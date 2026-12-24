"""Gold-evidence matching by TEXT SPAN, not chunk id.

Each question lists evidence items {title, span}. We locate every occurrence of the span in the
article (whitespace/case/dash/quote-insensitive, with a fuzzy fallback) and get character
intervals. A retrieved chunk counts as relevant to an evidence item when it comes from that
article and covers at least `min_coverage` of one occurrence. Because this works on character
offsets, the same gold labels stay valid for every chunk size and overlap.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .chunking import Chunk
from .corpus import Document

_TRANS = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2018": "'", "\u2019": "'",
                        "\u201c": '"', "\u201d": '"', "\u00a0": " "})


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Lower-case, unify dashes/quotes, collapse whitespace. Returns (normalized, index map),
    where map[i] is the original char index of normalized char i."""
    out, idx = [], []
    prev_space = False
    for i, ch in enumerate(text):
        ch = unicodedata.normalize("NFKC", ch).translate(_TRANS).lower()
        for c in ch:
            if c.isspace():
                if prev_space:
                    continue
                c, prev_space = " ", True
            else:
                prev_space = False
            out.append(c)
            idx.append(i)
    return "".join(out), idx


def normalize(text: str) -> str:
    return normalize_with_map(text)[0].strip()


@dataclass
class SpanMatch:
    start: int
    end: int
    method: str  # "exact" | "fuzzy"
    score: float


def find_span(doc_text: str, span: str, fuzzy_threshold: float = 90.0) -> list[SpanMatch]:
    norm_doc, idx = normalize_with_map(doc_text)
    norm_span = normalize(span)
    if not norm_span:
        return []
    matches = [SpanMatch(idx[m.start()], idx[m.end() - 1] + 1, "exact", 100.0)
               for m in re.finditer(re.escape(norm_span), norm_doc)]
    if matches:
        return matches
    try:
        from rapidfuzz import fuzz
    except ImportError:  # pragma: no cover
        return []
    al = fuzz.partial_ratio_alignment(norm_span, norm_doc, score_cutoff=fuzzy_threshold)
    if al is None or al.dest_end <= al.dest_start:
        return []
    return [SpanMatch(idx[al.dest_start], idx[al.dest_end - 1] + 1, "fuzzy", al.score)]


class EvidenceIndex:
    """Pre-computes span locations for all questions once per corpus."""

    def __init__(self, docs: list[Document], questions: list[dict], fuzzy_threshold: float = 90.0,
                 min_coverage: float = 0.5):
        self.min_coverage = min_coverage
        by_title = {d.title: d for d in docs}
        self.locations: dict[tuple[str, int], list[SpanMatch]] = {}
        self.missing: list[dict] = []
        for q in questions:
            for j, ev in enumerate(q.get("evidence", [])):
                doc = by_title.get(ev["title"])
                found = find_span(doc.text, ev["span"], fuzzy_threshold) if doc else []
                self.locations[(q["id"], j)] = found
                if not found:
                    self.missing.append({"id": q["id"], "title": ev["title"], "span": ev["span"],
                                         "reason": "article not in corpus" if doc is None else "span not found"})

    def relevant(self, qid: str, ev_idx: int, ev_title: str, chunk: Chunk) -> bool:
        if chunk.title != ev_title:
            return False
        for m in self.locations.get((qid, ev_idx), []):
            overlap = min(chunk.end, m.end) - max(chunk.start, m.start)
            if overlap > 0 and overlap / (m.end - m.start) >= self.min_coverage:
                return True
        return False

    def relevance_matrix(self, q: dict, chunks: list[Chunk]) -> list[list[bool]]:
        """rows = retrieved chunks (in rank order), cols = evidence items."""
        return [[self.relevant(q["id"], j, ev["title"], c) for j, ev in enumerate(q.get("evidence", []))]
                for c in chunks]
