"""Token-based chunking that keeps exact character offsets into each article.

Chunk sizes are measured in tokens of the *embedding model's own tokenizer* when it is
available, so "512 tokens" means what the embedder actually sees. A regex word/punctuation
tokenizer is the fallback (used in tests and when no model is loaded).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .corpus import Document


class Tokenizer(Protocol):
    name: str

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character (start, end) span of every token in `text`."""


class RegexTokenizer:
    name = "regex-words"
    _pat = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in self._pat.finditer(text)]


class HFTokenizer:
    """Wraps a Hugging Face *fast* tokenizer (needed for offset mappings)."""

    def __init__(self, hf_tokenizer, name: str):
        if not getattr(hf_tokenizer, "is_fast", False):
            raise ValueError("Need a fast tokenizer for offset mapping")
        self.tok = hf_tokenizer
        self.name = name

    def offsets(self, text: str) -> list[tuple[int, int]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        return [(s, e) for s, e in enc["offset_mapping"] if e > s]


@dataclass
class Chunk:
    chunk_id: str
    title: str
    text: str
    start: int  # char offset in the article
    end: int
    n_tokens: int

    def embed_text(self, prepend_title: bool) -> str:
        return f"{self.title}\n{self.text}" if prepend_title else self.text


def chunk_document(doc: Document, tokenizer: Tokenizer, size: int, overlap: int) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be < size")
    offs = tokenizer.offsets(doc.text)
    chunks: list[Chunk] = []
    step = size - overlap
    i = 0
    while i < len(offs):
        j = min(i + size, len(offs))
        start, end = offs[i][0], offs[j - 1][1]
        chunks.append(
            Chunk(
                chunk_id=f"{doc.title}::{len(chunks)}",
                title=doc.title,
                text=doc.text[start:end],
                start=start,
                end=end,
                n_tokens=j - i,
            )
        )
        if j == len(offs):
            break
        i += step
    return chunks


def chunk_corpus(docs: list[Document], tokenizer: Tokenizer, size: int, overlap: int) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, tokenizer, size, overlap))
    return out
