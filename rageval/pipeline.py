"""The RAG pipeline: chunk -> embed -> FAISS -> top-k -> grounded answer."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import prompts
from .chunking import Chunk, HFTokenizer, RegexTokenizer, Tokenizer, chunk_corpus
from .corpus import Document
from .embed import Embedder, VectorIndex
from .llm import LLM


def make_tokenizer(embedder: Embedder) -> Tokenizer:
    inner = getattr(embedder, "inner", embedder)
    hf = getattr(inner, "hf_tokenizer", None)
    if hf is not None and getattr(hf, "is_fast", False):
        return HFTokenizer(hf, inner.name)
    return RegexTokenizer()


@dataclass
class RetrievalIndex:
    chunk_size: int
    overlap: int
    chunks: list[Chunk]
    index: VectorIndex
    truncated_frac: float  # share of chunks longer than the embedder's max_seq_length

    def search(self, query_vecs: np.ndarray, k: int) -> list[list[tuple[Chunk, float]]]:
        scores, ids = self.index.search(query_vecs, k)
        return [[(self.chunks[i], float(s)) for i, s in zip(row_ids, row_s) if i >= 0]
                for row_ids, row_s in zip(ids, scores)]


def build_index(docs: list[Document], embedder: Embedder, tokenizer: Tokenizer, size: int, overlap: int,
                prepend_title: bool = True) -> RetrievalIndex:
    chunks = chunk_corpus(docs, tokenizer, size, overlap)
    vecs = embedder.encode([c.embed_text(prepend_title) for c in chunks], is_query=False)
    max_len = embedder.max_seq_length
    # +title tokens and special tokens make this approximate; it flags configs the embedder truncates.
    truncated = sum(c.n_tokens + 16 > max_len for c in chunks) / len(chunks) if max_len else 0.0
    return RetrievalIndex(size, overlap, chunks, VectorIndex(vecs), truncated)


_NOT_FOUND_RE = re.compile(r"^\W*not\s+found\b", re.I)


def is_abstention(answer: str) -> bool:
    a = answer.strip()
    return bool(_NOT_FOUND_RE.match(a)) or prompts.NOT_FOUND in a


def answer_question(llm: LLM, question: str, chunks: list[Chunk]) -> str:
    return llm.chat(prompts.ANSWER_SYSTEM, prompts.answer_user(question, chunks)).strip()
