"""Retrieval metrics computed from a relevance matrix (rows = ranked chunks, cols = evidence items).

hit@k     1 if any evidence item is covered in the top k, else 0.
all@k     1 if every evidence item is covered in the top k (what multi-hop questions need).
recall@k  fraction of evidence items covered in the top k.
mrr@k     1 / rank of the first relevant chunk within the top k (0 if none).
"""
from __future__ import annotations

import math
from collections import Counter


def retrieval_metrics(rel: list[list[bool]], k: int) -> dict[str, float]:
    top = rel[:k]
    n_ev = len(rel[0]) if rel else 0
    if n_ev == 0:
        raise ValueError("question has no evidence items (unanswerable questions are skipped)")
    covered = [any(row[j] for row in top) for j in range(n_ev)]
    first = next((i for i, row in enumerate(top) if any(row)), None)
    return {
        f"hit@{k}": float(any(covered)),
        f"all@{k}": float(all(covered)),
        f"recall@{k}": sum(covered) / n_ev,
        f"mrr@{k}": 0.0 if first is None else 1.0 / (first + 1),
    }


def mean(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(xs: list[float], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean. With ~50 questions, differences < the CI width are noise."""
    import numpy as np

    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    arr = np.asarray(xs, dtype=float)
    boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[v] / n) * (cb[v] / n) for v in (True, False))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
