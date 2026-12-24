"""Config loading, seeding and small shared helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    """Load .env (API keys) if python-dotenv is installed. Never committed to git."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(ROOT / ".env")


def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = deep_update(cfg, overrides or {})
    # Resolve relative paths against the project root.
    for key, val in cfg.get("paths", {}).items():
        p = Path(val)
        cfg["paths"][key] = str(p if p.is_absolute() else ROOT / p)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    ans, judge = cfg["llm"]["answerer"], cfg["llm"]["judge"]
    same = ans["backend"] == judge["backend"] and ans["model"] == judge["model"]
    if same and not cfg["llm"].get("allow_same_judge", False):
        raise ValueError(
            "The judge model must differ from the answerer model (self-grading inflates scores). "
            "Change llm.judge in config.yaml, or set llm.allow_same_judge: true if you really mean it."
        )
    for ov in cfg["retrieval"]["overlaps"]:
        if not 0 <= ov < 1:
            raise ValueError(f"retrieval.overlaps are fractions of the chunk size in [0, 1); got {ov}")


def overlap_tokens(chunk_size: int, overlap_frac: float) -> int:
    return int(round(chunk_size * overlap_frac))


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def stable_hash(obj: Any) -> str:
    """Deterministic hash of any JSON-serialisable object."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
