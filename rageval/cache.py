"""On-disk caches so re-running a sweep never re-pays for embeddings or LLM calls."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import numpy as np


class KVCache:
    """Tiny SQLite key/value store for LLM responses (JSON values)."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self._conn.commit()
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            row = self._conn.execute("SELECT v FROM kv WHERE k = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (key, json.dumps(value, ensure_ascii=False))
            )
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM kv").fetchone()[0]


class ArrayCache:
    """Stores numpy arrays (embedding matrices) as .npy files keyed by a hash."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.dir / f"{key}.npy"

    def get(self, key: str):
        p = self.path(key)
        return np.load(p) if p.exists() else None

    def set(self, key: str, arr: np.ndarray) -> None:
        tmp = self.path(key).with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(self.path(key))
