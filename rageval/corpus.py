"""Load the cleaned corpus written by scripts/download_corpus.py."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    title: str
    text: str
    url: str = ""
    revid: int | None = None


def load_corpus(corpus_dir: str | Path) -> list[Document]:
    corpus_dir = Path(corpus_dir)
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No corpus at {corpus_dir}. Run: python scripts/download_corpus.py"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("articles"):
        raise FileNotFoundError("Corpus manifest is empty. Run: python scripts/download_corpus.py")
    docs = []
    for entry in manifest["articles"]:
        path = corpus_dir / entry["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} listed in manifest but missing; re-run the download script")
        docs.append(
            Document(
                title=entry["title"],
                text=path.read_text(encoding="utf-8"),
                url=entry.get("url", ""),
                revid=entry.get("revid"),
            )
        )
    # Sorted for determinism regardless of filesystem order.
    return sorted(docs, key=lambda d: d.title)
