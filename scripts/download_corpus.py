"""Download and clean the Wikipedia corpus (25 space-mission articles).

Reproducibility: the first run records each article's revision id in data/corpus/manifest.json.
Later runs (and anyone cloning your repo) download exactly those revisions, so the gold spans in
data/questions.jsonl keep matching. Use --refresh to move to the latest revisions on purpose.

    python scripts/download_corpus.py            # uses pinned revisions if the manifest has them
    python scripts/download_corpus.py --refresh  # re-pin to latest revisions
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "corpus"
API = "https://en.wikipedia.org/w/api.php"

# Theme: robotic and crewed space missions. Several near-duplicate families on purpose
# (Apollo 8/11/13/17, Voyager 1/2, Curiosity/Perseverance/Viking 1) to stress retrieval.
ARTICLES = [
    "Apollo 8", "Apollo 11", "Apollo 13", "Apollo 17", "Apollo–Soyuz",
    "Sputnik 1", "Vostok 1",
    "Voyager 1", "Voyager 2", "Pioneer 10", "New Horizons",
    "Hubble Space Telescope", "James Webb Space Telescope",
    "Cassini–Huygens", "Juno (spacecraft)", "Galileo (spacecraft)",
    "Rosetta (spacecraft)", "Hayabusa2", "Parker Solar Probe",
    "Curiosity (rover)", "Perseverance (rover)", "Ingenuity (helicopter)", "Viking 1",
    "Chandrayaan-3", "Mars Orbiter Mission",
]

DROP_SECTIONS = {"references", "external links", "see also", "notes", "further reading", "bibliography",
                 "sources", "citations", "footnotes", "explanatory notes", "gallery", "works cited"}
DROP_SELECTORS = ["table", "style", "script", "sup.reference", "sup.noprint", "span.mw-editsection",
                  ".navbox", ".infobox", ".thumb", "figure", ".hatnote", ".metadata", ".mw-empty-elt",
                  ".reflist", ".refbegin", ".gallery", ".sidebar", ".shortdescription", ".mw-references-wrap",
                  "math", ".mwe-math-element", ".noprint", "link"]


def session() -> requests.Session:
    s = requests.Session()
    # Wikimedia asks API clients for a descriptive User-Agent. Put your own contact in .env if you like.
    ua = os.environ.get("WIKI_USER_AGENT", "rag-answer-quality-eval/0.1 (student research project)")
    s.headers["User-Agent"] = ua
    return s


def api_get(s: requests.Session, **params) -> dict:
    params = {"format": "json", "formatversion": "2", **params}
    for attempt in range(6):
        r = s.get(API, params=params, timeout=60)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(float(r.headers.get("retry-after", 2 ** attempt)))
            continue
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(f"Wikipedia API error: {data['error']}")
        return data
    raise RuntimeError("Wikipedia API kept failing")


def latest_revision(s, title: str) -> tuple[str, int, int]:
    data = api_get(s, action="query", prop="revisions", rvprop="ids", titles=title, redirects=1)
    page = data["query"]["pages"][0]
    if page.get("missing"):
        raise RuntimeError(f"No Wikipedia page named {title!r}")
    return page["title"], page["pageid"], page["revisions"][0]["revid"]


def fetch_html(s, revid: int) -> str:
    data = api_get(s, action="parse", oldid=revid, prop="text", disablelimitreport=1, disableeditsection=1)
    return data["parse"]["text"]


def clean_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for sel in DROP_SELECTORS:
        for el in soup.select(sel):
            el.decompose()
    root = soup.select_one(".mw-parser-output") or soup
    parts: list[str] = []
    skipping = False
    for el in root.find_all(["h2", "h3", "h4", "p", "li"], recursive=True):
        if el.name in ("h2", "h3", "h4"):
            heading = el.get_text().strip()
            if el.name == "h2":
                skipping = heading.lower() in DROP_SECTIONS
            if not skipping:
                parts.append(f"\n## {heading}\n")
            continue
        if skipping:
            continue
        if el.name == "li" and el.find_parent(["li"]):  # nested items are covered by their parent
            continue
        # No separator: inline links must not split words ("Earth's", "1990,").
        text = re.sub(r"\s+", " ", el.get_text()).strip()
        if not text:
            continue
        parts.append(("- " if el.name == "li" else "") + text)
    text = "\n".join(parts)
    text = re.sub(r"\[(?:\d+|[a-z]|citation needed|clarification needed|when\?|which\?|note \d+)\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ".txt"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="ignore pinned revisions and fetch the latest")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    pinned = {}
    if manifest_path.exists() and not args.refresh:
        pinned = {a["title"]: a for a in json.loads(manifest_path.read_text(encoding="utf-8"))["articles"]}
    s = session()
    articles = []
    for requested in ARTICLES:
        entry = pinned.get(requested)
        if entry and entry.get("revid"):
            title, pageid, revid = requested, entry.get("pageid"), entry["revid"]
        else:
            title, pageid, revid = latest_revision(s, requested)
        text = clean_html(fetch_html(s, revid))
        fname = slug(title)
        (OUT / fname).write_text(text, encoding="utf-8")
        sha = hashlib.sha256(text.encode()).hexdigest()[:16]
        articles.append({"title": requested, "pageid": pageid, "revid": revid, "file": fname,
                         "url": f"https://en.wikipedia.org/w/index.php?oldid={revid}",
                         "chars": len(text), "sha256_16": sha})
        print(f"{requested:32s} rev {revid}  {len(text):>7,} chars")
        time.sleep(0.5)  # be polite
    manifest = {"source": "English Wikipedia", "license": "CC BY-SA 4.0",
                "theme": "space missions", "articles": articles}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {len(articles)} articles to {OUT}. Commit manifest.json so revisions stay pinned.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
