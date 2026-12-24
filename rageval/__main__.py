"""Command line entry point: `python -m rageval <command>`."""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config, load_env


def _overrides(args) -> dict:
    ov: dict = {}
    if getattr(args, "answerer", None):
        b, m = args.answerer.split(":", 1)
        ov.setdefault("llm", {})["answerer"] = {"backend": b, "model": m}
    if getattr(args, "judge", None):
        b, m = args.judge.split(":", 1)
        ov.setdefault("llm", {})["judge"] = {"backend": b, "model": m}
    if getattr(args, "embedder", None):
        ov["embedding"] = {"model": args.embedder}
    return ov


def main(argv=None) -> int:
    load_env()
    p = argparse.ArgumentParser(prog="rageval", description=__doc__)
    p.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sweep", help="run the config sweep and write CSV/Markdown tables")
    s.add_argument("--name", help="run name (folder under results/)")
    s.add_argument("--retrieval-only", action="store_true", help="skip LLM answering and judging")
    s.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    s.add_argument("--allow-missing-evidence", action="store_true")
    s.add_argument("--answerer", help="override, e.g. ollama:qwen2.5:7b or groq:openai/gpt-oss-120b")
    s.add_argument("--judge", help="override, e.g. ollama:llama3.1:8b or gemini:gemini-flash-latest")
    s.add_argument("--embedder", help="override embedding model name")

    sub.add_parser("validate", help="check every gold evidence span is found in the downloaded corpus")

    m = sub.add_parser("models", help="list models available for a backend (free-tier IDs change often)")
    m.add_argument("backend", choices=["ollama", "groq", "gemini"])

    h = sub.add_parser("handcheck", help="export judge verdicts for hand-labelling, or score your labels")
    hs = h.add_subparsers(dest="hcmd", required=True)
    he = hs.add_parser("export")
    he.add_argument("run_dir")
    he.add_argument("--n", type=int, default=20)
    he.add_argument("--kind", choices=["claims", "grades"], default="claims")
    he.add_argument("--out")
    hsc = hs.add_parser("score")
    hsc.add_argument("csv")

    f = sub.add_parser("failures", help="write failure examples for the write-up")
    f.add_argument("run_dir")
    f.add_argument("--config", dest="gen_config", help="chunk/overlap/k, e.g. 512/0.125/5")
    f.add_argument("--per-category", type=int, default=2)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    if args.cmd == "models":
        from .llm import list_models

        print("\n".join(list_models(args.backend)))
        return 0
    if args.cmd == "handcheck" and args.hcmd == "score":
        from .handcheck import score

        score(args.csv)
        return 0

    cfg = load_config(args.config, _overrides(args))
    if args.cmd == "sweep":
        from .sweep import run_sweep

        out = run_sweep(cfg, args.name, args.retrieval_only, args.limit, args.allow_missing_evidence)
        print((out / "summary.md").read_text(encoding="utf-8"))
    elif args.cmd == "validate":
        return validate(cfg)
    elif args.cmd == "handcheck":
        from .handcheck import export

        export(args.run_dir, args.n, cfg["seed"], args.kind, args.out)
    elif args.cmd == "failures":
        from .failures import extract

        extract(args.run_dir, args.gen_config, args.per_category, cfg["seed"])
    return 0


def validate(cfg: dict) -> int:
    from collections import Counter

    from .corpus import load_corpus
    from .evidence import EvidenceIndex
    from .sweep import load_questions

    docs = load_corpus(cfg["paths"]["corpus_dir"])
    qs = load_questions(cfg["paths"]["questions"])
    ev = EvidenceIndex(docs, qs, cfg["evidence"]["fuzzy_threshold"], cfg["evidence"]["min_coverage"])
    print(f"{len(docs)} articles, {len(qs)} questions: {dict(Counter(q['type'] for q in qs))}")
    fuzzy = [(k, m) for k, ms in ev.locations.items() for m in ms if m.method == "fuzzy"]
    for (qid, j), mt in fuzzy:
        print(f"  fuzzy match {qid} evidence {j}: score {mt.score:.0f}")
    bad_q = [q["id"] for q in qs if q["type"] != "unanswerable" and not q.get("evidence")]
    if bad_q:
        print(f"Answerable questions without evidence: {bad_q}")
    if ev.missing:
        print("MISSING spans (edit data/questions.jsonl so each span is copied from the article text):")
        for mm in ev.missing:
            print("  " + json.dumps(mm, ensure_ascii=False))
        return 1
    print("All gold evidence spans found.")
    return 0 if not bad_q else 1


if __name__ == "__main__":
    sys.exit(main())
