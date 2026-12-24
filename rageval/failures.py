"""Pull failure examples out of a run for the write-up."""
from __future__ import annotations

import json
import random
from pathlib import Path

CATEGORIES = {
    "retrieval_miss": ("Retrieval miss: no gold passage in the top-k",
                       lambda r: r["type"] != "unanswerable" and r.get("hit") == 0.0),
    "partial_multihop": ("Multi-hop: only some of the needed passages were retrieved",
                         lambda r: r["type"] == "multi_hop" and r.get("hit") == 1.0 and r.get("all") == 0.0),
    "unfaithful": ("Unfaithful: answer contains claims the context does not support",
                   lambda r: r.get("faithfulness") is not None and r["faithfulness"] < 1.0),
    "wrong_despite_retrieval": ("Wrong answer even though the gold passage was retrieved",
                                lambda r: r.get("hit") == 1.0 and r.get("correctness") == 0.0 and not r["abstained"]),
    "false_abstention": ("Said NOT FOUND although the gold passage was retrieved",
                         lambda r: r["type"] != "unanswerable" and r["abstained"] and r.get("hit") == 1.0),
    "answered_unanswerable": ("Answered a question the corpus cannot answer",
                              lambda r: r["type"] == "unanswerable" and not r["abstained"]),
}


def extract(run_dir: str | Path, config: str | None = None, per_category: int = 2, seed: int = 42,
            out: str | None = None) -> Path:
    run_dir = Path(run_dir)
    recs = [json.loads(line) for line in (run_dir / "generation_per_question.jsonl").open(encoding="utf-8")]
    if config:
        size, ov, k = config.split("/")
        recs = [r for r in recs if (str(r["chunk_size"]), str(r["overlap"]), str(r["top_k"])) == (size, ov, k)]
        if not recs:
            raise SystemExit(f"no records for config {config} (format chunk/overlap/k, e.g. 512/0.125/5)")
    rng = random.Random(seed)
    lines = [f"# Failure examples ({run_dir.name}{', config ' + config if config else ''})", "",
             "Pick 3-5 of these for the write-up and fill in the diagnosis line yourself.", ""]
    for name, (title, pred) in CATEGORIES.items():
        hits = sorted((r for r in recs if pred(r)), key=lambda r: (r["id"], r["chunk_size"], r["top_k"]))
        lines += [f"## {title} ({len(hits)} cases)", ""]
        for r in rng.sample(hits, min(per_category, len(hits))):
            lines += [f"### {r['id']} ({r['type']}, chunk {r['chunk_size']}, overlap {r['overlap']}, k {r['top_k']})",
                      f"- **Question:** {r['question']}",
                      f"- **Gold answer:** {r['gold_answer']}",
                      f"- **Model answer:** {r['answer']}",
                      f"- **Retrieved:** " + "; ".join(
                          f"{x['title']} ({x['score']:.2f}{', gold' if x.get('relevant') else ''})"
                          for x in r["retrieved"])]
            bad = [c for c in (r.get("claims") or []) if c.get("supported") is False]
            for c in bad:
                lines.append(f"- **Unsupported claim:** {c['claim']} (judge: {c.get('reason', '')})")
            if r.get("grade_reason"):
                lines.append(f"- **Grade:** {r.get('grade')} ({r['grade_reason']})")
            lines += ["- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_", ""]
    out_path = Path(out) if out else run_dir / "failures.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")
    return out_path
