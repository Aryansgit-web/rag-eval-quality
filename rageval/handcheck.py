"""Hand-checking the LLM judge.

export: samples ~20 judge verdicts (claims by default, stratified between "supported" and
        "unsupported") into a CSV with an empty `human_label` column for you to fill in.
score:  reads the filled CSV and reports raw agreement, Cohen's kappa and the disagreements.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from .metrics import cohen_kappa

TRUE = {"y", "yes", "true", "1", "supported", "correct", "t"}
FALSE = {"n", "no", "false", "0", "unsupported", "incorrect", "f"}


def _load_gen(run_dir: Path) -> list[dict]:
    p = run_dir / "generation_per_question.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} not found: run a sweep with generation first")
    return [json.loads(line) for line in p.open(encoding="utf-8")]


def _context(rec: dict) -> str:
    return "\n\n".join(f"[{i + 1}] {r['title']}\n{r['text']}" for i, r in enumerate(rec["retrieved"]))


def export(run_dir: str | Path, n: int = 20, seed: int = 42, kind: str = "claims", out: str | None = None) -> Path:
    run_dir = Path(run_dir)
    recs = _load_gen(run_dir)
    items = []
    if kind == "claims":
        for r in recs:
            for c in r.get("claims") or []:
                if c.get("supported") is None:
                    continue
                items.append({"config": f"{r['chunk_size']}/{r['overlap']}/{r['top_k']}", "id": r["id"],
                              "question": r["question"], "answer": r["answer"], "claim": c["claim"],
                              "judge_label": c["supported"], "judge_reason": c.get("reason", ""),
                              "context": _context(r)})
    elif kind == "grades":
        for r in recs:
            if r.get("grade") in ("correct", "partially_correct", "incorrect"):
                items.append({"config": f"{r['chunk_size']}/{r['overlap']}/{r['top_k']}", "id": r["id"],
                              "question": r["question"], "gold_answer": r["gold_answer"], "answer": r["answer"],
                              "judge_label": r["grade"] == "correct", "judge_reason": r.get("grade_reason", ""),
                              "judge_grade": r["grade"]})
    else:
        raise ValueError("kind must be claims or grades")
    rng = random.Random(seed)
    pos = [i for i in items if i["judge_label"]]
    neg = [i for i in items if not i["judge_label"]]
    rng.shuffle(pos)
    rng.shuffle(neg)
    # Stratify: up to half from each class, so you actually test the judge's "no" verdicts too.
    take_neg = min(len(neg), n // 2)
    sample = neg[:take_neg] + pos[: n - take_neg]
    if len(sample) < n:
        sample += neg[take_neg: take_neg + n - len(sample)]
    rng.shuffle(sample)
    out_path = Path(out) if out else run_dir / f"handcheck_{kind}.csv"
    cols = list(sample[0].keys()) + ["human_label", "human_notes"] if sample else []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, s in enumerate(sample):
            w.writerow({**s, "human_label": "", "human_notes": ""})
    print(f"Wrote {len(sample)} items ({sum(not s['judge_label'] for s in sample)} judged negative) to {out_path}")
    print("Fill `human_label` with y/n WITHOUT looking at judge_label first (cover that column), then run "
          f"`python -m rageval handcheck score {out_path}`")
    return out_path


def score(csv_path: str | Path) -> dict:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    judge, human, disagreements = [], [], []
    for r in rows:
        h = r.get("human_label", "").strip().lower()
        if h not in TRUE | FALSE:
            continue
        jl = r["judge_label"].strip().lower() in TRUE
        hl = h in TRUE
        judge.append(jl)
        human.append(hl)
        if jl != hl:
            disagreements.append(r)
    n = len(judge)
    if n == 0:
        raise SystemExit("No rows have a y/n human_label yet.")
    agree = sum(a == b for a, b in zip(judge, human)) / n
    tp = sum(j and h for j, h in zip(judge, human))
    tn = sum((not j) and (not h) for j, h in zip(judge, human))
    fp = sum(j and not h for j, h in zip(judge, human))
    fn = sum((not j) and h for j, h in zip(judge, human))
    res = {"n": n, "agreement": agree, "kappa": cohen_kappa(judge, human),
           "judge_yes_human_yes": tp, "judge_no_human_no": tn, "judge_yes_human_no": fp, "judge_no_human_yes": fn}
    print(f"Labelled items: {n}")
    print(f"Raw agreement:  {agree:.2f}")
    print(f"Cohen's kappa:  {res['kappa']:.2f}   (>0.6 substantial, >0.8 near-perfect)")
    print(f"Judge too lenient (said yes, you said no): {fp}")
    print(f"Judge too strict  (said no, you said yes): {fn}")
    for d in disagreements:
        print(f"\n- [{d['id']}] {d.get('claim') or d.get('answer')}\n  judge={d['judge_label']} "
              f"reason={d['judge_reason'][:200]}\n  you: {d.get('human_notes', '')}")
    return res
