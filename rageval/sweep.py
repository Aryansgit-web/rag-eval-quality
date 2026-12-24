"""One command that sweeps retrieval configs (and a chosen subset for generation + judging) and
writes per-question JSONL plus CSV / Markdown summary tables."""
from __future__ import annotations

import csv
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from . import judge as J
from .cache import ArrayCache, KVCache
from .config import overlap_tokens, set_seeds
from .corpus import load_corpus
from .embed import build_embedder
from .evidence import EvidenceIndex
from .llm import build_llm
from .metrics import bootstrap_ci, mean, retrieval_metrics
from .pipeline import answer_question, build_index, is_abstention, make_tokenizer

log = logging.getLogger(__name__)


def load_questions(path: str | Path) -> list[dict]:
    qs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("//"):
                qs.append(json.loads(line))
    ids = [q["id"] for q in qs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in test set")
    return qs


def is_answerable(q: dict) -> bool:
    return q["type"] != "unanswerable"


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _fmt(x, ci=None) -> str:
    if x is None or x != x:
        return "–"
    s = f"{x:.2f}"
    if ci and ci[0] == ci[0]:
        s += f" ({ci[0]:.2f}–{ci[1]:.2f})"
    return s


def _gen_configs(cfg: dict) -> list[tuple[int, float, int]]:
    g = cfg["generation"]["configs"]
    r = cfg["retrieval"]
    if g == "all":
        return [(s, o, k) for s in r["chunk_sizes"] for o in r["overlaps"] for k in r["top_ks"]]
    return [(c["chunk_size"], c["overlap"], c["top_k"]) for c in g]


def run_sweep(cfg: dict, run_name: str | None = None, retrieval_only: bool = False, limit: int | None = None,
              allow_missing_evidence: bool = False) -> Path:
    seed = cfg["seed"]
    set_seeds(seed)
    paths = cfg["paths"]
    run_name = run_name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(paths["results_dir"]) / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    docs = load_corpus(paths["corpus_dir"])
    questions = load_questions(paths["questions"])
    if limit:
        questions = questions[:limit]
    ev = EvidenceIndex(docs, questions, cfg["evidence"]["fuzzy_threshold"], cfg["evidence"]["min_coverage"])
    if ev.missing:
        msg = "\n".join(f"  {m['id']}: [{m['title']}] {m['span']!r} ({m['reason']})" for m in ev.missing)
        if not allow_missing_evidence:
            raise SystemExit(f"Gold evidence spans not found in corpus:\n{msg}\n"
                             "Fix data/questions.jsonl (run `python -m rageval validate`) "
                             "or pass --allow-missing-evidence.")
        log.warning("Missing evidence (those items can never be 'hit'):\n%s", msg)

    cache_dir = Path(paths["cache_dir"])
    embedder = build_embedder(cfg, ArrayCache(cache_dir / "embeddings"))
    tokenizer = make_tokenizer(embedder)
    log.info("embedder=%s tokenizer=%s", embedder.name, tokenizer.name)
    qvecs = embedder.encode([q["question"] for q in questions], is_query=True)

    r = cfg["retrieval"]
    max_k = max(r["top_ks"] + [k for _, _, k in _gen_configs(cfg)])
    gen_set = set() if retrieval_only else set(_gen_configs(cfg))
    gen_sizes = {(s, o) for s, o, _ in gen_set}
    grid = sorted({(s, o) for s in r["chunk_sizes"] for o in r["overlaps"]} | gen_sizes)

    retr_rows, retr_summary, gen_rows = [], [], []
    indexes = {}
    for size, ov in grid:
        idx = build_index(docs, embedder, tokenizer, size, overlap_tokens(size, ov), r.get("prepend_title", True))
        indexes[(size, ov)] = idx
        results = idx.search(qvecs, max_k)
        log.info("chunk=%d overlap=%.3f -> %d chunks (%.0f%% exceed embedder max length)",
                 size, ov, len(idx.chunks), 100 * idx.truncated_frac)
        for k in sorted(set(r["top_ks"]) | {kk for s, o, kk in gen_set if (s, o) == (size, ov)}):
            per_q = []
            for q, res in zip(questions, results):
                if not is_answerable(q):
                    continue
                rel = ev.relevance_matrix(q, [c for c, _ in res])
                m = retrieval_metrics(rel, k)
                row = {"chunk_size": size, "overlap": ov, "top_k": k, "id": q["id"], "type": q["type"],
                       **{name.split("@")[0]: v for name, v in m.items()}}
                per_q.append(row)
            retr_rows.extend(per_q)
            for qtype in ["ALL"] + sorted({p["type"] for p in per_q}):
                sub = [p for p in per_q if qtype == "ALL" or p["type"] == qtype]
                retr_summary.append({"chunk_size": size, "overlap": ov, "top_k": k, "type": qtype, "n": len(sub),
                                     "n_chunks": len(idx.chunks), "truncated_frac": round(idx.truncated_frac, 3),
                                     **{m: round(mean(p[m] for p in sub), 4)
                                        for m in ("hit", "all", "recall", "mrr")}})
    _write_jsonl(out / "retrieval_per_question.jsonl", retr_rows)
    _write_csv(out / "retrieval_summary.csv", retr_summary)

    if gen_set:
        kv = KVCache(cache_dir / "llm_cache.sqlite")
        answerer = build_llm(cfg["llm"]["answerer"], seed, kv)
        judge = build_llm(cfg["llm"]["judge"], seed, kv)
        log.info("answerer=%s judge=%s", answerer.label, judge.label)
        gen_path = out / "generation_per_question.jsonl"
        with open(gen_path, "w", encoding="utf-8") as f:
            for size, ov, k in sorted(gen_set):
                results = indexes[(size, ov)].search(qvecs, k)
                desc = f"gen chunk={size} ov={ov} k={k}"
                for q, res in tqdm(list(zip(questions, results)), desc=desc):
                    rec = _evaluate_one(q, res, size, ov, k, answerer, judge, ev)
                    gen_rows.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
        log.info("LLM calls: answerer %d new / %d cached; judge %d new / %d cached",
                 answerer.calls, answerer.cache_hits, judge.calls, judge.cache_hits)

    summary = summarize(retr_rows, gen_rows, cfg, seed)
    _write_csv(out / "summary.csv", summary)
    (out / "summary.md").write_text(render_markdown(summary, retr_summary, cfg, run_name, embedder.name),
                                    encoding="utf-8")
    log.info("wrote %s", out)
    return out


def _evaluate_one(q, res, size, ov, k, answerer, judge, ev) -> dict:
    chunks = [c for c, _ in res]
    answer = answer_question(answerer, q["question"], chunks)
    abstained = is_abstention(answer)
    rec = {"chunk_size": size, "overlap": ov, "top_k": k, "id": q["id"], "type": q["type"],
           "question": q["question"], "gold_answer": q["gold_answer"], "answer": answer, "abstained": abstained,
           "retrieved": [{"chunk_id": c.chunk_id, "title": c.title, "score": round(s, 4), "text": c.text}
                         for c, s in res]}
    if is_answerable(q):
        rel = ev.relevance_matrix(q, chunks)
        for i, row in enumerate(rel):
            rec["retrieved"][i]["relevant"] = any(row)
        rec.update({n.split("@")[0]: v for n, v in retrieval_metrics(rel, k).items()})
        if abstained:
            rec.update({"faithfulness": None, "claims": [], "correctness": 0.0, "grade": "abstained"})
        else:
            rec.update(J.faithfulness(judge, q["question"], answer, chunks))
            rec.update(J.grade(judge, q["question"], q["gold_answer"], answer))
    else:
        rec["correctness"] = 1.0 if abstained else 0.0
        rec["grade"] = "correct_abstention" if abstained else "answered_unanswerable"
        if not abstained:  # still check whether what it said is grounded
            rec.update(J.faithfulness(judge, q["question"], answer, chunks))
    return rec


def summarize(retr_rows, gen_rows, cfg, seed) -> list[dict]:
    rows = []
    retr_by = defaultdict(list)
    for r in retr_rows:
        retr_by[(r["chunk_size"], r["overlap"], r["top_k"])].append(r)
    gen_by = defaultdict(list)
    for g in gen_rows:
        gen_by[(g["chunk_size"], g["overlap"], g["top_k"])].append(g)
    for key in sorted(set(retr_by) | set(gen_by)):
        rr, gg = retr_by.get(key, []), gen_by.get(key, [])
        row = {"chunk_size": key[0], "overlap": key[1], "top_k": key[2], "n_answerable": len(rr)}
        for m in ("hit", "all", "recall", "mrr"):
            vals = [x[m] for x in rr]
            row[m] = mean(vals)
            row[m + "_ci"] = bootstrap_ci(vals, seed=seed)
        if gg:
            ans = [g for g in gg if g["type"] != "unanswerable"]
            una = [g for g in gg if g["type"] == "unanswerable"]
            faith = [g.get("faithfulness") for g in gg if g.get("faithfulness") is not None]
            corr = [g["correctness"] for g in ans if g.get("correctness") is not None]
            row.update({
                "faithfulness": mean(faith), "faithfulness_ci": bootstrap_ci(faith, seed=seed),
                "correctness": mean(corr), "correctness_ci": bootstrap_ci(corr, seed=seed),
                "abstain_acc_unanswerable": mean([float(g["abstained"]) for g in una]),
                "false_abstain_rate": mean([float(g["abstained"]) for g in ans]),
                "n_unanswerable": len(una),
                "judge_errors": sum(1 for g in gg if g.get("judge_error") or
                                    (g.get("grade") is None and g["type"] != "unanswerable")),
            })
        rows.append(row)
    return rows


def render_markdown(summary, retr_summary, cfg, run_name, embedder_name) -> str:
    a, j = cfg["llm"]["answerer"], cfg["llm"]["judge"]
    lines = [f"# Results: {run_name}", "",
             f"- Embedder: `{embedder_name}`  ",
             f"- Answerer: `{a['backend']}:{a['model']}`  Judge: `{j['backend']}:{j['model']}`  ",
             f"- Seed: {cfg['seed']}. Values are means; brackets are 95% bootstrap CIs over questions.", ""]
    gen = [s for s in summary if "faithfulness" in s]
    if gen:
        lines += ["## Generation + retrieval (configs that were answered and judged)", "",
                  "| chunk | overlap | k | hit@k | recall@k | MRR | faithfulness | correctness | "
                  "abstain acc. (unans.) | false abstain |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for s in gen:
            lines.append(f"| {s['chunk_size']} | {s['overlap']} | {s['top_k']} | {_fmt(s['hit'], s['hit_ci'])} | "
                         f"{_fmt(s['recall'])} | {_fmt(s['mrr'])} | "
                         f"{_fmt(s['faithfulness'], s['faithfulness_ci'])} | "
                         f"{_fmt(s['correctness'], s['correctness_ci'])} | "
                         f"{_fmt(s['abstain_acc_unanswerable'])} | {_fmt(s['false_abstain_rate'])} |")
        lines.append("")
    lines += ["## Retrieval sweep (all questions with gold evidence)", "",
              "| chunk | overlap | k | hit@k | all@k | recall@k | MRR | % chunks truncated by embedder |",
              "|---|---|---|---|---|---|---|---|"]
    for s in retr_summary:
        if s["type"] != "ALL":
            continue
        lines.append(f"| {s['chunk_size']} | {s['overlap']} | {s['top_k']} | {_fmt(s['hit'])} | {_fmt(s['all'])} | "
                     f"{_fmt(s['recall'])} | {_fmt(s['mrr'])} | {100 * s['truncated_frac']:.0f}% |")
    lines += ["", "## Retrieval by question type (recall@k)", ""]
    types = sorted({s["type"] for s in retr_summary if s["type"] != "ALL"})
    lines += ["| chunk | overlap | k | " + " | ".join(types) + " |", "|---|---|---|" + "---|" * len(types)]
    by = defaultdict(dict)
    for s in retr_summary:
        by[(s["chunk_size"], s["overlap"], s["top_k"])][s["type"]] = s
    for key in sorted(by):
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | " +
                     " | ".join(_fmt(by[key].get(t, {}).get("recall")) for t in types) + " |")
    return "\n".join(lines) + "\n"
