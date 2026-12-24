# RAG answer-quality eval (space missions)

**Results:** [one-page write-up](writeup/WRITEUP.md) · [full tables](results/final/summary.md)

The published run used `--judge gemini:gemini-flash-lite-latest` and covers 99 of the 280 planned answers because of free-tier limits. Claude wrote the code and test questions.

A small, reproducible experiment: how do **chunk size** and **top-k** affect retrieval quality and
the correctness and faithfulness of RAG answers? Everything here is free: open-source code, Wikipedia
text, and free API tiers (Groq answers, Gemini judges). No GPU needed; local Ollama models are optional.

```
25 Wikipedia articles ─► chunk (256/512/1024 tok, overlap) ─► embed ─► FAISS ─► top-k ─► answerer LLM
                                                                         │                   │
56 questions + gold spans ─► hit@k, all@k, recall@k, MRR ◄───────────────┘                   ▼
                               judge LLM (different model): claim split + verify ─► faithfulness
                                                            grade vs gold answer ─► correctness
```

## 1. Install

Python 3.11–3.13.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# Get the small CPU-only build of torch first (saves a multi-GB download; no GPU is needed)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                                       # Windows: copy .env.example .env
python -m pytest -q                                        # offline tests, ~2 s
```

## 2. Get the corpus

```bash
python scripts/download_corpus.py
python -m rageval validate          # every gold span must be found in the text
git add data/corpus/manifest.json   # pins the exact Wikipedia revisions
```

The first download pins each article's revision id in `data/corpus/manifest.json`; later downloads
fetch exactly those revisions, so results are reproducible. If `validate` reports a missing span (an
article was edited since the test set was written), copy the right phrase from the `.txt` file into
`data/questions.jsonl`.

## 3. Set up the LLMs (all free)

**Default: cloud, no GPU needed.** The answerer is `openai/gpt-oss-120b` on Groq and the judge is
`gemini-flash-latest` on Gemini, so the two are different models (self-grading inflates scores; the
config refuses it). Your laptop only runs the small embedding model (about 1 GB of RAM).

1. Get a free Groq key at console.groq.com/keys and a free Gemini key at aistudio.google.com/apikey.
2. Put them in `.env` as `GROQ_API_KEY=...` and `GEMINI_API_KEY=...` (git ignores `.env`).
3. Check the model names still exist on your keys (free-tier models change often):

```bash
python -m rageval models groq
python -m rageval models gemini
```

If a default model is gone, pick another from those lists and change it in `config.yaml`
(`llm.answerer`, `llm.judge`) or per run with `--answerer groq:<model> --judge gemini:<model>`.

**Free-tier limits.** `requests_per_minute` in `config.yaml` keeps you under each provider's
per-minute limit, and 429 / 5xx errors are retried with backoff (honouring `Retry-After`). Free tiers
also have *daily* request caps. If you hit one, the run stops with an error; just rerun the same
command the next day. Every finished call is cached, so it picks up where it stopped. A full run is
about 280 answer calls and 800 judge calls (see below), so it may take more than one day.

**Optional: local models with Ollama.** Works offline, but on an 8 GB laptop without a strong GPU a
7–8B model is very slow and leaves little RAM free. A 3B model is the realistic local choice:

```bash
ollama pull qwen2.5:3b
python -m rageval sweep --answerer ollama:qwen2.5:3b --name local
```

(The judge stays on Gemini, which keeps it a different model.) Any OpenAI-compatible server
(OpenRouter free models, LM Studio) also works via `backend: openai_compatible`.

## 4. Run

```bash
# Retrieval only: no LLM, a few minutes on CPU. Start here.
python -m rageval sweep --retrieval-only --name retrieval

# Smoke test the LLM path on 5 questions
python -m rageval sweep --limit 5 --name smoke

# Full run: retrieval grid + answering/judging on the configs in config.yaml -> generation
python -m rageval sweep --name main
```

Each run writes to `results/<name>/`:

| File | What |
|---|---|
| `summary.md` / `summary.csv` | the results tables (means and 95% bootstrap CIs) |
| `retrieval_summary.csv` | every chunk/overlap/k, overall and by question type |
| `retrieval_per_question.jsonl`, `generation_per_question.jsonl` | per-question detail: retrieved chunks, answer, claims, verdicts |
| `config.json` | the exact config used |

**Everything is cached** in `.cache/` (embeddings as `.npy`, LLM responses in SQLite). A crashed or
rate-limited run simply resumes when you rerun the same command, and a finished run costs nothing to
repeat. This also lets you spread a large run over several days of free-tier quota. Delete `.cache/`
to force fresh calls. Changing a prompt in `rageval/prompts.py` re-runs only that step.

**Cost of a full run:** 5 generation configs × 56 questions = 280 answers, plus about 3 judge calls each,
so roughly 280 answerer calls and 800 judge calls. Fewer configs in `generation.configs` = faster.

## 5. Check the judge by hand

```bash
python -m rageval handcheck export results/main --n 20     # writes results/main/handcheck_claims.csv
# open the CSV, hide the judge_label column, fill human_label with y/n for each claim vs context
python -m rageval handcheck score results/main/handcheck_claims.csv
```

The sample is stratified so about half are claims the judge called *unsupported*. `score` prints raw
agreement, Cohen's kappa and every disagreement. `--kind grades` does the same for correctness grades.

## 6. Write it up

```bash
python -m rageval failures results/main --config 512/0.125/5   # failure examples by category
```

Then fill in `writeup/TEMPLATE.md` (one page: setup, results table, judge agreement, 3–5 failures).

## How it works

**Metrics.** Retrieval metrics use only answerable questions (48).
- `hit@k`: any gold passage in the top k. `all@k`: *every* gold passage in the top k (what multi-hop needs).
- `recall@k`: fraction of gold passages in the top k. `MRR`: 1 / rank of the first gold passage.
- `faithfulness`: the judge splits the answer into atomic claims, then checks each against the
  retrieved context; score = supported / total. Abstentions ("NOT FOUND") are not scored.
- `correctness`: judge compares the answer to the gold answer (correct 1, partial 0.5, incorrect 0).
  Saying NOT FOUND to an answerable question scores 0.
- `abstain acc.`: share of the 8 unanswerable questions answered with NOT FOUND. `false abstain`:
  share of answerable questions wrongly answered NOT FOUND.

**Gold evidence by text span, not chunk id.** Each question lists `{title, span}` pairs. The span is
located in the article (case/whitespace/dash-insensitive, fuzzy fallback at 90), and a retrieved
chunk counts as relevant if it covers ≥ 50% of the span. That's why one set of labels works for every
chunk size and overlap.

**Test set** (`data/questions.jsonl`, 56 questions): 32 single-fact, 8 near-duplicate (Voyager 1 vs 2,
Curiosity vs Perseverance, Apollo commanders, Hubble vs Webb), 8 multi-hop across two articles, 8
unanswerable (false premises and out-of-corpus missions). Gold spans were checked against the live
articles on 2026-12-17.

**Chunking** counts tokens with the embedding model's own tokenizer and keeps exact character
offsets. The default embedder (`ibm-granite/granite-embedding-small-english-r2`, 47M params) reads up
to 8k tokens, so 1024-token chunks are not truncated; the results table reports the share of
truncated chunks if you switch to a 512-token model like `BAAI/bge-small-en-v1.5`.

**Reproducibility.** Pinned packages and Wikipedia revisions, seed 42 everywhere (Python, NumPy,
torch, LLM `seed` parameter), temperature 0, exact (flat) FAISS search, cached LLM responses. Local
models can still differ slightly across hardware; the cache makes a given machine's results stable.

## Layout

```
config.yaml              all settings
scripts/download_corpus.py
data/questions.jsonl     test set          data/corpus/manifest.json   pinned revisions
rageval/
  chunking.py embed.py pipeline.py         RAG pipeline
  llm.py                                   Ollama / Groq / Gemini / OpenAI-compatible / mock
  evidence.py metrics.py judge.py prompts.py
  sweep.py handcheck.py failures.py __main__.py
tests/                   offline tests (hashing embedder + mock LLM)
writeup/TEMPLATE.md
```

Wikipedia text is CC BY-SA 4.0; cite the article revisions from the manifest if you publish results.
