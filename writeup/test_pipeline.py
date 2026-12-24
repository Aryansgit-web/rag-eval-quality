"""Offline tests: no network, no model downloads (hashing embedder + mock LLM)."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rageval.chunking import RegexTokenizer, chunk_document  # noqa: E402
from rageval.config import load_config  # noqa: E402
from rageval.corpus import Document  # noqa: E402
from rageval.evidence import EvidenceIndex, find_span  # noqa: E402
from rageval.llm import LLMSettings, MockLLM, RetryableError, parse_json  # noqa: E402
from rageval.metrics import cohen_kappa, retrieval_metrics  # noqa: E402
from rageval.pipeline import is_abstention  # noqa: E402

DOCS = {
    "Apollo 11": "Apollo 11 was the first crewed Moon landing. Eagle landed at 20:17:40 UTC on Sunday July 20 "
                 "with fuel remaining. Command Module Pilot Michael Collins stayed in lunar orbit. " * 3,
    "Viking 1": "Viking 1 was a NASA Mars mission. The lander touched down on Mars on July 20, 1976, the first "
                "successful Mars lander in history. It operated for years. " * 3,
    "Voyager 2": "Voyager 2 is a space probe launched by NASA on August 20, 1977. It is the only spacecraft to "
                 "have visited either of the ice giant planets. " * 3,
}
QUESTIONS = [
    {"id": "a", "type": "single", "question": "Who was the command module pilot of Apollo 11?",
     "gold_answer": "Michael Collins", "evidence": [{"title": "Apollo 11", "span": "Command Module Pilot Michael Collins"}]},
    {"id": "b", "type": "single", "question": "When did the Viking 1 lander touch down on Mars?",
     "gold_answer": "July 20, 1976", "evidence": [{"title": "Viking 1", "span": "touched down on Mars on July 20, 1976"}]},
    {"id": "c", "type": "multi_hop", "question": "Which landed first, Viking 1 or Apollo 11's Eagle?",
     "gold_answer": "Apollo 11 (1969)", "evidence": [{"title": "Apollo 11", "span": "Eagle landed at 20:17:40 UTC"},
                                                     {"title": "Viking 1", "span": "July 20, 1976"}]},
    {"id": "d", "type": "unanswerable", "question": "What was the budget of Artemis III?",
     "gold_answer": "NOT FOUND", "evidence": []},
]


@pytest.fixture
def project(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    arts = []
    for i, (t, txt) in enumerate(DOCS.items()):
        (corpus / f"{i}.txt").write_text(txt, encoding="utf-8")
        arts.append({"title": t, "file": f"{i}.txt", "revid": i})
    (corpus / "manifest.json").write_text(json.dumps({"articles": arts}))
    qpath = tmp_path / "q.jsonl"
    qpath.write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    cfg = load_config(ROOT / "config.yaml", {
        "paths": {"corpus_dir": str(corpus), "questions": str(qpath), "cache_dir": str(tmp_path / "cache"),
                  "results_dir": str(tmp_path / "results")},
        "embedding": {"model": "hashing"},
        "retrieval": {"chunk_sizes": [16, 32], "overlaps": [0.0, 0.25], "top_ks": [1, 3]},
        "generation": {"configs": [{"chunk_size": 32, "overlap": 0.25, "top_k": 3}]},
        "llm": {"answerer": {"backend": "mock", "model": "answerer"}, "judge": {"backend": "mock", "model": "judge"}},
    })
    return cfg, tmp_path


def test_chunk_offsets_roundtrip():
    doc = Document("X", DOCS["Apollo 11"])
    chunks = chunk_document(doc, RegexTokenizer(), size=10, overlap=3)
    for c in chunks:
        assert doc.text[c.start:c.end] == c.text
        assert c.n_tokens <= 10
    assert chunks[-1].end == len(doc.text.rstrip())


def test_find_span_normalises_dashes_case_and_whitespace():
    text = "It orbits the Sun–Earth  L2 Lagrange point."
    m = find_span(text, "sun-earth l2 lagrange POINT")
    assert m and text[m[0].start:m[0].end] == "Sun–Earth  L2 Lagrange point"
    assert find_span(text, "completely absent phrase here") == []


def test_find_span_fuzzy():
    m = find_span("Eagle landed at 20:17:40 UTC on Sunday, July 20 with fuel", "Eagle landed at 20:17:40 UTC on Sunday July 20")
    assert m and m[0].method == "fuzzy"


def test_retrieval_metrics():
    rel = [[False, False], [True, False], [False, True]]
    m1 = retrieval_metrics(rel, 1)
    assert m1 == {"hit@1": 0.0, "all@1": 0.0, "recall@1": 0.0, "mrr@1": 0.0}
    m3 = retrieval_metrics(rel, 3)
    assert m3["hit@3"] == 1.0 and m3["all@3"] == 1.0 and m3["recall@3"] == 1.0 and m3["mrr@3"] == 0.5
    assert retrieval_metrics(rel, 2)["recall@2"] == 0.5


def test_relevance_is_span_based_not_chunk_id():
    doc = Document("Viking 1", DOCS["Viking 1"])
    ev = EvidenceIndex([doc], [QUESTIONS[1]])
    small = chunk_document(doc, RegexTokenizer(), 8, 0)
    big = chunk_document(doc, RegexTokenizer(), 64, 0)
    assert any(ev.relevant("b", 0, "Viking 1", c) for c in small)
    assert any(ev.relevant("b", 0, "Viking 1", c) for c in big)
    assert not ev.relevant("b", 0, "Apollo 11", big[0])


def test_abstention_detection():
    assert is_abstention("NOT FOUND")
    assert is_abstention("Not found.")
    assert is_abstention("The context does not say. NOT FOUND")
    assert not is_abstention("Michael Collins [1]")


def test_parse_json_lenient():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<think>hmm</think> Sure: {"claims": ["x"]} done') == {"claims": ["x"]}


def test_same_judge_rejected():
    with pytest.raises(ValueError):
        load_config(ROOT / "config.yaml", {"llm": {"answerer": {"backend": "mock", "model": "m"},
                                                   "judge": {"backend": "mock", "model": "m"}}})


def test_retry_then_cache(tmp_path, monkeypatch):
    from rageval.cache import KVCache

    calls = {"n": 0}

    class Flaky(MockLLM):
        def _call(self, system, user, json_mode):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RetryableError("429", retry_after=0)
            return "ok"

    monkeypatch.setattr("time.sleep", lambda s: None)
    llm = Flaky(LLMSettings("mock", "m"), KVCache(tmp_path / "c.sqlite"))
    assert llm.chat("s", "u") == "ok" and calls["n"] == 3
    assert llm.chat("s", "u") == "ok" and calls["n"] == 3  # served from cache
    assert llm.cache_hits == 1


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_full_sweep_handcheck_and_failures(project):
    from rageval.failures import extract
    from rageval.handcheck import export, score
    from rageval.sweep import run_sweep

    cfg, tmp = project
    out = run_sweep(cfg, "t")
    summary = list(csv.DictReader(open(out / "summary.csv")))
    assert len(summary) == 2 * 2 * 2  # sizes x overlaps x ks (gen config is inside the grid)
    gen = [json.loads(line) for line in open(out / "generation_per_question.jsonl")]
    assert len(gen) == len(QUESTIONS)
    assert all("hit" in g for g in gen if g["type"] != "unanswerable")
    md = (out / "summary.md").read_text()
    assert "faithfulness" in md and "| 32 | 0.25 | 3 |" in md

    # Second run hits the cache for every LLM call.
    out2 = run_sweep(cfg, "t2")
    assert (out2 / "generation_per_question.jsonl").read_text() == (out / "generation_per_question.jsonl").read_text()

    csv_path = export(out, n=4)
    rows = list(csv.DictReader(open(csv_path)))
    assert rows and rows[0]["human_label"] == ""
    for r in rows:
        r["human_label"] = "y" if r["judge_label"] == "True" else "n"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert score(csv_path)["agreement"] == 1.0
    assert extract(out).exists()


def test_clean_html():
    from download_corpus import clean_html

    html = """<div class="mw-parser-output"><table class="infobox"><tr><td>Launch date: July 16</td></tr></table>
    <p>It was the first crewed spacecraft to leave <a href="#">Earth</a>'s gravitational sphere on
    <a href="#">December 21</a>, 1968.<sup class="reference">[1]</sup></p>
    <div class="mw-heading"><h2>History</h2></div><p>Details here.[citation needed]</p>
    <h2>References</h2><ol><li>Some ref</li></ol></div>"""
    text = clean_html(html)
    assert "Earth's gravitational sphere on December 21, 1968." in text
    assert "## History" in text and "Details here." in text
    assert "infobox" not in text and "Launch date" not in text and "Some ref" not in text and "[1]" not in text
