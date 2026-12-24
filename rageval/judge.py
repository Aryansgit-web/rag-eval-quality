"""LLM-as-judge: faithfulness (claim splitting + per-claim verification) and answer correctness.

The judge is a DIFFERENT model from the answerer (enforced in config.py)."""
from __future__ import annotations

import logging

from . import prompts
from .llm import LLM, LLMError, parse_json

log = logging.getLogger(__name__)

GRADE_SCORES = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


def _chat_json(llm: LLM, system: str, user: str) -> dict | None:
    for attempt_user in (user, user + prompts.JSON_RETRY_SUFFIX):
        try:
            return parse_json(llm.chat(system, attempt_user, json_mode=True))
        except (ValueError, LLMError) as e:
            last = e
    log.warning("judge JSON failed twice: %s", str(last)[:200])
    return None


def split_claims(judge: LLM, question: str, answer: str) -> list[str] | None:
    data = _chat_json(judge, prompts.SPLIT_SYSTEM, prompts.split_user(question, answer))
    if data is None or not isinstance(data.get("claims"), list):
        return None
    return [str(c).strip() for c in data["claims"] if str(c).strip()]


def verify_claims(judge: LLM, chunks, claims: list[str]) -> list[dict] | None:
    if not claims:
        return []
    data = _chat_json(judge, prompts.VERIFY_SYSTEM, prompts.verify_user(chunks, claims))
    if data is None or not isinstance(data.get("verdicts"), list):
        return None
    verdicts = data["verdicts"]
    out = []
    for i, claim in enumerate(claims):  # align by position; tolerate missing entries
        v = verdicts[i] if i < len(verdicts) and isinstance(verdicts[i], dict) else {}
        sup = v.get("supported")
        if isinstance(sup, str):
            sup = sup.strip().lower() in {"true", "yes", "supported"}
        out.append({"claim": claim, "supported": bool(sup) if sup is not None else None,
                    "reason": str(v.get("reason", ""))})
    return out


def faithfulness(judge: LLM, question: str, answer: str, chunks) -> dict:
    claims = split_claims(judge, question, answer)
    if claims is None:
        return {"faithfulness": None, "claims": None, "judge_error": "split_failed"}
    verdicts = verify_claims(judge, chunks, claims)
    if verdicts is None:
        return {"faithfulness": None, "claims": claims, "judge_error": "verify_failed"}
    judged = [v for v in verdicts if v["supported"] is not None]
    score = sum(v["supported"] for v in judged) / len(judged) if judged else None
    return {"faithfulness": score, "claims": verdicts, "judge_error": None}


def grade(judge: LLM, question: str, gold: str, answer: str) -> dict:
    data = _chat_json(judge, prompts.GRADE_SYSTEM, prompts.grade_user(question, gold, answer))
    verdict = (data or {}).get("verdict", "")
    verdict = str(verdict).strip().lower().replace(" ", "_")
    if verdict not in GRADE_SCORES:
        return {"correctness": None, "grade": None, "grade_reason": "judge_error"}
    return {"correctness": GRADE_SCORES[verdict], "grade": verdict, "grade_reason": str(data.get("reason", ""))}
