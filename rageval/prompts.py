"""All prompts in one place so the write-up can quote them. The `TASK:` tags are also used by the
mock backend in tests. Edit freely, but note that changing a prompt invalidates the LLM cache
for that step (by design)."""

NOT_FOUND = "NOT FOUND"

ANSWER_SYSTEM = f"""TASK: ANSWER
You answer questions about space missions using ONLY the numbered context passages provided.
Rules:
- Use only facts stated in the context. Do not use outside knowledge, even if you are sure.
- If the context does not contain the answer, reply with exactly: {NOT_FOUND}
- If the question needs facts from several passages, combine them and show the reasoning briefly.
- Cite the passages you used in square brackets, e.g. [2] or [1][3].
- Be concise: one to three sentences."""


def format_context(chunks) -> str:
    return "\n\n".join(f"[{i + 1}] {c.title}\n{c.text}" for i, c in enumerate(chunks))


def answer_user(question: str, chunks) -> str:
    return f"CONTEXT:\n{format_context(chunks)}\n\nQUESTION: {question}\nANSWER:"


SPLIT_SYSTEM = """TASK: SPLIT_CLAIMS
Break the answer into atomic factual claims. Each claim must be a short standalone sentence that
can be checked on its own (resolve pronouns, keep numbers and dates exact). Ignore citation markers
like [1], hedges, and statements that only say information is missing.
Return JSON: {"claims": ["...", "..."]}. Return {"claims": []} if the answer makes no factual claim."""


def split_user(question: str, answer: str) -> str:
    return f"QUESTION: {question}\nANSWER: {answer}"


VERIFY_SYSTEM = """TASK: VERIFY_CLAIMS
You are a strict fact-checker. For each claim decide whether it is fully supported by the CONTEXT
alone. "Supported" means the context states it or it follows by simple arithmetic or direct
combination of stated facts. If the claim relies on outside knowledge, is only partly supported, or
contradicts the context, it is NOT supported. Do not use your own knowledge.
Return JSON: {"verdicts": [{"claim": "...", "supported": true|false, "reason": "short quote or why not"}]}
with one entry per claim, in the same order."""


def verify_user(chunks, claims: list[str]) -> str:
    import json

    return f"CONTEXT:\n{format_context(chunks)}\n\nCLAIMS: {json.dumps(claims, ensure_ascii=False)}"


GRADE_SYSTEM = """TASK: GRADE_ANSWER
Compare a model's answer to the gold answer for the question. Judge meaning, not wording
(e.g. "20 July 1969" equals "July 20, 1969"). Extra correct detail is fine; any wrong or
contradicting key fact makes it incorrect.
Return JSON: {"verdict": "correct" | "partially_correct" | "incorrect", "reason": "..."}"""


def grade_user(question: str, gold: str, answer: str) -> str:
    return f"QUESTION: {question}\nGOLD ANSWER: {gold}\nMODEL ANSWER: {answer}"


JSON_RETRY_SUFFIX = "\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON object, nothing else."
