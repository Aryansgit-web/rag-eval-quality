"""Pluggable, free LLM backends: Ollama (local), Groq / any OpenAI-compatible API, Gemini.

Every backend goes through `LLM.chat`, which adds:
  * an on-disk response cache (same prompt + model + params => no new call),
  * a client-side rate limiter (requests per minute) for free tiers,
  * retries with exponential backoff that honour Retry-After / Gemini retryDelay on 429/5xx.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field

import requests

from .cache import KVCache
from .config import stable_hash

log = logging.getLogger(__name__)

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class RetryableError(LLMError):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


@dataclass
class LLMSettings:
    backend: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int = 42
    requests_per_minute: float | None = None
    max_retries: int = 8
    timeout: float = 300.0
    extra: dict = field(default_factory=dict)


def _retry_after_from_response(resp: requests.Response) -> float | None:
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return float(ra)
        except ValueError:
            pass
    # Gemini puts it in the body: "retryDelay": "17s"
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', resp.text or "")
    return float(m.group(1)) if m else None


def _post(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except (requests.ConnectionError, requests.Timeout) as e:
        raise RetryableError(f"network error: {e}") from e
    if resp.status_code in RETRY_STATUS:
        raise RetryableError(f"HTTP {resp.status_code}: {resp.text[:300]}", _retry_after_from_response(resp))
    if resp.status_code >= 400:
        raise LLMError(f"HTTP {resp.status_code} from {url.split('?')[0]}: {resp.text[:500]}")
    return resp.json()


class LLM:
    def __init__(self, settings: LLMSettings, cache: KVCache | None = None):
        self.s = settings
        self.cache = cache
        self._lock = threading.Lock()
        self._last_call = 0.0
        self.calls = 0  # real (uncached) calls, for reporting
        self.cache_hits = 0

    @property
    def label(self) -> str:
        return f"{self.s.backend}:{self.s.model}"

    # --- public -----------------------------------------------------------------------
    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        key = stable_hash({"backend": self.s.backend, "model": self.s.model, "system": system, "user": user,
                           "json": json_mode, "t": self.s.temperature, "max": self.s.max_tokens,
                           "seed": self.s.seed, "extra": self.s.extra})
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache_hits += 1
                return hit
        text = self._with_retries(system, user, json_mode)
        self.calls += 1
        if self.cache is not None:
            self.cache.set(key, text)
        return text

    # --- internals --------------------------------------------------------------------
    def _throttle(self) -> None:
        if not self.s.requests_per_minute:
            return
        with self._lock:
            gap = 60.0 / self.s.requests_per_minute
            wait = self._last_call + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _with_retries(self, system: str, user: str, json_mode: bool) -> str:
        delay = 2.0
        for attempt in range(self.s.max_retries + 1):
            self._throttle()
            try:
                return self._call(system, user, json_mode)
            except RetryableError as e:
                if attempt == self.s.max_retries:
                    raise LLMError(f"{self.label}: gave up after {attempt + 1} attempts: {e}") from e
                wait = e.retry_after if e.retry_after is not None else delay * (1 + random.random() * 0.25)
                wait = min(wait, 120.0)
                log.warning("%s: %s; retrying in %.1fs (attempt %d)", self.label, str(e)[:120], wait, attempt + 1)
                time.sleep(wait)
                delay = min(delay * 2, 60.0)
        raise AssertionError("unreachable")

    def _call(self, system: str, user: str, json_mode: bool) -> str:  # pragma: no cover - overridden
        raise NotImplementedError


class OllamaLLM(LLM):
    """Local models via Ollama (https://ollama.com). Free, no key, runs on CPU or GPU."""

    def _call(self, system, user, json_mode):
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        if not host.startswith("http"):
            host = "http://" + host
        options = {"temperature": self.s.temperature, "seed": self.s.seed, "num_predict": self.s.max_tokens,
                   "num_ctx": self.s.extra.get("num_ctx", 16384)}
        payload = {"model": self.s.model, "stream": False, "options": options,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            payload["format"] = "json"
        if "think" in self.s.extra:
            payload["think"] = self.s.extra["think"]
        try:
            data = _post(f"{host}/api/chat", payload, {}, self.s.timeout)
        except RetryableError as e:
            if "network error" in str(e):
                raise LLMError(f"Cannot reach Ollama at {host}. Is `ollama serve` running and did you "
                               f"`ollama pull {self.s.model}`?") from e
            raise
        return data["message"]["content"]


class OpenAICompatibleLLM(LLM):
    """Groq (free key at console.groq.com) or any OpenAI-compatible endpoint (OpenRouter free models,
    LM Studio, llama.cpp server, vLLM...)."""

    DEFAULT_BASE = {"groq": "https://api.groq.com/openai/v1", "openai_compatible": None}
    KEY_ENV = {"groq": "GROQ_API_KEY", "openai_compatible": "OPENAI_COMPATIBLE_API_KEY"}

    def _call(self, system, user, json_mode):
        base = self.s.extra.get("base_url") or os.environ.get("OPENAI_COMPATIBLE_BASE_URL") \
            or self.DEFAULT_BASE.get(self.s.backend)
        if not base:
            raise LLMError("Set llm.<role>.extra.base_url or OPENAI_COMPATIBLE_BASE_URL")
        key_env = self.KEY_ENV.get(self.s.backend, "OPENAI_COMPATIBLE_API_KEY")
        key = os.environ.get(key_env)
        if not key and self.s.backend == "groq":
            raise LLMError(f"{key_env} is not set. Put it in .env (see .env.example).")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        payload = {"model": self.s.model, "temperature": self.s.temperature, "max_tokens": self.s.max_tokens,
                   "seed": self.s.seed,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.s.extra.get("params", {}))  # provider-specific, e.g. reasoning_effort
        data = _post(f"{base.rstrip('/')}/chat/completions", payload, headers, self.s.timeout)
        return data["choices"][0]["message"]["content"] or ""


class GeminiLLM(LLM):
    """Google Gemini API free tier (key at aistudio.google.com)."""

    def _call(self, system, user, json_mode):
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set. Put it in .env (see .env.example).")
        gen = {"temperature": self.s.temperature, "maxOutputTokens": self.s.max_tokens, "seed": self.s.seed}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if "thinking_budget" in self.s.extra:
            gen["thinkingConfig"] = {"thinkingBudget": self.s.extra["thinking_budget"]}
        payload = {"systemInstruction": {"parts": [{"text": system}]},
                   "contents": [{"role": "user", "parts": [{"text": user}]}],
                   "generationConfig": gen}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.s.model}:generateContent"
        data = _post(url, payload, {"x-goog-api-key": key}, self.s.timeout)
        cands = data.get("candidates") or []
        if not cands:
            raise LLMError(f"Gemini returned no candidates: {json.dumps(data)[:300]}")
        parts = cands[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


class MockLLM(LLM):
    """Deterministic fake for tests and dry runs. Answers with the first context sentence,
    splits claims on sentences, and marks a claim supported if its words appear in the context."""

    def _call(self, system, user, json_mode):
        if "TASK: ANSWER" in system:
            ctx = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\[2\]|\nQUESTION:)", user, re.S)
            if not ctx:
                return "NOT FOUND"
            first = re.split(r"(?<=[.!?])\s+", ctx.group(1).strip())[0]
            return f"{first} [1]"
        if "TASK: SPLIT_CLAIMS" in system:
            ans = user.split("ANSWER:", 1)[1].strip()
            claims = [c.strip() for c in re.split(r"(?<=[.!?])\s+", re.sub(r"\[\d+\]", "", ans)) if c.strip()]
            return json.dumps({"claims": claims})
        if "TASK: VERIFY_CLAIMS" in system:
            ctx = user.split("CLAIMS:", 1)[0].lower()
            claims = json.loads(user.split("CLAIMS:", 1)[1])
            verdicts = []
            for c in claims:
                words = re.findall(r"\w{4,}", c.lower())
                ok = bool(words) and sum(w in ctx for w in words) / len(words) >= 0.8
                verdicts.append({"claim": c, "supported": ok, "reason": "mock word overlap"})
            return json.dumps({"verdicts": verdicts})
        if "TASK: GRADE_ANSWER" in system:
            gold = re.search(r"GOLD ANSWER:\s*(.+)", user).group(1).lower()
            pred = re.search(r"MODEL ANSWER:\s*(.+)", user, re.S).group(1).lower()
            words = re.findall(r"\w{3,}", gold)
            frac = sum(w in pred for w in words) / max(len(words), 1)
            verdict = "correct" if frac >= 0.6 else "partially_correct" if frac >= 0.3 else "incorrect"
            return json.dumps({"verdict": verdict, "reason": "mock overlap"})
        return "NOT FOUND"


BACKENDS = {"ollama": OllamaLLM, "groq": OpenAICompatibleLLM, "openai_compatible": OpenAICompatibleLLM,
            "gemini": GeminiLLM, "mock": MockLLM}


def build_llm(role_cfg: dict, seed: int, cache: KVCache | None) -> LLM:
    backend = role_cfg["backend"]
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choose from {sorted(BACKENDS)}")
    s = LLMSettings(
        backend=backend, model=role_cfg["model"], temperature=role_cfg.get("temperature", 0.0),
        max_tokens=role_cfg.get("max_tokens", 1024), seed=seed,
        requests_per_minute=role_cfg.get("requests_per_minute"), max_retries=role_cfg.get("max_retries", 8),
        timeout=role_cfg.get("timeout", 300.0), extra=role_cfg.get("extra", {}) or {},
    )
    return BACKENDS[backend](s, cache)


def parse_json(text: str) -> dict:
    """Lenient JSON extraction: strips code fences / think blocks and grabs the outermost object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError(f"no JSON object in: {text[:200]!r}")


def list_models(backend: str) -> list[str]:
    """Ask the provider which models your key can use (model IDs change often on free tiers)."""
    if backend == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        return [m["name"] for m in requests.get(f"{host}/api/tags", timeout=10).json().get("models", [])]
    if backend == "groq":
        r = requests.get("https://api.groq.com/openai/v1/models", timeout=20,
                         headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
        r.raise_for_status()
        return sorted(m["id"] for m in r.json()["data"])
    if backend == "gemini":
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", timeout=20,
                         headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, params={"pageSize": 1000})
        r.raise_for_status()
        return sorted(m["name"].removeprefix("models/") for m in r.json().get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []))
    raise ValueError(f"list_models not supported for {backend}")
