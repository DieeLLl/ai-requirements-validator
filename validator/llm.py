"""Клиенты LLM без внешних SDK (только стандартная библиотека).

Провайдеры:
  * gemini  — Google AI Studio (бесплатный тариф), REST generateContent;
  * openai  — любой OpenAI-совместимый endpoint: OpenAI, Ollama (/v1), Groq,
              OpenRouter, vLLM, LM Studio.

Все ответы запрашиваются в JSON, temperature=0 — для воспроизводимости прогона.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class LLMError(RuntimeError):
    pass


@dataclass
class CallStat:
    stage: str
    seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class BaseLLM:
    model: str
    temperature: float = 0.0
    max_output_tokens: int = 16384
    min_interval: float = 0.0          # пауза между вызовами (лимиты бесплатного тарифа)
    timeout: int = 300
    stats: list[CallStat] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)   # запасные модели, если основная не отвечает
    models_used: list[str] = field(default_factory=list)
    models_failed: list[str] = field(default_factory=list)  # модели, на которых пришлось переключиться
    _last_call: float = 0.0
    _switches: int = 0

    provider = "base"

    def complete_json(self, stage: str, system: str, user: str) -> dict:
        """Вызов модели с ожиданием JSON. Одна повторная попытка при битом JSON."""
        prompt = user
        for attempt in range(2):
            text = self._call_with_retry(stage, system, prompt)
            try:
                return parse_json(text)
            except ValueError:
                if attempt == 1:
                    raise LLMError(f"[{stage}] модель вернула не-JSON:\n{text[:800]}")
                prompt = user + "\n\nВАЖНО: предыдущий ответ не был валидным JSON. Верни ТОЛЬКО JSON-объект."
        raise LLMError("unreachable")

    def _call_with_retry(self, stage: str, system: str, user: str) -> str:
        delays = [5, 15, 30, 60, 90]
        for i in range(len(delays) + 1):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            try:
                text, usage = self._call(system, user)
                self._last_call = time.time()
                self._switches = 0   # лимит переключений — на один запрос, а не на весь прогон
                if self.model not in self.models_used:
                    self.models_used.append(self.model)
                self.stats.append(CallStat(stage, round(time.time() - t0, 1), *usage))
                return text
            except _ModelGone as e:
                # модель снята с обслуживания (404): сразу на следующую запасную, обратно в круг не возвращаем
                if not self.fallbacks:
                    raise
                self._switch(f"{e}".split(":")[0], keep=False)
                return self._call_with_retry(stage, system, user)
            except _Retryable as e:
                self._last_call = time.time()
                if i == len(delays) or (i >= 2 and self.fallbacks):
                    if self.fallbacks and self._switches < 12:
                        # перегрузка временная: модель уходит в конец очереди и может пригодиться снова
                        self._switch(str(e), keep=True)
                        return self._call_with_retry(stage, system, user)
                    raise LLMError(f"[{stage}] не удалось после повторов: {e}") from e
                delay = e.retry_after or delays[i]
                log(f"  … {e}; повтор через {delay:.0f} с")
                time.sleep(delay)
        raise LLMError("unreachable")

    def _switch(self, reason: str, keep: bool) -> None:
        old, self.model = self.model, self.fallbacks.pop(0)
        self._switches += 1
        if keep:
            self.fallbacks.append(old)
        if old not in self.models_failed:
            self.models_failed.append(old)
        log(f"  … {old} не отвечает ({reason}); переключаюсь на запасную модель {self.model}")
        if keep and self._switches % max(1, len(self.fallbacks) + 1) == 0:
            log("  … все модели заняты, жду 45 с")
            time.sleep(45)

    def _call(self, system: str, user: str) -> tuple[str, tuple[int | None, int | None]]:
        raise NotImplementedError


class _ModelGone(LLMError):
    """Модель недоступна (HTTP 404): её не стоит повторять."""


class _Retryable(Exception):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


def _post(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:1000]
        if e.code in (429, 500, 502, 503, 504) or (e.code == 403 and "SERVICE_DISABLED" not in detail):
            ra = e.headers.get("Retry-After")
            m = re.search(r'"retryDelay":\s*"(\d+)', detail)
            retry = float(ra) if ra and ra.isdigit() else (float(m.group(1)) + 1 if m else None)
            raise _Retryable(f"HTTP {e.code}", retry) from e
        if e.code == 404:
            raise _ModelGone(f"HTTP 404: {detail}") from e
        raise LLMError(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise _Retryable(f"сеть: {e}") from e


class GeminiLLM(BaseLLM):
    provider = "Google Gemini API"

    def __init__(self, api_key: str, model: str, **kw):
        super().__init__(model=model, **kw)
        self.api_key = api_key
        self.base = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")

    def _call(self, system, user):
        url = f"{self.base}/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        data = _post(url, payload, {"x-goog-api-key": self.api_key}, self.timeout)
        cands = data.get("candidates") or []
        if not cands:
            raise LLMError(f"Пустой ответ Gemini: {json.dumps(data, ensure_ascii=False)[:500]}")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text.strip():
            reason = cands[0].get("finishReason")
            raise _Retryable(f"пустой текст (finishReason={reason})")
        um = data.get("usageMetadata") or {}
        return text, (um.get("promptTokenCount"), um.get("candidatesTokenCount"))

    def list_models(self) -> list[str]:
        req = urllib.request.Request(f"{self.base}/models?pageSize=200",
                                     headers={"x-goog-api-key": self.api_key})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m["name"].removeprefix("models/") for m in data.get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])]


class OpenAICompatLLM(BaseLLM):
    provider = "OpenAI-compatible API"

    def __init__(self, api_key: str, model: str, base_url: str, **kw):
        super().__init__(model=model, **kw)
        self.api_key = api_key
        self.base = base_url.rstrip("/")
        if "11434" in self.base or "ollama" in self.base:
            self.provider = "Ollama (локально)"

    def _call(self, system, user):
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post(f"{self.base}/chat/completions", payload, headers, self.timeout)
        text = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        return text, (u.get("prompt_tokens"), u.get("completion_tokens"))


def parse_json(text: str) -> dict:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # «размышления» reasoning-моделей (Qwen3, DeepSeek-R1)
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("no json")
        try:
            obj = json.loads(t[a:b + 1])
        except json.JSONDecodeError as e:
            raise ValueError(str(e)) from e
    if isinstance(obj, list):
        obj = {"items": obj}
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


def from_env() -> BaseLLM:
    """Выбор провайдера по переменным окружения (.env)."""
    provider = os.getenv("LLM_PROVIDER", "").lower()
    common = dict(
        temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        max_output_tokens=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "16384")),
        min_interval=float(os.getenv("LLM_MIN_INTERVAL", "4")),
    )
    if provider in ("", "gemini") and os.getenv("GEMINI_API_KEY"):
        key = os.environ["GEMINI_API_KEY"]
        if key.startswith("your_"):
            raise LLMError("В .env остался шаблонный GEMINI_API_KEY — вставьте свой ключ.")
        model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        fb = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash,gemini-3.8-flash,gemini-3.5-flash-lite").split(",")
              if m.strip() and m.strip() != model]
        return GeminiLLM(key, model, fallbacks=fb, **common)
    if provider in ("", "openai", "ollama") and (os.getenv("OPENAI_API_KEY") or os.getenv("OLLAMA_MODEL")):
        if os.getenv("OLLAMA_MODEL") and not os.getenv("OPENAI_API_KEY"):
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1"
            llm = OpenAICompatLLM("", os.environ["OLLAMA_MODEL"], base, **common)
            llm.provider = "Ollama (локально)"
            return llm
        return OpenAICompatLLM(os.environ["OPENAI_API_KEY"], os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                               os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"), **common)
    raise LLMError("Не найден ключ LLM. Скопируйте .env.example в .env и укажите GEMINI_API_KEY "
                   "(или OPENAI_API_KEY / OLLAMA_MODEL).")


def load_dotenv(path: str = ".env") -> None:
    """Минимальный парсер .env (чтобы не тянуть python-dotenv)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip()
            if " #" in v and not v.startswith(("'", '"')):
                v = v.split(" #", 1)[0].strip()
            os.environ.setdefault(k.strip(), v.strip("'\""))


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
