"""Shared base classes, error normalization, retry, usage parsing, and image adapters."""

import random
import sys
import time
from abc import ABC, abstractmethod
from typing import Any, List, Optional

from argent.logger import get_logger

logger = get_logger("providers")

_TRANSPORT_EXTRA_RETRIES = 2
_MAX_RETRY_DELAY = 15.0

_TRANSIENT_HINTS = (
    "idle", "timeout", "timed out", "upstream", "overload", "unavailable",
    "502", "503", "504", "529", "rate limit", "connection reset", "connection error",
    "internal server error", "server error", "status code: 500",
)

_EFFORT_PROVIDERS = frozenset({"openai", "openrouter", "deepseek", "zai", "gemini"})
_REASONING_CONTENT_PROVIDERS = frozenset({"deepseek"})
_MIN_CACHEABLE_CHARS = 2000


class ProviderError(Exception):
    def __init__(self, message: str, retryable: bool = False, original_error: Exception = None):
        super().__init__(message)
        self.retryable = retryable
        self.original_error = original_error


class UpstreamBodyError(Exception):
    """A 200 response whose body is an error or carries no choices."""

    def __init__(self, message: str, status_code: Optional[int] = None, body: Optional[dict] = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body

    @property
    def retryable(self) -> bool:
        return self.status_code is None or self.status_code in (408, 429, 500, 502, 503, 504, 529)

    @classmethod
    def from_response(cls, provider_name: str, response) -> "UpstreamBodyError":
        err = getattr(response, "error", None)
        if err is None:
            extra = getattr(response, "model_extra", None)
            err = extra.get("error") if isinstance(extra, dict) else None
        if isinstance(err, dict):
            code = err.get("code")
            message = " ".join(str(err.get("message") or "provider returned an error").split())[:240]
            return cls(
                f"{provider_name.upper()} returned an error: {message}",
                code if isinstance(code, int) else None,
                {"error": err},
            )
        return cls(f"{provider_name.upper()} returned no choices (empty response)")


def _sleep_fn():
    """Honor monkeypatch.setattr('argent.providers.time.sleep', ...) if active."""
    prov_mod = sys.modules.get("argent.providers")
    if prov_mod is not None and hasattr(prov_mod, "time"):
        return prov_mod.time.sleep
    return time.sleep


def with_retry(fn, max_retries=3, base_delay=1.0):
    """Call `fn`, repeating on retryable ProviderError, HTTP 408/429/5xx, or transport error."""
    from src.agent.netstate import is_transport_error
    max_retries = max(1, max_retries)
    base_delay = max(0.0, base_delay)
    retryable_codes = ("429", "500", "502", "503", "529", "408")
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            transport = is_transport_error(e)
            if isinstance(e, ProviderError):
                retryable = e.retryable or transport
            else:
                retryable = any(c in str(e) for c in retryable_codes) or transport
            limit = max_retries + (_TRANSPORT_EXTRA_RETRIES if transport else 0)
            if not retryable or attempt >= limit - 1:
                if isinstance(e, ProviderError):
                    raise
                raise ProviderError(str(e), retryable=retryable, original_error=e)
            delay = min(_MAX_RETRY_DELAY, base_delay * (2 ** attempt)) + random.uniform(0, 1)
            logger.warning("Retrying in %.1fs (attempt %d/%d): %s", delay, attempt + 1, limit, e)
            _sleep_fn()(delay)
            attempt += 1


def _parse_openai_usage(usage) -> dict:
    """Normalize an OpenAI usage object to {prompt, completion, total, cost?, cached?}."""
    if usage is None:
        return {}

    def _get(obj, *keys, default=0):
        for k in keys:
            if isinstance(obj, dict):
                if k in obj and obj[k] is not None:
                    return obj[k]
            else:
                v = getattr(obj, k, None)
                if v is not None:
                    return v
        return default

    prompt = int(_get(usage, "prompt_tokens", "input_tokens", default=0) or 0)
    completion = int(_get(usage, "completion_tokens", "output_tokens", default=0) or 0)
    total = int(_get(usage, "total_tokens", default=0) or 0) or (prompt + completion)
    d: dict[str, Any] = {"prompt": prompt, "completion": completion, "total": total}

    cached = 0
    details = _get(usage, "prompt_tokens_details", default=None)
    if details is not None:
        cached = int(_get(details, "cached_tokens", default=0) or 0)
    if not cached:
        cached = int(_get(usage, "prompt_cache_hit_tokens", "cache_read_input_tokens", default=0) or 0)
    if cached:
        d["cached"] = cached

    cost = _get(usage, "cost", default=None)
    if cost is None:
        extra = getattr(usage, "model_extra", None)
        if isinstance(extra, dict):
            cost = extra.get("cost")
    if cost is not None:
        try:
            d["cost"] = float(cost)
        except (TypeError, ValueError):
            pass
    return d


def _is_transient_stream_error(e) -> bool:
    from src.agent.netstate import is_transport_error
    return any(h in str(e).lower() for h in _TRANSIENT_HINTS) or is_transport_error(e)


def _client_timeout():
    """httpx timeout for cloud SDK clients."""
    try:
        import httpx

        from argent.config import get_stream_read_timeout
        return httpx.Timeout(connect=15.0, read=max(300.0, get_stream_read_timeout()), write=60.0, pool=15.0)
    except Exception:
        return None


def _friendly_stream_error(provider_name: str, e) -> str:
    msg = " ".join(str(e).split())
    if len(msg) > 200:
        msg = msg[:197] + "..."
    logger.warning("%s stream error: %s", provider_name.upper(), e)
    if _is_transient_stream_error(e):
        return (
            f"{provider_name.upper()}: {msg}. The model backend stopped responding "
            f"mid-generation — common on free/overloaded models. Retry, switch model "
            f"with /model, or split big outputs into smaller steps (create the file, "
            f"then append to it)."
        )
    return f"{provider_name.upper()} stream error: {msg}"


def _friendly_api_error(provider_name: str, e) -> str:
    status = getattr(e, "status_code", "?")
    msg = None
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            meta = err.get("metadata")
            if isinstance(meta, dict):
                upstream = meta.get("provider_name")
                if upstream and msg:
                    msg = f"{msg} (upstream: {upstream})"
    if not msg:
        msg = getattr(e, "message", None) or str(e)
    msg = " ".join(str(msg).split())
    if len(msg) > 280:
        msg = msg[:277] + "..."

    logger.warning("%s API error HTTP %s: %s", provider_name.upper(), status, getattr(e, "body", None) or e)
    return f"{provider_name.upper()} error (HTTP {status}): {msg}"


class LLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    splits_volatile_system = False
    wants_reasoning_content = False

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def validate_config(self) -> Optional[str]: ...

    @abstractmethod
    def list_models(self) -> List[str]: ...

    @abstractmethod
    def stream_chat(self, model, messages, tools=None, context_window=None, temperature=None, format_schema=None): ...

    def abort(self) -> None:
        pass

    def supports_constrained_decoding(self) -> bool:
        return False

    def resolve_model(self, text: str) -> Optional[str]:
        return text

    def suggest_models(self, text: str, n: int = 5) -> List[str]:
        return []

    def default_model(self) -> Optional[str]:
        return None

    def get_balance(self) -> Optional[tuple[float, str]]:
        return None

    @abstractmethod
    def sync_chat(self, model, messages, temperature=0.3, json_format=False, timeout=None) -> str: ...

    @abstractmethod
    def format_tool_result(self, content: str, tool_call_id: str = None) -> dict: ...


def _images_for_ollama(messages):
    """Translate neutral image attachments into Ollama's bare base64 list."""
    out, touched = [], False
    for m in messages:
        images = m.get("images") if isinstance(m, dict) else None
        if not images:
            out.append(m)
            continue
        touched = True
        copy = {k: v for k, v in m.items() if k != "images"}
        copy["images"] = [img["data"] if isinstance(img, dict) else img for img in images]
        out.append(copy)
    return out if touched else messages


def _images_for_openai(messages):
    """Translate neutral image attachments into OpenAI data: URI content parts."""
    out, touched = [], False
    for m in messages:
        images = m.get("images") if isinstance(m, dict) else None
        if not images:
            out.append(m)
            continue
        touched = True
        parts = []
        text = m.get("content")
        if isinstance(text, str) and text:
            parts.append({"type": "text", "text": text})
        for img in images:
            data = img["data"] if isinstance(img, dict) else img
            media = img.get("media_type", "image/png") if isinstance(img, dict) else "image/png"
            parts.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
        copy = {k: v for k, v in m.items() if k != "images"}
        copy["content"] = parts
        out.append(copy)
    return out if touched else messages


def wants_reasoning_content(provider_name: str) -> bool:
    """Whether history sent to this provider must keep each assistant turn's reasoning."""
    return (provider_name or "").strip().lower() in _REASONING_CONTENT_PROVIDERS


def _is_openai_reasoning_model(model_name: str) -> bool:
    if not model_name:
        return False
    name = model_name.lower().split("/")[-1]
    return name.startswith("o1") or name.startswith("o3") or "deepseek-reasoner" in name


def _is_claude_model(model_name: str) -> bool:
    if not model_name:
        return False
    m = model_name.lower()
    return "claude" in m or "anthropic" in m
