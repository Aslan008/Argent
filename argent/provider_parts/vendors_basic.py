"""ZAI, KoboldCPP, OpenAICompat, and OpenRouter providers."""

from typing import List, Optional

from argent.provider_parts.base import ProviderError, _friendly_api_error
from argent.provider_parts.openai_base import OpenAICompatibleProvider


class ZAIProvider(OpenAICompatibleProvider):
    """Z.AI cloud LLM provider (OpenAI-compatible API)."""

    def __init__(self, api_key: str, base_url: str):
        super().__init__(api_key=api_key, base_url=base_url)

    @property
    def name(self) -> str:
        return "zai"

    def validate_config(self) -> Optional[str]:
        if not self._api_key:
            return "Z.AI API key is not set. Use /provider to configure it."
        return None

    def list_models(self) -> List[str]:
        return [
            "glm-5.1", "glm-5", "glm-5-turbo",
            "glm-4.7", "glm-4.7-flashx",
            "glm-4.6", "glm-4.5", "glm-4.5-x",
            "glm-4.5-air", "glm-4.5-airx",
            "glm-4-32b-0414-128k",
            "glm-4.7-flash", "glm-4.5-flash",
        ]

    def _handle_api_status_error(self, e):
        if e.status_code == 429:
            raise ProviderError(
                f"Z.AI: Insufficient balance or rate limited. Recharge at https://z.ai/manage-apikey/billing\n{e}",
                retryable=True,
                original_error=e,
            )
        elif e.status_code == 401:
            raise ProviderError(
                "Z.AI: Invalid API key. Use /provider to update your key.",
                original_error=e,
            )
        else:
            super()._handle_api_status_error(e)


class KoboldCPPProvider(OpenAICompatibleProvider):
    """KoboldCPP local LLM provider (OpenAI-compatible API)."""

    def __init__(self, base_url: str):
        super().__init__(api_key="dummy_key", base_url=base_url)

    def abort(self) -> None:
        super().abort()
        try:
            import urllib.request
            base = (self._base_url or "").rstrip("/")
            if base.endswith("/v1"):
                base = base[:-3]
            req = urllib.request.Request(f"{base}/api/extra/abort", data=b"", method="POST")
            urllib.request.urlopen(req, timeout=0.5)
        except Exception:
            pass

    @property
    def name(self) -> str:
        return "koboldcpp"

    def validate_config(self) -> Optional[str]:
        try:
            client = self._get_client()
            client.models.list()
            return None
        except Exception as e:
            return f"Cannot connect to KoboldCPP at {self._base_url}: {e}. Is KoboldCPP running?"

    def list_models(self) -> List[str]:
        try:
            client = self._get_client()
            models_response = client.models.list()
            return [m.id for m in models_response.data]
        except Exception:
            return ["koboldcpp-model"]


class OpenAICompatProvider(OpenAICompatibleProvider):
    """Generic OpenAI-compatible server provider (LM Studio, vLLM, llama-server, etc.)."""

    corrects_model_spelling = False

    def __init__(self, base_url: str = "", api_key: Optional[str] = None):
        super().__init__(api_key=(api_key or "not-needed"), base_url=(base_url or ""))

    @property
    def name(self) -> str:
        return "openaicompat"

    def validate_config(self) -> Optional[str]:
        if not self._base_url:
            return (
                "Адрес OpenAI-совместимого сервера не задан: /provider openaicompat <адрес> "
                "(например http://localhost:8080/v1)."
            )
        try:
            self._get_client().models.list()
        except Exception as e:
            status = getattr(e, "status_code", 0)
            if status in (401, 403):
                return (
                    f"{self._base_url} требует ключ (HTTP {status}). Задайте его: /key "
                    f"(или /provider openaicompat {self._base_url})."
                )
            return f"Cannot connect to {self._base_url}: {e}. Is the server running?"
        return None

    def list_models(self) -> List[str]:
        try:
            return [m.id for m in self._get_client().models.list().data]
        except Exception:
            from argent.config import get_model_for_provider
            saved = get_model_for_provider(self.name)
            return [saved] if saved else []

    def _handle_api_status_error(self, e):
        status = getattr(e, "status_code", 0)
        has_key = self._api_key and self._api_key != "not-needed"
        if status in (401, 403):
            raise ProviderError(
                f"OpenAI Compatible: {self._base_url} отклонил запрос (HTTP {status}) — "
                f"{'ключ не подошёл' if has_key else 'сервер требует ключ, а он не задан'}. "
                f"Задайте ключ командой /key.",
                original_error=e,
            )
        if status == 404:
            raise ProviderError(
                f"OpenAI Compatible: {self._base_url} не нашёл модель (HTTP 404). Проверьте "
                f"адрес (он должен оканчиваться на /v1) и имя модели командой /model.",
                original_error=e,
            )
        super()._handle_api_status_error(e)


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter cloud aggregator (OpenAI-compatible API)."""

    corrects_model_spelling = True
    _ATTRIBUTION_HEADERS = {
        "HTTP-Referer": "https://github.com/Aslan008/Argent",
        "X-Title": "Argent",
    }

    def __init__(self, api_key: str, base_url: str):
        super().__init__(api_key=api_key, base_url=base_url, default_headers=self._ATTRIBUTION_HEADERS)

    def _extra_create_kwargs(self) -> dict:
        return {"extra_body": {"usage": {"include": True}}}

    @property
    def name(self) -> str:
        return "openrouter"

    @staticmethod
    def is_free_model(model_id: str) -> bool:
        return model_id.endswith(":free")

    @classmethod
    def sort_free_first(cls, models: List[str]) -> List[str]:
        return sorted(models, key=lambda m: (not cls.is_free_model(m), m))

    def list_free_models(self, min_context: int = 16000) -> List[str]:
        try:
            data = self._get_client().models.list().data
        except Exception:
            data = []
        ranked = []
        for m in data:
            mid = str(getattr(m, "id", "") or "")
            if not self.is_free_model(mid):
                continue
            extra = getattr(m, "model_extra", None) or {}
            ctx = extra.get("context_length") or getattr(m, "context_length", None) or 0
            ctx = int(ctx) if isinstance(ctx, (int, float)) else 0
            if ctx and ctx < min_context:
                continue
            arch = extra.get("architecture")
            outputs = arch.get("output_modalities") if isinstance(arch, dict) else None
            if outputs and "text" not in outputs:
                continue
            ranked.append((-ctx, mid))
        if not ranked:
            return [m for m in self._fallback_models() if self.is_free_model(m)]
        return [mid for _, mid in sorted(ranked)]

    def validate_config(self) -> Optional[str]:
        if not self._api_key:
            return (
                "OpenRouter API key is not set. Use /provider to configure it. "
                "A free key from https://openrouter.ai/keys is enough to use the free "
                "(':free') models; add credits later only if you want the paid ones."
            )
        return None

    def list_models(self) -> List[str]:
        try:
            client = self._get_client()
            models_response = client.models.list()
            ids = [m.id for m in models_response.data]
            return sorted(ids) if ids else self._fallback_models()
        except Exception:
            return self._fallback_models()

    def get_balance(self) -> Optional[tuple[float, str]]:
        if not self._api_key:
            return None
        try:
            import requests
            base = self._base_url.rstrip("/")
            response = requests.get(
                base + "/credits",
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=8,
            )
            if not response.ok:
                return None
            data = (response.json() or {}).get("data") or {}
            total = float(data.get("total_credits", 0) or 0)
            used = float(data.get("total_usage", 0) or 0)
            return max(0.0, total - used), "USD"
        except Exception:
            return None

    @staticmethod
    def _fallback_models() -> List[str]:
        return [
            "deepseek/deepseek-chat-v3-0324:free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemini-2.0-flash-exp:free",
            "qwen/qwen-2.5-coder-32b-instruct:free",
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-opus-5.5",
            "anthropic/claude-haiku-5.5",
            "anthropic/claude-3.7-sonnet",
            "anthropic/claude-3.5-sonnet",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "google/gemini-2.0-flash-001",
            "deepseek/deepseek-chat",
        ]

    def _handle_api_status_error(self, e):
        if e.status_code == 401:
            raise ProviderError("OpenRouter: Invalid API key. Use /provider to update it.", original_error=e)
        elif e.status_code == 402:
            raise ProviderError(
                "OpenRouter: Insufficient credits. Top up at https://openrouter.ai/credits", original_error=e
            )
        elif e.status_code == 429:
            raise ProviderError(
                f"OpenRouter: Rate limited. {_friendly_api_error(self.name, e)}",
                retryable=True,
                original_error=e,
            )
        else:
            super()._handle_api_status_error(e)
