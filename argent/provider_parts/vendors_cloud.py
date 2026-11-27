"""XKiro, WormSoft, DeepSeek, and Gemini providers."""

from typing import List, Optional

from argent.provider_parts.base import ProviderError, _friendly_api_error
from argent.provider_parts.openai_base import OpenAICompatibleProvider

_GEMINI_EFFORT = {"xhigh": "high", "max": "high"}


class XKiroProvider(OpenAICompatibleProvider):
    """xKiro AI aggregator (OpenAI-compatible gateway at https://api.xkiro.com/v1)."""

    corrects_model_spelling = True

    def __init__(self, api_key: str, base_url: str):
        super().__init__(api_key=api_key, base_url=base_url)

    @property
    def name(self) -> str:
        return "xkiro"

    def validate_config(self) -> Optional[str]:
        if not self._api_key:
            return (
                "xKiro API key is not set. Get one at https://xkiro.com "
                "and configure it with /provider or /key."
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

    @staticmethod
    def _fallback_models() -> List[str]:
        return [
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-opus-5.5",
            "anthropic/claude-haiku-5.5",
            "anthropic/claude-3.5-sonnet",
            "anthropic/claude-3.7-sonnet",
            "deepseek/deepseek-chat",
            "deepseek/deepseek-reasoner",
            "google/gemini-2.0-flash",
            "google/gemini-2.5-pro",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "qwen/qwen-2.5-72b-instruct",
        ]

    def _handle_api_status_error(self, e):
        if e.status_code == 401:
            raise ProviderError(
                "xKiro: Invalid API key. Use /provider or /key to update it.", original_error=e
            )
        elif e.status_code == 402:
            raise ProviderError(
                "xKiro: Insufficient credits or balance. Top up at https://xkiro.com", original_error=e
            )
        elif e.status_code == 429:
            raise ProviderError(
                "xKiro: Rate limited. Slow down or check your limits.", retryable=True, original_error=e
            )
        else:
            super()._handle_api_status_error(e)


class WormSoftProvider(OpenAICompatibleProvider):
    """ai.wormsoft.ru AI aggregator (OpenAI-compatible gateway at https://ai.wormsoft.ru/api/gpt)."""

    corrects_model_spelling = True

    def __init__(self, api_key: str, base_url: str):
        super().__init__(api_key=api_key, base_url=base_url)

    @property
    def name(self) -> str:
        return "wormsoft"

    def validate_config(self) -> Optional[str]:
        if not self._api_key:
            return (
                "WormSoft API key is not set. Get one at https://ai.wormsoft.ru "
                "and configure it with /provider or /key."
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

    @staticmethod
    def _fallback_models() -> List[str]:
        return [
            "wormsoft/code/high",
            "wormsoft/code/medium",
            "wormsoft/agent/high",
            "wormsoft/agent/medium",
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-opus-5.5",
            "anthropic/claude-haiku-5.5",
            "anthropic/claude-sonnet-5",
            "anthropic/claude-opus-5",
            "anthropic/claude-haiku-4.5",
            "openai/gpt-6-astra",
            "openai/gpt-5.6-sol",
            "openai/gpt-5.6-terra",
            "openai/gpt-5.6-luna",
            "openai/gpt-oss:120b",
            "deepseek-ai/deepseek-v4-pro",
            "deepseek-ai/deepseek-v4-flash",
            "kimi/kimi-k3",
            "kimi/kimi-k2.7-code",
            "qwen/qwen3.8:27b",
            "zai/glm-5.3",
            "google/gemma4:31b",
        ]

    def _handle_api_status_error(self, e):
        if e.status_code == 401:
            raise ProviderError(
                "WormSoft: Invalid API key. Get one at https://ai.wormsoft.ru and use /provider or /key to update it.",
                original_error=e,
            )
        elif e.status_code == 402:
            raise ProviderError(
                "WormSoft: Insufficient credits or balance. Top up at https://ai.wormsoft.ru",
                original_error=e,
            )
        elif e.status_code == 429:
            raise ProviderError(
                "WormSoft: Rate limited. Slow down or check your limits.", retryable=True, original_error=e
            )
        else:
            super()._handle_api_status_error(e)


class DeepSeekProvider(OpenAICompatibleProvider):
    """DeepSeek API provider (https://api.deepseek.com)."""

    wants_reasoning_content = True

    def __init__(self, api_key: str, base_url: str):
        super().__init__(api_key=api_key, base_url=base_url)

    @property
    def name(self) -> str:
        return "deepseek"

    def default_model(self) -> Optional[str]:
        return "deepseek-flash"

    def _thinking_extra_body(self, thinking_mode: str, effort, budget):
        if thinking_mode == "off":
            return {"thinking": {"type": "disabled"}}
        body = {}
        if thinking_mode == "on":
            body["thinking"] = {"type": "enabled"}
        if effort:
            body["reasoning_effort"] = effort
        return body

    def validate_config(self) -> Optional[str]:
        if not self._api_key:
            return (
                "DeepSeek API key is not set. Get one at https://platform.deepseek.com "
                "and configure it with /provider or /key."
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

    @staticmethod
    def _fallback_models() -> List[str]:
        return ["deepseek-flash", "deepseek-v4-pro"]

    def get_balance(self) -> Optional[tuple[float, str]]:
        if not self._api_key:
            return None
        try:
            import requests
            url = self._base_url.rstrip("/") + "/user/balance"
            response = requests.get(url, headers={"Authorization": f"Bearer {self._api_key}"}, timeout=8)
            if not response.ok:
                return None
            payload = response.json() or {}
            infos = payload.get("balance_infos") or []
            if not infos:
                return None
            info = next((i for i in infos if str(i.get("currency", "")).upper() == "USD"), infos[0])
            amount = float(info.get("total_balance", 0) or 0)
            return amount, str(info.get("currency", "USD") or "USD").upper()
        except Exception:
            return None

    def _handle_api_status_error(self, e):
        if e.status_code == 401:
            raise ProviderError(
                "DeepSeek: Invalid API key. Get one at https://platform.deepseek.com and use /provider or /key to update it.",
                original_error=e,
            )
        elif e.status_code == 402:
            raise ProviderError(
                "DeepSeek: Insufficient balance. Top up at https://platform.deepseek.com", original_error=e
            )
        elif e.status_code == 429:
            raise ProviderError(
                "DeepSeek: Rate limited or server busy. Slow down or check your limits.",
                retryable=True,
                original_error=e,
            )
        elif e.status_code == 503:
            raise ProviderError("DeepSeek: Service temporarily overloaded. Retrying...", retryable=True, original_error=e)
        else:
            super()._handle_api_status_error(e)


class GeminiProvider(OpenAICompatibleProvider):
    """Google Gemini (OpenAI-compatible endpoint)."""

    corrects_model_spelling = False
    speaks_local_dialect = False

    def __init__(self, api_key: str, base_url: str):
        super().__init__(api_key=api_key, base_url=base_url)

    @property
    def name(self) -> str:
        return "gemini"

    def default_model(self) -> Optional[str]:
        return "gemini-2.5-flash"

    def _thinking_extra_body(self, thinking_mode: str, effort, budget):
        if thinking_mode == "off":
            return {"reasoning_effort": "none"}
        if not effort:
            return {}
        return {"reasoning_effort": _GEMINI_EFFORT.get(effort, effort)}

    def validate_config(self) -> Optional[str]:
        if not self._api_key:
            return (
                "Gemini API key is not set. Get one at https://aistudio.google.com/apikey "
                "and configure it with /provider or /key."
            )
        return None

    def list_models(self) -> List[str]:
        try:
            ids = [str(getattr(m, "id", "") or "") for m in self._get_client().models.list().data]
            ids = [i for i in ids if i]
            return sorted(ids) if ids else self._fallback_models()
        except Exception:
            return self._fallback_models()

    @staticmethod
    def _fallback_models() -> List[str]:
        return [
            "gemini-3.8-flash",
            "gemini-3-pro",
            "gemini-3-flash",
            "gemini-3.1-flash-lite",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
        ]

    def _handle_api_status_error(self, e):
        status = getattr(e, "status_code", 0)
        if status in (401, 403):
            raise ProviderError(
                "Gemini: неверный API-ключ или он не даёт доступа. Получите ключ на "
                "https://aistudio.google.com/apikey и задайте через /provider или /key.",
                original_error=e,
            )
        elif status == 429:
            raise ProviderError(
                "Gemini: превышена квота (лимит запросов). Подождите или проверьте квоты в Google AI Studio.",
                retryable=True,
                original_error=e,
            )
        elif status == 400:
            raise ProviderError(
                f"Gemini: запрос отклонён (HTTP 400). {_friendly_api_error(self.name, e)}",
                original_error=e,
            )
        else:
            super()._handle_api_status_error(e)
