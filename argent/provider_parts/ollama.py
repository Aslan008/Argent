"""Ollama local LLM provider."""

import json
from typing import List, Optional

from argent.provider_parts.base import (
    LLMProvider,
    ProviderError,
    _friendly_stream_error,
    _images_for_ollama,
    _is_transient_stream_error,
    logger,
    with_retry,
)


class OllamaProvider(LLMProvider):
    """Ollama local LLM provider."""

    _THINK_LEVEL_FAMILIES = ("gpt-oss",)
    _THINK_LEVELS = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high"}
    _think_capable: dict = {}

    def __init__(self):
        import ollama as _ollama

        try:
            import httpx

            from argent.config import get_stream_read_timeout

            self._ollama = _ollama.Client(
                timeout=httpx.Timeout(connect=15.0, read=get_stream_read_timeout(), write=60.0, pool=15.0)
            )
        except Exception as e:
            logger.warning(
                "falling back to the default ollama client (%s); a dropped connection will hang instead of failing",
                e,
            )
            self._ollama = _ollama
        self._active_stream = None
        self._aborted = False

    def abort(self) -> None:
        self._aborted = True
        stream = getattr(self, "_active_stream", None)
        if stream is not None:
            self._active_stream = None
            try:
                resp = getattr(stream, "response", None)
                if resp is not None and hasattr(resp, "close") and callable(resp.close):
                    resp.close()
            except Exception as e:
                logger.debug("Error closing ollama response on abort: %s", e)
            try:
                if hasattr(stream, "close") and callable(stream.close):
                    stream.close()
            except Exception as e:
                logger.debug("Error closing ollama stream on abort: %s", e)

    @property
    def name(self) -> str:
        return "ollama"

    def validate_config(self) -> Optional[str]:
        try:
            self._ollama.list()
            return None
        except Exception as e:
            return f"Cannot connect to Ollama: {e}. Is Ollama running?"

    def list_models(self) -> List[str]:
        try:
            models_response = self._ollama.list()
            models = []
            if hasattr(models_response, "models"):
                models_raw = models_response.models
            elif isinstance(models_response, dict):
                models_raw = models_response.get("models", [])
            else:
                models_raw = []
            for m in models_raw:
                if isinstance(m, dict):
                    models.append(m.get("model", m.get("name")))
                else:
                    models.append(getattr(m, "model", getattr(m, "name", str(m))))
            return models
        except Exception:
            return []

    def supports_constrained_decoding(self) -> bool:
        return True

    def _model_can_think(self, model: str) -> bool:
        if model in OllamaProvider._think_capable:
            return OllamaProvider._think_capable[model]
        try:
            info = self._ollama.show(model)
            caps = info.get("capabilities") if isinstance(info, dict) else getattr(info, "capabilities", None)
            verdict = "thinking" in [str(c).lower() for c in (caps or [])]
        except Exception as e:
            logger.info("could not read the capabilities of %r from Ollama (%s); `think` is not sent", model, e)
            return False
        OllamaProvider._think_capable[model] = verdict
        return verdict

    def _think_param(self, model: str):
        from argent.config import get_reasoning_effort, get_thinking_mode

        mode = (get_thinking_mode() or "auto").strip().lower()
        effort = (get_reasoning_effort() or "").strip().lower()
        if mode == "auto" and not effort:
            return None
        if not self._model_can_think(model):
            return None
        if mode == "off":
            return False
        level = self._THINK_LEVELS.get(effort)
        if level and any(f in (model or "").lower() for f in self._THINK_LEVEL_FAMILIES):
            return level
        return True

    @staticmethod
    def _sampling_options(temperature=None, context_window=None) -> dict:
        from argent.config import get_min_p, get_repeat_penalty, get_top_k, get_top_p

        options = {}
        if context_window:
            options["num_ctx"] = context_window
        if temperature is not None:
            options["temperature"] = temperature
        for key, getter in (
            ("top_p", get_top_p),
            ("top_k", get_top_k),
            ("min_p", get_min_p),
            ("repeat_penalty", get_repeat_penalty),
        ):
            val = getter()
            if val is not None:
                options[key] = val
        return options

    def stream_chat(self, model, messages, tools=None, context_window=None, temperature=None, format_schema=None):
        kwargs = {
            "model": model,
            "messages": _images_for_ollama(messages),
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
        if format_schema:
            kwargs["format"] = format_schema

        think = self._think_param(model)
        if think is not None:
            kwargs["think"] = think

        options = self._sampling_options(temperature=temperature, context_window=context_window)
        if options:
            kwargs["options"] = options

        from src.agent.governor import server_options
        extra = server_options("ollama", model)
        if extra:
            kwargs.setdefault("options", {}).update(extra)

        self._aborted = False
        try:
            response_stream = self._ollama.chat(**kwargs)
        except Exception as e:
            if getattr(self, "_aborted", False):
                return
            raise ProviderError(
                f"Ollama connection error: {e}", retryable=_is_transient_stream_error(e), original_error=e
            )

        self._active_stream = response_stream
        emitted_tool_calls = 0

        try:
            for chunk in response_stream:
                if getattr(self, "_aborted", False):
                    break
                msg = chunk.get("message", {})
                tool_call_deltas = []
                if "tool_calls" in msg:
                    for tc in msg["tool_calls"] or []:
                        args = tc.get("function", {}).get("arguments", {})
                        tool_call_deltas.append({
                            "index": emitted_tool_calls,
                            "id": "",
                            "function_name_delta": tc.get("function", {}).get("name", ""),
                            "function_arguments_delta": json.dumps(args) if isinstance(args, dict) else str(args),
                        })
                        emitted_tool_calls += 1
                result = {
                    "content": msg.get("content", ""),
                    "thinking": msg.get("thinking", ""),
                    "tool_call_deltas": tool_call_deltas,
                }
                if chunk.get("done"):
                    prompt = chunk.get("prompt_eval_count", 0) or 0
                    completion = chunk.get("eval_count", 0) or 0
                    result["usage"] = {"prompt": prompt, "completion": completion, "total": prompt + completion}
                yield result
        except Exception as e:
            if getattr(self, "_aborted", False):
                return
            raise ProviderError(
                _friendly_stream_error("ollama", e),
                retryable=_is_transient_stream_error(e),
                original_error=e,
            )
        finally:
            if getattr(self, "_active_stream", None) is response_stream:
                self._active_stream = None

    def sync_chat(self, model, messages, temperature=0.3, json_format=False, timeout=None) -> str:
        options = self._sampling_options(temperature=temperature)
        kwargs = {"model": model, "messages": messages, "stream": False}
        from src.agent.governor import server_options
        options.update(server_options("ollama", model))
        if options:
            kwargs["options"] = options
        if json_format:
            kwargs["format"] = "json"

        def _call():
            try:
                response = self._ollama.chat(**kwargs)
                return response.get("message", {}).get("content", "")
            except Exception as e:
                raise ProviderError(f"Ollama error: {e}", original_error=e)

        return with_retry(_call, max_retries=2)

    def format_tool_result(self, content: str, tool_call_id: str = None) -> dict:
        return {"role": "tool", "content": content}
