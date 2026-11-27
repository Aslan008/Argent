"""Base class for OpenAI-compatible LLM providers."""

import json
from abc import ABC
from typing import List, Optional

from argent.provider_parts.base import (
    _EFFORT_PROVIDERS,
    LLMProvider,
    ProviderError,
    UpstreamBodyError,
    _client_timeout,
    _friendly_api_error,
    _friendly_stream_error,
    _images_for_openai,
    _is_claude_model,
    _is_openai_reasoning_model,
    _is_transient_stream_error,
    _parse_openai_usage,
    logger,
    with_retry,
)


class OpenAICompatibleProvider(LLMProvider, ABC):
    """Base class for OpenAI-compatible providers."""

    corrects_model_spelling = False
    speaks_local_dialect = True

    def resolve_model(self, text: str) -> Optional[str]:
        text = (text or "").strip()
        if not self.corrects_model_spelling or not text:
            return text
        from argent.model_names import match_known
        try:
            ids = self.list_models()
        except Exception:
            return text
        return match_known(text, ids) or text

    def suggest_models(self, text: str, n: int = 5) -> List[str]:
        if not self.corrects_model_spelling:
            return []
        from argent.model_names import suggest
        try:
            return suggest(text, self.list_models(), n)
        except Exception:
            return []

    def __init__(self, api_key: str, base_url: str, default_headers: dict = None):
        import openai
        self._openai = openai
        self._api_key = api_key
        self._base_url = base_url
        self._default_headers = default_headers
        self._active_client = None
        self._active_stream = None
        self._aborted = False

    def abort(self) -> None:
        self._aborted = True
        client = getattr(self, "_active_client", None)
        if client is not None:
            self._active_client = None
            try:
                client.close()
            except Exception as e:
                logger.debug("Failed closing client on abort: %s", e)
        stream = getattr(self, "_active_stream", None)
        if stream is not None:
            self._active_stream = None
            try:
                resp = getattr(stream, "response", None)
                if resp is not None and hasattr(resp, "close") and callable(resp.close):
                    resp.close()
            except Exception as e:
                logger.debug("Failed closing response on abort: %s", e)
            try:
                if hasattr(stream, "close") and callable(stream.close):
                    stream.close()
            except Exception as e:
                logger.debug("Failed closing stream on abort: %s", e)

    def _get_client(self):
        kwargs = {"api_key": self._api_key, "base_url": self._base_url}
        if self._default_headers:
            kwargs["default_headers"] = self._default_headers
        timeout = _client_timeout()
        if timeout is not None:
            kwargs["timeout"] = timeout
        return self._openai.OpenAI(**kwargs)

    @staticmethod
    def _apply_prompt_cache(messages, model):
        """Mark the system prompt as a cacheable prefix for Anthropic models."""
        name = (model or "").lower()
        if "claude" not in name and "anthropic" not in name:
            return messages

        out = []
        marked = False
        for m in messages:
            if not marked and m.get("role") == "system" and isinstance(m.get("content"), str):
                text = m["content"]
                if len(text) < 2000:
                    out.append(m)
                    continue
                out.append({
                    **m,
                    "content": [{
                        "type": "text",
                        "text": text,
                        "cache_control": {"type": "ephemeral"},
                    }],
                })
                marked = True
            else:
                out.append(m)
        return out

    @staticmethod
    def _normalize_outgoing_messages(messages):
        """Make message history conform to OpenAI / Jinja chat template specs."""
        messages = _images_for_openai(messages)
        out = []
        for i, m in enumerate(messages):
            if i > 0 and m.get("role") == "system":
                m = {**m, "role": "user"}

            tcs = m.get("tool_calls")
            if not tcs:
                out.append(m)
                continue
            new_tcs = []
            for tc in tcs:
                fn = tc.get("function")
                if fn is not None and not isinstance(fn.get("arguments"), str):
                    fn = {**fn, "arguments": json.dumps(fn.get("arguments") or {}, ensure_ascii=False)}
                    tc = {**tc, "function": fn}
                new_tcs.append(tc)
            out.append({**m, "tool_calls": new_tcs})
        return out

    def _thinking_extra_body(self, thinking_mode: str, effort, budget):
        return None

    def stream_chat(self, model, messages, tools=None, context_window=None, temperature=None, format_schema=None):
        client = self._get_client()
        self._active_client = client
        openai_tools = None
        if tools:
            openai_tools = [{"type": "function", "function": t["function"]} for t in tools]

        kwargs = {
            "model": model,
            "messages": self._apply_prompt_cache(self._normalize_outgoing_messages(messages), model),
            "tools": openai_tools,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        kwargs.update(self._extra_create_kwargs())

        from argent.config import (
            get_max_generation_tokens,
            get_min_p,
            get_reasoning_effort,
            get_repeat_penalty,
            get_thinking_budget,
            get_thinking_mode,
            get_top_k,
            get_top_p,
        )

        is_reasoning = _is_openai_reasoning_model(model)
        is_claude = _is_claude_model(model)

        thinking_mode = get_thinking_mode()
        effort = get_reasoning_effort()
        budget = get_thinking_budget()

        if not is_reasoning:
            if is_claude and (thinking_mode == "on" or (thinking_mode == "auto" and budget and budget > 0)):
                kwargs["temperature"] = 1.0
            elif temperature is not None:
                kwargs["temperature"] = temperature

        max_gen = get_max_generation_tokens()
        if max_gen:
            if is_reasoning:
                kwargs["max_completion_tokens"] = max_gen
            else:
                kwargs["max_tokens"] = max_gen

        if not is_reasoning:
            top_p = get_top_p()
            if top_p is not None:
                kwargs["top_p"] = top_p

        extra_body = {}
        chat_template_kwargs = {}
        provider_name = (getattr(self, "name", "") or "").lower()
        send_effort = is_reasoning or provider_name in _EFFORT_PROVIDERS
        effort_for_wire = "high" if (effort == "max" and provider_name != "deepseek") else effort

        own_dialect = self._thinking_extra_body(thinking_mode, effort_for_wire, budget)
        if own_dialect is not None:
            extra_body.update(own_dialect)
        else:
            if thinking_mode == "off":
                chat_template_kwargs["enable_thinking"] = False
                if send_effort:
                    extra_body["reasoning_effort"] = "none"
            elif thinking_mode == "on":
                chat_template_kwargs["enable_thinking"] = True
                if effort_for_wire:
                    if send_effort:
                        extra_body["reasoning_effort"] = effort_for_wire
                    chat_template_kwargs["reasoning_effort"] = effort_for_wire
            elif thinking_mode == "auto":
                if effort_for_wire:
                    if send_effort:
                        extra_body["reasoning_effort"] = effort_for_wire
                    chat_template_kwargs["reasoning_effort"] = effort_for_wire

            if budget is not None and budget > 0 and self.speaks_local_dialect:
                extra_body["reasoning_budget"] = budget

        if is_reasoning and effort_for_wire and effort_for_wire in ("low", "medium", "high"):
            kwargs["reasoning_effort"] = effort_for_wire

        if not is_reasoning and self.speaks_local_dialect:
            top_k = get_top_k()
            if top_k is not None and not (is_claude and thinking_mode == "on"):
                extra_body["top_k"] = top_k

            min_p = get_min_p()
            if min_p is not None:
                extra_body["min_p"] = min_p

            rep_pen = get_repeat_penalty()
            if rep_pen is not None:
                extra_body["repetition_penalty"] = rep_pen

        if chat_template_kwargs and self.speaks_local_dialect:
            extra_body["chat_template_kwargs"] = chat_template_kwargs

        if extra_body:
            if "extra_body" in kwargs and isinstance(kwargs["extra_body"], dict):
                kwargs["extra_body"].update(extra_body)
            else:
                kwargs["extra_body"] = extra_body

        self._aborted = False
        try:
            response_stream = client.chat.completions.create(**kwargs)
        except self._openai.APIStatusError as e:
            if getattr(self, "_aborted", False):
                return
            self._handle_api_status_error(e)
        except Exception as e:
            if getattr(self, "_aborted", False):
                return
            raise ProviderError(
                f"{self.name.upper()} connection error: {e}",
                retryable=_is_transient_stream_error(e),
                original_error=e,
            )

        self._active_stream = response_stream
        try:
            for chunk in self._guarded_stream(response_stream):
                if getattr(self, "_aborted", False):
                    break
                chunk_usage = getattr(chunk, "usage", None)
                if not chunk.choices:
                    if chunk_usage:
                        yield {
                            "content": "",
                            "thinking": "",
                            "tool_call_deltas": [],
                            "usage": _parse_openai_usage(chunk_usage),
                        }
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                tool_call_deltas = []
                if getattr(delta, "tool_calls", None):
                    for tc in delta.tool_calls:
                        tool_call_deltas.append({
                            "index": tc.index,
                            "id": getattr(tc, "id", "") or "",
                            "function_name_delta": getattr(tc.function, "name", "") or "",
                            "function_arguments_delta": getattr(tc.function, "arguments", "") or "",
                        })

                result = {
                    "content": delta.content or "",
                    "thinking": getattr(delta, "reasoning_content", "") or "",
                    "tool_call_deltas": tool_call_deltas,
                }

                if getattr(choice, "finish_reason", None) == "length":
                    result["truncated"] = True

                if chunk_usage:
                    result["usage"] = _parse_openai_usage(chunk_usage)

                yield result
        finally:
            if getattr(self, "_active_client", None) is client:
                self._active_client = None
            if getattr(self, "_active_stream", None) is response_stream:
                self._active_stream = None

    def sync_chat(self, model, messages, temperature=0.3, json_format=False, timeout=None) -> str:
        client = self._get_client()
        self._active_client = client
        kwargs = {
            "model": model,
            "messages": self._normalize_outgoing_messages(messages),
        }
        if not _is_openai_reasoning_model(model):
            kwargs["temperature"] = temperature
        if json_format:
            kwargs["response_format"] = {"type": "json_object"}
        if timeout is not None:
            kwargs["timeout"] = timeout

        def _call():
            try:
                response = client.chat.completions.create(**kwargs)
                choices = getattr(response, "choices", None)
                if not choices:
                    raise UpstreamBodyError.from_response(self.name, response)
                return choices[0].message.content or ""
            except self._openai.APIStatusError as e:
                self._handle_api_status_error(e)
            except UpstreamBodyError as e:
                raise ProviderError(
                    f"{self.name.upper()} error: {e}", retryable=e.retryable, original_error=e
                )
            except Exception as e:
                raise ProviderError(
                    f"{self.name.upper()} error: {e}",
                    retryable=_is_transient_stream_error(e),
                    original_error=e,
                )

        return with_retry(_call, max_retries=2)

    def format_tool_result(self, content: str, tool_call_id: str = None) -> dict:
        msg = {"role": "tool", "content": content}
        if tool_call_id:
            msg["tool_call_id"] = tool_call_id
        return msg

    def _extra_create_kwargs(self) -> dict:
        return {}

    def _guarded_stream(self, response_stream):
        try:
            for chunk in response_stream:
                if getattr(self, "_aborted", False):
                    return
                yield chunk
        except self._openai.APIStatusError as e:
            if getattr(self, "_aborted", False):
                return
            self._handle_api_status_error(e)
        except Exception as e:
            if getattr(self, "_aborted", False):
                return
            raise ProviderError(
                _friendly_stream_error(self.name, e),
                retryable=_is_transient_stream_error(e),
                original_error=e,
            )

    def _handle_api_status_error(self, e):
        raise ProviderError(
            _friendly_api_error(self.name, e),
            retryable=getattr(e, "status_code", 0) >= 500,
            original_error=e,
        )
