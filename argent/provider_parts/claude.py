"""Anthropic Claude API provider."""

import json
from typing import Any, Dict, List, Optional

from argent.provider_parts.base import (
    _MIN_CACHEABLE_CHARS,
    LLMProvider,
    ProviderError,
    _client_timeout,
    _friendly_stream_error,
    _is_transient_stream_error,
    logger,
    with_retry,
)


class ClaudeProvider(LLMProvider):
    """Anthropic Claude API provider (https://api.anthropic.com)."""

    splits_volatile_system = True

    def __init__(self, api_key: str = None, base_url: str = None, workspace_id: str = None):
        import anthropic
        self._anthropic = anthropic
        self._api_key = api_key
        self._base_url = base_url
        self._workspace_id = (workspace_id or "").strip() or None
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
                logger.debug("Failed closing claude response on abort: %s", e)
            try:
                if hasattr(stream, "close") and callable(stream.close):
                    stream.close()
            except Exception as e:
                logger.debug("Failed closing claude stream on abort: %s", e)

    @property
    def name(self) -> str:
        return "claude"

    def _get_client(self):
        kwargs = {}
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self._base_url:
            kwargs["base_url"] = self._base_url
        if self._workspace_id:
            kwargs["default_headers"] = {"anthropic-workspace-id": self._workspace_id}
        timeout = _client_timeout()
        if timeout is not None:
            kwargs["timeout"] = timeout
        return self._anthropic.Anthropic(**kwargs)

    def validate_config(self) -> Optional[str]:
        if not self._api_key:
            return (
                "Claude API key is not set. Get one at https://console.anthropic.com "
                "and configure it with /provider or /key."
            )
        return None

    def catalog(self, refresh: bool = False):
        import hashlib

        import argent.claude_catalog as claude_catalog
        scope = (
            f"{self._base_url or ''}|{self._workspace_id or ''}|"
            f"{hashlib.sha1((self._api_key or '').encode()).hexdigest()[:12]}"
        )
        return claude_catalog.load(self._get_client, scope=scope, refresh=refresh)

    def list_models(self) -> List[str]:
        self._last_catalog = self.catalog(refresh=True)
        return self._last_catalog.ids()

    def default_model(self) -> Optional[str]:
        import argent.claude_catalog as claude_catalog
        return claude_catalog.default_model(self.catalog().entries)

    def resolve_model(self, text: str) -> Optional[str]:
        from argent.model_names import canonical_claude, resolve_claude
        catalog = self.catalog()
        found = resolve_claude(text, catalog.entries)
        if found or catalog.authoritative:
            return found
        return canonical_claude(text)

    def suggest_models(self, text: str, n: int = 5) -> List[str]:
        from argent.model_names import suggest
        return suggest(text, self.catalog().ids(), n)

    def _request_model(self, model: str) -> str:
        resolved = self.resolve_model(model)
        if resolved:
            return resolved
        similar = self.suggest_models(model)
        raise ProviderError(
            f"Claude: '{model}' не является моделью Claude, которую знает Anthropic. "
            f"Выберите модель командой /model (список берётся из Anthropic)."
            + (f" Похожие: {', '.join(similar)}." if similar else "")
        )

    @staticmethod
    def _sdk_accepts() -> frozenset:
        import inspect
        try:
            from anthropic.resources.messages import Messages
            return frozenset(inspect.signature(Messages.create).parameters)
        except Exception:
            return frozenset({"temperature", "top_p", "top_k", "thinking", "output_config"})

    def format_tool_result(self, content: str, tool_call_id: str = None) -> dict:
        msg = {"role": "tool", "content": content}
        if tool_call_id:
            msg["tool_call_id"] = tool_call_id
        return msg

    @staticmethod
    def _build_system_param(stable_texts, volatile_texts):
        stable = "\n\n".join(t for t in stable_texts if t)
        volatile = "\n\n".join(t for t in volatile_texts if t)

        if not stable:
            return volatile or None

        blocks = [{"type": "text", "text": stable}]
        if len(stable) >= _MIN_CACHEABLE_CHARS:
            blocks[0]["cache_control"] = {"type": "ephemeral"}
        if not volatile:
            return blocks if "cache_control" in blocks[0] else stable
        blocks.append({"type": "text", "text": volatile})
        return blocks

    def _convert_messages(self, messages: List[Dict[str, Any]]):
        stable_texts = []
        volatile_texts = []
        converted = []

        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "system":
                bucket = volatile_texts if m.get("volatile") else stable_texts
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    bucket.append(c.strip())
                elif isinstance(c, list):
                    for part in c:
                        if isinstance(part, dict) and part.get("type") == "text":
                            bucket.append(part.get("text", ""))
                        elif isinstance(part, str):
                            bucket.append(part)
                continue

            blocks = []
            for img in m.get("images", []):
                data = img.get("data") if isinstance(img, dict) else img
                media = img.get("media_type", "image/png") if isinstance(img, dict) else "image/png"
                blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": media, "data": data},
                })

            if role == "assistant" and m.get("tool_calls"):
                if m.get("content"):
                    blocks.append({"type": "text", "text": str(m["content"])})
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except Exception:
                            args = {"raw": args}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id") or "tool_call",
                        "name": fn.get("name", ""),
                        "input": args if isinstance(args, dict) else {"value": args},
                    })
            elif role == "tool":
                cid = m.get("tool_call_id") or "tool_call"
                content = m.get("content") or ""
                blocks.append({
                    "type": "tool_result",
                    "tool_use_id": cid,
                    "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                })
            else:
                c = m.get("content")
                if c:
                    if isinstance(c, str):
                        blocks.append({"type": "text", "text": c})
                    elif isinstance(c, list):
                        blocks.extend(c)

            anthropic_role = "user" if role in ("user", "tool") else "assistant"
            if not blocks:
                blocks = [{"type": "text", "text": " "}]

            if converted and converted[-1]["role"] == anthropic_role:
                converted[-1]["content"].extend(blocks)
            else:
                converted.append({"role": anthropic_role, "content": blocks})

        if not converted:
            converted = [{"role": "user", "content": [{"type": "text", "text": " "}]}]
        elif converted[0]["role"] != "user":
            converted.insert(0, {"role": "user", "content": [{"type": "text", "text": " "}]})

        system_param = self._build_system_param(stable_texts, volatile_texts)
        return system_param, converted

    @staticmethod
    def _convert_tools(tools):
        if not tools:
            return None
        anthropic_tools = []
        for t in tools:
            fn = t.get("function", t)
            name = fn.get("name")
            if not name:
                continue
            desc = fn.get("description", "")
            schema = fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}}
            anthropic_tools.append({"name": name, "description": desc, "input_schema": schema})
        if anthropic_tools:
            anthropic_tools[-1] = {**anthropic_tools[-1], "cache_control": {"type": "ephemeral"}}
        return anthropic_tools if anthropic_tools else None

    def stream_chat(self, model, messages, tools=None, context_window=None, temperature=None, format_schema=None):
        client = self._get_client()
        self._active_client = client
        system_param, conv_messages = self._convert_messages(messages)
        anthropic_tools = self._convert_tools(tools)

        import argent.claude_catalog as claude_catalog
        from argent.config import (
            get_max_generation_tokens,
            get_reasoning_effort,
            get_thinking_budget,
            get_thinking_mode,
            get_top_k,
            get_top_p,
        )

        model = self._request_model(model)
        entry = self.catalog().get(model)
        accepts = self._sdk_accepts()

        thinking_mode = get_thinking_mode()
        budget = get_thinking_budget()
        wants_thinking = thinking_mode == "on" or (thinking_mode == "auto" and bool(budget and budget > 0))
        style = claude_catalog.thinking_style(model, entry) if wants_thinking else None

        max_gen = get_max_generation_tokens() or 8192
        kwargs = {"model": model, "messages": conv_messages, "stream": True}
        if system_param:
            kwargs["system"] = system_param
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools

        if style == "enabled" and "thinking" in accepts:
            thinking_budget = max(1024, budget if (budget and budget > 0) else 2048)
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
            max_gen = max(max_gen, thinking_budget + 1024)
        elif style == "adaptive" and "thinking" in accepts:
            kwargs["thinking"] = {"type": "adaptive"}

        effort = (get_reasoning_effort() or "").strip().lower()
        if effort and "output_config" in accepts and entry is not None and effort in (entry.effort_levels or ()):
            kwargs["output_config"] = {"effort": effort}

        if entry is not None and entry.max_output:
            max_gen = min(max_gen, entry.max_output)
        kwargs["max_tokens"] = max_gen

        if "thinking" not in kwargs:
            if temperature is not None and "temperature" in accepts:
                kwargs["temperature"] = temperature
            top_p = get_top_p()
            if top_p is not None and "top_p" in accepts:
                kwargs["top_p"] = top_p
            top_k = get_top_k()
            if top_k is not None and "top_k" in accepts:
                kwargs["top_k"] = top_k

        self._aborted = False
        try:
            response_stream = client.messages.create(**kwargs)
        except self._anthropic.APIStatusError as e:
            if getattr(self, "_aborted", False):
                return
            self._handle_api_status_error(e)
        except Exception as e:
            if getattr(self, "_aborted", False):
                return
            raise ProviderError(
                f"CLAUDE connection error: {e}", retryable=_is_transient_stream_error(e), original_error=e
            )

        self._active_stream = response_stream
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        active_tools = {}
        next_tool_call_idx = 0

        try:
            for event in self._guarded_stream(response_stream):
                if getattr(self, "_aborted", False):
                    break
                etype = getattr(event, "type", "")
                if etype == "message_start":
                    usage = getattr(getattr(event, "message", None), "usage", None)
                    if usage:
                        prompt_tokens = getattr(usage, "input_tokens", 0) or 0
                        cached_tokens = getattr(usage, "cache_read_input_tokens", 0) or 0
                elif etype == "content_block_start":
                    cb = getattr(event, "content_block", None)
                    if cb and getattr(cb, "type", "") == "tool_use":
                        tc_idx = next_tool_call_idx
                        next_tool_call_idx += 1
                        tool_id = getattr(cb, "id", "") or ""
                        tool_name = getattr(cb, "name", "") or ""
                        active_tools[getattr(event, "index", 0)] = {
                            "id": tool_id,
                            "name": tool_name,
                            "tool_call_index": tc_idx,
                            "args_emitted": False,
                        }
                        yield {
                            "content": "",
                            "thinking": "",
                            "tool_call_deltas": [{
                                "index": tc_idx,
                                "id": tool_id,
                                "function_name_delta": tool_name,
                                "function_arguments_delta": "",
                            }],
                        }
                elif etype == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    if delta:
                        dtype = getattr(delta, "type", "")
                        if dtype == "text_delta":
                            yield {
                                "content": getattr(delta, "text", "") or "",
                                "thinking": "",
                                "tool_call_deltas": [],
                            }
                        elif dtype == "thinking_delta":
                            yield {
                                "content": "",
                                "thinking": getattr(delta, "thinking", "") or "",
                                "tool_call_deltas": [],
                            }
                        elif dtype == "input_json_delta":
                            partial = getattr(delta, "partial_json", "") or ""
                            block_idx = getattr(event, "index", 0)
                            tc_info = active_tools.get(block_idx)
                            tc_idx = tc_info["tool_call_index"] if tc_info else 0
                            if tc_info:
                                tc_info["args_emitted"] = True
                            yield {
                                "content": "",
                                "thinking": "",
                                "tool_call_deltas": [{
                                    "index": tc_idx,
                                    "id": "",
                                    "function_name_delta": "",
                                    "function_arguments_delta": partial,
                                }],
                            }
                elif etype == "content_block_stop":
                    block_idx = getattr(event, "index", 0)
                    tc_info = active_tools.get(block_idx)
                    if tc_info and not tc_info.get("args_emitted"):
                        yield {
                            "content": "",
                            "thinking": "",
                            "tool_call_deltas": [{
                                "index": tc_info["tool_call_index"],
                                "id": "",
                                "function_name_delta": "",
                                "function_arguments_delta": "{}",
                            }],
                        }
                elif etype == "message_delta":
                    delta = getattr(event, "delta", None)
                    stop_reason = getattr(delta, "stop_reason", None)
                    truncated = stop_reason == "max_tokens"
                    usage = getattr(event, "usage", None)
                    if usage:
                        completion_tokens = getattr(usage, "output_tokens", 0) or 0
                    yield {
                        "content": "",
                        "thinking": "",
                        "tool_call_deltas": [],
                        "truncated": truncated,
                        "usage": {
                            "prompt": prompt_tokens,
                            "completion": completion_tokens,
                            "total": prompt_tokens + completion_tokens,
                            "cached": cached_tokens,
                        },
                    }
        finally:
            if getattr(self, "_active_client", None) is client:
                self._active_client = None
            if getattr(self, "_active_stream", None) is response_stream:
                self._active_stream = None

    def sync_chat(self, model, messages, temperature=0.3, json_format=False, timeout=None) -> str:
        client = self._get_client()
        self._active_client = client
        model = self._request_model(model)
        system_param, conv_messages = self._convert_messages(messages)
        kwargs = {"model": model, "messages": conv_messages, "max_tokens": 4096}
        if system_param:
            if json_format:
                if isinstance(system_param, list):
                    kwargs["system"] = system_param + [{"type": "text", "text": "Respond with valid JSON only."}]
                else:
                    kwargs["system"] = f"{system_param}\nRespond with valid JSON only."
            else:
                kwargs["system"] = system_param
        elif json_format:
            kwargs["system"] = "Respond with valid JSON only."

        if temperature is not None and "temperature" in self._sdk_accepts():
            kwargs["temperature"] = temperature
        if timeout is not None:
            kwargs["timeout"] = timeout

        def _call():
            try:
                resp = client.messages.create(**kwargs)
                parts = []
                for block in resp.content:
                    if getattr(block, "type", "") == "text":
                        parts.append(getattr(block, "text", ""))
                return "".join(parts)
            except self._anthropic.APIStatusError as e:
                self._handle_api_status_error(e)
            except Exception as e:
                raise ProviderError(
                    f"CLAUDE error: {e}", retryable=_is_transient_stream_error(e), original_error=e
                )

        return with_retry(_call, max_retries=2)

    def _guarded_stream(self, response_stream):
        try:
            for chunk in response_stream:
                if getattr(self, "_aborted", False):
                    return
                yield chunk
        except self._anthropic.APIStatusError as e:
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
        status = getattr(e, "status_code", 0)
        if status == 401:
            raise ProviderError(
                "Claude: Invalid API key. Get one at https://console.anthropic.com and use /provider or /key to update it.",
                original_error=e,
            )
        elif status == 402:
            raise ProviderError(
                "Claude: Insufficient balance or credits. Top up at https://console.anthropic.com/settings/billing",
                original_error=e,
            )
        elif status == 404:
            raise ProviderError(
                "Claude: модель не найдена (404). Выберите существующую командой /model — "
                "список берётся прямо из Anthropic.",
                original_error=e,
            )
        elif status == 429:
            raise ProviderError(
                "Claude: Rate limited. Slow down or check your limits.", retryable=True, original_error=e
            )
        elif status == 529:
            raise ProviderError(
                "Claude: Anthropic API is temporarily overloaded (529). Retrying...",
                retryable=True,
                original_error=e,
            )
        elif status >= 500:
            raise ProviderError(
                f"Claude: Server error ({status}). Retrying...", retryable=True, original_error=e
            )
        elif status == 400 and "workspace" in str(getattr(e, "message", None) or e).lower():
            raise ProviderError(
                "Claude: этот API-ключ не привязан к рабочему пространству (workspace). Укажите его ID: "
                "/key workspace <ID> (или переменная ANTHROPIC_WORKSPACE_ID), либо используйте ключ, "
                "созданный внутри workspace.",
                original_error=e,
            )
        else:
            msg = getattr(e, "message", None) or str(e)
            raise ProviderError(f"Claude error (HTTP {status}): {msg}", retryable=status >= 500, original_error=e)
