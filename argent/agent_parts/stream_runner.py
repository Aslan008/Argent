"""Interruptible provider streaming and stream-tag/raw-tool state machine."""

import contextvars
import queue
import threading

RAW_TOOL_MARKERS = ('```json', '{\n  "name":')
RAW_TOOL_LOOKBACK = max(len(m) for m in RAW_TOOL_MARKERS) - 1

START_TAGS = ("<thought>", "<think>", "<reasoning>")
END_TAGS = ("</thought>", "</think>", "</reasoning>")
RETHINK_START_TAGS = ("<rethink>", "<reflection>")
RETHINK_END_TAGS = ("</rethink>", "</reflection>")
ALL_STREAM_TAGS = START_TAGS + END_TAGS + RETHINK_START_TAGS + RETHINK_END_TAGS
MAX_STREAM_TAG_LEN = max(len(t) for t in ALL_STREAM_TAGS)
ALL_STREAM_TAG_PREFIXES = {t[:i] for t in ALL_STREAM_TAGS for i in range(1, len(t))}


def raw_tool_marker_started(buffer: str, previous_len: int) -> bool:
    """Whether a raw-tool marker begins at or after `previous_len` in `buffer`."""
    tail = buffer[max(0, previous_len - RAW_TOOL_LOOKBACK):]
    return any(marker in tail for marker in RAW_TOOL_MARKERS)


def provider_stream(open_stream, stopped, on_stop=None):
    """Yield a provider's chunks so a stop ends even a silent request at once."""
    events: "queue.Queue" = queue.Queue()
    cancel = threading.Event()
    active = {"stream": None}

    def close_stream(stream) -> None:
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def pump():
        try:
            if cancel.is_set():
                return
            stream = open_stream()
            active["stream"] = stream
            if cancel.is_set():
                close_stream(stream)
                return
            for item in stream:
                if cancel.is_set():
                    break
                events.put(("chunk", item))
            events.put(("end", None))
        except BaseException as exc:
            events.put(("error", exc))
        finally:
            active["stream"] = None

    ctx = contextvars.copy_context()
    threading.Thread(
        target=lambda: ctx.run(pump),
        daemon=True,
        name="ArgentProviderStream",
    ).start()
    try:
        while True:
            try:
                kind, item = events.get(timeout=0.1)
            except queue.Empty:
                if stopped():
                    cancel.set()
                    if on_stop:
                        try:
                            on_stop()
                        except Exception:
                            pass
                    yield {}
                    return
                continue
            if kind == "chunk":
                yield item
            elif kind == "end":
                return
            else:
                raise item
    finally:
        cancel.set()
        if on_stop:
            try:
                on_stop()
            except Exception:
                pass
        stream = active.get("stream")
        if stream is not None:
            threading.Thread(
                target=close_stream,
                args=(stream,),
                daemon=True,
                name="ArgentProviderClose",
            ).start()


class StreamTagAccumulator:
    """Accumulates streamed LLM chunks, splitting reasoning/rethink tags and raw-tool JSON."""

    def __init__(self, resume_prefix: str = "", constrained_extractor=None, speculative_observer=None):
        self.full_content = resume_prefix
        self.full_reasoning = ""
        self.full_rethink = ""
        self.tool_calls_accumulator = []
        self.is_building_raw_tool = False
        self.raw_tool_buffer = ""
        self.reasoning_tag_active = False
        self.rethink_tag_active = False
        self.tag_lookahead_buffer = ""
        self.is_truncated = False
        self.constrained_extractor = constrained_extractor
        self.speculative_observer = speculative_observer

    def _emit_segment(self, text: str, check_markers_in_full_buf: bool = False):
        """Route a plain text segment to rethink, reasoning, content, or raw-tool buffer."""
        if not text:
            return
        if self.rethink_tag_active:
            self.full_rethink += text
            self.full_reasoning += text
            yield {"type": "rethink_stream", "content": text}
        elif self.reasoning_tag_active:
            self.full_reasoning += text
            yield {"type": "thinking_stream", "content": text}
            if self.speculative_observer is not None:
                self.speculative_observer.feed(text)
        else:
            self.full_content += text
            prev_len = len(self.raw_tool_buffer)
            self.raw_tool_buffer += text
            if check_markers_in_full_buf:
                if "```json" in self.raw_tool_buffer or '{\n  "name":' in self.raw_tool_buffer:
                    self.is_building_raw_tool = True
            elif not self.is_building_raw_tool and raw_tool_marker_started(self.raw_tool_buffer, prev_len):
                self.is_building_raw_tool = True
            if not self.is_building_raw_tool:
                yield {"type": "content_stream", "content": text}
            else:
                yield {"type": "tool_generating", "name": "?", "bytes": len(self.raw_tool_buffer), "delta": text}

    def feed_chunk(self, chunk: dict):
        """Process one streamed provider chunk and yield UI events."""
        if chunk.get("truncated"):
            self.is_truncated = True

        usage_data = chunk.get("usage")
        if usage_data:
            yield {"type": "usage", "data": usage_data}

        thinking_chunk = chunk.get("thinking", "")
        if thinking_chunk:
            self.full_reasoning += thinking_chunk
            yield {"type": "thinking_stream", "content": thinking_chunk}
            if self.speculative_observer is not None:
                self.speculative_observer.feed(thinking_chunk)

        for tc_delta in chunk.get("tool_call_deltas", []):
            index = tc_delta["index"]
            while len(self.tool_calls_accumulator) <= index:
                self.tool_calls_accumulator.append(
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
            if tc_delta.get("id"):
                self.tool_calls_accumulator[index]["id"] = tc_delta["id"]
            if tc_delta.get("function_name_delta"):
                self.tool_calls_accumulator[index]["function"]["name"] += tc_delta["function_name_delta"]
            if tc_delta.get("function_arguments_delta"):
                self.tool_calls_accumulator[index]["function"]["arguments"] += tc_delta["function_arguments_delta"]
                yield {
                    "type": "tool_generating",
                    "name": self.tool_calls_accumulator[index]["function"]["name"],
                    "bytes": len(self.tool_calls_accumulator[index]["function"]["arguments"]),
                    "delta": tc_delta["function_arguments_delta"],
                }

        content_chunk = chunk.get("content", "")
        if content_chunk and self.constrained_extractor is not None:
            emitted = self.constrained_extractor.feed(content_chunk)
            if emitted:
                self.full_content += emitted
                yield {"type": "content_stream", "content": emitted}
            elif self.constrained_extractor.mode == "tool":
                yield {
                    "type": "tool_generating",
                    "name": "?",
                    "bytes": self.constrained_extractor.size,
                    "delta": content_chunk,
                }
        elif content_chunk:
            text_to_process = self.tag_lookahead_buffer + content_chunk
            self.tag_lookahead_buffer = ""

            while text_to_process:
                earliest_idx = -1
                earliest_tag = None
                for stag in ALL_STREAM_TAGS:
                    sidx = text_to_process.find(stag)
                    if sidx != -1 and (earliest_idx == -1 or sidx < earliest_idx):
                        earliest_idx = sidx
                        earliest_tag = stag

                if earliest_tag is not None:
                    before_tag = text_to_process[:earliest_idx]
                    yield from self._emit_segment(before_tag, check_markers_in_full_buf=True)

                    if earliest_tag in RETHINK_START_TAGS:
                        self.rethink_tag_active = True
                        self.reasoning_tag_active = False
                    elif earliest_tag in RETHINK_END_TAGS:
                        self.rethink_tag_active = False
                        self.reasoning_tag_active = False
                    elif earliest_tag in START_TAGS:
                        self.reasoning_tag_active = True
                        self.rethink_tag_active = False
                    elif earliest_tag in END_TAGS:
                        self.reasoning_tag_active = False
                        self.rethink_tag_active = False

                    text_to_process = text_to_process[earliest_idx + len(earliest_tag):]
                else:
                    longest_prefix_len = 0
                    for plen in range(min(len(text_to_process), MAX_STREAM_TAG_LEN - 1), 0, -1):
                        if text_to_process[-plen:] in ALL_STREAM_TAG_PREFIXES:
                            longest_prefix_len = plen
                            break

                    if longest_prefix_len > 0:
                        emit_part = text_to_process[:-longest_prefix_len]
                        self.tag_lookahead_buffer = text_to_process[-longest_prefix_len:]
                    else:
                        emit_part = text_to_process

                    yield from self._emit_segment(emit_part, check_markers_in_full_buf=False)
                    break

    def flush(self):
        """Flush any buffered lookahead text and speculative observer at stream end."""
        if self.tag_lookahead_buffer:
            yield from self._emit_segment(self.tag_lookahead_buffer, check_markers_in_full_buf=False)
            self.tag_lookahead_buffer = ""
        if self.speculative_observer is not None:
            self.speculative_observer.flush()
