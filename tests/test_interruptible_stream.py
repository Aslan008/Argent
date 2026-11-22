"""Ctrl+C must end a silent provider wait at once, not at the read timeout.

A provider call blocks twice: the SDK waits for the response headers even with
`stream=True`, and the chunk iterator then waits on the socket. The stop flag was
only read between chunks, so a provider that had not produced its first token
left the turn — and the "Останавливаю…" plate — waiting for five minutes.
"""

import threading
import time

import pytest

from argent.agent import _provider_stream


class _BlockingStream:
    """A provider response that never produces a chunk until it is closed."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()

    def __iter__(self):
        return self

    def __next__(self):
        self.entered.set()
        self.release.wait(5)
        raise StopIteration

    def close(self):
        self.closed.set()
        self.release.set()


def test_a_stop_ends_a_blocked_read_within_a_tick():
    stream = _BlockingStream()
    stop = threading.Event()
    chunks = _provider_stream(lambda: stream, stop.is_set)

    def press_ctrl_c():
        # Only after the read is really blocked, as in the reported hang.
        assert stream.entered.wait(2)
        stop.set()

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    started = time.monotonic()
    first = next(chunks)
    elapsed = time.monotonic() - started

    assert first == {}, "ход должен получить пустой чанк и увидеть флаг остановки"
    assert elapsed < 1.5, f"остановка ждала {elapsed:.1f}с — это и был висящий ход"
    chunks.close()
    assert stream.closed.wait(2), "сокет провайдера не закрыт"


def test_a_stop_ends_a_blocked_open_within_a_tick():
    """The response headers never arrive: the request itself is stuck."""
    opened = threading.Event()

    def open_stream():
        opened.set()
        time.sleep(5)          # a hung endpoint, before the first byte
        return iter([])

    stop = threading.Event()

    def press_ctrl_c():
        assert opened.wait(2)
        stop.set()

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    started = time.monotonic()
    first = next(_provider_stream(open_stream, stop.is_set))
    elapsed = time.monotonic() - started

    assert first == {}
    assert elapsed < 1.5, f"открытие потока держало ход {elapsed:.1f}с"


def test_a_stream_opened_after_the_cancel_is_closed():
    """The request lands after the person already stopped: close it, do not leak it."""
    stop = threading.Event()
    stream = _BlockingStream()
    opened = threading.Event()

    def open_stream():
        stop.set()
        opened.set()
        return stream

    chunks = _provider_stream(open_stream, stop.is_set)
    assert next(chunks) == {}
    assert opened.wait(2)
    chunks.close()
    # The pump (or the generator's cleanup) closes a stream that arrived after the cancel.
    assert stream.closed.wait(2), "поток, пришедший после отмены, остался открытым"
    chunks.close()


def test_chunks_pass_through_and_the_stream_ends():
    source = iter([{"content": "a"}, {"content": "b"}])

    assert list(_provider_stream(lambda: source, lambda: False)) == [
        {"content": "a"},
        {"content": "b"},
    ]


def test_a_stream_error_reaches_the_turn():
    def open_stream():
        raise ValueError("backend exploded")

    with pytest.raises(ValueError, match="backend exploded"):
        next(_provider_stream(open_stream, lambda: False))


def test_on_stop_called_when_stopped():
    on_stop_called = threading.Event()
    stop = threading.Event()
    stream = _BlockingStream()

    def press_ctrl_c():
        assert stream.entered.wait(2)
        stop.set()

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    chunks = _provider_stream(
        lambda: stream,
        stop.is_set,
        on_stop=on_stop_called.set,
    )
    first = next(chunks)
    assert first == {}
    assert on_stop_called.wait(1.0), "on_stop was not invoked on stop"
    chunks.close()
