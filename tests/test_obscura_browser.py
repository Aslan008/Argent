"""Tests for Obscura headless browser integration in Argent."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import argent.config as config
from argent.browser_detect import find_obscura, resolve_obscura_executable
from argent.browser_engine import BrowserEngine
from src.cli.commands import registry
from src.cli.commands.base import CommandContext


@pytest.mark.real_getters
class TestObscuraConfig:
    def test_obscura_is_default_browser_engine(self):
        assert config.get_browser_engine() == "obscura"
        assert config.get_obscura_path() == ""

    def test_set_browser_engine_normalizes_and_validates(self):
        config.set_browser_engine("playwright")
        assert config.get_browser_engine() == "chromium"
        config.set_browser_engine("OBSCURA")
        assert config.get_browser_engine() == "obscura"
        with pytest.raises(ValueError, match="Invalid browser_engine"):
            config.set_browser_engine("firefox")

    def test_set_obscura_path_persists(self):
        config.set_obscura_path("  D:\\Obscura\\obscura.exe  ")
        assert config.get_obscura_path() == "D:\\Obscura\\obscura.exe"


class TestObscuraDetection:
    def test_resolve_obscura_executable_from_dir_and_file(self, tmp_path):
        exe_name = "obscura.exe" if os.name == "nt" else "obscura"
        exe = tmp_path / exe_name
        exe.write_bytes(b"stub")

        assert resolve_obscura_executable(str(tmp_path)) == str(exe)
        assert resolve_obscura_executable(f'"{exe}"') == str(exe)
        assert resolve_obscura_executable(str(tmp_path / "missing.exe")) is None

    def test_find_obscura_prefers_explicit_path(self, tmp_path):
        exe_name = "obscura.exe" if os.name == "nt" else "obscura"
        exe = tmp_path / exe_name
        exe.write_bytes(b"stub")

        info = find_obscura(custom_path=str(tmp_path))
        assert info is not None
        assert info.key == "obscura"
        assert info.exe_path == str(exe)


@pytest.mark.real_getters
class TestObscuraEngineLifecycle:
    def test_default_isolated_headless_routes_to_obscura(self, monkeypatch):
        eng = BrowserEngine()
        mock_pw = MagicMock()
        mock_pw.chromium = MagicMock()

        with patch("playwright.async_api.async_playwright") as mock_apw, \
             patch.object(eng, "_launch_obscura", AsyncMock()) as mock_obscura, \
             patch.object(eng, "_launch_isolated", AsyncMock()) as mock_isolated:
            mock_apw.return_value.start = AsyncMock(return_value=mock_pw)
            asyncio.run(eng._ensure_browser(headed=False, mode_override="auto"))

        mock_obscura.assert_awaited_once()
        mock_isolated.assert_not_awaited()

    def test_headed_true_uses_playwright_chromium_with_notice(self):
        eng = BrowserEngine()
        mock_pw = MagicMock()

        with patch("playwright.async_api.async_playwright") as mock_apw, \
             patch.object(eng, "_launch_obscura", AsyncMock()) as mock_obscura, \
             patch.object(eng, "_launch_isolated", AsyncMock()) as mock_isolated:
            mock_apw.return_value.start = AsyncMock(return_value=mock_pw)
            asyncio.run(eng._ensure_browser(headed=True, mode_override="auto"))

        mock_obscura.assert_not_awaited()
        mock_isolated.assert_awaited_once_with(True)
        assert "Obscura is headless-only" in (eng._last_fallback_notice or "")

    def test_switching_engine_restarts_running_browser(self):
        eng = BrowserEngine()
        mock_browser = MagicMock()
        mock_browser.is_connected.return_value = True
        eng._browser = mock_browser
        eng._playwright = MagicMock()
        eng._headed = False
        eng._cdp_mode = False
        eng._engine_name = "obscura"

        config.set_browser_engine("chromium")

        async def fake_shutdown():
            eng._browser = None
            eng._engine_name = None

        with patch.object(eng, "shutdown", side_effect=fake_shutdown) as mock_shutdown, \
             patch.object(eng, "_launch_isolated", AsyncMock()) as mock_isolated:
            asyncio.run(eng._ensure_browser(headed=False))

        mock_shutdown.assert_awaited_once()
        mock_isolated.assert_awaited_once_with(False)

    def test_launch_obscura_passes_expected_flags_and_shutdown_stops_process(self, tmp_path):
        exe = tmp_path / "obscura.exe"
        exe.write_bytes(b"stub")
        storage = tmp_path / "storage"

        eng = BrowserEngine()
        mock_browser = MagicMock()
        mock_browser.close = AsyncMock()
        mock_pw = MagicMock()
        mock_pw.chromium.connect_over_cdp = AsyncMock(return_value=mock_browser)
        eng._playwright = mock_pw

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None

        def fake_popen(cmd, **kwargs):
            ready_idx = cmd.index("--ready-file") + 1
            Path(cmd[ready_idx]).write_text(json.dumps({"port": 19222}), encoding="utf-8")
            return mock_proc

        from argent.browser_detect import BrowserInfo
        fake_info = BrowserInfo(name="Obscura", key="obscura", exe_path=str(exe), user_data_dir=str(storage))

        with patch("argent.browser_detect.find_obscura", return_value=fake_info), \
             patch.object(eng, "_find_free_port", return_value=19222), \
             patch("subprocess.Popen", side_effect=fake_popen) as mock_popen:
            asyncio.run(eng._launch_obscura())

        cmd = mock_popen.call_args[0][0]
        assert cmd[0] == str(exe)
        assert cmd[1] == "serve"
        assert "--allow-private-network" in cmd
        assert "--stealth" in cmd
        assert eng._engine_name == "obscura"
        assert eng._cdp_mode is False
        assert eng._cdp_port == 19222
        mock_pw.chromium.connect_over_cdp.assert_awaited_once_with("http://127.0.0.1:19222", timeout=5000)

        asyncio.run(eng.shutdown())
        mock_proc.terminate.assert_called_once()
        assert eng._obscura_process is None
        assert eng._engine_name is None

    def test_launch_obscura_missing_binary_falls_back_to_playwright(self):
        eng = BrowserEngine()
        eng._playwright = MagicMock()
        with patch("argent.browser_detect.find_obscura", return_value=None), \
             patch.object(eng, "_launch_isolated", AsyncMock()) as mock_isolated:
            asyncio.run(eng._launch_obscura())

        mock_isolated.assert_awaited_once_with(headed=False)
        assert "Obscura executable not found" in (eng._last_fallback_notice or "")


@pytest.mark.real_getters
class TestObscuraCLICommands:
    def test_browser_cli_switches_between_obscura_and_chromium(self, tmp_path):
        exe_name = "obscura.exe" if os.name == "nt" else "obscura"
        exe = tmp_path / exe_name
        exe.write_bytes(b"stub")

        res = registry.dispatch("/browser chromium", CommandContext(agent=None, user_input="/browser chromium"))
        assert res.handled and res.should_continue
        assert config.get_browser_engine() == "chromium"
        assert config.get_browser_mode() == "isolated"

        res = registry.dispatch(f"/browser obscura {tmp_path}", CommandContext(agent=None, user_input=f"/browser obscura {tmp_path}"))
        assert res.handled and res.should_continue
        assert config.get_browser_engine() == "obscura"
        assert config.get_browser_mode() == "isolated"
        assert config.get_obscura_path() == str(exe)

    def test_browser_cli_rejects_nonexistent_obscura_path(self, tmp_path):
        config.set_browser_engine("chromium")
        missing = tmp_path / "nope.exe"
        res = registry.dispatch(f"/browser obscura {missing}", CommandContext(agent=None, user_input=f"/browser obscura {missing}"))
        assert res.handled and res.should_continue
        assert config.get_browser_engine() == "chromium"


@pytest.mark.integration
@pytest.mark.real_getters
def test_obscura_real_end_to_end():
    """Live integration test against D:\\Obscura\\obscura.exe."""
    info = find_obscura()
    if not info:
        pytest.skip("obscura.exe not found on this machine")

    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    html = (
        b"<html><head><title>Obscura Test</title></head>"
        b"<body><h1>Hello Obscura</h1>"
        b"<input id='name' type='text' placeholder='Your name'/>"
        b"<button id='btn' onclick=\"document.getElementById('out').innerText='Hi '+document.getElementById('name').value\">Submit</button>"
        b"<div id='out'>waiting</div>"
        b"</body></html>"
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html)
        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    eng = BrowserEngine()
    try:
        config.set_browser_mode("isolated")
        config.set_browser_engine("obscura")
        url = f"http://127.0.0.1:{srv.server_address[1]}/"
        opened = eng.run(eng.open_page(url, session="obscura_e2e", headed=False, return_state=True))
        assert "Mode: isolated (Obscura)" in opened
        assert "Obscura Test" in opened

        eng.run(eng.fill_input(selector="#name", text="Argent", session="obscura_e2e", return_state=False))
        eng.run(eng.click(selector="#btn", session="obscura_e2e", return_state=False))
        res_text = eng.run(eng.eval_js("document.getElementById('out').innerText", session="obscura_e2e"))
        assert "Hi Argent" in res_text

        shot = eng.run(eng.screenshot(session="obscura_e2e"))
        assert "Screenshot saved to:" in shot
    finally:
        eng.run(eng.shutdown())
        srv.shutdown()
