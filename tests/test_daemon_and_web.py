"""
Regression tests for issues #13 and #14.

#13: ``create_app`` used the Starlette ``add_websocket_route`` shortcut, which
     Starlette 1.0 removed, so the daemon crashed on modern FastAPI.
#14: ``_is_alive`` only caught ProcessLookupError/PermissionError, but on
     Windows ``os.kill(pid, 0)`` on a stale PID raises a plain ``OSError``
     (e.g. ``[WinError 11]``), so ``pythonclaw start`` crashed with a traceback.
"""
import ctypes
import os
import sys
import warnings

import pytest

from pythonclaw import daemon

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def daemon_dir(tmp_path, monkeypatch):
    """Point the daemon's PID/meta/log files at a temp directory."""
    monkeypatch.setattr(daemon, "PYTHONCLAW_DIR", tmp_path)
    monkeypatch.setattr(daemon, "PID_FILE", tmp_path / "pythonclaw.pid")
    monkeypatch.setattr(daemon, "META_FILE", tmp_path / "daemon.meta.json")
    monkeypatch.setattr(daemon, "LOG_FILE", tmp_path / "daemon.log")
    return tmp_path


def _posix_only_probe(monkeypatch):
    """Force the os.kill() probe path even when the suite runs on Windows."""
    monkeypatch.setattr(daemon.sys, "platform", "linux")


# ── #14: _is_alive must never raise ──────────────────────────────────────────

class TestIsAlive:
    def test_current_process_is_alive(self):
        assert daemon._is_alive(os.getpid()) is True

    def test_non_positive_pid_is_not_alive(self):
        assert daemon._is_alive(0) is False
        assert daemon._is_alive(-1) is False

    def test_process_lookup_error_is_not_alive(self, monkeypatch):
        _posix_only_probe(monkeypatch)

        def _kill(pid, sig):
            raise ProcessLookupError(3, "No such process")

        monkeypatch.setattr(daemon.os, "kill", _kill)
        assert daemon._is_alive(12345) is False

    def test_permission_error_keeps_existing_behaviour(self, monkeypatch):
        _posix_only_probe(monkeypatch)

        def _kill(pid, sig):
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(daemon.os, "kill", _kill)
        assert daemon._is_alive(12345) is False

    def test_generic_oserror_is_not_alive(self, monkeypatch):
        """The Windows failure mode from #14: a plain OSError with a WinError code."""
        _posix_only_probe(monkeypatch)

        def _kill(pid, sig):
            exc = OSError(22, "An attempt was made to load a program with an incorrect format")
            exc.winerror = 11
            raise exc

        monkeypatch.setattr(daemon.os, "kill", _kill)
        assert daemon._is_alive(12345) is False

    def test_windows_path_never_calls_os_kill(self, monkeypatch):
        """On Windows os.kill(pid, 0) would TerminateProcess; the probe must not use it."""
        monkeypatch.setattr(daemon.sys, "platform", "win32")
        calls = []
        monkeypatch.setattr(daemon.os, "kill", lambda *a: calls.append(a))
        monkeypatch.setattr(daemon, "_is_alive_windows", lambda pid: True)

        assert daemon._is_alive(12345) is True
        assert calls == []


class _FakeKernel32:
    """Minimal stand-in for ctypes.WinDLL('kernel32') used by _is_alive_windows."""

    STILL_ACTIVE = 259

    def __init__(self, *, open_ok: bool, exit_code: int | None):
        self._open_ok = open_ok
        self._exit_code = exit_code
        self.closed = []

    class _Fn:
        def __init__(self, impl):
            self._impl = impl
            self.restype = None
            self.argtypes = None

        def __call__(self, *args):
            return self._impl(*args)

    @property
    def OpenProcess(self):
        return self._Fn(lambda access, inherit, pid: 0x1234 if self._open_ok else None)

    @property
    def GetExitCodeProcess(self):
        def impl(handle, out_ptr):
            if self._exit_code is None:
                return 0
            out_ptr._obj.value = self._exit_code
            return 1
        return self._Fn(impl)

    @property
    def CloseHandle(self):
        return self._Fn(lambda handle: self.closed.append(handle) or 1)


class TestIsAliveWindows:
    @pytest.fixture(autouse=True)
    def _fake_ctypes(self, monkeypatch):
        self._kernel32 = None

        def _windll(name, **kwargs):
            assert name == "kernel32"
            return self._kernel32

        monkeypatch.setattr(ctypes, "WinDLL", _windll, raising=False)

    def test_running_process(self):
        self._kernel32 = _FakeKernel32(open_ok=True, exit_code=_FakeKernel32.STILL_ACTIVE)
        assert daemon._is_alive_windows(4242) is True
        assert self._kernel32.closed == [0x1234]

    def test_exited_process(self):
        self._kernel32 = _FakeKernel32(open_ok=True, exit_code=0)
        assert daemon._is_alive_windows(4242) is False
        assert self._kernel32.closed == [0x1234]

    def test_open_failure_means_not_alive(self):
        self._kernel32 = _FakeKernel32(open_ok=False, exit_code=None)
        assert daemon._is_alive_windows(4242) is False

    def test_exit_code_query_failure_means_not_alive(self):
        self._kernel32 = _FakeKernel32(open_ok=True, exit_code=None)
        assert daemon._is_alive_windows(4242) is False
        assert self._kernel32.closed == [0x1234]

    def test_dll_load_error_means_not_alive(self, monkeypatch):
        def _boom(name, **kwargs):
            raise OSError("cannot load kernel32")

        monkeypatch.setattr(ctypes, "WinDLL", _boom, raising=False)
        assert daemon._is_alive_windows(4242) is False


# ── #14: start/status with a stale PID file ──────────────────────────────────

def _raise_winerror(pid, sig):
    exc = OSError(22, "An attempt was made to load a program with an incorrect format")
    exc.winerror = 11
    raise exc


class TestStalePidFile:
    def test_status_cleans_up_stale_pid(self, daemon_dir, monkeypatch, capsys):
        _posix_only_probe(monkeypatch)
        monkeypatch.setattr(daemon.os, "kill", _raise_winerror)
        daemon.PID_FILE.write_text("99999\n")
        daemon.META_FILE.write_text('{"port": 7788}\n')

        assert daemon.daemon_status() is None
        assert not daemon.PID_FILE.exists()
        assert not daemon.META_FILE.exists()

        daemon.print_status()
        assert "No daemon is running" in capsys.readouterr().out

    def test_stop_reports_stale_pid(self, daemon_dir, monkeypatch, capsys):
        _posix_only_probe(monkeypatch)
        monkeypatch.setattr(daemon.os, "kill", _raise_winerror)
        daemon.PID_FILE.write_text("99999\n")

        daemon.stop_daemon()
        assert "Stale PID file" in capsys.readouterr().out
        assert not daemon.PID_FILE.exists()

    def test_start_with_stale_pid_does_not_crash(self, daemon_dir, monkeypatch, capsys):
        _posix_only_probe(monkeypatch)
        monkeypatch.setattr(daemon.os, "kill", _raise_winerror)
        monkeypatch.setattr(daemon.time, "sleep", lambda s: None)
        daemon.PID_FILE.write_text("99999\n")

        class _FakeProc:
            pid = 54321
            returncode = None

            def poll(self):
                return None

        popen_calls = []

        def _popen(cmd, **kwargs):
            popen_calls.append(cmd)
            return _FakeProc()

        monkeypatch.setattr(daemon.subprocess, "Popen", _popen)

        daemon.start_daemon()

        out = capsys.readouterr().out
        assert "Stale PID file (process 99999 not running)" in out
        assert "Daemon started (PID 54321)" in out
        assert len(popen_calls) == 1
        assert daemon.read_pid() == 54321

    def test_start_when_already_running(self, daemon_dir, monkeypatch, capsys):
        monkeypatch.setattr(daemon, "_is_alive", lambda pid: True)
        daemon.PID_FILE.write_text("4242\n")
        popen_calls = []
        monkeypatch.setattr(daemon.subprocess, "Popen", lambda *a, **k: popen_calls.append(a))

        daemon.start_daemon()

        assert "Already running (PID 4242)" in capsys.readouterr().out
        assert popen_calls == []


# ── #13: the web app builds and serves on current FastAPI ────────────────────

@pytest.fixture
def web_home(tmp_path, monkeypatch):
    from pythonclaw import config

    monkeypatch.setattr(config, "PYTHONCLAW_HOME", tmp_path)
    return tmp_path


class TestWebApp:
    def test_create_app_builds_without_deprecated_starlette_shortcuts(self, web_home):
        from pythonclaw.web.app import create_app

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            app = create_app(None)

        paths = {getattr(r, "path", None) for r in app.routes}
        assert "/" in paths
        assert "/ws/chat" in paths

    def test_index_and_websocket_respond(self, web_home):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        from pythonclaw.web.app import create_app

        app = create_app(None)
        with TestClient(app) as client:
            resp = client.get("/")
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert "<html" in resp.text.lower()

            status = client.get("/api/status").json()
            assert status["providerReady"] is False

            with client.websocket_connect("/ws/chat") as ws:
                ws.send_text("hello")
                msg = ws.receive_json()
                assert msg["type"] == "error"
                assert "not configured" in msg["content"]

    def test_on_startup_hook_runs_via_lifespan(self, web_home):
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        from pythonclaw.web.app import create_app

        seen = []

        async def _hook(app):
            seen.append(app)

        app = create_app(None, on_startup=_hook)
        assert seen == []
        with TestClient(app):
            assert seen == [app]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX probe is exercised directly on POSIX")
def test_posix_probe_uses_os_kill_zero(monkeypatch):
    calls = []
    monkeypatch.setattr(daemon.os, "kill", lambda pid, sig: calls.append((pid, sig)))
    assert daemon._is_alive(777) is True
    assert calls == [(777, 0)]
