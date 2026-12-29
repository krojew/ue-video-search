"""Tests for main.py CLI robustness (interactive crash, exit codes, top-k bounds).

The search backend is monkeypatched so no network/Qdrant/Ollama is needed.
Commands import `search_videos` inside the function body via
`from src.search import search_videos`, so we patch `src.search.search_videos`.
"""
import src.search as search_mod
from click.testing import CliRunner

import main as cli_mod


# --- BUG 2: real errors must produce a non-zero exit code -------------------

def test_search_connection_error_exits_nonzero(monkeypatch):
    def boom(query, top_k=10):
        raise ConnectionError("Ollama is down")

    monkeypatch.setattr(search_mod, "search_videos", boom)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo"])

    assert result.exit_code != 0
    # Friendly message, not a raw traceback.
    assert "Connection Error" in result.output
    # The backend exception was converted to a clean exit, not propagated.
    assert result.exc_info is None or result.exc_info[0] is SystemExit


def test_search_runtime_error_exits_nonzero(monkeypatch):
    def boom(query, top_k=10):
        raise RuntimeError("Qdrant exploded")

    monkeypatch.setattr(search_mod, "search_videos", boom)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo"])

    assert result.exit_code != 0
    assert "Search Error" in result.output
    assert result.exc_info is None or result.exc_info[0] is SystemExit


def test_search_value_error_exits_nonzero(monkeypatch):
    def boom(query, top_k=10):
        raise ValueError("bad query")

    monkeypatch.setattr(search_mod, "search_videos", boom)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo"])

    assert result.exit_code != 0
    # Pin the ValueError branch specifically: its message must surface, and it
    # must NOT have fallen through to the generic 'Unexpected Error' handler.
    assert "bad query" in result.output
    assert "Unexpected Error" not in result.output
    assert result.exc_info is None or result.exc_info[0] is SystemExit


def test_search_unexpected_error_exits_nonzero(monkeypatch):
    def boom(query, top_k=10):
        raise KeyError("surprise")

    monkeypatch.setattr(search_mod, "search_videos", boom)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo"])

    assert result.exit_code != 0
    assert "Unexpected Error" in result.output
    assert result.exc_info is None or result.exc_info[0] is SystemExit


# --- BUG 2 happy path: "no results" is NOT an error (exit 0) ----------------

def test_search_no_results_exits_zero(monkeypatch):
    monkeypatch.setattr(search_mod, "search_videos", lambda query, top_k=10: [])

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo"])

    assert result.exit_code == 0
    assert "No results found" in result.output


def test_search_with_results_exits_zero(monkeypatch):
    fake = [
        {
            "video_url": "https://youtu.be/abc",
            "video_title": "Demo Video",
            "time_range": "00:01 - 00:10",
            "score": 0.91,
            "timestamped_url": "https://youtu.be/abc?t=1",
            "excerpt": "some transcript text",
        }
    ]
    monkeypatch.setattr(search_mod, "search_videos", lambda query, top_k=10: fake)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo"])

    assert result.exit_code == 0
    assert "Demo Video" in result.output


# --- BUG 3: --top-k must be >= 1 (IntRange rejects 0 / negative) ------------

def test_search_top_k_zero_rejected():
    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo", "--top-k", "0"])
    assert result.exit_code != 0


def test_search_top_k_negative_rejected():
    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo", "--top-k", "-3"])
    assert result.exit_code != 0


def test_search_top_k_valid_accepted(monkeypatch):
    seen = {}

    def capture(query, top_k=10):
        seen["top_k"] = top_k
        return []

    monkeypatch.setattr(search_mod, "search_videos", capture)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["search", "foo", "--top-k", "5"])

    assert result.exit_code == 0
    assert seen["top_k"] == 5


# --- BUG 1: interactive must not crash on backend errors --------------------

def test_interactive_survives_backend_error(monkeypatch):
    """A RuntimeError from the backend prints a friendly message and the loop
    continues; feeding 'quit' afterwards exits cleanly (exit_code == 0)."""
    inputs = iter(["unreal nanite", "quit"])

    def fake_input(prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr(cli_mod.console, "input", fake_input)

    def boom(query, top_k=10):
        raise RuntimeError("Qdrant down")

    monkeypatch.setattr(search_mod, "search_videos", boom)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["interactive"])

    assert result.exit_code == 0
    assert "Search Error" in result.output
    assert "Goodbye" in result.output
    # The loop survived the backend error and exited cleanly (no exception
    # propagated out of the command).
    assert result.exception is None


def test_interactive_survives_connection_error_via_eof(monkeypatch):
    """Even without an explicit 'quit', EOF ends the loop after an error."""
    inputs = iter(["query one"])

    def fake_input(prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr(cli_mod.console, "input", fake_input)

    def boom(query, top_k=10):
        raise ConnectionError("Ollama down")

    monkeypatch.setattr(search_mod, "search_videos", boom)

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["interactive"])

    assert result.exit_code == 0
    assert "Connection Error" in result.output
    assert "Goodbye" in result.output
    # The loop survived the backend error and exited cleanly (no exception
    # propagated out of the command).
    assert result.exception is None


# --- R3: --force flows through to run_fetch ----------------------------------

import src.pipeline as pipeline_mod


def _stub_run_fetch(captured):
    def _run_fetch(**kwargs):
        captured.update(kwargs)
        return []  # empty list -> fetch command prints an empty table, exit 0
    return _run_fetch


def test_fetch_force_flag_passed_through(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(pipeline_mod, "run_fetch", _stub_run_fetch(captured))

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["fetch", "--refresh", "--force"])

    assert result.exit_code == 0
    assert captured.get("force") is True
    assert captured.get("use_cached") is False


def test_fetch_without_force_defaults_false(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(pipeline_mod, "run_fetch", _stub_run_fetch(captured))

    runner = CliRunner()
    result = runner.invoke(cli_mod.cli, ["fetch", "--refresh"])

    assert result.exit_code == 0
    assert captured.get("force") is False


# --- serve: optional HTTPS with a custom certificate ------------------------
# `serve` imports uvicorn inside the function body, so patching `uvicorn.run`
# captures the call without binding a socket.

import uvicorn

# Clear the env fallbacks so a developer's shell cannot leak into the tests.
_NO_TLS_ENV = {"SERVE_SSL_CERTFILE": None, "SERVE_SSL_KEYFILE": None}


def _invoke_serve(monkeypatch, args, env=None):
    captured: dict = {}

    def _run(app, **kwargs):
        captured["app"] = app
        captured.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", _run)
    result = CliRunner().invoke(
        cli_mod.cli, ["serve", *args], env={**_NO_TLS_ENV, **(env or {})}
    )
    return result, captured


def _pem_files(tmp_path):
    # Contents are irrelevant: uvicorn.run is stubbed, so only existence matters.
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    cert.write_text("cert")
    key.write_text("key")
    return str(cert), str(key)


def test_serve_defaults_to_plain_http(monkeypatch):
    result, captured = _invoke_serve(monkeypatch, [])

    assert result.exit_code == 0, result.output
    assert captured["ssl_certfile"] is None
    assert captured["ssl_keyfile"] is None
    assert "http://0.0.0.0:8000" in result.output


def test_serve_passes_cert_and_key_to_uvicorn(monkeypatch, tmp_path):
    cert, key = _pem_files(tmp_path)

    result, captured = _invoke_serve(
        monkeypatch, ["--ssl-certfile", cert, "--ssl-keyfile", key]
    )

    assert result.exit_code == 0, result.output
    assert captured["ssl_certfile"] == cert
    assert captured["ssl_keyfile"] == key
    assert "https://0.0.0.0:8000" in result.output


def test_serve_reads_cert_and_key_from_env(monkeypatch, tmp_path):
    # The Docker image's CMD passes no TLS flags, so env vars must suffice.
    cert, key = _pem_files(tmp_path)

    result, captured = _invoke_serve(
        monkeypatch, [], env={"SERVE_SSL_CERTFILE": cert, "SERVE_SSL_KEYFILE": key}
    )

    assert result.exit_code == 0, result.output
    assert captured["ssl_certfile"] == cert
    assert captured["ssl_keyfile"] == key


def test_serve_accepts_cert_without_separate_key(monkeypatch, tmp_path):
    # A single PEM holding both the certificate and the private key.
    cert, _ = _pem_files(tmp_path)

    result, captured = _invoke_serve(monkeypatch, ["--ssl-certfile", cert])

    assert result.exit_code == 0, result.output
    assert captured["ssl_certfile"] == cert
    assert captured["ssl_keyfile"] is None


def test_serve_rejects_key_without_cert(monkeypatch, tmp_path):
    _, key = _pem_files(tmp_path)

    result, captured = _invoke_serve(monkeypatch, ["--ssl-keyfile", key])

    assert result.exit_code == 2
    assert "requires --ssl-certfile" in result.output
    assert captured == {}


def test_serve_rejects_missing_cert_file(monkeypatch, tmp_path):
    result, captured = _invoke_serve(
        monkeypatch, ["--ssl-certfile", str(tmp_path / "missing.pem")]
    )

    assert result.exit_code == 2
    assert "does not exist" in result.output
    assert captured == {}
