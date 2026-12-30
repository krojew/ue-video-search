"""Tests for src.config env-var validation.

config reads the environment at IMPORT time, so we test by reloading the
module under a monkeypatched environment.
"""
import importlib

import pytest


# Env vars config reads; the defaults test must clear any ambient values
# (e.g. a QDRANT_PORT exported to point tests at a live service) so it
# genuinely exercises the built-in defaults rather than the environment.
_CONFIG_ENV_VARS = (
    "MAX_AGE_YEARS",
    "MIN_DURATION_SECONDS",
    "EMBEDDING_DIM",
    "QDRANT_PORT",
    "QDRANT_HOST",
    "QDRANT_HTTPS",
    "QDRANT_CA_CERT",
    "CHUNK_DURATION_SECONDS",
    "CHUNK_OVERLAP_SECONDS",
    "OLLAMA_BASE_URL",
)


def reload_config(monkeypatch, *, clear_ambient=False, **env):
    if clear_ambient:
        for k in _CONFIG_ENV_VARS:
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import src.config as c
    return importlib.reload(c)


@pytest.fixture(autouse=True)
def _restore_config():
    """Restore src.config to default (unpatched) env after each test.

    monkeypatch auto-undoes the env changes; we reload once more here so other
    test modules importing src.config see a clean, default-valued module.
    """
    yield
    import src.config as c
    importlib.reload(c)


def test_valid_defaults_reload_ok(monkeypatch):
    c = reload_config(monkeypatch, clear_ambient=True)
    assert c.MAX_AGE_YEARS == 3
    assert c.MIN_DURATION_SECONDS == 900
    assert c.EMBEDDING_DIM == 1024
    assert c.QDRANT_PORT == 6333
    assert c.CHUNK_DURATION_SECONDS == 120
    assert c.CHUNK_OVERLAP_SECONDS == 15
    assert all(isinstance(v, int) for v in (
        c.MAX_AGE_YEARS,
        c.MIN_DURATION_SECONDS,
        c.EMBEDDING_DIM,
        c.QDRANT_PORT,
        c.CHUNK_DURATION_SECONDS,
        c.CHUNK_OVERLAP_SECONDS,
    ))


def test_max_age_years_non_integer_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, MAX_AGE_YEARS="three")
    assert "MAX_AGE_YEARS" in str(exc.value)
    assert "three" in str(exc.value)


def test_max_age_years_zero_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, MAX_AGE_YEARS="0")
    assert "MAX_AGE_YEARS" in str(exc.value)


def test_max_age_years_negative_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, MAX_AGE_YEARS="-2")
    assert "MAX_AGE_YEARS" in str(exc.value)


def test_min_duration_negative_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, MIN_DURATION_SECONDS="-5")
    assert "MIN_DURATION_SECONDS" in str(exc.value)


def test_min_duration_zero_ok(monkeypatch):
    c = reload_config(monkeypatch, MIN_DURATION_SECONDS="0")
    assert c.MIN_DURATION_SECONDS == 0


def test_chunk_overlap_exceeds_duration_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(
            monkeypatch,
            CHUNK_OVERLAP_SECONDS="200",
            CHUNK_DURATION_SECONDS="120",
        )
    msg = str(exc.value)
    assert "CHUNK_OVERLAP_SECONDS" in msg
    assert "CHUNK_DURATION_SECONDS" in msg


def test_chunk_overlap_equal_duration_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(
            monkeypatch,
            CHUNK_OVERLAP_SECONDS="120",
            CHUNK_DURATION_SECONDS="120",
        )
    assert "CHUNK_OVERLAP_SECONDS" in str(exc.value)


def test_qdrant_port_too_high_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, QDRANT_PORT="70000")
    assert "QDRANT_PORT" in str(exc.value)


def test_qdrant_port_negative_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, QDRANT_PORT="-1")
    assert "QDRANT_PORT" in str(exc.value)


def test_embedding_dim_zero_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, EMBEDDING_DIM="0")
    assert "EMBEDDING_DIM" in str(exc.value)


def test_config_error_is_value_error():
    import src.config as c
    assert issubclass(c.ConfigError, ValueError)


# ── Qdrant TLS ────────────────────────────────────────────────────────────
#
# A Qdrant server that switched to TLS-only answers plain HTTP with a binary
# TLS alert, which surfaces as "illegal request line" — these settings are the
# only way to point the client at such a server.


def test_qdrant_tls_off_by_default(monkeypatch):
    c = reload_config(monkeypatch, clear_ambient=True)
    assert c.QDRANT_HTTPS is False
    assert c.QDRANT_CA_CERT is None


@pytest.mark.parametrize("raw", ["true", "TRUE", "1", "yes", "on"])
def test_qdrant_https_truthy(monkeypatch, raw):
    c = reload_config(monkeypatch, clear_ambient=True, QDRANT_HTTPS=raw)
    assert c.QDRANT_HTTPS is True


@pytest.mark.parametrize("raw", ["false", "0", "no", "off", ""])
def test_qdrant_https_falsy(monkeypatch, raw):
    c = reload_config(monkeypatch, clear_ambient=True, QDRANT_HTTPS=raw)
    assert c.QDRANT_HTTPS is False


def test_qdrant_https_invalid_raises(monkeypatch):
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, QDRANT_HTTPS="maybe")
    assert "QDRANT_HTTPS" in str(exc.value)
    assert "maybe" in str(exc.value)


def test_qdrant_ca_cert_implies_https(monkeypatch, tmp_path):
    ca = tmp_path / "ca.pem"
    ca.write_text("placeholder")
    c = reload_config(monkeypatch, clear_ambient=True, QDRANT_CA_CERT=str(ca))
    assert c.QDRANT_CA_CERT == ca
    assert c.QDRANT_HTTPS is True


def test_qdrant_ca_cert_missing_file_raises(monkeypatch, tmp_path):
    missing = tmp_path / "nope.pem"
    with pytest.raises(ValueError) as exc:
        reload_config(monkeypatch, QDRANT_CA_CERT=str(missing))
    assert "QDRANT_CA_CERT" in str(exc.value)
    assert "nope.pem" in str(exc.value)


# ── yt-dlp request throttling ───────────────────────────────────────────────
#
# An unthrottled ingest issues hundreds of back-to-back requests and gets the
# host IP served "Sign in to confirm you're not a bot" on EVERY subsequent
# video — an IP-wide block that outlasts the run. These flags are the only
# mitigation available without authenticating, so a silent regression to
# zero-delay requests is a real outage, not a style nit.


def test_throttle_args_include_request_sleep(monkeypatch):
    """Metadata scrapes get --sleep-requests but not the download-only range."""
    import src.config as config
    monkeypatch.setattr(config, "YT_DLP_SLEEP_REQUESTS", 1.5)
    args = config.yt_dlp_throttle_args()
    assert args == ["--sleep-requests", "1.5"]
    assert "--sleep-interval" not in args, (
        "a metadata-only scrape must not pay the per-download pause"
    )


def test_throttle_args_include_download_range(monkeypatch):
    """Media downloads additionally get the randomised sleep range."""
    import src.config as config
    monkeypatch.setattr(config, "YT_DLP_SLEEP_REQUESTS", 1.0)
    monkeypatch.setattr(config, "YT_DLP_MIN_SLEEP_INTERVAL", 2.0)
    monkeypatch.setattr(config, "YT_DLP_MAX_SLEEP_INTERVAL", 7.0)
    args = config.yt_dlp_throttle_args(downloading=True)
    assert args[:2] == ["--sleep-requests", "1.0"]
    assert "--sleep-interval" in args and "2.0" in args
    assert "--max-sleep-interval" in args and "7.0" in args


def test_throttle_args_disabled_when_zero(monkeypatch):
    """Zeroed settings emit no flags at all rather than explicit zeros."""
    import src.config as config
    monkeypatch.setattr(config, "YT_DLP_SLEEP_REQUESTS", 0.0)
    monkeypatch.setattr(config, "YT_DLP_MIN_SLEEP_INTERVAL", 0.0)
    monkeypatch.setattr(config, "YT_DLP_MAX_SLEEP_INTERVAL", 0.0)
    assert config.yt_dlp_throttle_args(downloading=True) == []


def test_throttling_is_on_by_default():
    """Defaults must throttle: shipping zero delay is what caused the block."""
    import src.config as config
    assert config.YT_DLP_SLEEP_REQUESTS > 0
    assert config.YT_DLP_MAX_SLEEP_INTERVAL > 0
