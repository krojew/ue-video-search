"""Central configuration.

All settings can be overridden via environment variables.
"""

import os
from pathlib import Path


class ConfigError(ValueError):
    """Raised when an environment-derived setting is invalid."""


def _env_int(name, default, *, min_value=None, max_value=None):
    """Read an int setting from the environment with clear error reporting.

    Parses ``os.environ[name]`` (falling back to ``default``) as an int and
    applies optional inclusive bounds. On any failure raises a ``ConfigError``
    naming the variable, its offending value, and the violated constraint.
    """
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        # `from None` suppresses the chained int() ValueError so the operator
        # sees only the clear, actionable ConfigError message.
        raise ConfigError(
            f"{name} must be an integer, got {raw!r}."
        ) from None
    if min_value is not None and value < min_value:
        raise ConfigError(
            f"{name} must be >= {min_value}, got {value}."
        )
    if max_value is not None and value > max_value:
        raise ConfigError(
            f"{name} must be <= {max_value}, got {value}."
        )
    return value


def _env_float(name, default, *, min_value=None, max_value=None):
    """Read a float setting from the environment with clear error reporting.

    Float rather than int because request throttling is tuned in fractions of
    a second; otherwise identical in behaviour to ``_env_int``.
    """
    raw = os.environ.get(name, str(default))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"{name} must be a number, got {raw!r}."
        ) from None
    if min_value is not None and value < min_value:
        raise ConfigError(
            f"{name} must be >= {min_value}, got {value}."
        )
    if max_value is not None and value > max_value:
        raise ConfigError(
            f"{name} must be <= {max_value}, got {value}."
        )
    return value


_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})


def _env_bool(name, default):
    """Read a boolean setting from the environment, rejecting ambiguous values.

    Accepts 1/true/yes/on and 0/false/no/off (case-insensitive); an unset or
    blank variable yields ``default``. Anything else raises ``ConfigError``
    rather than silently falling back, so a typo cannot flip a setting.
    """
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE_STRINGS:
        return True
    if raw in _FALSE_STRINGS:
        return False
    raise ConfigError(
        f"{name} must be a boolean (true/false, yes/no, on/off, 1/0), got {raw!r}."
    )


# ── Paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"

# ── YouTube ────────────────────────────────────────────
CHANNEL_URL = os.environ.get("CHANNEL_URL", "https://www.youtube.com/unrealengine")
MAX_AGE_YEARS = _env_int("MAX_AGE_YEARS", 3, min_value=1)
MIN_DURATION_SECONDS = _env_int("MIN_DURATION_SECONDS", 15 * 60, min_value=0)

# ── yt-dlp request throttling ──────────────────────────
# An unthrottled ingest issues hundreds of requests back-to-back, which trips
# YouTube's rate heuristics and gets the host IP served "Sign in to confirm
# you're not a bot" on EVERY subsequent video. That block is IP-wide and
# outlasts the run, so the only lever available without authenticating is to
# stay under the threshold in the first place.
#
# Defaults are deliberately conservative rather than zero: the cost is a few
# seconds per video against a transcription step measured in minutes, so the
# throughput hit is negligible next to re-running a blocked ingest.

# Seconds to pause before each extraction request (yt-dlp --sleep-requests).
# Applies to metadata/player API calls, which are what the heuristics count.
YT_DLP_SLEEP_REQUESTS = _env_float("YT_DLP_SLEEP_REQUESTS", 1.0, min_value=0.0)

# Random pause before each media download, drawn from this range
# (yt-dlp --sleep-interval / --max-sleep-interval). Randomised because a fixed
# cadence is itself a bot signal. Set both to 0 to disable.
YT_DLP_MIN_SLEEP_INTERVAL = _env_float("YT_DLP_MIN_SLEEP_INTERVAL", 1.0, min_value=0.0)
YT_DLP_MAX_SLEEP_INTERVAL = _env_float("YT_DLP_MAX_SLEEP_INTERVAL", 5.0, min_value=0.0)
if YT_DLP_MAX_SLEEP_INTERVAL < YT_DLP_MIN_SLEEP_INTERVAL:
    raise ConfigError(
        f"YT_DLP_MAX_SLEEP_INTERVAL ({YT_DLP_MAX_SLEEP_INTERVAL}) must be >= "
        f"YT_DLP_MIN_SLEEP_INTERVAL ({YT_DLP_MIN_SLEEP_INTERVAL})."
    )

# ── Whisper ────────────────────────────────────────────
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")

# faster-whisper decodes the whole track into RAM and computes a single log-mel
# spectrogram over all of it, so peak memory grows with audio length — measured
# ~8.7 GB RSS for a 2h20m video against a ~1.7 GB baseline. In an 8 GB container
# that gets the process OOM-killed mid-run: no Python exception is raised, so the
# ingest worker's error handling never fires and every video still queued behind
# it is silently dropped. Audio longer than this is transcribed in slices so the
# peak stays flat regardless of duration. Set to 0 to transcribe in one pass.
TRANSCRIBE_SLICE_SECONDS = _env_int("TRANSCRIBE_SLICE_SECONDS", 20 * 60, min_value=0)

# Seconds of preceding audio each slice re-reads, so Whisper has left context at
# a boundary instead of starting cold mid-sentence. Segments beginning before the
# slice's nominal start are discarded, since the previous slice already covered
# that span — the overlap conditions the decode without duplicating output.
TRANSCRIBE_SLICE_OVERLAP_SECONDS = _env_int(
    "TRANSCRIBE_SLICE_OVERLAP_SECONDS", 5, min_value=0
)
if TRANSCRIBE_SLICE_SECONDS and TRANSCRIBE_SLICE_OVERLAP_SECONDS >= TRANSCRIBE_SLICE_SECONDS:
    raise ConfigError(
        f"TRANSCRIBE_SLICE_OVERLAP_SECONDS ({TRANSCRIBE_SLICE_OVERLAP_SECONDS}) must "
        f"be less than TRANSCRIBE_SLICE_SECONDS ({TRANSCRIBE_SLICE_SECONDS})."
    )

# ── Ollama ─────────────────────────────────────────────
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
EMBEDDING_DIM = _env_int("EMBEDDING_DIM", 1024, min_value=1)

# Asymmetric retrieval: many embedding models (Qwen3, BGE, E5, ...) expect
# queries to be wrapped differently from documents. The template receives
# {instruction} and {query}; reference whichever placeholders the model needs.
# Set the template to "{query}" to disable wrapping entirely.
EMBEDDING_QUERY_INSTRUCTION = os.environ.get(
    "EMBEDDING_QUERY_INSTRUCTION",
    "Given a search query about Unreal Engine, retrieve transcript passages "
    "from technical videos that answer the query.",
)
EMBEDDING_QUERY_TEMPLATE = os.environ.get(
    "EMBEDDING_QUERY_TEMPLATE",
    "Instruct: {instruction}\nQuery: {query}",
)

# ── Qdrant ─────────────────────────────────────────────
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = _env_int("QDRANT_PORT", 6333, min_value=1, max_value=65535)

# PEM CA bundle used to verify Qdrant's TLS certificate, for servers whose cert
# is signed by a private CA rather than a publicly trusted one. Setting it
# implies QDRANT_HTTPS. Checked here so a missing mount fails at startup with a
# clear message instead of as an opaque error on the first ingest.
_qdrant_ca_cert = os.environ.get("QDRANT_CA_CERT", "").strip()
QDRANT_CA_CERT = Path(_qdrant_ca_cert) if _qdrant_ca_cert else None
if QDRANT_CA_CERT is not None and not QDRANT_CA_CERT.is_file():
    raise ConfigError(
        f"QDRANT_CA_CERT must point to an existing PEM file, got {_qdrant_ca_cert!r}."
    )

# Must match the server. Plain HTTP against a TLS-only port does not fail with
# a TLS error: the server answers with a binary TLS alert, which the HTTP
# client reports as the cryptic "illegal request line".
QDRANT_HTTPS = _env_bool("QDRANT_HTTPS", False) or QDRANT_CA_CERT is not None

COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "ue_videos")

# ── Chunking ──────────────────────────────────────────
CHUNK_DURATION_SECONDS = _env_int("CHUNK_DURATION_SECONDS", 120, min_value=1)
CHUNK_OVERLAP_SECONDS = _env_int("CHUNK_OVERLAP_SECONDS", 15, min_value=0)
if CHUNK_OVERLAP_SECONDS >= CHUNK_DURATION_SECONDS:
    raise ConfigError(
        f"CHUNK_OVERLAP_SECONDS ({CHUNK_OVERLAP_SECONDS}) must be less than "
        f"CHUNK_DURATION_SECONDS ({CHUNK_DURATION_SECONDS})."
    )


def yt_dlp_throttle_args(*, downloading: bool = False) -> list[str]:
    """Return yt-dlp rate-limiting flags for the current configuration.

    ``downloading=True`` adds the per-download sleep range, which is only
    meaningful for calls that actually transfer media — a metadata-only scrape
    would otherwise pay the download pause for nothing.

    Kept as a function rather than module-level constants so tests (and a
    long-running server) can monkeypatch the settings without reimporting.
    """
    args: list[str] = []
    if YT_DLP_SLEEP_REQUESTS > 0:
        args += ["--sleep-requests", str(YT_DLP_SLEEP_REQUESTS)]
    if downloading and YT_DLP_MAX_SLEEP_INTERVAL > 0:
        args += [
            "--sleep-interval", str(YT_DLP_MIN_SLEEP_INTERVAL),
            "--max-sleep-interval", str(YT_DLP_MAX_SLEEP_INTERVAL),
        ]
    return args
