# Changelog

Notable changes to this project.

## 2.2.1

### Fixed

- Pin `av<19`. PyAV 19 dropped the `metadata_errors` keyword from `av.open()`,
  which faster-whisper still passes, so every video failed with
  `open() got an unexpected keyword argument 'metadata_errors'`.
- Stop the web ingest log from printing each message twice. Status snapshots
  are complete and `message` is sticky, so a counter-only update re-sent the
  previous line; the snapshot now carries a `message_seq` the UI dedupes on.
- Report how many videos will actually be processed. With `--incremental` the
  candidate pool is the whole cached list diffed against Qdrant, so
  "Found 0 new video(s)" is routinely followed by real work.

## 2.2.0

### Added

- Throttle yt-dlp requests by default: 1s between extraction requests, 1–5s
  randomised before each download. Tunable via `YT_DLP_SLEEP_REQUESTS`,
  `YT_DLP_MIN_SLEEP_INTERVAL`, `YT_DLP_MAX_SLEEP_INTERVAL`; set to `0` to
  disable. Unthrottled runs trip YouTube's rate heuristics and get the host IP
  blocked with `Sign in to confirm you're not a bot`.
- Install Deno 2.9.9 in the Docker image. yt-dlp needs a JavaScript runtime for
  YouTube's player challenges and auto-detects it on `PATH`.
