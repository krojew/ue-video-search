# Changelog

Notable changes to this project.

## 2.2.0

### Added

- Throttle yt-dlp requests by default: 1s between extraction requests, 1–5s
  randomised before each download. Tunable via `YT_DLP_SLEEP_REQUESTS`,
  `YT_DLP_MIN_SLEEP_INTERVAL`, `YT_DLP_MAX_SLEEP_INTERVAL`; set to `0` to
  disable. Unthrottled runs trip YouTube's rate heuristics and get the host IP
  blocked with `Sign in to confirm you're not a bot`.
- Install Deno 2.9.9 in the Docker image. yt-dlp needs a JavaScript runtime for
  YouTube's player challenges and auto-detects it on `PATH`.
