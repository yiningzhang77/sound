# Changelog

## [0.2.0-dev.1] — 2026-11-28

### Added
- Real-model bridge with selectable Pronunciada / OpenPronounce backends, raw JSON, per-word expandable phoneme/stress evidence and audio playback.
- Quality, transcript, alignment, and parent-boundary checks. Free-speech scores withheld.
- Explicit inference failure status; no ASR-derived scores.
- GitHub Actions CPU smoke test using synthetic speech, separate environments for each backend.

### Verification
- Local: 12 unit tests passed; synthetic F0 regression passed.
- Local actual inference blocked: package unavailable and PyPI DNS resolution failed. No model scores claimed.
- Model inference and human-speech validation remain release blockers; main remains v0.1.0.

## [Unreleased]

- Validate Pronunciada and OpenPronounce inference on permitted public fixtures.
- Verify word/phone boundaries and add same-text reference prosody.
- Add calibrated pronunciation scoring only after model validation.

## [0.1.0] — 2026-11-28

First experimental V1 inspector (not a production pronunciation assessor).

### Added
- FFmpeg decoding, per-channel acoustic analysis, Praat F0 extraction, QC and CSV exports.
- Offline PocketSphinx word and independent phone hypotheses, dictionary comparison and interactive clip playback.
- HTML inspector and JSON export; optional adapters for modern scoring and alignment tools.
- Synthetic F0 and adapter regression tests.

### Known limitations
- Legacy recognizer failed to transcribe a controlled sentence fully; hypotheses are not pronunciation scores.
- Modern models and exact alignment have not been validated in this environment.
- No scores or measured reference curve without sufficient evidence.
- Private test audio and results excluded.

Future changes: bump VERSION, add dated entries here, document model/dependency changes and test results, and use a reviewable commit or PR.
