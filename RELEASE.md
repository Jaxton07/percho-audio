Offline CPU speech worker for Percho, protocol 1. Each feature uses one shared platform runtime and its own model. No Python or Node installation is required for playback or dictation.

* **Read aloud** — Matcha zh-en (calibrated 8-bit acoustic weights, mixed precision Vocos, one bilingual voice, 16 kHz).
* **Dictation** — X-ASR 480 ms streaming INT8 with punctuation.
* Choose the runtime matching the app architecture. Use index.json to check SHA-256 before extraction. Binaries do not have developer certificate signatures or notarization.

See the [usage guide](https://github.com/Jaxton07/percho-audio/blob/v0.1.0/README.md) and [third-party notices](https://github.com/Jaxton07/percho-audio/blob/v0.1.0/NOTICE.md). The models can mispronounce or omit text. Check dictation before sending.
