Offline CPU speech for Percho. Protocol 1, no external service, Python or Node required at runtime.

* **Dictation** now uses `x-asr-mixed` by default. It combines grouped INT4 encoder weights with INT8 projections and windowed RNN-T search. Transcripts can differ from the original. Check names, numbers and technical terms before sending.
* **Read aloud** uses the new `matcha-cpu` pack, with preoptimized graphs, on-demand pronunciation lookup, improved English inflection and numeric rules, and a Mandarin clarity filter. The same bilingual voice is retained.
* **Percho and full runtime users** use `runtime-<platform>` with either or both new models. Both `matcha-calibrated8` and `x-asr-480` from [v0.1.0](https://github.com/Jaxton07/percho-audio/releases/tag/v0.1.0) remain compatible with the full worker. Extract each model into its own directory.
* **Dictation only** can use `xasr-runtime-<platform>` and `x-asr-mixed`. Run `percho-xasr asr PACK` using the same framed protocol.
* macOS and Linux support arm64 and x64. Windows supports x64. Binaries have no developer certificate signature or notarization. Verify downloads with SHA-256 in `index.json`.

[Usage and update instructions](https://github.com/Jaxton07/percho-audio/blob/v0.2.0/README.md) · [Notices](https://github.com/Jaxton07/percho-audio/blob/v0.2.0/NOTICE.md)
