Percho Audio v0.3.1 reduces memory use during offline reading. It keeps the Linxi voice, dictation models and protocol 1 from [v0.3.0](https://github.com/Jaxton07/percho-audio/releases/tag/v0.3.0).

* **Read aloud** loads only the Chinese dictionary entries relevant to the current text. On macOS, Linxi also releases large temporary buffers promptly.
* **Measured on an Apple M1 Pro**, peak worker memory fell from 101.79 to 46.07 MB across 301 utterances and from 100.58 to 49.20 MB in a repeated reading test. The two versions produced identical PCM across 372 test requests. Results vary with the platform, text and speed. See the [measurements and limitations](https://github.com/Jaxton07/percho-audio/blob/v0.3.1/docs/linxi-memory.md).
* **Upgrading from v0.3.0** only requires the new runtime. Keep your existing `mili-linxi` and `x-asr-mixed` packs. Linxi still supports native 24 kHz and legacy 16 kHz playback. Dictation-only installations can continue using the standalone worker.
* **Compatibility and rollback**. The full runtime still reads the v0.2.0 Matcha and v0.1.0 packs. Keep model directories separate. To roll back from v0.3.1, restore the v0.3.0 runtime with the same models.
* macOS and Linux support arm64 and x64. Windows supports x64. Binaries are unsigned and not notarized. Verify downloads with `index.json`.

[Usage and update instructions](https://github.com/Jaxton07/percho-audio/blob/v0.3.1/README.md) · [Notices](https://github.com/Jaxton07/percho-audio/blob/v0.3.1/NOTICE.md)
