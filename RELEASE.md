Offline CPU speech for Percho. Protocol 1, with no cloud service, GPU, Python or Node required at runtime.

* **Read aloud** now uses Linxi from Mili-TTS v0.3.1. The new `mili-linxi` pack shares one voice across Mandarin, English and mixed-language text. Install it together with the new full runtime.
* **Native 24 kHz** is available in WAV renders and in Linxi requests with `"sampleRate":24000`. Existing clients keep receiving 16 kHz PCM at the correct speed. Native playback requires client support. Check unusual names, numbers and abbreviations.
* **Dictation** keeps the exact `x-asr-mixed` archive from v0.2.0. The standalone `xasr-runtime-*` remains available.
* **Compatibility and rollback**. The new full runtime also reads the [v0.2.0 Matcha pack](https://github.com/Jaxton07/percho-audio/releases/tag/v0.2.0) and both [v0.1.0 packs](https://github.com/Jaxton07/percho-audio/releases/tag/v0.1.0). Keep models in separate directories. To roll back, restore the previous matching runtime and model.
* macOS and Linux support arm64 and x64. Windows supports x64. Binaries are unsigned and not notarized. Verify downloads with `index.json`.

[Usage and update instructions](https://github.com/Jaxton07/percho-audio/blob/v0.3.0/README.md) · [Notices](https://github.com/Jaxton07/percho-audio/blob/v0.3.0/NOTICE.md)
