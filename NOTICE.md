# Third-party acknowledgements

The MIT license covers original Percho Audio code. Model weights and third-party software retain their own terms.

* [X-ASR](https://github.com/Gilgamesh-J/X-ASR) by Gilgamesh-J and contributors, Apache License 2.0. The four inference files are unchanged from the [sherpa-onnx punctuated 480 ms INT8 export](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2).
* [Matcha zh-en and Vocos 16 kHz](https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010) by dengcunqin, Apache License 2.0. [Packaged by sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/matcha-icefall-zh-en.html), including the pronunciation dictionary, tokens and Chinese FSTs. Percho Audio modified model-steps-3.onnx and vocos-16khz-univ.onnx by folding constants, applying mixed precision quantization and correcting weight errors using calibration samples. This derivative has no upstream endorsement.
* [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/tree/v2.0.4), copyright the sherpa-onnx authors and contributors. Apache License 2.0. The runtime statically links the official CPU distribution. ONNX Runtime is copyright Microsoft Corporation, licensed under MIT. See accompanying licenses and notices.
