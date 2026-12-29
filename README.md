# Percho Audio

中英文流式听写与本地朗读，供 [Percho](https://github.com/Jaxton07/percho) 和独立应用使用。运行时采用 Rust 和静态链接的 sherpa-onnx 2.0.4，每个进程只加载指定的模型。无需 Python、Node、网络服务、GPU 或 API 密钥。

## 安装

从 [GitHub Releases](https://github.com/Jaxton07/percho-audio/releases) 下载同一版本的 index.json、适合本机的 runtime-*.tar.gz 和所需模型。校验压缩包的 SHA-256 与可信清单中的 digest 后解压。每个包包含一个同名目录。Percho 内置经过审核的清单，按需自动处理这些步骤。

| 资产 | 内容 |
| --- | --- |
| runtime-* | 听写与朗读共用的命令行程序。darwin 代表 macOS，win32 代表 Windows |
| matcha-calibrated8 | Matcha 中英单音色。校正后的 8 位声学模型、混合精度 Vocos、词典与数字规则 |
| x-asr-480 | X-ASR 480 ms 中英文流式标点版，INT8 编码器和联合网络 |

在 macOS Apple Silicon 上从解压目录执行以下示例。Windows 使用 percho-audio.exe。预编译文件未做开发者证书签名或公证。

```sh
A=./runtime-darwin-arm64/percho-audio
"$A" version
printf '你好，欢迎使用语音朗读。\nGood morning.\n' | "$A" render matcha-calibrated8 output
python3 eval/smoke.py "$A" matcha-calibrated8 x-asr-480
```

render 将标准输入逐行写到新建目录下的 0.wav、1.wav 等文件中。smoke.py 用两句合成语音检查双向通信和模型加载，不访问麦克风。

## 本地协议 v1

通过标准输入和输出通信，一次发送一帧，收到响应后再发送下一帧。每帧为 4 字节无符号小端长度和对应字节数的负载。请求上限为 16,384 字节。关闭标准输入结束进程，取消时可直接终止进程。诊断写入标准错误，可能含词典未收录的输入片段。

- `percho-audio tts PACK` 接收 UTF-8 JSON，例如 `{"text":"你好","lang":"zh","speed":0.95}`。语言为 zh 或 en，语速范围为 0.8 到 1.2。建议按句分段，每段最多 120 个字符。返回 16 kHz 单声道小端 Float32 PCM。
- `percho-audio asr PACK` 先发送 UTF-8 文本 `start`，收到空帧后逐次发送 16 kHz 单声道小端 Float32 PCM，推荐每帧 2048 个采样。最后发送 `finish`。每次返回当前整段 UTF-8 转写。一次听写结束后可重新开始。
- `manifest PACK` 和 `verify PACK FILE` 用于导出和核对 Matcha 的研究用权重清单。发行包校验使用 index.json，算法和资产范围见 [release.py](scripts/release.py)。

## 构建与发布

需要近期稳定版 Rust 和 Python 3.12。在干净检出中执行下列命令。构建使用上游发布的静态库，下载后按 [固定摘要](scripts/native-checksums.txt) 校验。各平台构建也可以运行 [Build runtimes](.github/workflows/runtime.yml)。

```sh
python3 scripts/release.py native
export SHERPA_ONNX_ARCHIVE_DIR="$PWD/dist"
cargo test --release --locked
cargo build --release --locked
python3 scripts/release.py runtime
python3 scripts/release.py models "$CALIBRATED" "$XASR"
# 将其他平台的 runtime-*.json 和 runtime-*.tar.gz 一同放入 dist
python3 scripts/release.py index
```

只发布清单列出的 tar.gz 文件和 index.json。模型源文件的 SHA-256 见 [models](models)，来源与许可见 [NOTICE](NOTICE.md)。重建权重时使用 [Matcha 配方](docs/local-tts-candidates.md#复现实验) 的校准步骤，将导出参数改为 `--modes calibrated8`，发布模型不设置随机种子。实验结果可能随导出环境变化。更新模型需复测并更新摘要。

## 研究资料

[听写实验与数据准备](docs/local-speech.md) · [模型选型](docs/local-speech-selection.md) · [Kokoro 量化](docs/local-tts-weight-edit.md) · [Matcha 导出](docs/local-tts-candidates.md) · [301 句评测](docs/local-tts-evaluation.md)

开发实验使用 Node 24 和 Python 3.12。运行 `npm ci`、`npx vitest run` 和 `python3 -m pip install -r eval/requirements.txt`。导出权重时还需 onnxruntime，准备 ASR 语料时需要 PyArrow 与 FFmpeg。Node 版识别器保留在 scripts/speech 中用作历史基准。下文的 XASR_RUNNER 为 scripts/speech/bench.mjs。

## 评测

[语料](eval/corpus.txt)有 301 句，含上次试听的回归句与另外 300 句。[前置句](eval/prefix.txt)用来恢复上次样音的随机状态。同一句随后连续合成 40 遍。固定初始随机种子不能保证不同长度的音频消耗完全相同的随机数。回归样音需要按同样的顺序合成。

1. 准备含原始 `model-steps-3.onnx` 和 `vocos-16khz-univ.onnx` 的目录，以及原生词典版混合包。后者提供所有对照共用的词典和数字规则。
2. 评测阶段用 Python 3.12 环境安装 `eval/requirements.txt`。准备两个离线转写器，分别为 X-ASR 480 ms 和 [SenseVoice Small INT8 2024-07-17](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)。X-ASR 使用外部传入的适配器，以便复现 Percho 实际的静音处理。历史基准使用 `scripts/speech/bench.mjs` 的 `--app` 路径。这个依赖仅用于交叉验证。
3. 在本目录运行下列命令。变量代表本地已有的模型目录与脚本，输出目录需尚不存在。可省略最后一项，仅测原始四组。

```sh
python3 eval/run.py "$ORIGINAL" "$MIXED" "$SENSEVOICE" "$XASR" "$XASR_RUNNER" "$OUTPUT" --calibrated "$CALIBRATED"
python3 -m unittest discover -s eval
```

输出的 `report/index.html` 与 `report/clips` 一起使用。先盲听，再揭晓模型及两套转写。评分可导出为 JSON，页面不会上传记录。中文按字，英文按词，混读按中文字符和英文词计算编辑距离。评测按句配对抽样一万次估计误差率差值的区间。它度量这批句子的变化，无法涵盖新的用户文本、随机种子和人工听感。

声学模型、声码器及前端均要分别对照。开关量化的四组用 fp、am、voc、mix 表示，分别对应全浮点、仅量化声学网络、仅量化声码器、两者同时量化。calibrated8 在 mix 的基础上校正 8 位声学权重。对所有版本使用相同基础音色、语速和词典。

### 通过 Actions 准备发布草稿

网络上传受限时，可以在名为 `staging-v0.1.0` 的临时草稿中放置 index.json 和分块后的本地文件。分块名以清单内的资产名开头，后接 `.part00`、`.part01` 等连续编号。其他运行时由 Build runtimes 产物提供，X-ASR 从上游固定版本重新打包。运行 [Assemble draft](.github/workflows/draft.yml) 时指定版本、已审核的清单 SHA-256 和构建运行 ID。工作流按清单校验所有合并后的文件，并检查上游识别权重的逐文件摘要。不同版本的压缩库可能产生不同的压缩包摘要，以最终草稿中的清单为准。核对后手动发布，并将最终 index.json 固定到客户端。不要在临时草稿中放置个人录音或用户配置。
