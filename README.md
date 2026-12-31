# Percho Audio

中英文流式听写与本地朗读，供 [Percho](https://github.com/Jaxton07/percho) 和独立应用使用。v0.3.1 降低了朗读时的内存占用，继续使用 Mili-TTS 林溪，支持同音色中英混读和原生 24 kHz 输出。听写沿用 v0.2.0 的混合精度 X-ASR。无需 Python、Node、网络服务、GPU 或 API 密钥。

## 安装

从 [GitHub Releases](https://github.com/Jaxton07/percho-audio/releases) 下载同一版本的 index.json、适合本机的 runtime-*.tar.gz 和所需模型。校验压缩包的 SHA-256 与可信清单中的 digest 后解压。每个包包含一个同名目录。支持语音组件独立更新的 Percho 可通过设置里的更新入口获取新版。模型名由清单中的 models.asr 和 models.tts 选择。已装旧包的用户仍可使用原来的版本。

| 资产 | 内容 |
| --- | --- |
| runtime-* | 听写与朗读共用的命令行程序。darwin 代表 macOS，win32 代表 Windows |
| xasr-runtime-* | 仅听写的 percho-xasr 程序，与 x-asr-mixed 一起使用 |
| mili-linxi | Mili-TTS v0.3.1，含双语 Q8 主干、林溪音色适配器和中文多音字模型 |
| x-asr-mixed | X-ASR 480 ms 中英文流式带标点，分组 INT4、INT8 和窗口搜索 |

已安装 v0.3.0 的用户可直接沿用林溪和听写模型，只需升级运行时。林溪需要 v0.3.0 或更新的运行时。完整程序兼容 [v0.2.0](https://github.com/Jaxton07/percho-audio/releases/tag/v0.2.0) 的 matcha-cpu 和 [v0.1.0](https://github.com/Jaxton07/percho-audio/releases/tag/v0.1.0) 的 matcha-calibrated8 和 x-asr-480 两个模型目录。模型包请各自解压到空目录，勿混用文件。回到旧版时请同时切换程序和两个旧模型。

在 macOS Apple Silicon 上从解压目录执行以下示例。Windows 使用 percho-audio.exe。预编译文件未做开发者证书签名或公证。

```sh
A=./runtime-darwin-arm64/percho-audio
"$A" version
printf '你好，欢迎使用语音朗读。\nGood morning.\n' | "$A" render mili-linxi output
python3 eval/smoke.py "$A" mili-linxi x-asr-mixed
```

render 将标准输入逐行写到新建目录下的 0.wav、1.wav 等文件中。林溪输出 24 kHz，旧 Matcha 输出 16 kHz。smoke.py 用两句合成语音检查双向通信和模型加载，不访问麦克风。

## 本地协议 v1

通过标准输入和输出通信，一次发送一帧，收到响应后再发送下一帧。每帧为 4 字节无符号小端长度和对应字节数的负载。请求上限为 16,384 字节。关闭标准输入结束进程，取消时可直接终止进程。诊断写入标准错误，可能含词典未收录的输入片段。

- `percho-audio tts PACK` 接收 UTF-8 JSON，例如 `{"text":"你好，Good morning!","lang":"zh","speed":1.0,"sampleRate":24000}`。语言为 zh 或 en，语速范围为 0.8 到 1.2。建议按句分段，每段最多 120 个字符。返回单声道小端 Float32 PCM。林溪会自动识别中英文，`speed: 1.0` 使用每种语言校准的原速。仅在已加载 mili-linxi 且播放器支持原生采样率时传 `"sampleRate":24000`。缺省或传 16000 时返回抗混叠降采样的 16 kHz 音频。旧 Matcha 固定返回 16 kHz，仅旧包使用 `clarity` 滤波。
- `percho-audio asr PACK` 先发送 UTF-8 文本 `start`，收到空帧后逐次发送 16 kHz 单声道小端 Float32 PCM，推荐每帧 2048 个采样。最后发送 `finish`。每次返回当前整段 UTF-8 转写。一次听写结束后可重新开始。精简版使用 `percho-xasr asr PACK` 和同一协议。对原生模型设置 `PERCHO_XASR_SEARCH=0` 可关闭窗口搜索。
- `manifest PACK` 和 `verify PACK FILE` 用于导出和核对 Mili 或 Matcha 的研究用权重清单。发行包校验使用 index.json，算法和资产范围见 [release.py](scripts/release.py)。

## 构建与发布

需要近期稳定版 Rust 和 Python 3.12。在干净检出中执行下列命令。构建使用上游发布的静态库，下载后按 [固定摘要](scripts/native-checksums.txt) 校验。提交前参见[贡献指南](CONTRIBUTING.md)。需要五个平台的试构建时，在 main 手动运行 [Release](.github/workflows/release.yml)。

```sh
python3 scripts/release.py native
export SHERPA_ONNX_ARCHIVE_DIR="$PWD/dist"
cargo test --release --locked
cargo build --release --locked
cargo build --release --locked --no-default-features --features xasr --bin percho-xasr
python3 scripts/release.py runtime
gh release download v0.2.0 -p index.json -p x-asr-mixed.tar.gz -D dist/original
python3 scripts/release_models.py
# 将其他平台的 runtime-* 和 xasr-runtime-* 的 JSON 与压缩包 一同放入 dist
python3 scripts/release.py index
python3 scripts/smoke_release.py
```

只发布清单列出的 tar.gz 文件和 index.json。模型源文件的 SHA-256 见 [models](models)，来源与许可见 [NOTICE](NOTICE.md)。林溪权重从 Hugging Face 固定提交下载并逐个校验，听写压缩包按 v0.2.0 清单校验并原样复用。更新模型需复测并更新摘要。

## 研究资料

[林溪内存与逐样本对照](docs/linxi-memory.md) · [听写实验与数据准备](docs/local-speech.md) · [模型选型](docs/local-speech-selection.md) · [Kokoro 量化](docs/local-tts-weight-edit.md) · [Matcha 导出](docs/local-tts-candidates.md) · [301 句评测](docs/local-tts-evaluation.md)

开发实验使用 Node 24 和 Python 3.12。运行 `npm ci`、`npx vitest run` 和 `python3 -m pip install -r eval/requirements.txt`。导出权重时还需 onnxruntime，准备 ASR 语料时需要 PyArrow 与 FFmpeg。Node 版识别器保留在 scripts/speech 中用作历史基准。下文的 XASR_RUNNER 为 scripts/speech/bench.mjs。

## Matcha 历史评测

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

### 发布语音包

先通过 PR 合入 main，等待 CI 通过，再从同一提交准备草稿和推送版本标签。工作流从摘要固定的 v0.1.0 原始包导出两个模型，在五个平台分别验证两种程序并回听中英文样例。核对草稿和全部文件后自动发布，最后检查客户端更新地址。手动运行仅构建和验证。具体命令及失败恢复见[发版流程](docs/release.md)。
