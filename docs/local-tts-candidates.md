# Percho 中英朗读模型的压缩实验

> 本文记录拆分前的选型和实验。原项目中的安装路径为当时的测试目录。当前运行时和模型见[使用说明](../README.md)。

**优先试听 Matcha 的混合量化版本。** 保留原生发音流程的语音包约 38.79 MB，适合先判断音色。用按需查词进一步降到 36.52 MB，朗读进程的内存占用更低，但还缺少数字和日期等文本处理。Percho 目前仍使用原有 Kokoro，以下均为独立实验。

后续的[301 句评测与 Rust 原型](local-tts-evaluation.md)覆盖了两套识别器和新版 8 位权重校正。

## 本机结果

Apple M1 Pro、16 GB、Node 24、sherpa-onnx-node 2.0.4，CPU 两线程，语速 0.95。每款单独启动 3 个不固定噪声种子的 Node 进程，每次合成相同的 6 句中文和 6 句英文，取中位数。峰值是整个朗读进程的 maxRSS，包含运行库，不包括 Electron、听写或其他进程。首句时间为初始化加合成“早上好，今天想先做点什么？”，不含启动 Node 和播放。合成总耗时不含初始化、保存 WAV 和播放。MB 用十进制，MiB 用二进制。

| 版本 | 安装 MB | 峰值 MiB | 首句秒数 | 12 句合成秒数 | 输出音频秒数 |
|---|---:|---:|---:|---:|---:|
| [Kokoro INT8 双音色](local-tts-weight-edit.md) | 123.61 | 486 | 2.851 | 25.532 | 35.27 |
| Matcha 原图与 Vocos FP32 | 137.19 | 396 | 1.201 | 1.395 | 36.05 |
| Matcha 8/4 位，原生查词 | 38.79 | 261 | 1.509 | 1.750 | 36.15 |
| Matcha 8/4 位，按需查词 | 36.52 | 179 | 1.152 | 1.872 | 36.89 |

Matcha 用同一声音读中英文，输出 16 kHz，Kokoro 输出 24 kHz。Matcha 在这台机器上合成更快，量化本身却增加了耗时。只比较同一原生查词流程的 Matcha，压缩后体积减少约 72%，峰值减少约 34%，合成时间增加约 25%。换成按需查词后，峰值相对双音色 Kokoro 减少约 63%。对照只覆盖短句，需另测长文、不同处理器和真实音频设备。

## 哪些改动起作用

1. **预计算固定值。** [三步单音色 Matcha](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/matcha-icefall-zh-en.html) 每一步都有 6 个与时间步关联的投影。用 16 条独立中英文校准文本确认 18 个输出恒定后，固化这些向量，移除用不到的子图。保留浮点时少 11.16 MB，控制随机源后 20 句 WAV 全部逐字节相同。这个改动只适用于指定的三步图和单条合成。
2. **低比特权重与校正。** [导出脚本](../scripts/speech/compact_matcha.py)按每 32 个值分组，把部分一维卷积改成滑动窗口矩阵乘法，声学图中 102 组独立矩阵跨步骤复用。声码器有 17 组矩阵。4 位校正版用独立文本运行原版模型，收集各层输入的均值和协方差，搜索截断范围，解析修正缩放值，参考 [GPTQ](https://arxiv.org/abs/2210.17323) 传播舍入误差，再校正均值偏移。无需录音、反向传播或重新训练。8 位权重按组对称舍入。嵌入表、转置卷积、部分较小卷积及激活等仍保留浮点。
3. **保护声学模型。** 对可转换层同时使用 4 位会造成明显错读。只保留编码器或解码器为 8 位，第一组中文仍分别有 8 和 9 处差异。两者都保留 8 位，声码器用校正后的 4 位，声学图 21.49 MB，Vocos 9.72 MB。固定这份声学图，仅对比 Vocos，相对浮点声码器的平均频谱偏差从直接 4 位的 0.935 dB 降至校正后的 0.431 dB。
4. **降低发音开销。** 在本机版本中直接用下载包的词典会跳过英语单词。实验拼入已安装 Kokoro 的英文发音词典，另按词根补上 minutes 和 results。所有原生查词对照都用这份相同词典。另用[索引工具](../scripts/speech/index_matcha.py)保留 246,440 条发音，按 UTF-8 键排序，将音素编号写成变长整数。[按需查词](../scripts/speech/matcha-tokens.mjs)直接二分查找字节缓冲区，通过 tokens 传给合成器。242,501 条纯小写英语或汉字词条的查询结果与文本词典一致。这条路径会改变断句，暂只接受已规范化文本，生词会报错，尚未处理日期、电话、数字和复杂标点。

## 校正前后对照

将合成器随机种子固定为 123。第一组 20 句中，9 句中文和 9 句英文用本机 X-ASR 480 ms 回听，另 2 句混读独立核对。选择 8/4 位后，用另外 8 句中文和 8 句英文复测。下表是识别器转写与参考文本的编辑距离，包含听写自身错误，插入可造成错误数大于词数。词典中已经补了两个缺词，无法用这些结果推算任意文本的词典覆盖率。

| 实验 | 第一组中文 / 128 字 | 第一组英文 / 82 词 | 复测中文 / 117 字 | 复测英文 / 68 词 |
|---|---:|---:|---:|---:|
| 浮点原图 | 1 | 1 | 2 | 4 |
| 可转换层直接 4 位，31.26 MB | 120 | 94 | — | — |
| 同样 4 位，校正后 | 23 | 3 | — | — |
| 声学 8 位，声码器直接 4 位 | 2 | 0 | 1 | 4 |
| 声学 8 位，声码器校正 4 位 | 2 | 1 | 3 | 4 |
| 同样 8/4 位，按需查词 | 4 | 0 | 1 | 4 |

浮点、两种查词的 8/4 位校正版都能回读两句中英混读样例。校正带来的频谱改善没有稳定转化成更低的回听错误率。自然度仍需盲听，尤其留意齿音、停顿和中文声调。受控的第一组 20 句相对浮点原图，直接 4 位、校正 4 位和校正 8/4 位的[平均频谱偏差](../scripts/speech/compare_kokoro.py)依次为 8.126、2.515、1.508 dB，平均时长绝对偏差为 91.68、43.05、13.48 ms。频谱使用 16 kHz PCM16、40 ms 窗、10 ms 帧移、64 维对数梅尔谱，动态时间规整窗口为 400 ms。盲听页仅在播放时降低同组较响片段的音量，原 WAV 未做后处理。

## 其他候选

以下为上游资料筛选。除了本文实测的 Matcha 和此前试听过的 MeloTTS 浮点包，其余只核对了公开资料。只统计合成模型和声码器，不含发音前端、额外音色库和运行库。

### 同一个声音读中英文

| 候选 | 合成模型 | 取舍 |
|---|---:|---|
| [MeloTTS 中文版](https://huggingface.co/myshell-ai/MeloTTS-Chinese) · MIT | [INT8 53.52 MB，原图 170.43 MB](https://huggingface.co/csukuangfj/vits-melo-tts-zh_en/tree/main) | [sherpa-onnx 的 VITS 接口](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html)支持单音色、44.1 kHz，英文只能读词典收录的词。先查技术缩写是否漏读。 |
| [Suxin-Light](https://huggingface.co/TEQUILA123/suxin-light) · [MIT，另列 GPL-3.0 依赖](https://huggingface.co/TEQUILA123/suxin-light/raw/main/LICENSE) | [混合 INT8 67.26 MB，原图 87.71 MB](https://huggingface.co/TEQUILA123/suxin-light/tree/main) | 28.65M 参数的 VITS 蒸馏模型，内置 SuxinVoc，22.05 kHz。作者保留解码器和时长控制的浮点精度，全图量化会破坏波形重建和调速。需适配 pypinyin 与 eSpeak NG 混合前端。 |
| [PrimeTTS v1](https://huggingface.co/Luigi/PrimeTTS) · Apache-2.0 | [16 kHz 三个 ONNX 共 20.16 MB](https://huggingface.co/Luigi/PrimeTTS/tree/main/v1b_16k) | 台湾国语女声，约 3.56M 参数的 FastSpeech 声学模型加 1.43M 参数的 Snake-HiFiGAN。[中文 g2pW 的 INT8 文件](https://huggingface.co/Luigi/PrimeTTS/tree/main/g2pw_int8)另占 159.71 MB。 |
| [Matcha zh-en](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/matcha-icefall-zh-en.html) · [Apache-2.0](https://modelscope.cn/models/dengcunqin/matcha_tts_zh_en_20251010) | [三步声学图 75.72 MB，Vocos 53.88 MB](https://modelscope.cn/api/v1/models/dengcunqin/matcha_tts_zh_en_20251010/repo/files?Revision=master&Recursive=true) | 单音色，16 kHz，有 Node 示例。两个图合计 129.60 MB。改用两步图仅减少约 0.22 MB，适合分别测试声学模型和声码器的量化损失。 |

**MeloTTS 的安装预算**。按[转换库清单](https://huggingface.co/api/models/csukuangfj/vits-melo-tts-zh_en/tree/main?recursive=true)去掉 `model.onnx` 和 `.gitattributes`，其余文件共 74.33 MB，比双音色 Kokoro 小约 40%。[此前的试听](local-speech-selection.md#哪些情况值得换)无法说明这个 INT8 版本的表现。现有合成器按 Kokoro 音色编号判断语言，切换到单音色时需另传语言信息。

**PrimeTTS 的关键实验**。先固定合成模型，对比[原版前端](https://huggingface.co/Luigi/PrimeTTS/blob/main/scripts/frontend_bopomofo.py)和[词典转注音](https://github.com/mozillazg/python-pinyin/blob/master/pypinyin/style/bopomofo.py)。保持音素编号、声调和英文重音一致，用“银行行长把 API 升到 v3.05”这类句子检查多音字和混读。读音合格后再量化声学模型，保留声码器作对照。

### 允许按语种换声

[tiny-voca-chinese](https://huggingface.co/AllenReder/tiny-voca-chinese) 的普通话固定女声约 4.55M 参数，FP32 约 18.24 MB，需移植 PyTorch 或 MLX 推理流程。[KittenTTS 2 Pico](https://huggingface.co/KittenML/kitten-tts-2-pico) 的英文模型约 7.2M 参数，[INT4 图 3.97 MB](https://huggingface.co/KittenML/kitten-tts-2-pico/tree/main)，英语音色包另占 2.09 MB，还有[发音词典和模型](https://huggingface.co/KittenML/kitten-tts-2-pico/tree/main/g2p)。两者均标 Apache-2.0，输出 24 kHz。约 22.21 MB 只含两个合成模型，需分段切换声音。

[Kitten 的量化说明](https://github.com/KittenML/KittenTTS/blob/main/docs/kitten-tts-2-tiny.md)值得参考。作者用量化感知蒸馏，每 128 个权重共享一个缩放值，约 1% 的敏感权重保留 INT8，计算仍用 FP32。体积收益不能直接换算成 CPU 加速，也不能推断对其他模型做训练后量化能达到同样音质。

## 复现实验

在仓库根目录使用当前分支的 Node 依赖、已安装的 Kokoro 和 X-ASR 语音包。新建目录，下载 [sherpa-onnx 的双语模型和声码器](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/matcha-icefall-zh-en.html)。以下命令针对本次实验的模型版本，导出脚本验证两个图的 SHA-256，输出目录需要是新路径。

```sh
mkdir -p .local
D=$(mktemp -d .local/matcha-XXXXXX)
S=scripts/speech
K=packages/desktop/.local/reading/kokoro-zh-en-6ea79a9e73
ASR=packages/desktop/.local/dictation/x-asr-480-fa5f63d618
python3 -m venv "$D/venv"
PY="$D/venv/bin/python"
"$PY" -m pip install onnx==1.19.1 onnxruntime==1.23.2 numpy==2.2.6
export VECLIB_MAXIMUM_THREADS=1
URL=https://github.com/k2-fsa/sherpa-onnx/releases/download
curl -fL "$URL/tts-models/matcha-icefall-zh-en.tar.bz2" -o "$D/matcha.tar.bz2"
tar -xjf "$D/matcha.tar.bz2" -C "$D"
M="$D/matcha-icefall-zh-en"
curl -fL "$URL/vocoder-models/vocos-16khz-univ.onnx" -o "$M/vocos-16khz-univ.onnx"
cat "$K/lexicon-us-en.txt" >> "$M/lexicon.txt"
printf '\nminutes m ˈ ɪ n ə t s\nresults ɹ ə z ˈ ʌ l t s\n' >> "$M/lexicon.txt"
B="$S/matcha-bench.mjs"
node "$B" "$M" "$D/cal" calibrate 2> "$D/cal.log"
"$PY" "$S/compact_matcha.py" "$M" "$D/test" "$D/cal.log" --seed 123 --modes ref fold raw fit acoustic
"$PY" "$S/index_matcha.py" "$D/test/acoustic" "$D/test/lean"
for mode in ref fold raw fit acoustic lean; do
  out="$D/out/$mode"
  node "$B" "$D/test/$mode" "$out"
  node "$S/bench.mjs" "$out/score.json" "$ASR" --app > "$out/transcripts.jsonl"
done
"$PY" "$S/compare_kokoro.py" --matcha "$D/out/ref" "$D/out/fold" "$D/out/raw" "$D/out/fit" "$D/out/acoustic"
```

[测试脚本](../scripts/speech/matcha-bench.mjs)最后一个参数可用 `holdout` 生成独立复测集，或用 `paired` 生成与 Kokoro 相同的 12 句。性能测试时去掉 `--seed 123` 另行导出。对比声码器时，分别将 `ref` 和 `raw` 目录下的 `vocos-16khz-univ.onnx` 与 `acoustic` 目录下的其他文件组成新包。整个实验无需改动桌面端的语音包或设置。
