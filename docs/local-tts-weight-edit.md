# 固定音色后，能把本地朗读模型压缩多少？

> 本文记录拆分前的选型和实验。原项目中的安装路径为当时的测试目录。当前运行时和模型见[使用说明](../README.md)。

**保留普通话 19 号与英语 Maple 两个声音，能让当前 Kokoro 安装目录从 176.36 MB 降到 123.61 MB。** 用固定随机源做配对测试，中英文各 6 句共 12 句的浮点波形逐字节相同。单音色再省 0.52 MB。推理仍要执行相同的合成网络，实测没有明显加速。

以下是独立实验。没有覆盖 Percho 的安装包或修改用户设置。原应用的文件校验会拒绝这些副本。若将来接入，需要另建清单并映射新旧音色编号。这里的 MB 按十进制计，MiB 按二进制计。

## 实验一　保留音色，减少占用

[sherpa-onnx 的 Kokoro 实现](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-tts-kokoro-model.cc)按音色编号和输入序列长度选择 256 维向量。本机的 v1.1-zh 语音包有 103 个声音，每个声音有 510 行，每行 256 个 float32，共 522,240 字节。保留一个声音时也要保留它的全部长度行。导出时裁剪 `voices.bin`，同步重建模型的说话人数、名称、双向编号表。所有合成网络权重保持原样。

Apple M1 Pro、16 GB、Node 24、sherpa-onnx-node 2.0.4、CPU 两线程、0.95 倍速。各方案单独启动一个 Node 进程，各跑一次。耗时为 12 句合成时间之和，不含初始化和保存 WAV。每一组都用相同声音和输入顺序作对照。为控制声源噪声，对两处随机算子统一设种子。导出工具也对上游图的节点排序，以通过 ONNX 检查器。

| 版本 | 安装 MB | 峰值 RSS MiB | 合成秒数 | 与对应原版逐采样相同 |
|---|---:|---:|---:|---:|
| 103 音色，两种语言都用 19 | 176.36 | 561 | 28.69 | 参照 |
| 仅 19 | 123.08 | 514 | 27.84 | 12/12 |
| 仅 19，音色投影层直接做 4-bit | 120.66 | 512 | 28.19 | 0/12 |
| 仅 19，相同 4-bit 层再校正 | 120.66 | 507 | 28.52 | 0/12 |
| 103 音色，中文 19、英文 0 | 176.36 | 591 | 27.18 | 参照 |
| 仅中文 19、英文 0 | 123.61 | 514 | 27.61 | 12/12 |

这里的参照是 Percho 已安装的混合精度 INT8 包，尚未对照浮点完整版。RSS 包含运行库和原生缓存。两组完整包的峰值也有差异，不能拿单次峰值差推算固定节省量。现有模型下载包约 147 MB，裁剪后的数字衡量本地文件总大小，若先下载完整包再裁剪，不会少下载。

## 实验二　固定声音，直接修正 4-bit 权重

选 19 号声音，把输入为音色向量的 73 个线性层共 6,359,552 个权重改成分块 4-bit。保留原来的激活量化，使用 [ONNX Runtime 的 MatMulNBits](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)。其余网络保持原精度。压缩范围只覆盖模型的一部分，额外节省约 2.42 MB。

**修正方法**　每 32 个权重共享一个缩放系数，每个输出通道有四组。先固定 4-bit 整数码，然后仅使用该音色表，按输入长度每五条留一条，其余用来计算均值与协方差。对每个输出通道解一个 4×4 的正则化最小二乘问题，修正四个缩放系数，幅度限于原值的 40%。最后把平均残差直接加到偏置上。没有使用录音、文本标签、反向传播或迭代训练。这是需要校准数据的解析修正，校准数据来自已有音色向量。

[投影层探针](../scripts/speech/probe_kokoro.py)用独立 ONNX Runtime 会话核查 73 个输出，计入偏置，测试时剔除校准集出现过的重复行。相对误差是拼接输出后，残差的二范数除以参考输出的二范数。表中后两行是把相同的修正量用于其他声音的负对照。

| 输入声音 | 去重验证行 | 直接 4-bit | 针对 19 号做修正 |
|---|---:|---:|---:|
| 19 号普通话女声 | 80 | 2.220% | 0.110% |
| 0 号英语女声 | 101 | 2.263% | 3.550% |
| 58 号普通话男声 | 97 | 2.309% | 3.572% |

导出脚本另报一个计算值，分母采用不含原偏置的投影值，19 号约 2.46% → 0.12%。两组指标口径不同。

**听感与可懂度**　用 19 号各合成 6 句中文和 6 句英文，未用这些句子选参数。12 句的平均绝对时长偏差从 17.53 ms 降至 5.43 ms。64 维对数梅尔频谱经最多 200 ms 的动态时间规整对齐后，平均绝对差从 1.417 dB 降到 1.158 dB，11 句更接近参照。频谱接近不能证明听感更自然，12 条中没有一条与参照完全相同。

把 WAV 转为 16 kHz 单声道，交给[本机听写基准](../scripts/speech/bench.mjs)的 `--app` 路径转写。参照、直接量化和校正三个版本的中文错误数分别是 3、5、5（68 字），英语均为 2（46 词）。中文额外的差异集中在“文字”被识别成“蚊子”。这项检查混入了识别器自己的错误，不能视作人工听写分数。保留英文原声 Maple 后，6 句英文回听为 0 个错误。正式评估应使用更多句子、多个随机种子和盲听。

另有两个只做过 4 句通路测试的双声音变体。`q4` 把文本编码器重复引用的六个浮点矩阵改为分块 4-bit，约 105.03 MB。`reuse8` 将这六个浮点矩阵改为复用图中已有的 8-bit 副本，约 101.58 MB。二者都改变了时长，尚未验证音质或速度收益。

## Qwen3-TTS 0.6B 固定声音的收益

检查了 [MLX 4-bit CustomVoice](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit/tree/main) 的主文件和[语音分词器文件](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit/tree/main/speech_tokenizer)的 safetensors 头。仅请求各文件前 512 KiB，按各张量的 data_offsets 差值统计。没有在本机运行或量化 Qwen3-TTS。

| 项目 | 文件或张量大小 | 解释 |
|---|---:|---|
| 主权重 | 1,006.77 MB | 含下两行，标注 4-bit 的版本依然混合了多种精度 |
| 文本嵌入表 | 622.33 MB | BF16，151,936 × 2,048 |
| 音频码嵌入表 | 6.29 MB | BF16，3,072 × 1,024，只有少量行对应音色 |
| 语音分词器 | 682.29 MB | 编码器 224.94 MB，解码器 457.29 MB |

[模型配置](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/blob/main/config.json)列出九个音色 ID。[官方模型代码](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/core/models/modeling_qwen3_tts.py)从音频码嵌入表查一行作为说话人条件。去掉八个 ID 理论上只涉及 8 × 1,024 × 2 = 16,384 字节，改配置本身不会缩小张量。裁剪共享表还要正确重映射其他标记。

[预设音色合成路径](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py)用解码器把预测音频码还原为声音。若只做预设音色朗读，优先验证能否让加载器跳过音频编码器，再试文本嵌入表按需读取或低比特存储。以每 64 个值带 4 字节缩放与偏置来估算，文本表的 4-bit 存储约 175 MB。两个改动都成功时，主文件与分词器合计可从约 1.69 GB 降至约 1.02 GB。这只是字节预算，不含额外运行时内存，也没有验证读音与首段延迟。

## 从 Qwen 权重编辑到本地 TTS

最吻合的是 [MIT CSAIL 的权重空间编程实验 8](https://rikiyat.github.io/blog/weight-space-programming/)。[OpenAI 的 GPT-6 Astra](https://github.com/RikiyaT/lm_understand-logs) 直接改写 Qwen3.5-0.8B 第 15、19 层的 131,072 个权重。它没用梯度训练，但用练习题做了 50 次批量前向推理，定位循环并验证修改。

同样开启思考、固定采样设置时，MATH-500 准确率从 7.9% 升至 48.1%，触及输出上限的比例从 93% 降至 33%。原报告未对比更大的 Qwen，无法确认数学能力相当。[独立复现](https://arxiv.org/abs/2612.05890)中，原模型只换用非思考推理配置就达到 43.4%。

[PAWP-TTS 第 5.2 节](https://arxiv.org/html/2611.29455v2#S5.SS2)中，改 96 个权重能定向延长词间停顿，但音素错误率未优于随机修改。仅校准一个全局时长偏置，尼泊尔语测试集的音素错误率就从 4.74% 降至 4.51%。本地可先复现停顿异常，以分句和语速调整为对照，用未参与校准的句子盲听，检查改权重能否改善自然度、减少漏读。

## 复现

在仓库根目录运行，使用已有的开发版语音包和项目锁定的 Node 依赖。脚本只识别上述版本的模型和音色库哈希，拒绝覆盖已有导出目录。测试时保留随机种子以便比较，日常试听导出时去掉 `--seed 123`。新编号从 0 开始，英文归一化要按原始语言选择，不能直接把重排后的编号交给原版界面。

```sh
mkdir -p .local
D=$(mktemp -d .local/speech-experiment-XXXXXX)
P=packages/desktop/.local/reading/kokoro-zh-en-6ea79a9e73
python3 -m venv "$D/venv"
PY="$D/venv/bin/python"
"$PY" -m pip install onnx==1.19.1 onnxruntime==1.23.2 numpy==2.2.6
export VECLIB_MAXIMUM_THREADS=1
EXPORT=scripts/speech/compact_kokoro.py
"$PY" "$EXPORT" "$P" "$D/all" --seed 123
"$PY" "$EXPORT" "$P" "$D/one" --seed 123 --ids 19
"$PY" "$EXPORT" "$P" "$D/pair" --seed 123 --ids 19 0
"$PY" "$EXPORT" "$P" "$D/raw" --seed 123 --ids 19 --mode style4
"$PY" "$EXPORT" "$P" "$D/fit" --seed 123 --ids 19 --mode style-fit
"$PY" scripts/speech/probe_kokoro.py "$D/all" "$D/one" "$D/raw" "$D/fit"
B=scripts/speech/kokoro-bench.mjs
node "$B" "$D/all" 19 19 "$D/out/ref"
for name in fit raw one; do
  node "$B" "$D/$name" 0 0 "$D/out/$name"
done
node "$B" "$D/pair" 0 1 "$D/out/pair"
node "$B" "$D/all" 19 0 "$D/out/refpair"
"$PY" scripts/speech/compare_kokoro.py "$D/out/ref" "$D/out/one" "$D/out/raw" "$D/out/fit"
"$PY" scripts/speech/compare_kokoro.py "$D/out/refpair" "$D/out/pair"
```

每轮的 `results.json`、24 kHz WAV 和 float32 数据都保存在对应的输出目录。基准脚本只调用底层合成器，使用已经写好的可读文本，并未运行 Electron UI 或测试真实音频设备。需要另测听感时，可以随机打乱相同语句的版本次序，隐藏版本名，分别记录漏读、读错、停顿和自然度。
