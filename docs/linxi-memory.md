# 林溪朗读内存实验

基线为 v0.3.0 正式发布的 macOS ARM64 程序。候选基于 61cdabd，包含分词优化和 macOS 缓冲区优化，使用同一份 Mili-TTS v0.3.1 林溪包。没有改模型、发音词典、语速逻辑、分句、声学计算或后处理。所有数据来自 Apple M1 Pro、macOS 27.3、CPU、Rust 1.93.1 release 构建。其他平台尚未实测。

## 实测

前五组共 372 次请求，334 条不同文本，约 21 分 17 秒音频。新旧输出的长度与 PCM 摘要逐条一致。最后一组单独重跑两段长文，不重复计数。默认语速下各组峰值都降了一半以上。0.8 倍速时测到 51.92 MB，不能将 50 MB 视为上限。

| 测试组 | 峰值 RSS / MB | 降幅 | 首次 / ms | 热 P50 / ms | 热 P95 / ms | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 301 条回归 | 101.79 → 46.07 | 54.7% | 766 → 674 | 243 → 234 | 841 → 835 | 0.120 → 0.110 |
| 32 次连续朗读 | 100.58 → 49.20 | 51.1% | 507 → 469 | 1316 → 1338 | 1736 → 1759 | 0.144 → 0.148 |
| 15 条补充文本 | 102.86 → 49.69 | 51.7% | 281 → 232 | 472 → 473 | 2967 → 2822 | 0.131 → 0.129 |
| 0.8 倍速，6 次，24 kHz | 103.86 → 51.92 | 50.0% | 936 → 896 | 724 → 726 | 4175 → 4155 | 0.137 → 0.136 |
| 1.2 倍速，18 次，16 kHz | 100.78 → 47.05 | 53.3% | 624 → 599 | 453 → 458 | 2492 → 2509 | 0.123 → 0.124 |
| 单独两段长文 | 111.15 → 48.45 | 56.4% | 3052 → 2981 | 2609 → 2519 | 2609 → 2519 | 0.152 → 0.148 |

每格依次列出正式版和候选版。除标明外均用 24 kHz、1.0 倍速。每组首次只有 1 个样本，其余为热请求。单独两段长文的热请求只有 1 次。热 P95 使用最近秩，小样本时接近最大值。

短句「茶泡好了。」新旧版各交替启动 5 次，峰值 RSS 中位数 96.85 → 35.03 MB。冷启动耗时原始值为 281、274、275、274、275 ms 和 232、230、230、229、230 ms。每次都新建进程，未清空系统文件缓存。另一次刚复制候选程序后的首次运行耗时 908 ms，未计入这组交替复测。

连续朗读的热请求中位数增加 22 ms，P95 增加 23 ms。301 条的两个指标则分别减少约 9 ms、7 ms。连续朗读采用无并行构建时的复测值。首次测试与编译重叠，热 P95 为 2,740 ms，峰值为 48.87 MB。两次均比对了 PCM。301 条正式包首次测试期间也有编译任务，耗时只作参考。

- 每组启动一个独立的 `percho-audio tts` 子进程，用 `wait4` 读取从启动、模型加载、合成到结束的峰值 RSS，1 MB = 1,000,000 字节。表中的双引擎运行库只启动朗读，不计播放器、测试脚本或另一个听写进程。
- 首次请求从启动进程到收到第一帧完整 PCM，热请求从发出请求到收到 PCM。协议每次回传一整句。RTF 是总耗时除以音频时长。系统缓存和调度会影响结果，单次数字不构成资源上限。
- 301 条来自仓库回归集。32 次连续朗读沿用发版时的 8 条短句加 4 条长句循环 6 次。15 条补充测试含多音字、儿化、繁体、英中切换和两段 87–90 字的长文。另留 6 条未参与调试的文本验收语速边界，含 101 字长文。均为工程回归样本。
- 逐条比对原始 Float32 PCM 的样本数和 SHA-256。沿用发布版每段种子 `1337 + i`。这是同一声音输出的一致性测试，不能说明原版读音都正确，也没有借助听写误差推断听感。
- TTS 独立安装按同一协议运行库与模型目录的文件字节求和，含声明文件。旧版约 34.463 MB，新版约 34.462 MB。压缩下载约 19.351 → 19.379 MB。若和 X-ASR 合装，共享一份运行库，新版为 128.712 MB，压缩约 104.698 MB。独立听写程序及两种模型均无需更新。

## 为什么能省内存

1. `zh_frontend` 原来在启动时把整本 Jieba 词典解析为临时条目，再建可变前缀树。林溪的 349,045 条原始记录已经按词排序。[只读适配层](../crates/linxi-jieba/src/lib.rs)保留原始 UTF-8 文本和每行一个 32 位偏移量，两者有效数据合计 6,468,027 字节。查词在全表二分，分词和词性标注只把输入中可能命中的所有子串载入原版分词器，包括重叠的候选。
2. 省略的词仍会影响路径分数。去重后把剩余词频放到无法进入切词路径的 NUL 占位词，保留分母 60,101,964。协议拒绝 NUL，Jieba 也不会把它当作可切词的字符。Cargo 只为 Mili 所需的三种操作适配 jieba-rs，底层固定到原 0.12.1 对应的 Git 提交，保留原有 HMM 和词性算法。更新上游时需要复查词典顺序、格式、依赖版本及 API。
3. 只换分词器的初版，301 条回归集峰值为 48.55 MB，但 32 次连续朗读仍为 68.26 MB。长句在韵律和声学计算时需要较大的临时数组。macOS 上[林溪缓冲区分配](../src/linxi_buffers.rs)对至少 128 KiB、对齐要求不超过 4 KiB 的 Rust 分配使用匿名页，用完即解除映射。模式一旦选定就不再切换。如果启动前已有符合条件的分配，则全程沿用系统分配器。其他工作模式、独立 X-ASR 和非 macOS 平台使用系统分配器。

## 复测

按 [README](../README.md) 构建本地程序。将已校验的 v0.3.0 正式运行库和模型解压到 `dist/stock`。在同一台机器上顺序执行，避免后台构建干扰耗时。

```sh
compare_linxi() {
    label=$1
    corpus=$2
    shift 2
    python3 eval/linxi_memory.py dist/stock/runtime-darwin-arm64/percho-audio \
        dist/stock/mili-linxi "$corpus" "dist/old-$label.json" "$@" &&
    python3 eval/linxi_memory.py target/release/percho-audio \
        dist/stock/mili-linxi "$corpus" "dist/new-$label.json" "$@" \
        --compare "dist/old-$label.json"
}
sed -n '2p' eval/linxi-holdout.txt > dist/short.txt
tail -2 eval/linxi-holdout.txt > dist/long.txt
python3 - <<'PYTHON' > dist/session.txt
from pathlib import Path
a = Path("eval/linxi-session.txt").read_text().splitlines()
print("\n".join(a[:8] + a[8:] * 6))
PYTHON
for i in 1 2 3 4 5; do
    compare_linxi "short-$i" dist/short.txt
done
compare_linxi long dist/long.txt
compare_linxi corpus eval/corpus.txt
compare_linxi session dist/session.txt
compare_linxi holdout eval/linxi-holdout.txt
compare_linxi slow eval/linxi-edge.txt --speed 0.8
compare_linxi fast eval/linxi-edge.txt --rate 16000 --speed 1.2 --repeat 3
```

词典压力测试单独运行。它检查每条词能否查到，并用两个独立种子生成 2,000 条组合文本，逐条对比开关 HMM 时的切分、字符及字节边界、词性。测试进程会同时加载两套词典，不能用来衡量朗读内存。

```sh
python3 - <<'PY'
import json, pathlib, subprocess, zlib
meta = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--offline", "--format-version", "1", "--filter-platform", "aarch64-apple-darwin"]))
zh = next(pathlib.Path(p["manifest_path"]).parent for p in meta["packages"] if p["name"] == "zh_frontend")
pathlib.Path("dist/dict.txt").write_bytes(zlib.decompress((zh / "data/jieba_dict.zlib").read_bytes()))
PY
LINXI_DICT="$PWD/dist/dict.txt" cargo test --release --locked \
    --manifest-path crates/linxi-jieba/Cargo.toml -- --include-ignored
```
