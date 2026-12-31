# 贡献指南

## 从 main 开始

以最新的 `origin/main` 为基线，每个改动使用一个短期分支。已有实验未提交时，用独立工作区隔离。

```sh
git fetch origin main
git switch -c fix/asr-pause origin/main
```

| 改动 | 分支示例 | PR 标题示例 |
| --- | --- | --- |
| 新功能 | `feat/voice-speed` | `feat(tts): 支持调节朗读语速` |
| 修复 | `fix/asr-pause` | `fix(asr): 保留短暂停顿前的文字` |
| 性能 | `perf/encoder-memory` | `perf(asr): 复用编码器缓冲区` |
| 发布准备 | `chore/prepare-0.2.1` | `chore(release): 准备 v0.2.1` |

分支格式为 `类型/简短英文描述`，标题遵循 Conventional Commits。允许 `feat`、`fix`、`perf`、`refactor`、`docs`、`test`、`ci`、`build`、`chore`、`style`、`revert`，范围可选，破坏性变更用 `!`。依赖机器人可用 `dependabot/`。本地提交建议使用同样的格式。CI 检查分支名和 PR 标题，合并时由标题生成一条 squash 提交。

## 验证和合并

安装稳定版 Rust、rustfmt 和 Python 3.12。在虚拟环境和干净工作区内运行以下检查。

```sh
python3 -m pip install -r eval/requirements.txt
python3 -m unittest discover -s eval
cargo fmt --check
export SHERPA_ONNX_ARCHIVE_DIR="$PWD/dist"
python3 scripts/release.py native
cargo test --release --locked
cargo build --release --locked
cargo build --release --locked --no-default-features --features xasr --bin percho-xasr
python3 scripts/release.py runtime
```

- 向 `main` 提 PR，写明变更原因、验证结果、兼容性和回退方法。语音改动需说明样本、平台、错漏读或转写变化、峰值内存和响应时间，注明小样本结论的范围。不要提交私有录音、模型包、构建产物或密钥。
- [CI](.github/workflows/ci.yml) 的 `check` 在每个 PR 上运行。纯文档 PR 省去 Rust 构建。主线提交始终运行全套源码检查。五平台构建和双向回听见[发版流程](docs/release.md)。
- GitHub 对 `main` 要求分支与主线同步、`check` 成功、1 个审核批准。新增提交会撤销旧批准。与 Percho 一致，管理员保留例外，日常也应走 PR 并等待检查通过。
- 只允许 squash 合并。主线保持线性，禁用强推和删除，合并后自动清理远端源分支。本地保留的分支按需清理。版本使用标签，避免长期维护发布或临时验包分支。
