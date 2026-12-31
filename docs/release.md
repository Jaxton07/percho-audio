# 语音组件发版流程

[Release](../.github/workflows/release.yml) 只有两个入口。手动构建不会写入 GitHub Releases。向官方仓库推送新版本标签会启动正式发布，需事先获得该版本的发布授权。

| 入口 | 来源 | 结果 |
| --- | --- | --- |
| Actions 手动运行 | `main` | 五平台程序、两个模型、回听结果和清单，保留为 Actions 产物 |
| 新建 `vX.Y.Z` 标签 | 已合入 `main` 且主线 CI 通过的提交 | 检查并补全同一提交的草稿，公开为最新版，读回更新清单 |

客户端协议 v1 只接受正式版数字标签。试构建用 `gh workflow run release.yml --ref main`。请勿推测试标签、移动已用标签，或把临时验包工作流合入主线。

## 1. 通过 PR 准备版本

按[贡献指南](../CONTRIBUTING.md)更新 `Cargo.toml`、`Cargo.lock` 和 [RELEASE.md](../RELEASE.md)。程序内置版本来自 Cargo，标签必须一致。说明使用英文，列出用户可见变化、模型及协议兼容性、限制、回退方式和指向本版标签的链接。更改模型时同步固定摘要，复测新旧包混用及升级。合并后等待该提交的主线 CI 通过。

在干净工作区使用同一终端执行以下命令。核对 origin 抓取与推送地址均指向官方仓库，以下版本号仅为示例。

```bash
set -euo pipefail
export GH_REPO=Jaxton07/percho-audio
tag=v0.2.1
test -z "$(git status --porcelain)"
git fetch origin main --tags
sha=$(git rev-parse origin/main)
git switch --detach "$sha"
test "$tag" = "$(python3 -c 'from scripts.publish import TAG; print(TAG)')"
latest=$(gh release view --json tagName --jq .tagName)
python3 -c 'import sys; from scripts.publish import version; sys.exit(version(sys.argv[1]) <= version(sys.argv[2]))' "$tag" "$latest"
test "$(gh run list --workflow ci.yml --branch main --event push --commit "$sha" --limit 1 --json conclusion --jq '.[0].conclusion')" = success
tags=$(git ls-remote --tags origin "refs/tags/$tag")
test -z "$tags"
existing=$(gh api --paginate repos/Jaxton07/percho-audio/releases --jq '.[].tag_name')
if grep -Fxq "$tag" <<< "$existing"; then exit 1; fi
git log --oneline "$latest..$sha"
cat RELEASE.md
```

## 2. 确认说明后创建草稿并推送单个标签

```bash
gh release create "$tag" --draft --target "$sha" --title "Percho Audio $tag" -F RELEASE.md
gh release view "$tag" --json targetCommitish,isDraft,body
git tag "$tag" "$sha"
git push origin "refs/tags/$tag"
```

保留本次的版本号、完整 SHA 和 Actions 运行 ID。流程独立构建两种程序，校验并复用 v0.2.0 听写压缩包，按固定提交与摘要打包 Mili 林溪，分别在五个平台运行中英文回听。林溪还会在各平台用该平台的 v0.3.0 正式包对照 8 条试听文本，分别核对 24 kHz 和 16 kHz 的 PCM 长度与摘要，同时记录进程峰值。调整音色或发音算法时，需重新审听并更新对照基线。全部成功后，唯一有写权限的发布任务核对远端标签、主线 CI、最新版本和草稿提交。逐项比对 12 个压缩包及 `index.json` 的字节数与 SHA-256，全部匹配才公开。草稿正文保留。

## 3. 核验与恢复

```bash
gh run list --workflow release.yml --commit "$sha"
gh release view --json tagName,isDraft,isPrerelease,url,assets --jq '[.tagName,.isDraft,.isPrerelease,.url,(.assets|length)]'
curl -fsSL https://github.com/Jaxton07/percho-audio/releases/latest/download/index.json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["tag"], d["models"], len(d["assets"]))'
```

- 预期正式版本号与标签相同、无草稿或预发布标记、共 13 个附件。客户端清单有 12 个包，分别更新听写和朗读，复测旧模型和新模型。
- 构建失败或平台排队时，保留标签和草稿。在同一次运行中重跑失败的任务。若需改源码，重新走 PR 和新版本流程。
- 上传中断时，核对草稿和已传文件。重跑失败任务会跳过完全匹配的文件。遇到未知附件或校验不一致时停止，排查来源，切勿覆盖公开附件。
- 若公开地址回读失败，先核对 GitHub 最新正式版和清单，等待缓存刷新。已经发布的版本不得重复发布。需要回退时可让客户端切回匹配的旧程序和旧模型，再用更高补丁版本发布修复。
