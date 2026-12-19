# 维护三条来源镜像

[同步脚本](../scripts/sync_upstreams.py)只操作下表中指定的三个目标。它不会把上游提交合并到 `integration/unified-handright` 或 `master`。每条来源的变更都需要单独评审。

| remote | HTTPS URL | 读分支 → origin 写目标 |
|---|---|---|
| origin | https://github.com/MarkShawn007/Handright.git | 仅下列三条镜像 |
| upstream | https://github.com/Gsllchb/Handright.git | master；历史参考，不写入 |
| upstream-14790897 | https://github.com/14790897/Handright.git | master → fork/14790897-v8.7 |
| upstream-tiaod | https://github.com/tiaod/Handright.git | master → fork/tiaod-v8.3 |
| upstream-shoal-rat | https://github.com/shoal-rat/Handright.git | v9 → fork/shoal-rat-v9 |

## 本地检查和同步

从目标仓库的完整克隆运行，需 Git 和 Python 3.9+，脚本不需要图像依赖。先运行 `git remote -v`，只为缺少的名称执行相应命令。已有 URL 不符合时先确认原因。不要把令牌写入 URL、脚本或日志。

```console
git remote add upstream https://github.com/Gsllchb/Handright.git
git remote add upstream-14790897 https://github.com/14790897/Handright.git
git remote add upstream-tiaod https://github.com/tiaod/Handright.git
git remote add upstream-shoal-rat https://github.com/shoal-rat/Handright.git
python scripts/sync_upstreams.py --dry-run
python scripts/sync_upstreams.py
```

预演可以获取 Git 对象，不修改远端。普通模式只执行无强制参数的单引用推送。脚本校验所有远端的有效读取和推送地址（允许省略末尾 `.git`），拒绝多地址和 mirror 模式。每条记录包含 UTC 时间、映射和实际 SHA。相等则跳过，否则获取两端历史，检查旧目标是否为上游的祖先，输出提交数、文件数和建议的回归范围。推送前重读两端，完成后再次核验。会继续检查其他映射，任一失败则整体退出非零。

## GitHub Actions

[同步工作流](../.github/workflows/sync-upstreams.yml)由[专用 PR #1](https://github.com/MarkShawn007/Handright/pull/1)安装到默认分支。每天 **03:23 UTC（北京时间 11:23）** 调度一次。仅允许目标仓库的 `master` 运行，使用固定 checkout 提交和完整历史。同步 job 声明 `contents: write`，使用临时仓库令牌；并发组避免互相覆盖。权限本身面向仓库，三条目标限制由脚本落实。工作流不检出或执行上游代码。

[运行记录](https://github.com/MarkShawn007/Handright/actions/workflows/sync-upstreams.yml) → Run workflow → master。手动默认勾选 `dry_run`，取消后才执行快进。定时运行是实际模式。也可运行：

```console
gh workflow run sync-upstreams.yml --repo MarkShawn007/Handright --ref master -f dry_run=true
gh run list --repo MarkShawn007/Handright --workflow sync-upstreams.yml
```

2026-12-19 已验证：默认分支安装提交 [21ec716](https://github.com/MarkShawn007/Handright/commit/21ec716ee803e3ccd75e214a5a9fd4c5dc784277)，工作流状态为 `active`。[手动预演](https://github.com/MarkShawn007/Handright/actions/runs/50424121751)和[手动实际模式](https://github.com/MarkShawn007/Handright/actions/runs/50424364423)均成功，日志中三组目标、来源、结束 SHA 分别一致，均跳过写入。快进推送在隔离 Git 仓库验证。两次运行的事件均为 `workflow_dispatch`，不计作定时实例。

后续更改同步策略时，将脚本和工作流的同一版本经专用 PR 安装到默认分支；整合分支上的副本用于测试。不要把整个引擎作为同步配置一起合并。

## 故障处理

- **地址或分支缺失**：核对上表、`git remote get-url --push --all origin`、`git ls-remote --heads <remote>`。脚本不会自行重建缺失的镜像。
- **回退、分歧、历史不完整**：先排除浅克隆。用 `git log --left-right --graph --oneline <旧SHA>...<新SHA>` 检查两侧提交，保留现有引用并单独评审。可快进只能证明两个可见端点存在祖先关系，不能还原两次检查间的全部操作。
- **竞争、网络或拒绝推送**：检查两端最新 SHA、身份、分支规则和 Actions 日志。若传输中断，先确认写入是否已经生效；重跑预演，再决定是否重试。涉及工作流文件的上游提交可能需要人工审核和额外权限。
- **定时未执行**：检查默认分支文件、Actions 启用状态与最近运行事件。手动成功不能证明某一未来定时实例已经执行。
- **整合回归**：运行 `python -m pytest -q tests/test_sync_upstreams.py` 检查本地临时仓库中的快进、拒绝和竞争场景。渲染改动比对固定种子样图和多页 PDF；接口改动验证 CLI、MCP、Web；构建改动验证最低依赖和干净环境安装。完整步骤见[测试报告](TEST_REPORT.md)。
