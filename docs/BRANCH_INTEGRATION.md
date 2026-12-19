# 整合决策与来源

2026-12-19：通过 GitHub 远端分支和四个独立上游重新核对，初始 SHA 与给定参考点相同。三个 fork 相对原版的共同祖先均为 `7a52cb0`。下表是**引擎的来源快照**；默认分支后来通过 PR 安装的运维配置不属于这组基线。

| 版本 / 本仓库分支 | 已核对上游及提交 | 相对原版的差异 |
|---|---|---|
| 8.2.0 · `master` | [Gsllchb/master](https://github.com/Gsllchb/Handright/commit/7a52cb0ee8f3d333ab754dd94c0f2d8c3e364b75) · `7a52cb0ee8f3d333ab754dd94c0f2d8c3e364b75` | 历史接口、布局和异常 |
| 8.7.1 · `fork/14790897-v8.7` | [14790897/master](https://github.com/14790897/Handright/commit/d6a6b5e19a314779f79373719af1704052a95e65) · `d6a6b5e19a314779f79373719af1704052a95e65` | 9 文件，+313 / −70；涂改、墨深、透明度、PDF |
| 8.3.0 · `fork/tiaod-v8.3` | [tiaod/master](https://github.com/tiaod/Handright/commit/0d7fcfe39936c09190f8654da64a7562ee97c60f) · `0d7fcfe39936c09190f8654da64a7562ee97c60f` | 12 文件，+302 / −67；笔画形变、字重和构建 |
| 9.0.0.dev0 · `fork/shoal-rat-v9` | [shoal-rat/v9](https://github.com/shoal-rat/Handright/commit/e077da432a58cf727ed7976bb7ae0be00cffbb4a) · `e077da432a58cf727ed7976bb7ae0be00cffbb4a` | 112 文件，+57,570 / −1,163；独立布局与渲染、纸张、个人笔迹和多入口 |

## 为什么选择 v9

先评估了 8.7.1。它只有 Pillow 依赖，适合小型图片任务，保留了文件与内存 PDF 入口；但若以它为主线，需要将 v9 的布局、字形分析、纸张、墨水、个人笔迹、API 和全部界面重新接到 8.x 单体内核上。三条分支都修改了模板和渲染，不适合逐行合并。v9 已保留原版模板前 18 个参数，且把布局、绘制及导出分开。尽管授权字体替换暴露了更多基线问题，它提供了更完整的回归覆盖。选择在 v9 上迁移小范围行为，并以 8.2 的调用方式和四份独立基线验收。代价是 Python 最低版本升至 3.9，新增数值和图像依赖，启动和峰值内存上升，见[测试报告](TEST_REPORT.md)。

## 功能迁移与冲突

- **模板和种子**：保留 v9 的字段表、样式、旧 getter/setter、模板轮换和可序列化字体。8.3 与 8.7 在第 19 位开始含义冲突，分支扩展统一改为关键字。种子进入独立布局、修正和逐字渲染随机流；不重用全局 random。相同版本和字体可复现；不承诺跨版本一致。
- **tiaod** [8f496a2](https://github.com/tiaod/Handright/commit/8f496a27ebf7f80547a86340444f483eb74b5f34) → `42fa07d`、`cfca23f`：按覆盖率求每个连通区域的主轴，在组件中心组合拉伸和原有变换。随机半径与统一字重分开；有校准的笔尖在重描后加偏移，字体轮廓保留形态学路径。沿用 v9 的边缘覆盖和超采样、pyproject.toml 和包数据规则，保留 tiaod `0fac7c3` 的构建迁移方向。
- **14790897** `aaa0185`、`4a9ab5c`、`ffd4bb1`、`7277516`、`82eec34`、`03a6702`、[c908db8](https://github.com/14790897/Handright/commit/c908db8d44ccbd78ff0b9c1aaeb26aef0b00bbfd) → `49a49d5`：非零概率走横排中文的错字插入路径，斜线由同一笔尖合成，保留候选上限、留白和放得下的检查。保留原种子测试并增加跨进程、透明度与纯标点用例。墨深使用 v9 的光学叠加，而不是直接改 RGBA 通道。
- **PDF** [f041197](https://github.com/14790897/Handright/commit/f0411977723185860728912309f2d2eaf191dbb4) → `b56fa6d`：共用 v9 逐页写入器；内存流回卷，文件先写临时文件再替换。无页时明确报错，不覆盖现有文件。
- **v9 修复**：`a076acd` 初始化 Pillow 编解码器，修复 Windows 路径和只读输出；`5da8f63` 处理窄页标点和划线与墨迹错开；`9e08642` 修正网格孤立偏移、数字和偏旁混淆以及部件选择。测试按实际墨迹间隙合成照片，在不同 FreeType 版本保持同一误切条件。
- **发行**：8.2、8.3 和上游 v9 的发行名为 handright（大小写不敏感），8.7.1 为 handrightbeta，均提供同名模块。整合版为 `handright-unified 9.0.0.dev1`，不依赖上述发行包。请使用独立环境，见[迁移指南](migration-9.md)。

## 许可与边界

源代码沿用 [BSD-3-Clause](../LICENSE.txt)。保留 Chenghui Li、shoal-rat 版权及原分支历史；上述提交记录 tiaod 与 14790897 的贡献。保留[第三方声明](../THIRD_PARTY_NOTICES.md)及 cjk-decomp 数据许可。未将授权不明确的历史测试字体带入整合版当前文件树或安装包；使用固定版本的霞鹜文楷及合成样本。旧分支的像素算法、旧发行配置和额外位置参数仍可在各自来源快照查阅。没有公开个人笔迹或用户文档。

复查：`git merge-base 7a52cb0 <来源SHA>`、`git diff --stat 7a52cb0...<来源SHA>`、`git log --reverse --oneline e077da4..integration/unified-handright`。后续更新只快进镜像，按[维护说明](UPSTREAM_SYNC.md)逐次评估。
