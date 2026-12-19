# Handright Unified 验证记录

2026-12-19 · `handright-unified 9.0.0.dev1` · [来源与迁移取舍](BRANCH_INTEGRATION.md)。这是一份开发版的实测记录，结果仅适用于所列输入、环境和提交。包导入名为 `handright`。

## 如何复查

在整合分支、全新的独立环境中执行。需要 Git、curl；首次获取测试字体需要联网。字体与 OFL 文本来自[固定提交](https://github.com/lxgw/LxgwWenKai/tree/f4cc16fa07f7d115135d203065e711d43c3076d3)，脚本逐个校验 SHA-256。测试不要求把字体装到系统，也不需要私人笔迹或上传用户输入。

```console
python -m pip install -e ".[test]" build twine
python scripts/fetch_test_font.py
python -m pip check
python -m pytest -q --tb=short -rs -p no:cacheprovider --disable-warnings
python -m build
python -m twine check --strict dist/*
python examples/compare_versions.py out-compare
python examples/quickstart.py out-quick
```

本地构建使用额外的 `--outdir` 指定隔离目录。CI 不隐藏警告。验证最低组合时使用 Python 3.9，安装命令为 `python -m pip install "pillow==9.1.0" "numpy==1.22.4" -e ".[test]"`。这里验证的是具体可安装组合，并非所有依赖的理论最低值。

## 来源基线

macOS 15.7.7，Apple M4，16 GiB。四个来源各自使用独立检出和 Conda 环境，Python 3.11.18、Pillow 10.4.0、pytest 9.2.0。为避免使用授权不明确的旧字体，仅在临时检出中替换测试字体路径和相关名称，用各自的测试集运行 `python -m pytest`。结果反映替换字体后的情况，不能视为原作者环境中的失败率。

| 版本 · 快照 | 通过 | 失败 | 准备错误 | 观察 |
|---|---:|---:|---:|---|
| 8.2.0 · `7a52cb0` | 27 | 0 | 0 | 原版接口基线 |
| 8.3.0 · `0d7fcfe` | 27 | 0 | 0 | 默认参数与原版对照 |
| 8.7.1 · `d6a6b5e` | 30 | 1 | 0 | `test_multi_templates::test_1_image`：灰度转二值与直接二值绘制结果不等 |
| 9.0.0.dev0 · `e077da4` | 1,278 | 28 | 5 | 字体覆盖、拉丁字宽和模拟照片的墨迹间距等与原假设不符 |

## 整合分支全量测试

下表均在同一台 Mac 上串行执行，运行的是工作树测试。三组 `pip check` 均无依赖错误。

| Python / Pillow | NumPy / OpenCV / scikit-image | pytest | 通过 / 失败 / 跳过 | 秒 |
|---|---|---|---|---:|
| 3.11.18 / 10.4.0 | 2.4.6 / 5.1.0.95 / 0.26.0 | 9.2.0 | 1,359 / 0 / 0 | 163.70 |
| 3.9.25 / 9.1.0 | 1.22.4 / 4.11.0.86 / 0.22.0 | 8.4.2 | 1,359 / 0 / 0 | 189.42 |
| 3.11.18 / 13.0.0 | 2.4.6 / 5.1.0.95 / 0.26.0 | 9.2.0 | 1,359 / 0 / 0 | 162.99 |

三组均为 Augraphy 8.2.6。最低组合报告 46,091 条警告，主要来自旧依赖的弃用提示；该组合零失败不代表无警告。Pillow 13 环境也用于独立安装检查，表中测试数不重复计入安装或定向测试。

## 跨平台 CI

[整合回归运行 50422566810](https://github.com/MarkShawn007/Handright/actions/runs/50422566810)（`13fe9d69ccee8fe1059a137b5d5d2c8eac8b43b5`）：11 个任务全部成功。下列为各任务独立结果，不把多平台重复执行累加为新用例。后续提交可在[分支运行列表](https://github.com/MarkShawn007/Handright/actions/workflows/test.yml?query=branch%3Aintegration%2Funified-handright)按提交核对。

| 平台 | Python | 通过 / 失败 / 跳过（每组） |
|---|---|---|
| Linux、macOS | 各 3.10、3.12、3.13 | 1,359 / 0 / 0 |
| Windows | 3.10、3.12、3.13 | 1,357 / 0 / 2 |
| Ubuntu 24.04，Pillow 9.1.0、NumPy 1.22.4 | 3.9 | 1,359 / 0 / 0 |
| Ubuntu 构建 | 3.12 | 构建、检查、安装、仓库外导入及 CLI 成功 |

Windows 跳过的仅是 [字体目录](../tests/test_fontfinder.py) 与 [导出](../tests/test_io.py) 使用 POSIX 文件权限的两项检查，在其他平台运行。默认分支的 [Python](https://github.com/MarkShawn007/Handright/actions/runs/50424109082) 和 [Pillow](https://github.com/MarkShawn007/Handright/actions/runs/50424109112) 旧版矩阵是独立的 8.2 检查，不计入上述结果。

## 回归与接口

- [历史 v9 检查](https://github.com/shoal-rat/Handright/actions/runs/41698146434)涉及 Windows 路径行为和 Pillow 9.1 的 WebP 注册。统一文件路径处理，初始化编解码器，并检查只读目标；在 Windows 和最低依赖任务中复测。
- [整合首轮](https://github.com/MarkShawn007/Handright/actions/runs/50421518318)发现 Ubuntu 26.04 的 Python 3.9 安装失败，以及 Pillow 13 环境中的笔画、误切样本回归。将最低版本作业固定到 Ubuntu 24.04；在重描笔尖校准后应用字重，按实际墨迹位置构造断字照片，使用已有合成拉丁字体覆盖窄字测试。Pillow 13 先复测 281 项，再跑全量。
- [笔画](../tests/test_stroke_controls.py)覆盖三项参数的关闭、启用、边界、非法值与多种笔尖。[涂改](../tests/test_seed_strikethrough.py)覆盖相同和不同种子、全局随机状态、不同解释器、透明度和纯标点。排版回归包括多页、行距、字距、窄页标点、混排及同字变化。
- [API](../tests/test_api.py)和[导出](../tests/test_io.py)覆盖空输入、缺字与回退、字体路径、无效参数、未知格式、只读输出、内存流和文件。同一种子下，内存 PDF 与中文路径文件的两页图像流和绘制指令均一致。文件默认用文件名作为标题，内存流标题为空；统一标题后，两个 PDF 的全部字节一致。实际运行 CLI 在中文路径写 PDF；通过 MCP stdio 提交四个扩展参数并核对回传，导出一页 PDF；本地 Web 服务验证首页、渲染请求、466×661 PNG 和 69,885 字节 PDF。检查后关闭服务。
- wheel 和源码包均通过 `twine check --strict`。在干净环境安装 wheel，从仓库外导入并检查版本、命令行渲染、Web 页面、部件数据及许可证。解压源码包、准备授权测试字体后，针对兼容性、边界、笔画、涂改、文件导出和同步的 132 项测试通过。
- [同步策略](UPSTREAM_SYNC.md)在临时 Git 仓库中通过 7 项测试，包括真实快进、预演、回退/分歧、地址异常、竞争与写入后复核。GitHub 手动任务的两次结果均为三条镜像相等，无须写入。

## 样例与开销

[五版同页图](verification/comparison.jpg) · [混排原图](verification/mixed.png) · [笔画与涂改对照](verification/strokes.jpg) · [双页 PDF](verification/pages.pdf)

每个版本由独立解释器运行同一份 [compare_versions.py](../examples/compare_versions.py)。输入为李白《静夜思》和自拟的中英文、数字、标点与重复汉字。霞鹜文楷 44 px，900×560 白底，行距 76、字距 2、上下边距 36、左右边距 56、seed 20261219。每个版本在同一进程渲染四次，对比原始像素 SHA-256，四次分别一致。测时从创建模板至取完页面，不含导入和落盘。峰值为进程 RSS，包括解释器与依赖，不能视作每页增量内存。

| 版本 | 首次秒 | 后三次中位秒 | 峰值 MiB |
|---|---:|---:|---:|
| 8.2.0 | 0.040 | 0.039 | 43.4 |
| 8.3.0 | 0.084 | 0.039 | 41.0 |
| 8.7.1 | 0.044 | 0.041 | 49.0 |
| 9.0.0.dev0 | 0.668 | 0.083 | 176.2 |
| 9.0.0.dev1 | 0.565 | 0.082 | 183.0 |

在此样例上，8.2 与 8.3 的默认输出相同，整合版关闭新增扰动时与 v9 默认输出相同。与 8.2 相比，整合版热渲染约耗时两倍，峰值 RSS 约为四倍。仅为该机、该输入的短测。逐页检查图片和 PDF 栅格化结果，中文与标点、英文数字清晰可辨，未见截字；启用扩展后可以看到笔画粗细变化和斜线。用 `pdfinfo` 核对 PDF 共两页，每页 540×336 pt，`pdftoppm` 逐页转图检查。

另运行 [quickstart](../examples/quickstart.py) 生成两页 A4 PDF、[旧模板对照](../examples/template_8x.py)、[画廊](../examples/gallery.py) 11 张、[纸张与效果](../examples/papers_and_effects.py) 30 张（13 种纸、17 个预设，含 clean，未运行该示例中的 Augraphy）。[个人笔迹示例](../examples/personal_hand.py) 以字体模拟 300 个样本，输出两页，报告 37 个字符直接取样、40 个由部件合成、46 个回退到字体。数字是这份文本的来源统计，不是识别准确率。

## 限制

没有使用真实个人笔迹或私人文档，未验证任意拍摄条件、所有字体及浏览器的交互效果。个人笔迹误切和部件拼错仍需人工复核。未承诺跨版本、跨平台的像素一致性，未测试所有最低依赖排列，也未进行长时间大批量压力测试。PDF 为图像页。后续优先扩大授权字形及照片边界样本、降低启动与内存开销，并跟踪最低环境的依赖警告。
