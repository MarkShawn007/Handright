# Handright Unified · 9.0.0.dev1

[![tests](https://github.com/MarkShawn007/Handright/actions/workflows/test.yml/badge.svg?branch=integration%2Funified-handright)](https://github.com/MarkShawn007/Handright/actions/workflows/test.yml?query=branch%3Aintegration%2Funified-handright)

把文字写成一页像真手写的稿子：写在打印出来的横线本、作文纸、信纸上，再模拟扫描、复印或手机拍照的效果。

[English](README.en.md) ·
[教程](docs/tutorial.md) ·
[从 8.x 升级](docs/migration-9.md) ·
[更新日志](docs/release_notes.md) ·
[示例代码](examples/) · [整合依据](docs/BRANCH_INTEGRATION.md) · [架构](docs/ARCHITECTURE.md) ·
[测试报告](docs/TEST_REPORT.md) · [上游同步](docs/UPSTREAM_SYNC.md)

<p>
<a href="docs/images/hero_page.jpg"><img src="docs/images/hero_page.jpg" width="46%" alt="一页横线本：圆珠笔手写《再别康桥》，打印后平板扫描"></a>
<a href="docs/images/hero_crop.jpg"><img src="docs/images/hero_crop.jpg" width="52%" alt="同一页的局部，100%"></a>
</p>

<sub>左：一页横线本，圆珠笔手写《再别康桥》，打印后平板扫描（点开看整页）；右：同一页的局部，100%。画廊由 [`examples/gallery.py`](examples/gallery.py) 生成，文字是徐志摩《再别康桥》（公有领域），不含任何人的真实笔迹。</sub>

> 本分支基于 [shoal-rat 的 v9](https://github.com/shoal-rat/Handright/tree/v9)，延续 Chenghui Li 的 [Handright](https://github.com/Gsllchb/Handright)，整合 tiaod 的笔画控制和 14790897 的涂改、PDF 接口。当前是开发版。可查看[五版同页对照](docs/verification/comparison.jpg)和[双页 PDF](docs/verification/pages.pdf)。

## 9.0 相对原版改了什么

原版 Handright 8.x 把字体的字形加一点随机抖动贴到背景图上。9.0 的目标是一整页看起来像真手写的文档：纸、笔、书写习惯、最后怎么被扫描或拍下来，每一步都重新建模。

![同一段文字、同一个字体：8.x 与 9.0](docs/images/before_after.jpg)

| | 8.x（原项目） | 9.0（本仓库） |
|---|---|---|
| 字迹 | 字体字形直接贴上，整体抖动 | **用笔沿字形重写**：圆珠笔、中性笔、钢笔、铅笔；有压力变化、起笔收笔、断墨，墨水按真实颜料叠加 |
| 书写习惯 | 位置、大小、角度随机扰动 | **一个写字的人**：越写越快越潦草、行慢慢歪、基线漂移、字距词距有习惯、同一个字有几种写法、偶尔写错划掉 |
| 纸 | 要自己准备背景图 | **13 种纸**：横线本、作文纸、田字格、米字格、方格本、信纸、点阵本、英语本、康奈尔笔记……纸纹、印刷格线、撕边、折痕 |
| 交出去的样子 | 无 | **18 个效果预设**（含 clean 和 Augraphy）：平板扫描、扫描 App、手机拍照（含闪光灯、夜间、微信转发）、复印、传真、旧文件；可选接入 Augraphy |
| 你自己的笔迹 | 无 | **个人笔迹档案**：写一张采样纸或拍已有的手写，没写过的字用你写过的部件拼出来 |
| 怎么用 | Python API | Python 一行、命令行（`--json`）、**MCP 服务（Claude Code 等 AI agent 直接调用）**、本地网页界面 |
| 兼容 | — | 保留 8.2 的 18 个位置参数，扩展用关键字；旧观感见[迁移指南](docs/migration-9.md) |

同一页纸的三种“交出去”的样子：

![左：用笔写在纸上；中：打印的横线纸手写后扫描；右：手机拍照](docs/images/pipeline.jpg)

<sub>左：用笔写在纸上；中：打印的横线纸手写后平板扫描；右：手机拍照。</sub>

完整的改动清单见[更新日志](docs/release_notes.md)。

## 安装

需要 Python 3.9 或更高版本。请用独立环境：发行名 `handright-unified`，导入名和命令仍为 `handright`。不要与 `handright` 或 `handrightbeta` 混装，它们提供同名模块。

```console
python -m pip install "handright-unified @ git+https://github.com/MarkShawn007/Handright.git@integration/unified-handright"
```

或者克隆仓库后 `pip install -e .`。依赖 Pillow、NumPy、OpenCV、scikit-image 和 Augraphy（Augraphy 只在选用它的效果时才会加载）。可选：`pip install jieba` 让分词更准（用于词间距）。

> 上面的 Git 安装指向开发分支。要重现实验，可将最后的分支名换成经验证的完整提交 SHA。

Handright 不自带字体，默认使用系统里最像手写的中文字体（macOS 自带的“翩翩体”“手札体”等）。没有手写字体时，下载一个免费的：

```console
handright doctor                          # 检查字体、依赖，试渲染一次
handright fonts                           # 已安装的中文字体，最合适的排在前面
handright fonts --fetch lxgw-wenkai       # 下载霞鹜文楷（SIL OFL 1.1）
```

也可以设置环境变量 `HANDRIGHT_FONT` 指定默认字体。

## 30 秒上手

**Python**

```python
from handright import write

text = "轻轻的我走了，\n正如我轻轻的来；\n我轻轻的招手，\n作别西天的云彩。"
result = write(text, seed=1928)            # 横线本 + 圆珠笔 + 打印后扫描
result.save("out/", pdf=True)              # out/page001.jpg 和 out/handwriting.pdf
print(result.seed, result.warnings)        # 同一个 seed 再跑一次，得到同样的页面

write(text, paper="manuscript-400", style="neat", effect="phone").save("out/phone/")
```

**命令行**

```console
handright "轻轻的我走了，正如我轻轻的来。" -o out/                     # 扫描件 JPEG
handright "轻轻的我走了，正如我轻轻的来。" -o out/ --paper letter --effect phone
handright "轻轻的我走了" -o out/ --effect none                         # 干净的数字页面
handright -f essay.txt -o out/ --paper manuscript-400 --style neat --pdf   # 从文件读
```

**Claude Code（MCP）**

```console
claude mcp add handright -- /path/to/python -m handright mcp
```

`/path/to/python` 换成装了 Handright 的解释器的绝对路径。之后直接对 Claude 说“把《再别康桥》写成作文纸手写稿，手机拍照效果”即可；工具会返回图片路径、随机种子和第 1 页的预览图。

## 示例代码

在整合分支根目录运行以下命令。下载脚本只写入 `tests/fonts/`，校验固定版本的霞鹜文楷与 OFL 许可，不安装系统字体。

```console
python -m pip install -e ".[test]"
python scripts/fetch_test_font.py
python examples/compare_versions.py out
python -m pytest -q -p no:cacheprovider
```

使用 8.x 接口生成双页 PDF：

```python
from PIL import Image, ImageFont
from handright import Template, handwrite

tpl = Template(background=Image.new("RGB", (900, 560), "white"),
               font=ImageFont.truetype("tests/fonts/LXGWWenKai-Regular.ttf", 44),
               line_spacing=76, perturb_stretch_sigma=0.06,
               perturb_thickness_sigma=0.25, stroke_width=0.3)
handwrite("床前明月光。\fHandright 2026!", tpl, seed=42,
          export_pdf=True, save_to_file=True, file_path="out/pages.pdf")
```

默认返回图片迭代器；只传 `export_pdf=True` 返回可读的 `BytesIO`。
涂改可用 `strikethrough_probability=0.03` 开启。新增模板参数用关键字传入，CLI 用 `--set`，MCP 用 `template` 对象。

| 脚本 | 内容 |
|---|---|
| [`quickstart.py`](examples/quickstart.py) | 一行 `write()`：扫描件、手机拍照、干净页面三种输出 |
| [`papers_and_effects.py`](examples/papers_and_effects.py) | 输出 13 种纸和 17 个效果预设（含 clean，跳过 Augraphy） |
| [`personal_hand.py`](examples/personal_hand.py) | 个人笔迹档案：用“替身写手”建档，再写《再别康桥》，报告哪些字来自样本、哪些是拼出来的 |
| [`template_8x.py`](examples/template_8x.py) | 8.x 的 `Template` + `handwrite()` 原样运行，以及如何找回 8.x 的观感 |
| [`gallery.py`](examples/gallery.py) | 生成画廊图片 |
| [`compare_versions.py`](examples/compare_versions.py) | 生成当前安装版本的混排样页，检查固定种子并输出渲染耗时 |

## 纸张

`paper=`（命令行 `--paper`）。`size` 可以是 A4、A5、B5、16K、Letter、Legal 或 `148x210`（毫米）。

<p>
<img src="docs/images/paper_manuscript.jpg" width="32%" alt="作文纸，扫描 App 效果">
<img src="docs/images/paper_tianzige.jpg" width="32%" alt="田字格，打印后扫描">
<img src="docs/images/paper_letter_phone.jpg" width="32%" alt="信纸，手机拍照">
</p>

<sub>左：400 字作文纸，扫描 App 效果；中：田字格，打印后扫描；右：信纸，手机拍照。</sub>

| paper | 名称 | 说明 |
|---|---|---|
| `lined` | 横线本 | 默认。蓝灰横线，A4 上行距 8 mm，页眉有 No./Date |
| `lined-margin` | 带边线横线本 | 横线本加左侧红色竖边线 |
| `letter` | 信纸 | 红色横线和边框，页脚“第　页” |
| `grid` | 方格本 | 8 mm 绿色方格，一格一字 |
| `tianzige` / `mizige` | 田字格 / 米字格 | 14 mm 红格带虚线辅助线 |
| `manuscript-300` / `-400` / `-500` | 作文纸 | 20 列绿格，带计数、页脚和班级/姓名栏 |
| `dotted` | 点阵本 | 5 mm 灰点 |
| `english` | 英语本 | 四线三格 |
| `cornell` | 康奈尔笔记 | 线索栏 + 笔记区 + 总结框 |
| `blank` | 白纸 | 复印纸，无印刷 |
| `none` | 纯白页 | 无纹理无印刷 |

`paper_options`（命令行 `--paper-opt KEY=VALUE`）：`edge`（`torn` 撕下的、`perforated` 撕页本、`punched` 活页孔）、`fold`（`half`、`tri` 折痕）、`color`（`cream` 护眼纸、`recycled`……）、`texture`、`line_pitch_mm`、`cell_mm` 等。`background=` 给一张你自己拍的空白纸照片，就写在它上面。

## 书写风格、笔和墨水

![neat 与 rushed：长文的末尾](docs/images/styles.jpg)

<sub>同一首诗写两遍后的最后几行：上面 `neat` 一直工整；下面 `rushed` 越写越快，字变大、变斜、间距不匀。</sub>

| style | 说明 |
|---|---|
| `neat` | 工整，像交上去的作业、誊写稿 |
| `casual` | 平时记笔记的样子（`write()` 默认） |
| `messy` | 匆忙、不均匀 |
| `rushed` | 比 messy 更快，长文越写越潦草 |
| `default` | `Template` 的默认值：casual 的随机性，不加涂改 |

| pen | 说明 |
|---|---|
| `ballpoint` | 0.30 mm 圆珠笔，偶有断墨和小墨团（默认） |
| `gel` | 0.35 mm 中性笔，黑而均匀 |
| `fountain` | 0.38 mm 钢笔，笔画有粗细 |
| `pencil` | 0.45 mm 铅笔，有颗粒感 |
| `font` | 保留字体原本的轮廓，不用笔重写（8.x 的样子） |

墨水 `ink=`：`blue-black`（默认）、`black-gel`、`black-ballpoint`、`blue-ballpoint`、`royal-blue`、`red-pen`、`red-ballpoint`、`green-pen`、`pencil`，或者 `"#223355"` 这样的颜色，也认“黑色”“蓝黑”“纯蓝”。

其他常用选项：`typo_rate=0.01`（每个字 1% 的概率写错划掉重写）、`persona="小王"`（同一个名字总有同样的个人小习惯）、`vertical=True`（竖排）、`font=[字体1, 字体2]`（逐字混用）。

## 采集效果

`effect=`（命令行 `--effect`）决定这页纸怎么到读者手里；`effect_strength` 0 很轻、1 校准值（默认）、2 很重；`effect_options` 改单个参数（如 `{"light": "lamp"}`、`{"age": 0.4}`）。

![同一页的六种采集效果](docs/images/effects.jpg)

| effect | 说明 |
|---|---|
| `auto` | 默认：生成的纸用 `print-scan`；用 `background` 自带照片时不加效果 |
| `print-scan` | 打印的格纸，手写后平板彩色扫描 |
| `scan` / `scan-gray` / `scan-bw` | 平板扫描：彩色 / 灰度 / 黑白 |
| `adf` | 一体机自动进纸扫描 |
| `mfp-pdf` | 办公一体机扫成 PDF 的 200 dpi 灰度效果 |
| `scan-app` / `-gray` / `-bw` | 手机扫描 App 的“增强”效果 |
| `phone` | 手机拍照：透视、纸张微拱、桌面、光照不均、偶有手影 |
| `phone-flash` / `phone-night` | 开闪光灯 / 夜里台灯下 |
| `phone-wechat` | 拍照后经聊天软件发送（缩图并再压一次 JPEG） |
| `photocopy` | 复印件再扫描 |
| `fax` | 传真 |
| `aged` | 发黄的旧文件 |
| `augraphy` | 直接用 [Augraphy](https://github.com/sparkfish/augraphy) 的默认流水线（可选；也可用 `effect_options={"augraphy": ["InkBleed", ...]}` 或 `--augraphy InkBleed` 在任意效果上叠加单个 Augraphy 步骤） |
| `none` | 不加效果，输出干净的数字页面 |

内置 NumPy/OpenCV 效果在相同环境下可用固定种子复现。第三方 Augraphy 管线不保证逐像素一致。`fmt="auto"`（默认）下，`scan-bw`、`fax` 和 `none` 存成 PNG，其余存成 JPEG，并沿用“设备”自己的压缩质量，不会再压缩一遍。`pdf=True`（命令行 `--pdf`）另存一个多页 PDF，页面保持纸张的实际尺寸。

## 你自己的笔迹

给 Handright 一些你写的字，它就用你的字来写；你没写过的字，从你写过的部件拼出来（“氵”取自“消”，“皮”取自“被”，拼成“波”），拼不出来的才用字体代替，并告诉你是哪些字。

![替身写手：写过的样本、拼出来的字、以及同一个字在原字体里的样子](docs/images/hand_demo.jpg)

<sub>为了不用任何人的真实笔迹，这张图用测试字体扮演一个“替身写手”：给它 300 个常用字当样本，第二行是它从没写过、由部件拼出来的字（挑选），每个字下面写着部件取自哪些字；第三行是同一个字在原字体里的样子，用来对比。样本生成见 [`examples/personal_hand.py`](examples/personal_hand.py)，对照图由 [`examples/gallery.py`](examples/gallery.py) 绘制。</sub>

收集样本有两种方式，可以混用：

```console
# 1. 采样纸：打印、手写、拍照
handright hand init ~/my-hand
handright hand sheet ~/my-hand --chars auto -o sheet.pdf
handright hand ingest ~/my-hand photo.jpg        # 然后看 review 图，删掉坏样本
handright hand plan ~/my-hand --target essay.txt # 下一张该写哪些字

# 2. 已有的手写照片（笔记、信）
handright hand segment notes.jpg --work-dir seg  # 看 seg/contact.png，逐个框核对
handright hand label ~/my-hand --session seg --line "L1=轻轻的 我 走了，正如 我 轻轻的 来；"
handright hand habits ~/my-hand                  # 从成句的照片学到的排字习惯

# 用你的笔迹写
handright -f essay.txt -o out/ --hand ~/my-hand
```

照片切字要人或 agent 逐个框核对：框里的字缺了偏旁（“假”只剩“叚”，看着像“段”）或多了半个字，就是切错了，先用 `segment-edit` 合并或拆开再标注；标注时也会自动检查相邻两个字的分界。标注成句的照片时词与词之间加空格，Handright 会顺便学你的字距、词距、字号起伏和行距。结果里的 `hand_coverage` 说明多少字来自你的样本、哪些是拼的、哪些仍然用了字体。详细步骤见[教程](docs/tutorial.md#个人笔迹)。

## 给 AI agent

- **MCP 工具**：`handwrite`、`list_options`、`fetch_font`，以及个人笔迹的 `hand_init`、`hand_sheet`、`hand_ingest`、`hand_segment`、`hand_label`、`hand_review`、`hand_remove`、`hand_stats`、`hand_habits`、`hand_plan`、`hand_synth_report`。
- **命令行**：`handright schema` 一次输出全部选项和预设（JSON）；渲染时加 `--json`，标准输出只有一个 JSON 对象，`--preview` 额外给出第 1 页缩略图和 100% 局部的路径。
- **文档**：Claude Code 技能 [`skills/handright/SKILL.md`](skills/handright/SKILL.md)，给改代码的 agent 的 [`AGENTS.md`](AGENTS.md)，给 LLM 的概览 [`llms.txt`](llms.txt)。
- **本地网页界面**：`handright gui`（只监听本机）。

## 隐私

- Handright 在本地运行，不上传任何东西；唯一会联网的是下载开源字体（命令行 `handright fonts --fetch` 或 MCP 工具 `fetch_font`）。
- 个人笔迹档案就是你每个字的图片，只保存在你指定的本地目录（例如 `~/my-hand`），不要提交到公开仓库。
- 让 AI agent（Claude Code 等）帮你核对、标注笔迹时，它看到的对照图和预览图会发送给该 agent 的模型服务；不想让笔迹离开本机，就自己看图、自己标注。
- 本仓库的示例图、测试和文档只使用合成样本、公版和自拟文本，不含任何人的真实笔迹或个人信息。

## 使用须知

请不要用它冒充他人笔迹，或伪造签名、证件、公文、作业和考试材料。

## 局限

- 字形来自字体或你的样本。系统里没有合适的中文字体就写不出来；同一个字反复出现时近看仍能看出相似。
- 笔画是沿着字形用笔重写的，不是真实的运笔轨迹，连笔和行草效果有限。
- 拼字只能补上一部分缺字：用 300 个字的样本测试，没写过的常用字大约四到五成能拼出来；个别拼出来的字会走样（例如部件切错），拼不出来的用字体代替并在结果里列出。
- 照片切字（`hand segment`）需要人或 agent 核对一遍：粘在一起的字可能切错。
- 涂改效果（划掉、乱涂）还在改进，乱涂有时会像一块墨团。部分 Augraphy 步骤的结果目前不能逐字节复现。
- 这是图像层面的模拟，不是真的纸和笔，放大细看或做图像取证可以分辨。
- 速度：A4、300 dpi 每页几秒；`dpi=150` 约快一倍，`jobs=0` 用上所有 CPU 核。
- 主要按简体横排中文调校；竖排、繁体标点（`punctuation_locale="zh-TW"`）、英文也能用。
- 格子纸（田字格、作文纸）上字号按字高定，偏宽的字体可能压到格线，可用 `grid_fill=0.7` 写小一点。

## 许可证

BSD 3-Clause，见 [LICENSE.txt](LICENSE.txt)。版权所有 © 2017–2023 Chenghui Li (Gsllchb)，© 2026 shoal-rat。

第三方组件和数据见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：Augraphy（MIT）、OpenCV（Apache-2.0）、scikit-image（BSD-3）、Pillow、NumPy、字频数据（rwstats，CC0；Unihan，Unicode License）；拼字用的部件拆分数据来自 amake/cjk-decomp（Apache-2.0）；纸张上印的标签字形取自 Noto Serif SC（SIL OFL 1.1）。仓库和发行包均不附带字体文件，`fonts --fetch` 下载的字体保留其 SIL OFL 1.1 许可。
