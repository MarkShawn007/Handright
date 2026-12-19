# Handright 教程

这份教程从装好 Handright 开始，一步步讲到用你自己的笔迹写一整篇文章。命令和代码都可以直接复制运行（需要的文件名换成你自己的）。

- [准备](#准备)
- [第一页：write()](#第一页write)
- [文本的写法](#文本的写法)
- [纸张](#纸张)
- [书写：风格、笔、墨水、字体](#书写风格笔墨水字体)
- [采集效果](#采集效果)
- [作为库使用：Template 与 handwrite()](#作为库使用template-与-handwrite)
- [个人笔迹](#个人笔迹)
- [可复现：随机种子](#可复现随机种子)
- [性能](#性能)
- [命令行、MCP 与网页界面](#命令行mcp-与网页界面)
- [排错](#排错)

## 准备

安装（Python 3.9 及以上）：

```console
python -m pip install "handright-unified @ git+https://github.com/MarkShawn007/Handright.git@integration/unified-handright"
```

然后检查环境：

```console
handright doctor
```

它会列出 Pillow、NumPy、Augraphy、OpenCV 的版本，默认字体，并试着渲染两个字；有问题会给出具体的修复建议。命令行里的 `handright` 和 `python -m handright` 是一回事，如果 `handright` 不在 PATH 上就用后者。

**字体。** Handright 不自带字体，字形来自你电脑上的中文字体。`handright fonts` 按“像不像手写”排序列出已安装的中文字体，`*` 是默认会用的那个。没有手写字体时：

```console
handright fonts --fetch lxgw-wenkai
```

可下载的还有 `ma-shan-zheng`、`zhi-mang-xing`、`long-cang`、`liu-jian-mao-cao`，都是 SIL OFL 1.1 许可的免费字体，存放在用户数据目录（`HANDRIGHT_DATA_DIR` 可改）。

`font=` 可以是：

- 字体文件路径：`"~/fonts/my.ttf"`；`.ttc` 里的第二个字体写成 `"x.ttc#1"`；
- 已安装字体的名字（`handright fonts` 第一列）：`"HanziPen SC"`；
- 可下载字体的键名：`"lxgw-wenkai"`；
- 一个列表：逐字随机混用，像换着笔写。

环境变量 `HANDRIGHT_FONT` 设定默认字体。主字体缺的字会自动找一个已安装的字体补上，并在 `warnings` 里说明；想自己指定就传 `fallback_fonts=`。

## 第一页：write()

`handright.write()` 一次完成选纸、排版、书写和采集：

```python
from handright import write

text = "　　这几天心里颇不宁静。今晚在院子里坐着乘凉，忽然想起日日走过的荷塘。"
result = write(text, paper="lined", style="casual", seed=7)

result.pages        # PIL 图片列表，一页一张
result.seed         # 7；不传 seed 时是随机的，同样会记在这里
result.warnings     # 例如“某某字体没有这个字，用了另一个字体”
result.settings     # 所有选项最终取的值（JSON 可序列化）
saved = result.save("out/", pdf=True)
print(saved["pages"], saved["pdf"])
```

`save(out)` 的 `out` 可以是目录（`out/page001.jpg`……）、带 `{n}` 的文件名模式（`"out/p{n:02d}.png"`）、单个文件名，或者 `.pdf`（只写 PDF）。`fmt="auto"` 时，经过扫描、拍照等会产生 JPEG 的效果就存 JPEG，并沿用效果自己的压缩质量；否则存 PNG。也可以指定 `fmt="png"`。

只想要文件，用 `write_files()`，它返回一个 JSON 可序列化的字典：

```python
from handright import write_files

info = write_files("床前明月光，疑是地上霜。", out="out/", pdf=True,
                   paper="manuscript-400", preview=True)
print(info["pages"], info["seed"], info["preview"]["detail"])
```

`preview=True` 额外在临时目录里写一张第 1 页的缩略图和一张 100% 局部图，方便看效果。

同样的事用命令行：

```console
handright "床前明月光，疑是地上霜。" -o out/ --paper manuscript-400 --pdf
handright -f essay.txt -o out/ --json --preview
echo "你好" | handright - -o out/
```

`--json` 让标准输出只有一个 JSON 对象（`ok`、`pages`、`pdf`、`seed`、`warnings`、`settings`、`timing`），日志走标准错误；出错时是 `{"ok": false, "error": ..., "hint": ...}`，退出码 2 表示参数错误、1 表示运行错误。

## 文本的写法

- `\n` 换行；空一行就是空一行。
- 段首用两个全角空格 `"　　"` 缩进，和中文作文一样；格子纸上占两格。
- `\f`（换页符）强制换页。
- 一行开头有 4 个以上空白（全角空格算 1 个，半角空格算半个）时，这一行按落款处理，靠右写。署名、日期这样写：

```python
text = ("　　此致\n敬礼\n"
        "　　　　　　　　张三\n"
        "　　　　　　　　2026年10月27日")
```

- 标点会避开行首（“，”“。”等不会出现在行首，“（”“《”等不会留在行尾），必要时挤进行尾，和手写习惯一致。
- 词间距：`word_gap=0.3` 在词与词之间多留 0.3 个字高的空。词的边界来自文本里的 U+200B（零宽空格），装了 jieba 时用 jieba 分词，否则用简单的规则。不换行空格（U+00A0）和连接符（U+2060）连接的内容不会被拆到两行。

## 纸张

```python
from handright import write

result = write("床前明月光，疑是地上霜。", paper="tianzige", size="A5",
               orientation="landscape", dpi=300)
```

- `paper`：`lined`（默认）、`lined-margin`、`letter`、`grid`、`tianzige`、`mizige`、`manuscript-300`、`manuscript-400`、`manuscript-500`、`dotted`、`english`、`cornell`、`blank`、`none`。`handright papers` 列出每种纸的说明。
- `size`：`A4`（默认）、`A5`、`B5`、`16K`、`Letter`、`Legal`，或 `"148x210"`（毫米）。
- `dpi`：默认 300，50–1200。
- 字号默认按纸张自动定：横线本上字落在线上、格子纸上一格一字，并按所用字体实际的字面大小调整。要指定就传 `font_size=`（像素）。

**纸张选项** `paper_options`（命令行 `--paper-opt KEY=VALUE`，可重复）：

| 选项 | 取值 |
|---|---|
| `edge` | `cut`（默认）、`torn`（从本子上撕下来的毛边）、`perforated`（撕页本的齿孔边）、`punched`（活页孔） |
| `edge_side` | `auto`、`left`、`right`、`top`、`bottom` |
| `fold` | `None`、`half`（对折过）、`tri`（三折过） |
| `color` | `copy`、`cream`（护眼纸）、`zuowen`、`recycled`、`newsprint`，或 `(r, g, b)` |
| `texture` | 纸纹强度，0 是完全平整 |
| `rule_color` / `rule_opacity` | 印刷颜色（`blue-grey`、`green`、`red`、`grey`……）和浓淡（0–1） |
| `line_pitch_mm` / `cell_mm` | 横线间距 / 格子大小 |
| `margin_rule` | 横线本加红色边线 |
| `template_details` | `False` 去掉页眉里的 No./Date、班级/姓名等字段 |

```python
result = write(text, paper="lined",
               paper_options={"edge": "torn", "fold": "half",
                              "color": "cream"})
```

```console
handright -f note.txt -o out/ --paper lined --paper-opt edge=torn --paper-opt fold=half
```

多页文档每页用一张不同的纸（纹理、印刷偏差都不同），由种子决定。

**写在你自己的纸上。** `background=` 给一张空白纸的照片或扫描件（路径或 PIL 图片），就写在它上面。这时 `effect="auto"` 不再加采集效果（它本来就是照片），保存时沿用原 JPEG 的压缩方式。字号和页边距按图片大小估计，可以用 `font_size`、`left_margin` 等调整。

```python
result = write(text, background="blank_page.jpg", font_size=60)
```

**单独生成纸张。** `handright.paper` 模块可以只生成空白纸：

```python
from handright import handwrite, paper
from PIL import ImageFont

sheet = paper.make("manuscript-400", seed=7)
sheet.image.save("blank_400.png")
font = ImageFont.truetype("path/to/font.ttf", 80)
template = sheet.template(font)          # 字号按这种纸和这个字体算好
pages = list(handwrite("床前明月光，疑是地上霜。", template, seed=7))
```

`sheet.geometry` 里有每条线、每个格子的像素位置，`sheet.layout` 是对应的 `Template` 参数。

## 书写：风格、笔、墨水、字体

| 选项 | 默认 | 说明 |
|---|---|---|
| `style` | `casual` | `neat`、`casual`、`messy`、`rushed`、`default`；一次设定所有随机程度 |
| `pen` | `ballpoint` | `gel`、`fountain`、`pencil`、`font`（保留字体原本的轮廓） |
| `ink` | `blue-black` | 墨水名（`handright inks`）或 `"#223355"`；也认“黑色”“蓝黑” |
| `typo_rate` | 0 | 每个字写错后划掉重写的概率，0.005–0.02 比较自然 |
| `persona` | 无 | 任意名字。同一个名字每次都有同样的个人小习惯，两个人用同一个字体也能写得不一样 |
| `layout` | 按纸张 | `flow`（随写随排）或 `grid`（一格一字） |
| `vertical` | `False` | 竖排，从右往左。目前只在 `blank`、`none` 或自带背景上排得对，格子纸和横线纸上不对齐 |
| `font_size` | 按纸张 | 字号，像素 |

`style` 决定所有 `*_sigma` 参数的默认值。`neat` 和 `casual` 里会有少量涂改（每千字约 1 处和 3 处），`default` 没有；`typo_rate` 或 `correction_rate`（每千字处数）可以单独调。

其余任何 `Template` 参数都可以直接传给 `write()`，命令行用 `--set KEY=VALUE`（值按 JSON 解析）：

```python
result = write(text, slant=0.1, word_gap=0.3, pen_width=0.5,
               correction_rate=5)
```

```console
handright "你好" -o out/ --set slant=0.1 --set pen_width=0.5
```

`handright schema` 列出全部参数和默认值。常用的几个：

| 参数 | 说明 |
|---|---|
| `slant` | 整体倾斜，0.1 约 6° |
| `pen_width` | 笔迹宽度，毫米（圆珠笔默认 0.30） |
| `stroke_width` | 在笔迹宽度上再加粗（正）或减细（负），像素 |
| `speed` / `fatigue` | 书写速度（0 认真 … 1 赶），越写越快的程度 |
| `char_gap` / `word_gap` | 字间距 / 词间距，字高的倍数 |
| `tightness` | 0：每个字占满一格（8.x 的样子）；1：按墨迹紧挨着排 |
| `grid_fill` | 格子纸上字占格子高度的比例 |
| `procedural_punctuation` | `True`（默认）时 。，、：；“”——…… 用笔画出来，而不是用字体的标点 |
| `punctuation_locale` | `zh-CN`（默认）或 `zh-TW`（标点居中） |
| `correction_rate` | 涂改，每千字处数 |

## 采集效果

真实的手写件总要经过某个设备才到读者手里。`effect=` 选这个设备：

| effect | 什么样 |
|---|---|
| `auto`（默认） | 生成的纸用 `print-scan`；自带 `background` 时不加 |
| `print-scan` | 打印的格纸（格线有激光墨粉颗粒），手写，平板彩色扫描 |
| `scan`、`scan-gray`、`scan-bw` | 平板扫描：轻微歪斜、扫描盖和纸边阴影、玻璃灰尘 |
| `adf` | 自动进纸扫描：衬板颜色、固定位置的竖条纹 |
| `mfp-pdf` | 办公一体机扫成 PDF：200 dpi 灰度 JPEG（配合 `pdf=True`） |
| `scan-app`、`scan-app-gray`、`scan-app-bw` | 手机扫描 App 的“增强”：提白、加对比、矫正残差 |
| `phone` | 手机拍照：透视、纸张微拱、桌面、光照不均、偶有手影 |
| `phone-flash`、`phone-night` | 闪光灯 / 夜里台灯 |
| `phone-wechat` | 拍照后经聊天软件发送，缩图并再压一次 |
| `photocopy` | 复印件再扫描：字发黑，浅格线断续，硒鼓脏污 |
| `fax` | 传真：二值化，浅格线消失 |
| `aged` | 旧文件：纸张泛黄、霉斑、墨迹褪色 |
| `none` | 不加，输出干净的数字页面 |

`effect_strength` 调整整体强度：0 几乎不变，1 是校准值，2 很重；所有幅度都有上限，不会出现不可能的设备。`effect_options`（命令行 `--effect-opt KEY=VALUE`）改单个参数，例如：

```python
result = write(text, effect="phone",
               effect_options={"light": "lamp", "desk": "wood",
                               "hand_shadow_p": 0.0})
result = write(text, effect="scan", effect_options={"age": 0.4,
                                                    "skew_deg": 1.0})
```

常用参数：`skew_deg`（扫描歪斜）、`dust`（玻璃灰尘量）、`jpeg_quality`（整数或 `[lo, hi]`，`None` 不压缩）、`show_through`（背面字迹透过来的强度）、`back_written`（背面写了字的概率）、`desk`（`white`、`grey`、`wood`、`dark`）、`light`（`daylight`、`lamp`、`flash`）、`camera_pitch_deg`、`sheet_curl`、`age`、`toner`。全部参数和说明：`handright effects --json`，或 `handright.effects.describe()`。

效果对同一个种子是确定的：扫描仪的色调、玻璃上的灰尘、复印机硒鼓上的脏点在一份文档的每一页都相同，而歪斜、阴影、噪声每页不同。

**给任意图片加效果。** `handright.effects` 也能处理别的图片：

```python
from PIL import Image
from handright.effects import Effect, apply_effect

page = Image.open("page001.png")
photo = Effect("phone", strength=0.8)(page, seed=7)
copy = apply_effect(page, "photocopy", seed=7, jpeg_quality=80)
photo.save("photo.jpg", quality=92)
```

## 作为库使用：Template 与 handwrite()

`write()` 是在 `Template` 和 `handwrite()` 之上的一层。直接用它们可以完全控制页面，8.x 的代码也照常运行：

```python
from PIL import Image, ImageFont
from handright import Template, handwrite

template = Template(
    background=Image.new("RGB", (1240, 1754), "white"),
    font=ImageFont.truetype("path/to/font.ttf", 60),
    line_spacing=90,
    left_margin=100, top_margin=100, right_margin=100, bottom_margin=100,
    style="casual",          # 9.0 新增，均为关键字参数
    pen="gel",
    ink="black-gel",
)
for i, page in enumerate(handwrite("我能吞下玻璃而不伤身体。", template,
                                   seed=1, effect="scan")):
    page.save("page{}.png".format(i))
```

- 前 18 个参数（`background` 到 `features`）保持 8.x 的位置和含义，`get_xxx()` / `set_xxx()` 也都还在；新参数只能用关键字传。
- 所有长度单位是像素。`*_sigma` 留空（`None`）时由 `style` 按字号给出。
- `background` 可省略，默认是 300 dpi 的白色 A4（2480×3508）。`font` 可以是 PIL 字体、字体路径（此时用 `font_size=`）或它们的列表。
- `handwrite(text, template, seed=None, mapper=map, *, effect=None)` 返回页面的可迭代对象。`template` 也可以是一组 `Template`，按页循环使用（比如奇偶页不同）。`effect` 是预设名或 `handright.effects.Effect`。
- 没有纸张纹理时，可以用 `paper.make(...).template(font)` 或 `Template.from_paper(sheet, font)` 得到写在生成纸张上的模板。
- `Template.parameters()` 返回所有参数的说明。

排版参数的含义：

![排版参数示意](images/params_visualizing.png)

`Template` 的默认值和 `write()` 不同：`Template` 默认 `style="default"`（不加涂改）、黑色墨水、白纸、不加效果；`write()` 默认 `casual`、蓝黑圆珠笔、横线本、`print-scan`。从 8.x 升级时的差别见[迁移指南](migration-9.md)。

## 个人笔迹

个人笔迹存放在一个**档案目录**里（`profile.json` 加 `glyphs/` 下每个样本一张 PNG）。档案只在本地，你指定在哪里就在哪里；Handright 不上传任何东西。拿档案写字时，档案里有的字用你的样本，没有的先尝试用你写过的部件拼出来，再不行才用字体。

收集样本有两条路，可以混用：

1. **采样纸**：Handright 打印一张带格子和定位标记的纸，你照着写，拍照导入。每个字的位置是已知的，最准确。
2. **已有的手写照片**：笔记、信、作业的照片。Handright 找出每个字的框，你（或 AI agent）看一眼对照表，打出每行的文字，样本就归档了。还能顺便学到你排字的习惯。

下面的命令都可以用 `handright hand ...` 或 `python -m handright.hand ...` 运行，都支持 `--json`。

### 路线一：采样纸

```console
handright hand init ~/my-hand --name 我的字
handright hand sheet ~/my-hand --chars auto --target essay.txt -o sheet.pdf
```

`--chars auto` 自动挑一页要写的字：先是 `--target`（或 `--target-text`）里出现的字，再是常用标点、数字和高频字，最后是常用字的第二、第三种写法（让重复的字不完全一样）。也可以自己给：`--chars "春夏秋冬"`，`--repeats 2` 每个字写两格。默认 A4、20 mm 格子，一页 64 字。

**写和拍：**

- 按 100% 比例打印，不要“适合页面”缩放。
- 用平时写字的黑色或蓝色笔，每个字写在格子中央，不要碰到格线；标点写在格子里的虚线小框里。
- 按平时的速度和大小写，不要描红，也不要刻意写成书法。
- 拍照时纸放平，四角的定位标记都要拍进去；用扫描仪扫也可以（加 `--scan`）。

```console
handright hand ingest ~/my-hand photo.jpg
```

导入后会在 `~/my-hand/review/` 下生成两张图：`<ID>-review.png` 是新样本的对照表（每格标着“字#序号”和质量分），`<ID>-overlay.jpg` 是在原照片上标出的格子（绿色已收入，橙色有疑问，灰色是空格）。看一遍，把写错、切坏、糊掉的删掉：

```console
handright hand review ~/my-hand --max-quality 0.6   # 只看质量分低的
handright hand remove ~/my-hand '字#2'              # 删掉“字”的第 3 个样本
handright hand remove ~/my-hand --source sheet:bws4t1   # 删掉整张纸的样本
```

同一张纸重新拍照再导入，会替换之前从这些格子切出的样本（`--no-replace` 保留旧的）。定位标记读不出来时，用 `--sheet-id` 指定纸上印的 ID。

**下一张写什么：**

```console
handright hand plan ~/my-hand --target essay.txt --lang zh
handright hand stats ~/my-hand
```

`plan` 说明目标文本还缺哪些字、哪些缺字已经能拼出来、再写几张能覆盖日常文字的多少，以及接下来每一张的内容。然后再 `hand sheet --chars auto` 打印下一张，如此循环：

```
init → sheet → 写、拍 → ingest → review / remove → plan → sheet → …
```

### 路线二：已有的手写照片

```console
handright hand segment notes.jpg --work-dir seg
```

它在 `seg/` 下生成 `contact.png`（按行排列的每个框，框下标着 `L1-1`、`L1-2`……；框多时分成 `contact-1.png`、`contact-2.png`……）、`overlay.png`（框画在原照片上）和 `session.json`。照片是横着或倒着拍的会自动转正，也可以用 `--rotate 90` 指定；知道有几行可以加 `--expected-lines`。

**先逐个核对框，再标注。** 自动切字最常见的错误是把一个字切开，或者把相邻字的一笔切进来。看 `contact.png` 时，把每个框和它应该是的字对照一遍：

- 框里的字缺了偏旁或部件：比如“假”只剩右边的“叚”，看起来像“段”；“明”只剩“月”。说明左边的“亻”“日”被切成了单独的框（通常就是前一个框），用 `--merge` 合并。
- 框里多了一笔或半个字：两个字粘在一个框里，用 `--split L3-6=2` 拆开。
- 框里是污点、格线或桌面：标成 `?` 跳过。

用 `segment-edit` 修好再标注（下面的编号只是例子，换成你在 `contact.png` 上看到的）。合并后保留第一个框的编号，拆开的框编号变成 `L2-6a`、`L2-6b`；`contact.png` 会重新生成，再看一遍：

```console
handright hand segment-edit seg --merge L1-4,L1-5
handright hand segment-edit seg --split L2-6=2
```

切坏的框直接标注会把错的字形存进档案：“叚”被当成“假”入库后，以后写“假”都会缺一半。

**标注。** 看 `contact.png`，逐行打出每个框里的字，标点也算一个框。词与词之间加一个空格（空格不占框，见下面的“排字习惯”）：

```console
handright hand label ~/my-hand --session seg \
    --line "L1=老王 从 学校 骑车 去 上班。" \
    --line "L2=今天 天气 很 好，我们 去 公园。"
```

- 看不清的框写 `?`，会被跳过。
- 单独改一个框：`--box L1-3=家`。
- `label` 也接受 `--merge` 和 `--split`，效果和先 `segment-edit` 一样。
- 某行字数和框数对不上时，那一行不会入库，并提示原因；确认无误后加 `--force-line L2`（或 `--force`）按形状对齐。转写看起来整体错位的行（`suspect_lines`）也不会入库。
- 标注也可以写成 JSON：`--labels '{"lines": {"L1": "..."}, "boxes": {"L1-3": "家"}, "merge": [["L2-4", "L2-5"]], "split": {"L3-6": 2}}'`。
- 同一个框重新标注会替换之前的样本，所以标错了重新标一次即可。

入库后看 `seg/labelled.png` 核对一遍，有问题用 `hand remove` 删掉。

**排字习惯。** 单字样本只教字形；成句的照片还能教 Handright 你怎么排字：字与字、词与词之间留多少空，字的大小起伏多大，字在行上怎么上下浮动，行距多大。`label` 在入库的同时就会从完整入库的行里学这些（`--no-habits` 关闭）；转写里的空格标出词的边界，没有空格就只学字距、不学词距。像字表那样字与字隔得很开的行不算成句，不参与学习。

```console
handright hand habits ~/my-hand            # 学到了什么，来自哪些照片
handright hand habits ~/my-hand --clear    # 忘掉（--source 只忘掉某一张照片的）
```

习惯保存在档案里，每张照片单独记录、按字数加权合并；同一张照片重新标注会重新测量，不会重复计算。之后用这个档案写字时，没有手动设置的字距、词距、字号起伏、基线浮动和行距参数都按你的习惯来（`hand_habits=False` 关闭）。

### 拼出没写过的字

一篇文章用到的字远多于档案里的字，但大多数汉字由少数部件组成（“女”在 好、妈、她、姐 里，“氵”在 河、洗 里）。档案缺某个字时，Handright 按部件拆分数据找到它的组成，从你写过的、含有这些部件的字里把部件切出来，按参考字体的位置、并参考你自己的比例拼起来。笔画全部来自你的样本，不重新画。

- 部件优先取自同一位置的写法（“姐”左边的“女”取自“好”的左边），所以 亻 氵 讠 这类偏旁形态是对的。
- 切得不干净或不像该部件的不用；拼不出来的字用字体代替。
- 拼好的字缓存在档案的 `.synth-cache/` 下。

查看哪些字能写：

```python
import os
from handright.hand import HandProfile, synth

profile = HandProfile(os.path.expanduser("~/my-hand"))
report = synth.report(profile, "春风又绿江南岸")
print(report["totals"])          # written / synthesized / fallback 各多少
for char, info in report["chars"].items():
    if info["status"] == "fallback":
        print(char, info["missing_components"])   # 写哪些字能补上
synth.review_sheet(profile, "春风又绿江南岸").save("synth.png")
```

`missing_components` 指出缺的部件以及含有它的常用字，把这些字加进下一张采样纸即可。`hand plan` 在规划时已经考虑了拼字（`--no-synth` 关闭）。MCP 里对应的是 `hand_synth_report` 和 `hand_review`（`synthesized=true`）。

### 用自己的笔迹写

```console
handright hand render ~/my-hand "夜来风雨声，花落知多少。" -o preview.png --compare
handright -f essay.txt -o out/ --hand ~/my-hand --json
```

`hand render` 只画一行文字的预览，`--compare` 同时输出一张不用档案的对照图。正式出稿用 `--hand`，其余选项（纸张、效果……）照常可用。Python 里是 `write(text, hand="~/my-hand")`。

结果里的 `hand_coverage`：`hand_share` 是直接用你的样本写的字（按出现次数）的比例，`own_share` 再加上拼出来的字，`font_chars` 是仍然用字体写的字（笔画出来的标点不算在内）；`warnings` 也会列出这些字，并提示下一步该写什么。用来补缺的字体会按你的笔迹调整粗细、大小和倾斜（`hand_match=False` 关闭），不拼字用 `hand_synthesize=False`。

### 隐私

- 档案、采样纸照片、`seg/` 目录都只在你的电脑上；除了 `handright fonts --fetch` 下载字体，Handright 不联网。
- 不要把档案或照片提交到公开仓库。
- 让 AI agent 帮你核对、标注时，它查看的对照图（`contact.png`、review 图）会发送给它所用的模型服务。不想让笔迹离开本机，就自己看图、自己标注。

## 可复现：随机种子

- `seed` 可以是整数或字符串。不传时随机生成，结果里的 `result.seed`（命令行 `--json` 输出里的 `seed`）记下了它。
- 同样的文本、种子、选项、字体文件和 Handright 版本，得到逐像素相同的页面，与 `jobs` 并行与否无关。不同版本的 Handright（以及 Pillow/FreeType）之间不保证一致。
- 每页的纸张、每页的采集效果都由同一个种子派生，所以多页文档整体可复现。
- `handwrite()` 的 `seed` 可以是任意可哈希的值；`None` 每次不同。Handright 不会改动全局的 `random` / `numpy.random` 状态。

## 性能

- A4、300 dpi，带 `print-scan` 效果，一整页字大约 2–4 秒；`effect="none"` 约省三分之一。时间主要花在逐字重描和采集效果上。
- `dpi=150` 大约快一倍，适合预览。
- `jobs=0`（命令行 `--jobs 0`）用所有 CPU 核并行渲染页面，结果和串行完全相同。在脚本里并行时，入口代码要放在 `if __name__ == "__main__":` 下（macOS 和 Windows 用 spawn 启动子进程，会重新导入你的脚本）：

```python
from handright import write

if __name__ == "__main__":
    text = open("essay.txt", encoding="utf-8").read()
    write(text, jobs=0, seed=1).save("out/")
```

- 用 `Template` 时，传 `mapper=pool.map` 达到同样目的（`Template` 和 `Effect` 都可以序列化）。
- 第一次运行会扫描系统字体并缓存（`HANDRIGHT_CACHE_DIR`）；字形分析结果也缓存在磁盘上，同一个字体第二次起更快。
- 用个人笔迹时，拼字的结果缓存在档案目录里。

## 命令行、MCP 与网页界面

| 命令 | 作用 |
|---|---|
| `handright TEXT -o DIR` | 渲染（等同 `handright render`） |
| `handright fonts` / `papers` / `styles` / `inks` / `pens` / `effects` | 列出可选项，加 `--json` 输出 JSON |
| `handright schema` | 全部选项、预设、Template 参数，JSON |
| `handright doctor` | 检查安装 |
| `handright mcp` | 以 stdio 方式运行 MCP 服务 |
| `handright gui` | 打开本地网页界面（只监听本机） |
| `handright hand ...` | 个人笔迹：`init`、`sheet`、`ingest`、`segment`、`segment-edit`、`label`、`review`、`remove`、`stats`、`habits`、`plan`、`render` |

**MCP。** 注册到 Claude Code：

```console
claude mcp add handright -- /path/to/.venv/bin/python -m handright mcp
```

其他客户端：`{"mcpServers": {"handright": {"command": "python", "args": ["-m", "handright", "mcp"]}}}`。工具 `handwrite` 返回图片路径、种子、警告和第 1 页预览图（`detail=true` 再加一张 100% 局部）；没有指定 `output_dir` 时，图片存到服务工作目录下的 `handwriting/`，不可写时存到 `~/Documents/Handright/`（`HANDRIGHT_OUTPUT_DIR` 可改）。`list_options` 列出字体、纸张、效果等；个人笔迹工具和上面的 `hand` 命令一一对应。Claude Code 的使用方法见 [`skills/handright/SKILL.md`](../skills/handright/SKILL.md)。

**环境变量：** `HANDRIGHT_FONT`（默认字体）、`HANDRIGHT_FONT_DIRS`（额外的字体目录）、`HANDRIGHT_DATA_DIR`（下载字体的存放位置）、`HANDRIGHT_CACHE_DIR`（缓存）、`HANDRIGHT_OUTPUT_DIR`（MCP 输出目录）。

## 排错

- **先跑 `handright doctor`。** 它会给出缺什么、怎么装。
- **“某某字体没有 X 这个字”**：主字体缺字，Handright 已自动用别的字体补上；不满意就传 `fallback_fonts=` 或换一个字更全的字体。
- **`LayoutError`**：字号比行距大、页边距太宽，或者纸放不下。减小 `font_size` 或页边距，或换大一点的纸。
- **字太小 / 太大**：在横线纸和格子纸上字号是自动算的；传 `font_size=` 覆盖，但不能超过行距或格子。
- **竖排在格子纸上对不齐**：目前竖排只适合 `blank`、`none` 或自带背景。
- **采样纸导入失败**：确认四角定位标记都在照片里、纸是平的、按 100% 打印；标记看不清时用 `--sheet-id`，扫描件加 `--scan`。
- **照片切字切错**：用 `segment-edit` 或 `label` 的 `--merge` / `--split` 修正；字很小时拍近一点。
