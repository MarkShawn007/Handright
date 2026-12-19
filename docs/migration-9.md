# 从 8.x 升级到 9.0

8.2 的常规调用可直接运行，但同样的代码画出来的页面不一样：9.0 用笔重描字形、用笔画出标点、按真实墨水叠加颜色，随机程度也换了一套模型。这份文档说明哪些照旧、哪些变了，以及怎样找回 8.x 的样子。

（English summary at the end.）

## 安装与依赖

| | 8.2 | 9.0 |
|---|---|---|
| Python | ≥ 3.8 | ≥ 3.9 |
| Pillow | ≥ 8.3.2 | ≥ 9.1（测试到 13） |
| 新增依赖 | | NumPy ≥ 1.22、OpenCV ≥ 4.5、scikit-image ≥ 0.18、Augraphy ≥ 8.2（只在选用它的效果时加载） |
| 安装 | `pip install handright` | 从 GitHub 安装，见 [README](../README.md#安装) |

整合版发行名为 `handright-unified`，模块名和命令仍是 `handright`。请在新环境安装，避免与 `handright`、`handrightbeta` 写入同一模块目录。

## 从两个扩展分支迁移

- 8.3：把第 18 个参数之后的扩展改为关键字。主轴扰动 `perturb_stretch_sigma` 为比例，长度变化限制在 ±15%；`perturb_thickness_sigma` 为像素半径的标准差，`stroke_width` 为统一半径偏移（−32 至 32 像素）。三者默认 0。正值加粗，负值变细；过大的负偏移可能令细笔画不可见。
- 8.7.1：`strikethrough_probability` 为横排中文逐字概率，取值 0–1，其非零值优先于 `typo_rate`。宽度、宽度扰动、长度扰动分别为 `strikethrough_width`、`strikethrough_width_sigma`、`strikethrough_length_sigma`（px），`strikethrough_angle_sigma` 单位为度。默认不启用 8.7 斜线，v9 的风格策略仍按模板生效。要禁用全部涂改，同时设置 `correction_rate=0`。墨深使用 v9 的 `ink_depth_sigma`，数值没有逐像素等价关系。
- `handwrite(text, tpl, export_pdf=True)` 返回已回到开头的 `BytesIO`；再传 `save_to_file=True, file_path="out/pages.pdf"` 写入文件并返回 `None`。空 PDF 抛出 `ValueError` 并保留原文件。普通图片调用仍返回可迭代对象。多页可用 `\f` 分隔。
- 新参数也可从 `write(..., stroke_width=0.3)`、CLI 的 `--set stroke_width=0.3` 和 MCP 的 `template` 对象传入。使用相同字体文件、版本、依赖、配置和随机种子做对照；跨版本像素不同是预期行为。

## 照旧可用

- `Template` 的前 18 个参数保持 8.x 的位置、名字和含义：`background, font, line_spacing, fill, left_margin, top_margin, right_margin, bottom_margin, word_spacing, line_spacing_sigma, font_size_sigma, word_spacing_sigma, start_chars, end_chars, perturb_x_sigma, perturb_y_sigma, perturb_theta_sigma, features`。按位置传参照样可以。
- 每个参数的 `get_xxx()` / `set_xxx(value)` 方法和 `get_size()`；`set_xxx()` 不带参数时恢复默认值。
- `handwrite(text, template, seed=None, mapper=map)`：返回页面的可迭代对象；`template` 可以是一组 `Template`，按页循环；`mapper=Pool().map` 并行渲染。
- `Feature.GRID_LAYOUT`，等同于新参数 `layout="grid"`。
- 异常 `Error`、`LayoutError`、`BackgroundTooLargeError`（不再抛出，背景大小没有限制了）。
- 背景图片的模式：`"1"`、`"L"`、`"RGB"`、`"RGBA"`、`"CMYK"` 都可以，输出与背景同模式。
- `release_font_resource()` 还在，但什么也不做并给出 `DeprecationWarning`：`Template` 现在可以直接序列化给子进程。

下面这段 8.x README 里的代码在 9.0 里照常运行：

```python
from PIL import Image, ImageFont
from handright import Template, handwrite

text = "我能吞下玻璃而不伤身体。"
template = Template(
    background=Image.new(mode="1", size=(1024, 2048), color=1),
    font=ImageFont.truetype("path/to/my/font.ttf", size=100),
)
images = handwrite(text, template)
for im in images:
    assert isinstance(im, Image.Image)
    im.show()
```

## 变了的地方

**默认值：**

| | 8.x | 9.0 |
|---|---|---|
| `background` | 必填 | 可省略，默认 300 dpi 白色 A4（2480×3508，RGB） |
| `font` | PIL 字体 | 也可以是字体路径（配 `font_size=`）或字体列表（逐字混用） |
| `*_sigma` 留空时 | 字号的固定比例（如 `font.size / 32`），`perturb_theta_sigma=0.07` | 由新参数 `style` 决定，默认 `"default"`（随机程度同 `casual`，不加涂改） |
| `start_chars` | `""` | `"“‘（《〈【〔「『［｛([{<"` |
| `end_chars` | 中英文常见标点 | 同上，加了 `〉〕」』…—～` 等 |
| 字形 | 字体位图，按笔画随机平移、旋转 | 用圆珠笔重新描（`pen="ballpoint"`），抗锯齿 |
| 标点 | 字体里的标点 | 用笔画出来（`procedural_punctuation=True`） |
| 叠色 | 直接填色 | `blend="subtractive"`：像墨水一样吸光，笔画交叉处更深，格线透过字迹 |
| 字距 | 每个字占满一格 | `tightness` 介于“占满一格”和“墨迹挨着墨迹”之间 |

**随机性：** 9.0 的字号、旋转、字距、基线、行倾斜等来自互相关联的过程（书写速度、疲劳、行的整体倾斜、左边距漂移），而不是每个字独立的噪声。同名的 `*_sigma` 参数还在，但含义细化了（例如 `font_size_sigma` 现在只是字号变化里“白噪声”的那一部分）。同一个种子在 8.x 和 9.0 里画出的页面不同。

**参数检查更严格：** 负的 sigma、超出 0–1 的 `tightness` 等会直接报 `ValueError`；未知的关键字参数报 `TypeError`。

## 新增的东西

`Template` 的新参数都只能用关键字传，完整列表和说明见 `Template.parameters()` 或 `handright schema`：

- **风格与速度**：`style`、`speed`、`fatigue`、`persona`、`persona_strength`
- **笔和墨水**：`pen`、`pen_width`、`ink`（`fill` 的别名，也接受墨水名）、`stroke_width`、`ink_depth_sigma`、`antialias`、`supersample`、`blend`、`dpi`
- **字形变化**：`char_rotation_sigma`、`slant`、`slant_sigma`、`warp_sigma`
- **排版**：`font_size`、`fallback_fonts`、`layout`、`grid_cell`、`vertical`、`align`、`tightness`、`char_gap`、`word_gap`、`letter_spacing`、`space_width`、`paragraph_spacing`、`paragraph_indent`、`baseline_drift_sigma`、`line_tilt_sigma`、`left_margin_sigma`、`grid_fill`、`grid_offset_sigma`
- **标点与涂改**：`procedural_punctuation`、`punctuation_locale`、`typo_rate`、`correction_rate`
- **个人笔迹**：`hand`、`hand_synthesize`、`hand_habits`、`hand_match`

`handwrite()` 新增关键字参数 `effect`（预设名或 `handright.effects.Effect`），给页面加扫描、拍照等效果。

新模块：`handright.write()` / `write_files()` / `options()` / `doctor()`（一次调用出图），`handright.paper`（生成纸张），`handright.effects`（采集效果），`handright.io`（保存图片和 PDF），`handright.fontfinder`（查找和下载字体），`handright.hand`（个人笔迹）；以及命令行 `handright`、MCP 服务 `handright mcp` 和网页界面 `handright gui`。用法见[教程](tutorial.md)。

## 找回 8.x 的样子

把 9.0 新加的处理关掉，并按 8.x 的公式给出各个 sigma：

```python
from PIL import Image, ImageFont
from handright import Template, handwrite


def v8_template(background, font, **kwargs):
    """A Template that writes like Handright 8.x (close, not identical)."""
    s = font.size
    values = dict(
        pen="font",                    # 字体轮廓，不用笔重描
        blend="normal",                # 直接填色
        antialias=False,               # 8.x 的硬边
        procedural_punctuation=False,  # 用字体里的标点
        tightness=0.0,                 # 每个字占满一格
        start_chars="",
        end_chars="，。》？；：’”】｝、！％）,.>?;:]}!%)′″℃℉",
        line_spacing_sigma=s / 32, font_size_sigma=s / 64,
        word_spacing_sigma=s / 32, perturb_x_sigma=s / 32,
        perturb_y_sigma=s / 32, perturb_theta_sigma=0.07,
        # 9.0 才有的随机项全部关掉
        warp_sigma=0, char_rotation_sigma=0, slant_sigma=0,
        baseline_drift_sigma=0, line_tilt_sigma=0, left_margin_sigma=0,
        ink_depth_sigma=0,
    )
    values.update(kwargs)
    return Template(background=background, font=font, **values)


template = v8_template(Image.new("RGB", (2480, 900), "white"),
                       ImageFont.truetype("path/to/font.ttf", 90),
                       line_spacing=130, left_margin=150, right_margin=150,
                       top_margin=60)
page = next(iter(handwrite("我能吞下玻璃而不伤身体。", template, seed=5)))
```

这样得到的页面和 8.x 观感接近，但不会逐像素相同：排版算法和随机数的取法都换了。

![同一个 Template：8.x 观感与 9.0 默认值](images/v8_vs_v9.jpg)

## 推荐的升级方式

如果你原来只是“给一段文字，出几张图”，可以直接换成 `write()`：纸张、字号、页边距、风格、扫描效果都有默认值，结果还带着随机种子。

```python
from handright import write

result = write("我能吞下玻璃而不伤身体。", font="path/to/my/font.ttf",
               paper="lined", effect="scan", seed=1)
result.save("out/")
```

如果要保留自己的背景图和排版，继续用 `Template`，再按需要加 `style=`、`pen=`、`ink=`，用 `handwrite(..., effect="scan")` 加采集效果。

## English summary

- 8.x code keeps working: the first 18 `Template` parameters keep their positions and meaning, `get_*`/`set_*` methods stay, `handwrite(text, template, seed, mapper)` is unchanged, and `Feature.GRID_LAYOUT` equals `layout="grid"`. `release_font_resource()` is a no-op with a `DeprecationWarning`.
- Requirements: Python ≥ 3.9, Pillow ≥ 9.1, NumPy ≥ 1.22, OpenCV ≥ 4.5, scikit-image ≥ 0.18 and Augraphy ≥ 8.2 (loaded only by the effects that use it).
- Changed defaults: `background` is optional (white A4 at 300 dpi); `*_sigma` left as `None` come from `style` (default `"default"`); glyphs are redrawn with a ballpoint pen model, antialiased, punctuation is drawn as pen strokes and ink is composited subtractively. The same seed gives different pages than 8.x.
- New keyword-only `Template` parameters (style, pen, ink, layout, spacing, corrections, punctuation, personal handwriting) and `handwrite(..., effect=...)`; new `write()`, `paper`, `effects`, `io`, `hand` modules, CLI, MCP server and GUI.
- For the 8.x look use the `v8_template()` recipe above (`pen="font"`, `blend="normal"`, `antialias=False`, `procedural_punctuation=False`, `tightness=0`, the 8.x sigma formulas and the new sigmas set to 0). It is close, not pixel-identical.
