# Handright
___A lightweight Python library for simulating Chinese handwriting___

> 此分支在原版 [Handright](https://github.com/Gsllchb/Handright) 基础上增强了笔画级扰动能力，详见 [改进说明](#改进说明)。

[![python version](https://img.shields.io/pypi/pyversions/Handright.svg)][pypi]
[![license](https://img.shields.io/github/license/Gsllchb/Handright.svg)][license]

[Tutorial][tutorial] |
[Release Notes][release-notes] |
[Contributing][contributing]

![](docs/images/slogan.png)

## Vision
Reveal the nature of Chinese handwriting and use it to implement beautiful, simple and easy-to-use interfaces.

## Algorithm
首先，在水平位置、竖直位置和字体大小三个自由度上，对每个字的整体做随机扰动。随后，在水平位置、竖直位置和旋转角度三个自由度上，对每个字的每个笔画做随机扰动。

本分支在笔画级扰动上额外增加了 **沿主方向各向异性拉伸** 和 **笔画粗细变化** 两个自由度，并可设置全局笔迹粗细。

## 改进说明

相对于 [原版 Handright](https://github.com/Gsllchb/Handright)，本分支增加了以下功能：

| 新增参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `perturb_stretch_sigma` | `float` | `0.0` | 沿笔画主方向（PCA）的各向异性拉伸强度。模拟运笔时笔画的自然拉长/压缩 |
| `perturb_thickness_sigma` | `float` | `0.0` | 每个笔画粗细的高斯扰动强度（像素）。模拟运笔轻重变化 |
| `stroke_width` | `int` | `0` | 所有笔画的基准粗细（像素）。设为正值可整体加粗笔迹 |

其他改进：
- 加粗笔迹使用**正圆形**（欧几里得距离）填充，边缘圆滑自然
- 项目使用 `uv` 管理依赖（`pyproject.toml`），支持 `uv sync` 一键安装

## Installation
```console
# 使用 uv（推荐）
git clone <this-repo-url> && cd Handright && uv sync

# 或使用 pip
pip install handright
```

## Installation
```console
pip install handright
```

或使用 uv：
```console
uv sync
```

## Quick Start
```python
# coding: utf-8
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
更多信息请参阅[Tutorial][tutorial]。


[tutorial]: docs/tutorial.md
[PIL]: http://www.pythonware.com/products/pil/
[Pillow]: http://python-pillow.org/
[release-notes]: docs/release_notes.md
[pypi]: https://pypi.org/project/handright/
[license]: LICENSE.txt
[contributing]: .github/CONTRIBUTING.md
