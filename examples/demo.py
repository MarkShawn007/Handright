# coding: utf-8
"""对比演示：原始 vs 新增拉伸+粗细扰动"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import PIL.Image
from handright import Template, handwrite

from tests.util import abs_path, get_default_font

SEED = "demo"
HERE = os.path.dirname(os.path.abspath(__file__))

# 短文本
text = "我能吞下玻璃而不伤身体。\n永和九年，岁在癸丑，暮春之初，会于会稽山阴之兰亭。\n明月几时有，把酒问青天。"

# 白色背景，L 模式（画布大小需配合字号）
bg = PIL.Image.new("L", (2800, 1200), color=255)

font = get_default_font(100)

# ── 原版（不开启新功能） ──
tpl_original = Template(
    background=bg.copy(),
    font=font,
    line_spacing=165,
    left_margin=80,
    top_margin=60,
    word_spacing_sigma=1.5,
    line_spacing_sigma=2.0,
    font_size_sigma=1.2,
    perturb_x_sigma=3.0,
    perturb_y_sigma=3.0,
)
images = handwrite(text, tpl_original, seed=SEED)
for i, im in enumerate(images):
    im.save(os.path.join(HERE, f"demo_original_{i}.png"))
print("原版已保存: examples/demo_original_0.png")

# ── 开启拉伸+粗细 ──
tpl_new = Template(
    background=bg.copy(),
    font=font,
    line_spacing=165,
    left_margin=80,
    top_margin=60,
    word_spacing_sigma=1.5,
    line_spacing_sigma=2.0,
    font_size_sigma=1.2,
    perturb_x_sigma=3.0,
    perturb_y_sigma=3.0,
    perturb_stretch_sigma=0.04,
    stroke_width=1,
    perturb_thickness_sigma=0.1,
)
images = handwrite(text, tpl_new, seed=SEED)
for i, im in enumerate(images):
    im.save(os.path.join(HERE, f"demo_new_{i}.png"))
print("新版已保存: examples/demo_new_0.png")

print("\n请查看以下文件对比效果：")
print("  examples/demo_original_0.png  — 原版（位移+旋转）")
print("  examples/demo_new_0.png       — 新版（位移+旋转+拉伸+粗细）")
