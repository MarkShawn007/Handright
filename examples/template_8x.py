# coding: utf-8
"""Handright 8.x code runs unchanged on 9.0.

    python examples/template_8x.py [OUT_DIR]

Template(...) + handwrite(...) work as before, positional arguments
included. The result looks different, because 9.0 redraws every glyph with
a pen; ``pen="font"`` and the other keyword-only options bring the 8.x look
back (see docs/migration-9.md).
"""
import os
import sys

from PIL import Image, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from handright import Template, handwrite  # noqa: E402

FONT = os.path.join(os.path.dirname(HERE), "tests", "fonts",
                    "Bo Le Locust Tree Handwriting Pen Chinese "
                    "Font-Simplified Chinese Fonts.ttf")
TEXT = "轻轻的我走了，正如我轻轻的来；我轻轻的招手，作别西天的云彩。"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "out-template"
    os.makedirs(out, exist_ok=True)
    template = Template(
        background=Image.new(mode="1", size=(1024, 512), color=1),
        font=ImageFont.truetype(FONT, size=60),
        line_spacing=90,
        left_margin=60,
        top_margin=60,
        right_margin=60,
        bottom_margin=60,
    )
    for i, page in enumerate(handwrite(TEXT, template, seed=1)):
        page.save(os.path.join(out, "9.0-defaults-{}.png".format(i)))

    # the 8.x look: glyphs pasted as the font draws them
    old = Template(
        background=Image.new(mode="1", size=(1024, 512), color=1),
        font=ImageFont.truetype(FONT, size=60), line_spacing=90,
        left_margin=60, top_margin=60, right_margin=60, bottom_margin=60,
        pen="font", blend="normal", antialias=False, tightness=0.0,
        procedural_punctuation=False, style="default")
    for i, page in enumerate(handwrite(TEXT, old, seed=1)):
        page.save(os.path.join(out, "8.x-look-{}.png".format(i)))
    print("saved under", os.path.abspath(out))


if __name__ == "__main__":
    main()
