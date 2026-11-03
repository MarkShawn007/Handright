# coding: utf-8
"""Write in a personal hand, with characters it never wrote built from parts.

    python examples/personal_hand.py [OUT_DIR]

A real profile is filled from photos of the user's own handwriting
(``handright hand sheet`` + ``hand ingest``, or ``hand segment`` +
``hand label``; see docs/tutorial.md). To keep this example runnable and
free of anyone's private handwriting, it fills a profile with 300 common
characters drawn from the font shipped with the test suite, as if a
"stand-in writer" had written them on a practice sheet, each one a little
off-centre and tilted like a real sample. Then it writes 再别康桥: characters
in the profile come from the samples, characters missing from it are
assembled from the components the profile does have (女 + 马 -> 妈), and only
the rest falls back to a font. ``result.settings["hand_sources"]`` reports
which is which.

Synthesis follows the layout of a standard (non-handwriting) Chinese font
installed on the system (Songti on macOS, Noto/Source Han Serif or Sans on
Linux); without one, nothing is synthesized and the font fills in.
"""
import os
import sys
import tempfile
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from handright import write  # noqa: E402
from handright.hand import HandProfile  # noqa: E402

FONT = os.path.join(ROOT, "tests", "fonts", "Bo Le Locust Tree Handwriting Pen "
                    "Chinese Font-Simplified Chinese Fonts.ttf")
POEM = os.path.join(HERE, "texts", "再别康桥.txt")


def common_chars(n):
    """The ``n`` most frequent Chinese characters (handright's own list)."""
    path = os.path.join(ROOT, "handright", "hand", "data", "frequency.txt")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            out.append(line.split()[0][0])
            if len(out) == n:
                break
    return out


def stand_in_profile(path, chars, font=FONT, cell=160, seed=0):
    """A profile filled with ``chars`` drawn from ``font``: one practice-sheet
    cell per character, each slightly shifted, scaled and rotated."""
    rng = np.random.default_rng(seed)
    profile = HandProfile(path, create=True)
    face = ImageFont.truetype(font, int(cell * 0.72))
    for ch in chars:
        im = Image.new("L", (cell, cell), 255)
        dx, dy = rng.normal(0, cell * 0.03, 2)
        ImageDraw.Draw(im).text((cell / 2 + dx, cell / 2 + dy), ch, fill=0,
                                font=face, anchor="mm")
        im = im.rotate(float(rng.normal(0, 2.0)), resample=Image.BICUBIC,
                       fillcolor=255)
        profile.add_cell(ch, im, source="stand-in:" + ch, save=False)
    profile.save()
    return profile


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "out-personal-hand"
    os.makedirs(out, exist_ok=True)
    warnings.simplefilter("ignore")
    with open(POEM, encoding="utf-8") as f:
        poem = f.read()
    with tempfile.TemporaryDirectory() as tmp:
        profile = stand_in_profile(os.path.join(tmp, "hand"),
                                   common_chars(300))
        result = write(poem, hand=profile.path, font=FONT, paper="lined",
                       style="casual", effect="scan", seed=1)
        result.save(out)
    sources = result.settings["hand_sources"]
    print("written by the stand-in writer:", sources["chars"]["hand"])
    print("assembled from its components: ", sources["chars"]["synthesized"])
    print("font (no sample, no parts):    ", sources["chars"]["font"])
    print("pages saved to", os.path.abspath(out))


if __name__ == "__main__":
    main()
