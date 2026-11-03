# coding: utf-8
"""The 30-second version: one call, one handwritten "scan".

    python examples/quickstart.py [OUT_DIR]

write() picks the paper, the pen, the writing style and how the page reached
its reader (default: printed lined paper, ballpoint, flatbed scan). It
returns the pages, the seed (pass it back to get the same pages again) and
every setting it used.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from handright import write  # noqa: E402

FONT = os.path.join(os.path.dirname(HERE), "tests", "fonts",
                    "Bo Le Locust Tree Handwriting Pen Chinese "
                    "Font-Simplified Chinese Fonts.ttf")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "out-quickstart"
    with open(os.path.join(HERE, "texts", "再别康桥.txt"),
              encoding="utf-8") as f:
        poem = f.read()

    # 1. defaults: lined paper, ballpoint, printed and flatbed-scanned
    result = write(poem, font=FONT, seed=1928)
    result.save(os.path.join(out, "scan"), pdf=True)
    print("seed", result.seed, "pages", len(result.pages), result.warnings)

    # 2. the same text on 400-cell essay paper, photographed with a phone
    write(poem, font=FONT, paper="manuscript-400", style="neat",
          effect="phone", seed=1928).save(os.path.join(out, "phone"))

    # 3. a clean digital page (no paper texture, no capture)
    write(poem, font=FONT, paper="none", effect=None,
          seed=1928).save(os.path.join(out, "clean"))

    print("saved under", os.path.abspath(out))


if __name__ == "__main__":
    main()
