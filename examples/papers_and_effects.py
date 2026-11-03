# coding: utf-8
"""Every paper and every capture effect on the same stanza.

    python examples/papers_and_effects.py [OUT_DIR]

Writes OUT_DIR/paper-<kind>.jpg (one per paper, flatbed scan) and
OUT_DIR/effect-<name>.<jpg|png> (one per capture effect, lined paper).
``handright papers`` and ``handright effects`` describe them.
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from handright import effects, paper, write  # noqa: E402

FONT = os.path.join(os.path.dirname(HERE), "tests", "fonts",
                    "Bo Le Locust Tree Handwriting Pen Chinese "
                    "Font-Simplified Chinese Fonts.ttf")
STANZA = "那河畔的金柳，\n是夕阳中的新娘；\n波光里的艳影，\n在我的心头荡漾。"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "out-papers-effects"
    os.makedirs(out, exist_ok=True)
    warnings.simplefilter("ignore")
    for kind in paper.kinds():
        result = write(STANZA * 3, font=FONT, paper=kind, size="A5",
                       effect="scan", seed=1)
        result.save(os.path.join(out, "paper-{}.jpg".format(kind)))
    for name in sorted(effects.presets()):
        if name == "augraphy":  # optional, slower: Augraphy's own pipeline
            continue
        result = write(STANZA * 3, font=FONT, paper="lined", size="A5",
                       effect=name, seed=1)
        ext = "png" if name in ("clean", "scan-bw", "fax") else "jpg"
        result.save(os.path.join(out, "effect-{}.{}".format(name, ext)))
    print("saved under", os.path.abspath(out))


if __name__ == "__main__":
    main()
