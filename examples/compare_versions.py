# coding: utf-8
"""Run once per installed Handright version, with the very same typeface."""
import argparse
import hashlib
from pathlib import Path
import statistics
import sys
import time

from PIL import Image, ImageFont

import handright


TEXT = ("床前明月光，疑是地上霜。\n举头望明月，低头思故乡。\n\n"
        "春风拂面，细雨润花。\nHandright 2026: ABC 123!\n"
        "同字对照：月月月，山山山。")
SEED = 20261219
FONT = Path(__file__).resolve().parents[1] / "tests/fonts/LXGWWenKai-Regular.ttf"


def render(text: str, **options):
    tpl = handright.Template(
        background=Image.new("RGB", (900, 560), "white"),
        font=ImageFont.truetype(str(FONT), 44), fill=(26, 43, 65),
        top_margin=36, bottom_margin=36, left_margin=56, right_margin=56,
        line_spacing=76, word_spacing=2, **options)
    return list(handright.handwrite(text, tpl, seed=SEED))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    version = handright.__version__
    timings = []
    for i in range(4):
        start = time.perf_counter()
        pages = render(TEXT)
        timings.append(time.perf_counter() - start)
        assert len(pages) == 1
        digest = hashlib.sha256(pages[0].tobytes()).hexdigest()
        if i == 0:
            first = digest
        assert digest == first, f"seed mismatch on {version}"
    print(version, f"first={timings[0]:.3f}s",
          f"warm={statistics.median(timings[1:]):.3f}s", digest)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        unit = 1048576 if sys.platform == "darwin" else 1024
        print(f"peak RSS={peak / unit:.1f} MiB")
    pages[0].save(args.output / f"{version}.png")


if __name__ == "__main__":
    main()
