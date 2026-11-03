# coding: utf-8
"""Render the showcase images used in the README.

    python examples/gallery.py [OUT_DIR]

Uses the font shipped with the test suite and 徐志摩's 再别康桥 (public
domain), so anyone can reproduce the images exactly (same seeds, same
pages). OUT_DIR defaults to docs/images. The personal-handwriting image
uses a "stand-in writer" built from the same font (see personal_hand.py)
and needs a standard Chinese font installed as the synthesis reference.
"""
import os
import sys
import tempfile
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from handright import Template, handwrite, write  # noqa: E402
from handright.hand import HandProfile  # noqa: E402
import personal_hand  # noqa: E402

FONT = personal_hand.FONT
with open(personal_hand.POEM, encoding="utf-8") as _f:
    _LINES = _f.read().strip("\n").split("\n")
# title and author on one line, the poem, the date as a right-aligned
# sign-off (a line opening with four or more blanks)
POEM = "\n".join(["再别康桥　徐志摩", ""] + _LINES[3:-2]
                 + ["", "　　　　　　" + _LINES[-1]])
STANZAS = POEM.split("\n\n")
FIRST = "\n".join(STANZAS[1].split("\n")[:4]) if len(STANZAS) > 1 else POEM
TWO = "\n\n".join(STANZAS[1:3])
LANCZOS = (Image.Resampling.LANCZOS if hasattr(Image, "Resampling")
           else Image.LANCZOS)


def save(image, out, name, width=None, quality=88):
    if width and image.width > width:
        height = round(image.height * width / image.width)
        image = image.resize((width, height), LANCZOS)
    path = os.path.join(out, name)
    if name.endswith(".jpg"):
        image.convert("RGB").save(path, quality=quality, optimize=True)
    else:
        image.save(path, optimize=True)
    print(path)
    return path


def ink_box(page, pad=0.03, level=110):
    """Box around the dark ink of ``page``, padded by ``pad`` x width.

    Printed rules and paper are lighter than ``level``; ink is darker.
    """
    gray = np.asarray(page.convert("L"))
    rows = np.nonzero((gray < level).sum(axis=1) > 2)[0]
    cols = np.nonzero((gray < level).sum(axis=0) > 2)[0]
    if not rows.size:
        return (0, 0) + page.size
    p = int(pad * page.width)
    return (max(int(cols[0]) - p, 0), max(int(rows[0]) - p, 0),
            min(int(cols[-1]) + p, page.width),
            min(int(rows[-1]) + p, page.height))


def _label(text, size, fill):
    """``text`` about ``size`` px tall on white."""
    try:
        font = ImageFont.load_default(size)
        scale = 1
    except TypeError:  # Pillow < 10.1: an 11 px bitmap font, scaled up
        font = ImageFont.load_default()
        scale = max(1, round(size / 11))
    try:
        x1, y1 = font.getbbox(text)[2:]
    except AttributeError:  # Pillow < 9.2 bitmap font
        x1, y1 = font.getsize(text)
    im = Image.new("RGB", (x1 + 2, y1 + 2), "white")
    ImageDraw.Draw(im).text((0, 0), text, fill=fill, font=font)
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    return im


def caption(image, text, size=36):
    """``image`` under a white band holding ``text`` (never over ink)."""
    image = image.convert("RGB")
    band = size + 20
    out = Image.new("RGB", (image.width, image.height + band), "white")
    out.paste(image, (0, band))
    label = _label(text, size, (150, 40, 30))
    out.paste(label.crop((0, 0, min(label.width, out.width - 12),
                          min(label.height, band - 8))), (12, 8))
    return out


def stack(tiles, gap=12):
    width = max(t.width for t in tiles)
    sheet = Image.new("RGB", (width, sum(t.height for t in tiles)
                              + gap * (len(tiles) - 1)), "white")
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height + gap
    return sheet


def row(tiles, gap=12):
    height = max(t.height for t in tiles)
    sheet = Image.new("RGB", (sum(t.width for t in tiles)
                              + gap * (len(tiles) - 1), height), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width + gap
    return sheet


def thumb(page, width):
    page = page.convert("RGB")
    return page.resize((width, round(page.height * width / page.width)),
                       LANCZOS)


def old_template(width, height, size, spacing, margin):
    """A Template configured like Handright 8.x (font pasted as is)."""
    s = float(size)
    return Template(background=Image.new("RGB", (width, height), "white"),
                    font=ImageFont.truetype(FONT, size),
                    line_spacing=spacing, left_margin=margin,
                    right_margin=margin, top_margin=margin,
                    bottom_margin=margin, pen="font", blend="normal",
                    antialias=False, tightness=0.0,
                    procedural_punctuation=False,
                    line_spacing_sigma=s / 32, font_size_sigma=s / 64,
                    word_spacing_sigma=s / 32, perturb_x_sigma=s / 32,
                    perturb_y_sigma=s / 32, perturb_theta_sigma=0.07,
                    warp_sigma=0, char_rotation_sigma=0, slant_sigma=0,
                    baseline_drift_sigma=0, line_tilt_sigma=0,
                    left_margin_sigma=0, ink_depth_sigma=0,
                    correction_rate=0)


# -- images -------------------------------------------------------------------
def hero(out):
    result = write(POEM, font=FONT, paper="lined", style="casual",
                   effect="print-scan", correction_rate=0, seed=1928)
    page = result.pages[0]
    save(page, out, "hero_page.jpg", width=1240)
    x0, y0, x1, y1 = ink_box(page, pad=0.02)
    save(page.crop((x0, y0, min(x1, x0 + int(0.6 * page.width)),
                    y0 + int(0.17 * page.height))), out, "hero_crop.jpg")


def pipeline(out):
    """The same page three ways: written, printed and scanned, photographed
    (the top half, so the writing stays readable)."""
    tiles = []
    for effect, name in ((None, "pen on paper"),
                         ("print-scan", "printed + scanned"),
                         ("phone", "phone photo")):
        page = write(TWO, font=FONT, paper="lined", size="A5",
                     style="casual", effect=effect, correction_rate=0,
                     seed=6).pages[0]
        w, h = page.size
        tiles.append(caption(thumb(page.crop((0, 0, w, int(h * 0.5))), 400),
                             name, size=28))
    save(row(tiles, gap=16), out, "pipeline.jpg", width=1240)


def before_after(out):
    """The same text and font: Handright 8.x vs 9.0, at 100%."""
    text = FIRST
    old = next(iter(handwrite(text, old_template(1240, 640, 64, 104, 60),
                              seed=3)))
    new = write(text, font=FONT, paper="lined", size="A5", style="casual",
                effect="print-scan", correction_rate=0, seed=3).pages[0]
    a = old.crop(ink_box(old, pad=0.03))
    b = new.crop(ink_box(new, pad=0.03))
    h = 420
    a = a.resize((round(a.width * h / a.height), h), LANCZOS)
    b = b.resize((round(b.width * h / b.height), h), LANCZOS)
    save(row([caption(a, "Handright 8.x"), caption(b, "Handright 9.0")],
             gap=24), out, "before_after.jpg", width=1240)


def styles(out):
    """neat vs rushed: the end of a long text, where a hurried writer has
    sped up (rushed tires over the page; neat stays steady)."""
    body = "".join(STANZAS[1:]).replace("\n", "")
    tiles = []
    for style in ("neat", "rushed"):
        page = write(body * 2, font=FONT, paper="lined", style=style,
                     effect=None, correction_rate=0, seed=7,
                     size="A5").pages[0]
        x0, y0, x1, y1 = ink_box(page, pad=0.02)
        y0 = max(y0, y1 - int(0.26 * page.height))
        tiles.append(caption(page.crop((0, y0, page.width, y1)), style))
    save(stack(tiles), out, "styles.jpg", width=1240)


def papers(out):
    body = "\n\n".join(STANZAS[1:])
    for kind, effect, text, name in (
            ("manuscript-400", "scan-app", body, "manuscript"),
            ("tianzige", "print-scan", body, "tianzige"),
            ("letter", "phone", POEM, "letter_phone")):
        # the test font is wide: a smaller cell fill keeps it off the rules
        extra = {"grid_fill": 0.68} if kind != "letter" else {}
        page = write(text, font=FONT, paper=kind, style="neat",
                     effect=effect, correction_rate=0, seed=3,
                     **extra).pages[0]
        save(page, out, "paper_{}.jpg".format(name), width=900)


def effects(out):
    """The same page captured six ways. Each panel is a part of the page at
    a size where the writing is readable, except the phone photo, whose
    whole frame (perspective, desk) is the point."""
    names = ("scan", "scan-app", "phone", "photocopy", "fax", "aged")
    side = 400
    tiles = []
    for name in names:
        page = write(POEM, font=FONT, paper="lined", size="A5",
                     style="casual", effect=name, correction_rate=0,
                     seed=11).pages[0].convert("RGB")
        w, h = page.size
        if name != "phone":
            page = page.crop((0, int(0.06 * h), int(0.62 * w),
                              int(0.06 * h + 0.62 * w * 1.3)))
        tiles.append(caption(thumb(page, side), name, size=28))
    cols = 3
    th = max(t.height for t in tiles)
    gap = 12
    sheet = Image.new("RGB", (cols * side + (cols - 1) * gap,
                              2 * th + gap), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (side + gap), (i // cols) * (th + gap)))
    save(sheet, out, "effects.jpg", width=1240)


def compare_v8(out):
    """The same Template code: Handright 8.x look vs 9.0 defaults (white
    page, no scan, so the difference is the writing itself)."""
    old = old_template(2480, 900, 90, 130, 150)
    common = dict(background=Image.new("RGB", (2480, 900), "white"),
                  font=ImageFont.truetype(FONT, 90), line_spacing=130,
                  left_margin=150, right_margin=150, top_margin=60)
    new = Template(style="casual", correction_rate=0, **common)
    tiles = []
    for tpl, name in ((old, "8.x"), (new, "9.0")):
        page = next(iter(handwrite(FIRST, tpl, seed=5)))
        x0, y0, x1, y1 = ink_box(page, pad=0.015)
        tiles.append(caption(page.crop((0, y0, page.width, y1)), name))
    save(stack(tiles, gap=24), out, "v8_vs_v9.jpg", width=1240)


def _overlap(glyph, ch, face, size=64):
    """IoU of a synthesized glyph and the font's own ``ch`` (both cropped
    to their ink and scaled to a common square, strokes thickened)."""
    def norm(im):
        box = im.getbbox()
        im = im.crop(box) if box else im
        im = im.resize((size, size), LANCZOS)
        return np.asarray(im.filter(ImageFilter.MaxFilter(5))) > 60

    a = norm(Image.fromarray(np.asarray(glyph.alpha, np.uint8)))
    ref = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(ref).text((100, 100), ch, fill=255, font=face,
                             anchor="mm")
    b = norm(ref)
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def hand_demo(out):
    """A stand-in writer's samples, and characters it never wrote built
    from their components, next to the font's true glyphs."""
    em = 150
    with tempfile.TemporaryDirectory() as tmp:
        profile = personal_hand.stand_in_profile(
            os.path.join(tmp, "hand"), personal_hand.common_chars(300))
        written = profile.chars()
        poem_chars = []
        for ch in POEM:
            if "一" <= ch <= "鿿" and ch not in written \
                    and ch not in poem_chars:
                poem_chars.append(ch)
        face = ImageFont.truetype(FONT, int(em * 0.72))
        built = []
        for ch in poem_chars:
            glyphs = profile.synthesized(ch)
            # a showcase: keep builds that resemble the writer's own glyph
            # (some come out wrong; see the README's limitations)
            if glyphs and glyphs[0].score >= 0.5 \
                    and _overlap(glyphs[0], ch, face, em) >= 0.35:
                built.append((ch, glyphs[0]))
            if len(built) == 10:
                break

        def cell(alpha=None, box=None, ch=None):
            im = Image.new("L", (em, em), 255)
            if alpha is not None:
                g = Image.fromarray(255 - np.asarray(alpha, np.uint8))
                s = em / float(profile.em)
                x0, y0, x1, y1 = box
                g = g.resize((max(int((x1 - x0) * s), 1),
                              max(int((y1 - y0) * s), 1)), LANCZOS)
                im.paste(g, (int(x0 * s), int(y0 * s)))
            elif ch is not None:
                ImageDraw.Draw(im).text((em / 2, em / 2), ch, fill=0,
                                        font=face, anchor="mm")
            return im.convert("RGB")

        sample_chars = [c for c in "我们的时候学生说话这个东西" if c in written]
        samples = row([cell(profile.alpha(profile.samples(c)[0]),
                            profile.samples(c)[0].box)
                       for c in sample_chars[:10]], gap=6)
        small = ImageFont.truetype(FONT, 26)

        def sourced(ch, g):
            """The built glyph over the chars its parts were cut from."""
            parts = []
            for src in g.sources:
                c = src.split("/")[0]
                if c not in parts:
                    parts.append(c)
            im = Image.new("RGB", (em, em + 34), "white")
            im.paste(cell(g.alpha, g.box), (0, 0))
            ImageDraw.Draw(im).text((em / 2, em + 16), " + ".join(parts),
                                    fill=(120, 120, 120), font=small,
                                    anchor="mm")
            return im

        synth = row([sourced(c, g) for c, g in built], gap=6)
        truth = row([cell(ch=c) for c, _ in built], gap=6)
    sheet = stack([caption(samples, "samples (written)", size=26),
                   caption(synth, "never written: built from parts of the "
                           "chars below them (selected)", size=26),
                   caption(truth, "the same chars in the writer's font "
                           "(for comparison)", size=26)], gap=18)
    save(sheet, out, "hand_demo.jpg", width=1240)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs",
                                                             "images")
    os.makedirs(out, exist_ok=True)
    warnings.simplefilter("ignore")
    hero(out)
    pipeline(out)
    before_after(out)
    styles(out)
    papers(out)
    effects(out)
    compare_v8(out)
    hand_demo(out)


if __name__ == "__main__":
    main()
