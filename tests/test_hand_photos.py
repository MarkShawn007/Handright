# coding: utf-8
"""Free-form segmentation of photo-like pages (handright.hand.segment).

Real photos of handwriting broke segmentation in ways clean pages do not:
lines written close together or drifting up and down, the shadow of a
hand across the page (its edge read as ink, the shade taken for a desk),
characters written against each other, digits and Latin letters among
ideographs. Each page here reproduces one of those with the bundled
handwriting font, written glyph by glyph so that every character's true
box is known; the check is that each character gets a box of its own.
"""
import unicodedata

import numpy as np
import PIL.Image
import PIL.ImageDraw
import pytest

from handright.hand import segment as seg
from tests.util import get_default_font

SIZE = 56
TEXT = ("今天天气很好，我们去公园散步。", "春风吹过湖面，柳树发出新芽。",
        "小明说：明天再来玩吧！", "学习使人进步，读书让人快乐。",
        "我们一起努力，迎接美好未来。")
_FONTS = {}


def _font(size: int):
    if size not in _FONTS:
        _FONTS[size] = get_default_font(size)
    return _FONTS[size]


def _glyph(ch: str, rng, digit_scale: float = 1.0):
    """Ink of one handwritten char (255 = ink) and its offset from the pen
    position on the baseline. Latin letters are written smaller and a
    little raised, as people do among ideographs; digits ``digit_scale``
    times the size."""
    latin = ch.isascii() and ch.isalpha()
    size = int(SIZE * rng.uniform(0.93, 1.05) * (
        0.8 if latin else digit_scale if ch.isdigit() else 1.0))
    im = PIL.Image.new("L", (3 * SIZE, 3 * SIZE), 0)
    PIL.ImageDraw.Draw(im).text((SIZE, 2 * SIZE), ch, font=_font(size),
                                fill=255, anchor="ls")
    im = im.rotate(rng.uniform(-3, 3), resample=PIL.Image.BICUBIC,
                   center=(1.5 * SIZE, 1.7 * SIZE))
    a = np.asarray(im)
    ys, xs = np.nonzero(a > 40)
    lift = int(0.18 * SIZE) if latin else 0
    return (a[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
            int(xs.min()) - SIZE, int(ys.min()) - 2 * SIZE - lift)


def _write(lines=TEXT, pitch=1.4, tilts=(0.0,), touch=(), width=1300,
           seed=0, digit_scale=1.0, digit_gap=0.2):
    """A page and the true box of every char, line by line. ``pitch`` is
    the line distance in char sizes, ``tilts`` the slope of each line in
    degrees (cycled), ``touch`` (line, char) pairs written against the
    next char; digits are written ``digit_scale`` times the size and
    ``digit_gap`` char sizes apart within a number."""
    rng = np.random.default_rng(seed)
    h = int(SIZE * (pitch * len(lines) + 1.6))
    ink = np.zeros((h, width), np.float32)
    truth = []
    for li, text in enumerate(lines):
        x = 70.0
        base = SIZE * (1.2 + pitch * li)
        slope = np.tan(np.deg2rad(tilts[li % len(tilts)]))
        boxes = []
        for ci, ch in enumerate(text):
            if ch == " ":
                x += 0.45 * SIZE
                continue
            a, dx, dy = _glyph(ch, rng, digit_scale)
            y = base + (x - 70.0) * slope + rng.uniform(-2, 2)
            # A narrow 1 has a large bearing. Keep the specified gap
            # between digits independent of the next glyph's bearing.
            if ci and ch.isdigit() and text[ci - 1].isdigit():
                x = boxes[-1][1][2] + digit_gap * SIZE - dx
            x0, y0 = max(int(round(x + dx)), 0), int(round(y + dy))
            gh, gw = a.shape
            if x0 + gw > ink.shape[1]:
                ink = np.pad(ink, ((0, 0), (0, x0 + gw + 10 - ink.shape[1])))
            ink[y0:y0 + gh, x0:x0 + gw] = np.maximum(
                ink[y0:y0 + gh, x0:x0 + gw], a)
            boxes.append((ch, [x0, y0, x0 + gw, y0 + gh]))
            gap = -0.06 if (li, ci) in touch else digit_gap if (
                ch.isdigit() and text[ci + 1:ci + 2].isdigit()) else 0.2
            x = x0 + gw + gap * SIZE + rng.uniform(-2, 2) - dx
        truth.append(boxes)
    page = 255.0 - ink * (230.0 / 255.0)
    return PIL.Image.fromarray(page.astype(np.uint8)).convert("RGB"), truth


def _shade(page, strength=0.72, where="diagonal"):
    """The shadow of a hand or phone: a dark area with a soft edge reaching
    the border of the photo, paper-coloured, on warm-lit paper."""
    a = np.asarray(page).astype(np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / w + yy / h - 0.9) / 0.1 if where == "diagonal" \
        else (xx / w - 0.62) / 0.06
    light = 1.0 - strength * np.clip(t, 0.0, 1.0)
    a = a * light[..., None] * np.array([0.98, 0.96, 0.9], np.float32)
    a += np.random.default_rng(1).normal(0.0, 3.0, a.shape)
    return PIL.Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / float((a[2] - a[0]) * (a[3] - a[1])
                         + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _own_boxes(session, truth):
    """For each written line: the found line it went to and the share of
    its chars with exactly one box of their own (IoU >= 0.5, in photo
    pixels)."""
    found = [[seg._photo_bbox(session, b["bbox"]) for b in ln["boxes"]]
             for ln in session["lines"]]
    out = []
    for boxes in truth:
        best = max(range(len(found)), key=lambda k: sum(
            max([_iou(t, f) for f in found[k]] or [0.0]) for _, t in boxes))
        hits = sum(sum(_iou(t, f) >= 0.5 for f in found[best]) == 1
                   for _, t in boxes)
        out.append((best, hits / float(len(boxes))))
    return out


def _check(page, truth, tmp_path, least=0.9):
    session = seg.segment_image(page, work_dir=str(tmp_path / "seg"))
    assert len(session["lines"]) == len(truth), [
        len(ln["boxes"]) for ln in session["lines"]]
    scores = _own_boxes(session, truth)
    assert [k for k, _ in scores] == list(range(len(truth)))
    assert all(share >= least for _, share in scores), scores
    return session


def _ideograph_pairs(step: int):
    """Every ``step``-th pair of neighbouring ideographs in TEXT."""
    pairs = set()
    for li, text in enumerate(TEXT):
        ks = [k for k in range(len(text) - 1)
              if unicodedata.category(text[k]) == "Lo"
              and unicodedata.category(text[k + 1]) == "Lo"]
        pairs.update((li, k) for k in ks[1::step])
    return pairs


# -- lines --------------------------------------------------------------------
def test_clean_page(tmp_path):
    _check(*_write(), tmp_path)


def test_close_lines(tmp_path):
    """Lines a quarter of a char apart: a page-wide projection ran them
    together into one line."""
    _check(*_write(pitch=1.12), tmp_path)


@pytest.mark.parametrize("pitch,tilts", [(1.25, (1.5,)),
                                         (1.5, (0.0, 1.5))])
def test_tilted_and_drifting_lines(tmp_path, pitch, tilts):
    """A page written 1.5 degrees off, and lines whose slopes differ by
    1.5 degrees (no single deskew angle fits): each line is followed on
    its own."""
    _check(*_write(pitch=pitch, tilts=tilts), tmp_path)


def test_hand_shadow_across_the_page(tmp_path):
    """A dark diagonal shadow reaching the border: neither its edge (read
    as a stroke) nor the shade (taken for the desk) may cost text."""
    page, truth = _write(pitch=1.3)
    session = _check(_shade(page), truth, tmp_path)
    assert session["angle"] == 0.0 or abs(session["angle"]) < 1.0


def test_shadow_alone_is_not_handwriting(tmp_path):
    """Flat-fielding keeps the shadow's edge where it is (no dark band
    left along it) and the noise it amplifies in the shade stays paper."""
    for strength in (0.72, 0.85):
        page = _shade(PIL.Image.new("RGB", (1300, 600), "white"), strength)
        norm, gain = seg._flat_field(np.asarray(page.convert("L")),
                                     gain=True)
        assert gain.max() > 3.0
        assert np.percentile(norm, 1) > 200  # no dark band
        if strength < 0.8:  # (near black counts as a desk)
            assert not seg._background(np.asarray(page)).any()
        session = seg.segment_image(page, work_dir=str(tmp_path / "s"))
        assert session["boxes"] == 0
        assert "no handwriting found" in session["warnings"]


def test_desk_is_masked_but_shade_is_not():
    page = np.asarray(_shade(_write()[0], 0.75, "right")).copy()
    assert seg._background(page).mean() < 0.01
    page[:, -150:] = (120, 78, 40)  # a wooden desk beside the paper
    mask = seg._background(page)
    assert mask[:, -120:].mean() > 0.9 and mask[:, :-260].mean() < 0.01


# -- characters ---------------------------------------------------------------
def test_touching_pairs(tmp_path):
    _check(*_write(touch=_ideograph_pairs(3)), tmp_path)


def test_wide_touching_pair_at_a_line_end_in_shade(tmp_path):
    """The last two characters written against each other at the right
    edge, in the shade: they were cut away with the 'desk'."""
    ends = {(li, len(t) - 3) for li, t in enumerate(TEXT)}
    page, truth = _write(touch=ends, width=800)
    session = _check(_shade(page, 0.72, "right"), truth, tmp_path)
    for (k, _), boxes in zip(_own_boxes(session, truth), truth):
        found = [seg._photo_bbox(session, b["bbox"])
                 for b in session["lines"][k]["boxes"]]
        for _, t in boxes[-3:-1]:
            assert max(_iou(t, f) for f in found) >= 0.5


def test_digits(tmp_path):
    """Spaced digits with runs written together and decimal points, and a
    long number among ideographs: narrow characters are not merged into
    square ideographs."""
    lines = ("1 2 3 4 5 6 7 8 9 10. 507318264 3.1415926.",
             "我的电话是13812345678，")
    _check(*_write(lines=lines, pitch=1.5), tmp_path)


def test_short_numbers_among_ideographs(tmp_path):
    """10月, 27日, 11点: two digits, written smaller than the ideographs
    and closer together, get a box each instead of being merged with
    each other or the character beside them (one box per char for 88%
    of each line or better, 90% on average over the pages)."""
    lines = ("今天是10月27日，明天28号。", "我们在6点和11点见面，共有12人")
    shares = []
    for seed in range(6):
        page, truth = _write(lines=lines, pitch=1.5, seed=seed,
                             digit_scale=0.78, digit_gap=0.06)
        session = seg.segment_image(page, work_dir=str(
            tmp_path / "s{}".format(seed)))
        scores = _own_boxes(session, truth)
        assert [k for k, _ in scores] == [0, 1]
        shares.append([share for _, share in scores])
    assert np.min(shares) >= 0.85, shares
    assert np.mean(shares, axis=0).min() >= 0.9, shares


def test_ideographs_in_pieces_are_no_numbers(tmp_path):
    """八, 儿, 川, 小, 的 (白 beside 勺) and 项 have narrow parts side by
    side; they stay one box each, written closely or spaced out."""
    lines = ("八月儿子川流不息小心引路", "的 一 是 不 了 人 我 在 有",
             "项目的功能和加法")
    for seed in range(3):
        page, truth = _write(lines=lines, pitch=1.6, seed=seed)
        session = seg.segment_image(page, work_dir=str(
            tmp_path / "s{}".format(seed)))
        counts = [len(ln["boxes"]) for ln in session["lines"]]
        assert counts == [12, 9, 8], counts
        assert all(share >= 0.85 for _, share in _own_boxes(session, truth))


def test_latin_letters_among_ideographs(tmp_path):
    lines = ("我们用jieba分词，效果不错。", "他说hello world给我听。",
             "我们用Python写代码，很好。")
    _check(*_write(lines=lines, pitch=1.5), tmp_path)


def test_ink_at_the_edge_of_the_photo_is_dropped(tmp_path):
    page, truth = _write()
    a = np.asarray(page).copy()
    a[-12:, 300:900] = 40  # the edge of a dark desk along the bottom
    session = _check(PIL.Image.fromarray(a), truth, tmp_path)
    assert max(ln["bbox"][3] for ln in session["lines"]) < a.shape[0] - 20


# -- junk ---------------------------------------------------------------------
def _desk(page, gray=True):
    """The page lying on a wooden desk that fills the right and bottom of
    the photo; in a grayscale photo the wood has the paper's colour."""
    w, h = page.size
    yy, xx = np.mgrid[0:h + 160, 0:w + 200].astype(np.float32)
    grain = np.sin(xx / 9.0 + 3.0 * np.sin(yy / 40.0))
    wood = np.stack([120 + 25 * grain, 80 + 18 * grain, 45 + 10 * grain], -1)
    wood += np.random.default_rng(0).normal(0.0, 6.0, wood.shape)
    wood[40:40 + h, 30:30 + w] = np.asarray(page)
    photo = PIL.Image.fromarray(np.clip(wood, 0, 255).astype(np.uint8))
    return photo.convert("L").convert("RGB") if gray else photo


def test_desk_texture_in_a_grayscale_photo(tmp_path):
    """Wood grain beside the page reads as faint marks: they are left out
    instead of joining the lines as boxes."""
    page, truth = _write()
    truth = [[(ch, [x0 + 30, y0 + 40, x1 + 30, y1 + 40])
              for ch, (x0, y0, x1, y1) in line] for line in truth]
    session = _check(_desk(page), truth, tmp_path)
    assert [len(ln["boxes"]) for ln in session["lines"]] == [
        len(t) for t in TEXT]
    assert any("faint mark" in w for w in session["warnings"])


@pytest.mark.parametrize("angle", [1.0, -1.0])
def test_photo_rotated_with_a_filled_border(tmp_path, angle):
    """A photo turned a little with its corners filled (the fill's edge is
    a long hairline): no row of tiny boxes, no line cut in two."""
    page, truth = _write()
    turned = page.rotate(angle, resample=PIL.Image.BICUBIC, expand=True,
                         fillcolor=(200, 195, 185))
    session = seg.segment_image(turned, work_dir=str(tmp_path / "seg"))
    assert [len(ln["boxes"]) for ln in session["lines"]] == [
        len(t) for t in TEXT]


def test_specks_and_dust_are_no_characters(tmp_path):
    """Pen specks between the lines, a speck high in a line and dust on
    the baseline get no box; real periods stay."""
    page, truth = _write()
    a = np.asarray(page).copy()
    for k in range(10):  # between the lines
        y = int(SIZE * (1.2 + 1.4 * (k % 4)) + 0.45 * SIZE)
        a[y:y + 3, 120 + 100 * k:123 + 100 * k] = 40
    line = truth[2]  # 小明说：明天再来玩吧！
    x = (line[9][1][2] + line[10][1][0]) // 2
    y = line[9][1][1] + 3
    a[y:y + 3, x:x + 3] = 40  # high, between 吧 and ！
    base = max(t[1][3] for t in truth[0])
    a[base - 2:base, 400:405] = 60  # dust on the baseline
    session = _check(PIL.Image.fromarray(a), truth, tmp_path)
    assert [len(ln["boxes"]) for ln in session["lines"]] == [
        len(t) for t in TEXT]


def test_unsure_orientation_keeps_the_photo(tmp_path, monkeypatch):
    """When the orientation check only guesses (no punctuation to tell),
    the photo is not turned: a guess turned level two-line photos
    sideways and ruined them."""
    page, truth = _write()
    monkeypatch.setattr(seg, "_orientation", lambda rgb: (
        270, {"runs": "vertical", "marks": [-1, 1], "sure": False}))
    session = _check(page, truth, tmp_path)
    assert session["rotation"] == 0
    assert session["orientation"]["guess"] == 270
    assert any("rotate=270" in w and "left as it is" in w
               for w in session["warnings"])
    monkeypatch.setattr(seg, "_orientation", lambda rgb: (
        90, {"runs": "vertical", "marks": [-1, 1], "sure": True}))
    sure = seg.segment_image(page.rotate(90, expand=True),
                             work_dir=str(tmp_path / "sure"))
    assert sure["rotation"] == 90 and len(sure["lines"]) == len(TEXT)
