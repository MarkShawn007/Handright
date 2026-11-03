# coding: utf-8
"""Tests for handright.effects (capture models)."""
import json
import multiprocessing
import os
import pickle
import random
import subprocess
import sys
import time

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import pytest

from handright import Template, handwrite
from handright import effects as fx
from handright.effects import Effect, apply_effect, describe, presets
from tests.util import get_default_font

PAPER = (246, 245, 241)
INK = (34, 44, 84)
REQUIRED = ("clean", "scan", "scan-gray", "scan-bw", "adf", "photocopy",
            "fax", "phone", "phone-flash", "phone-night", "scan-app",
            "print-scan", "aged")


def synthetic_page(width=360, height=480, ink_box=None, rules=True,
                   rule_width=1, rule_color=(170, 190, 220)):
    """Ruled paper with crosses of blue-black ink; returns (image, alpha)."""
    img = PIL.Image.new("RGB", (width, height), PAPER)
    draw = PIL.ImageDraw.Draw(img)
    for y in range(40, height, 30) if rules else ():
        draw.line([(10, y), (width - 10, y)], fill=rule_color,
                  width=rule_width)
    mask = PIL.Image.new("L", (width, height), 0)
    marks = PIL.ImageDraw.Draw(mask)
    if ink_box is None:
        for i in range((height - 80) // 30):
            y = 50 + i * 30
            for x in range(30, width - 40, 26):
                marks.line([(x, y), (x + 14, y + 16)], fill=255, width=3)
                marks.line([(x + 14, y), (x, y + 16)], fill=255, width=3)
    else:
        marks.rectangle(ink_box, fill=255)
    alpha = np.asarray(mask, np.float32) / 255.0
    arr = np.asarray(img, np.float32)
    arr = arr * (1 - alpha[..., None]) + np.float32(INK) * alpha[..., None]
    return PIL.Image.fromarray(np.uint8(arr + 0.5)), alpha


@pytest.fixture(scope="module")
def page():
    return synthetic_page()


def test_presets_and_describe_are_plain_json():
    table = presets()
    for name in REQUIRED:
        assert name in table
    for entry in table.values():
        assert entry["description_zh"] and entry["description_en"]
        assert entry["defaults"]["device"]
    text = json.dumps(describe(), ensure_ascii=False)
    assert "jpeg_quality" in text
    desc = Effect("phone", strength=0.5, desk="wood").describe()
    json.dumps(desc)
    assert desc["params"]["desk"] == "wood"
    assert desc["pipeline"]
    for name in presets():  # every built-in preset is native
        if name != "augraphy":
            assert Effect(name).describe()["augraphy"] == []
    assert Effect("augraphy").describe()["augraphy"]
    info = describe()["augraphy"]
    assert "InkBleed" in info["phases"]["ink"]
    assert "ColorPaper" in info["phases"]["paper"]
    assert describe()["params"]["augraphy"]["default"] is None


@pytest.mark.parametrize("name", sorted(presets()))
def test_every_preset_runs_and_is_deterministic(page, name):
    if name == "augraphy":
        pytest.importorskip("augraphy")
    image, alpha = page
    effect = Effect(name)
    out = effect.apply(image, alpha, 1234, 0)
    assert isinstance(out, PIL.Image.Image)
    mode = presets()[name]["defaults"]["mode"]
    assert out.mode == ("RGB" if mode == "color" else "L")
    assert min(out.size) >= 64
    again = effect.apply(image, alpha, 1234, 0)
    assert again.tobytes() == out.tobytes()
    if name != "clean":
        other = effect.apply(image, alpha, 1234, 1)
        assert other.tobytes() != out.tobytes()
        assert np.asarray(out).std() > 5  # not blank
    # the inputs are left alone
    assert image.tobytes() == synthetic_page()[0].tobytes()


def test_global_random_state_is_restored(page):
    image, alpha = page
    random.seed(5)
    np.random.seed(5)
    expected = ([random.random() for _ in range(3)],
                list(np.random.random(3)))
    random.seed(5)
    np.random.seed(5)
    for name in ("scan", "photocopy", "fax", "phone-flash", "scan-app",
                 "aged"):
        Effect(name, hand_shadow_p=1.0).apply(image, alpha, 99, 2)
    got = ([random.random() for _ in range(3)], list(np.random.random(3)))
    assert got == expected


@pytest.mark.parametrize("name", ["scan", "scan-gray", "scan-bw", "adf",
                                  "photocopy", "fax", "phone", "scan-app",
                                  "print-scan", "aged"])
def test_strength_zero_keeps_the_input(page, name):
    image, alpha = page
    out = Effect(name, strength=0).apply(image, alpha, 7, 0)
    assert out.size == image.size
    ref = np.asarray(image.convert(out.mode), np.float32)
    assert np.abs(np.asarray(out, np.float32) - ref).mean() < 0.5


def test_strength_scales_the_change(page):
    image, alpha = page
    src = np.asarray(image, np.float32)

    def change(s):
        out = Effect("scan", strength=s).apply(image, alpha, 7, 0)
        return np.abs(np.asarray(out, np.float32) - src).mean()

    assert change(0.1) < change(1.0) < change(2.0)


def test_output_modes(page):
    image, alpha = page
    bw = Effect("scan-bw").apply(image, alpha, 3, 0)
    assert bw.mode == "L"
    assert set(np.unique(np.asarray(bw))) <= {0, 255}
    fax = Effect("fax").apply(image, alpha, 3, 0)
    assert fax.mode == "L"
    assert set(np.unique(np.asarray(fax))) <= {0, 255}
    assert fax.width < image.width  # 204 dpi from a 300 dpi page
    mfp = Effect("mfp-pdf").apply(image, alpha, 3, 0)
    assert mfp.mode == "L" and mfp.width == round(image.width * 200 / 300)
    assert mfp.info["dpi"] == (200, 200)
    phone = Effect("phone").apply(image, alpha, 3, 0)
    assert phone.mode == "RGB"
    assert abs(phone.width / phone.height - 0.75) < 0.01
    clean = Effect("clean").apply(image, alpha, 3, 0)
    assert clean.tobytes() == image.tobytes()
    gray = Effect("scan", mode="gray", jpeg_quality=None).apply(
        image, alpha, 3, 0)
    assert gray.mode == "L"


def _text_page(w=600, h=800):
    """Blank paper with 'text lines' of crosses in the upper part, a short
    last line and a right-aligned signature: the layout a mirrored copy
    of the front would give away."""
    img = PIL.Image.new("RGB", (w, h), PAPER)
    mask = PIL.Image.new("L", (w, h), 0)
    draw = PIL.ImageDraw.Draw(mask)
    rows = [(60, w - 60)] * 8 + [(60, 260)]
    for i, (x0, x1) in enumerate(rows):
        y = 60 + i * 64
        for x in range(x0 + (50 if i == 0 else 0), x1, 26):
            draw.line([(x, y), (x + 20, y + 24)], fill=255, width=4)
            draw.line([(x + 20, y), (x, y + 24)], fill=255, width=4)
    for x in range(w - 200, w - 80, 26):  # the signature
        draw.line([(x, 640), (x + 20, 664)], fill=255, width=4)
        draw.line([(x + 20, 640), (x, 664)], fill=255, width=4)
    alpha = np.asarray(mask, np.float32) / 255.0
    arr = np.asarray(img, np.float32)
    arr = arr * (1 - alpha[..., None]) + np.float32(INK) * alpha[..., None]
    return PIL.Image.fromarray(np.uint8(arr + 0.5)), alpha


def _ghost(image, alpha, seed, page=0, **kw):
    quiet = dict(skew_deg=0.0, lid=False, dust=0, noise=0, sharpen=0,
                 jpeg_quality=None, background_removal=0.0)
    quiet.update(kw)
    with_ghost = Effect("scan", **quiet).apply(image, alpha, seed, page)
    quiet["show_through"] = 0.0
    without = Effect("scan", **quiet).apply(image, alpha, seed, page)
    diff = (np.asarray(without, np.float32).mean(axis=2)
            - np.asarray(with_ghost, np.float32).mean(axis=2))
    return diff - np.median(diff)  # the auto exposure shifts a level


def test_show_through_is_another_page_not_this_one_mirrored():
    image, alpha = _text_page()
    mirrored = np.ascontiguousarray(alpha[:, ::-1])
    blur = cv2.GaussianBlur(mirrored, (0, 0), 3.0)
    for seed in (3, 4, 5, 6):
        diff = _ghost(image, alpha, seed, show_through=0.12,
                      back_written=1.0)
        assert diff.max() > 3.0  # a back is written: its ghost shows
        assert diff.min() > -1.5  # the ghost only darkens
        g = cv2.GaussianBlur(np.maximum(diff, 0), (0, 0), 3.0)
        corr = np.corrcoef(g.ravel(), blur.ravel())[0, 1]
        assert corr < 0.6, corr  # a mirror of the front would be ~0.9
        # the signature never shows up mirrored on its own: its mirrored
        # place gets no more ghost than the middle of the same rows
        sig = np.maximum(diff[630:675, 80:200], 0).mean()
        mid = np.maximum(diff[630:675, 240:360], 0).mean()
        assert sig < 2.0 * mid + 0.3, (sig, mid)
    # pages of a document get different backs
    a = _ghost(image, alpha, 3, 0, show_through=0.12, back_written=1.0)
    b = _ghost(image, alpha, 3, 1, show_through=0.12, back_written=1.0)
    assert np.abs(a - b).mean() > 0.05


def test_show_through_needs_a_written_back_and_is_faint_on_a_desk():
    image, alpha = _text_page()
    blank = _ghost(image, alpha, 3, show_through=0.12, back_written=0.0)
    assert np.abs(blank).max() <= 1.0
    lin = fx._to_linear(np.asarray(image))
    loss = {}
    for device in ("flatbed", "phone"):
        p = fx._resolve("scan", {"device": device, "show_through": 0.12,
                                 "back_written": 1.0, "desk": "white"})
        ctx = fx._Ctx(p, 1.0, 9, 0, 300.0)
        out = lin.copy()
        fx._show_through(ctx, out, alpha)
        loss[device] = float((lin - out).sum())
    assert 0.0 < loss["phone"] < 0.7 * loss["flatbed"]


def test_back_page_layout_differs_from_the_front():
    _, alpha = _text_page()
    small = cv2.resize(alpha, (300, 400), interpolation=cv2.INTER_AREA)
    mm = 300.0 / 25.4 / 2
    starts, ends = set(), set()
    for seed in range(8):
        back = fx._back_page(np.random.default_rng(seed), small, mm,
                             False)
        rows = np.nonzero(back.sum(axis=1) > 0.5)[0]
        starts.add(int(rows[0]) // 16)
        ends.add(int(rows[-1]) // 16)
        # never the front's signature alone in its place
        sig = back[318:334, 200:260].sum()
        assert sig <= 2.0 * back[318:334, 100:160].sum() + 1.0
    assert len(starts) > 1 and len(ends) > 2


def test_dust_stays_put_while_the_page_moves():
    image, alpha = synthetic_page(600, 800, ink_box=(0, 0, 0, 0),
                                  rules=False)
    effect = Effect("scan", dust=20, noise=0, background_removal=0.0,
                    jpeg_quality=None, show_through=0.0, lid=False)
    a = np.asarray(effect.apply(image, alpha, 5, 0).convert("L"), float)
    b = np.asarray(effect.apply(image, alpha, 5, 1).convert("L"), float)
    paper = np.median(a)
    dark_a = a < paper - 25
    dark_b = b < paper - 25
    # blank paper: whatever is dark is dust or hair on the glass
    assert dark_a.sum() > 0
    overlap = (dark_a & dark_b).sum() / max(dark_a.sum(), 1)
    assert overlap > 0.6


def test_pickle_round_trip(page):
    image, alpha = page
    effect = Effect("phone", strength=0.6, desk="wood", light="lamp")
    clone = pickle.loads(pickle.dumps(effect))
    assert clone == effect
    assert repr(clone) == repr(effect)
    assert (clone.apply(image, alpha, 1, 0).tobytes()
            == effect.apply(image, alpha, 1, 0).tobytes())


def test_standalone_call_and_helper(page):
    image, _ = page
    a = Effect("scan")(image, seed="s")
    b = apply_effect(image, "scan", seed="s")
    assert a.tobytes() == b.tobytes()
    c = apply_effect(image, "scan", seed="t")
    assert c.tobytes() != a.tobytes()
    rgba = image.convert("RGBA")
    assert Effect("phone", strength=0.5)(rgba, seed=1).mode == "RGB"
    gray = image.convert("L")
    assert Effect("scan-gray")(gray, seed=1).mode == "L"


def test_parameter_validation():
    with pytest.raises(ValueError):
        Effect("no-such-preset")
    with pytest.raises(TypeError):
        Effect("scan", no_such_param=1)
    with pytest.raises(ValueError):
        Effect("scan", mode="sepia")
    with pytest.raises(ValueError):
        Effect("scan", jpeg_quality=[90, 80])
    with pytest.raises(ValueError):
        Effect("scan", strength=-1)
    assert Effect("scan", jpeg_quality=(80, 90)).params["jpeg_quality"] == [
        80.0, 90.0]


def test_handwrite_with_effect():
    template = Template(
        background=PIL.Image.new("RGB", (240, 180), PAPER),
        font=get_default_font(24), line_spacing=32, left_margin=10,
        top_margin=10, right_margin=10, bottom_margin=10)
    text = "我能吞下玻璃而不伤身体。" * 3
    by_name = list(handwrite(text, template, seed=1, effect="scan"))
    by_obj = list(handwrite(text, template, seed=1, effect=Effect("scan")))
    assert by_name and all(p.mode == "RGB" for p in by_name)
    assert [p.tobytes() for p in by_name] == [p.tobytes() for p in by_obj]
    plain = list(handwrite(text, template, seed=1))
    assert by_name[0].tobytes() != plain[0].tobytes()


def test_a4_scan_speed():
    image, alpha = synthetic_page(2480, 3508)
    effect = Effect("scan")
    effect.apply(image, alpha, 1, 0)  # warm caches
    start = time.perf_counter()
    out = effect.apply(image, alpha, 1, 1)
    elapsed = time.perf_counter() - start
    assert out.size == (2480, 3508)
    # budget is 1 s on a desktop; leave head-room for slow CI runners
    assert elapsed < 5.0, elapsed


def _luma(img):
    return np.asarray(img.convert("L"), np.float32)


def test_skew_is_never_square_and_never_large():
    rng = np.random.default_rng(3)
    draws = np.array([fx._skew(rng, 0.45, 1.0) for _ in range(4000)])
    assert np.abs(draws).min() >= 0.3 * 0.45 - 1e-9
    assert np.abs(draws).max() <= 1.2
    assert 0.3 < np.median(np.abs(draws)) < 0.6
    assert 0.4 < (draws > 0).mean() < 0.6
    assert fx._skew(rng, 0.45, 0.0) == 0.0


def test_flatbed_shows_lid_band_with_edge_shadow():
    # blank sheet: whatever is darker than the paper near the borders is
    # the paper edge's shadow on the lid; the lid band itself differs
    image, alpha = synthetic_page(600, 800, ink_box=(0, 0, 0, 0),
                                  rules=False)
    quiet = dict(dust=0, noise=0, sharpen=0, jpeg_quality=None,
                 background_removal=0.0, show_through=0.0)
    found = 0
    for seed in range(6):
        out = _luma(Effect("scan", **quiet).apply(image, alpha, seed, 0))
        paper = float(np.median(out))
        border = np.concatenate([out[:40].ravel(), out[-40:].ravel(),
                                 out[:, :40].ravel(), out[:, -40:].ravel()])
        if border.min() < paper - 6:
            found += 1
        # the middle of the sheet is untouched by the placement
        assert abs(float(np.median(out[300:500, 200:400])) - paper) < 2
    assert found >= 4


def test_adf_backing_frames_the_sheet():
    image, alpha = synthetic_page(600, 800, ink_box=(0, 0, 0, 0),
                                  rules=False)
    quiet = dict(dust=0, noise=0, sharpen=0, jpeg_quality=None,
                 background_removal=0.0, show_through=0.0, streaks=0)
    # entropies 2 and 13 draw a grey and a black feeder backing; it shows
    # above the late lead edge and in the skew wedges
    grey = _luma(Effect("adf", **quiet).apply(image, alpha, 2, 0))
    black = _luma(Effect("adf", **quiet).apply(image, alpha, 13, 0))
    assert 120 < grey[:6].min() < np.median(grey) - 30
    assert black[:6].min() < 80
    for out in (grey, black):
        assert abs(float(np.median(out[200:600, 150:450]))
                   - float(np.median(out))) < 2


def test_camera_round_trip_on_a_curled_sheet():
    w, h = 1240, 1754
    cam = fx._Camera(w, h, 1512, 2016, pitch=12.0, roll=2.0, yaw=1.0,
                     fill=0.9, offset=(0.2, -0.3))
    sheet = fx._Sheet(np.random.default_rng(1), w, h, 2.0)
    rng = np.random.default_rng(2)
    x = rng.uniform(-w / 2, w / 2, 500)
    y = rng.uniform(-h / 2, h / 2, 500)
    lift = sheet.height(x, y)
    uv = cam.project(x, y, lift)
    bx, by, blift = cam.unproject(uv[:, 0], uv[:, 1], sheet, iters=8)
    assert np.abs(bx - x).max() < 0.05
    assert np.abs(by - y).max() < 0.05
    assert np.abs(blift - lift).max() < 0.05
    # the top of the page recedes for a positive pitch
    top = cam.project(np.array([-w / 2, w / 2]), np.array([-h / 2, -h / 2]))
    bottom = cam.project(np.array([-w / 2, w / 2]), np.array([h / 2, h / 2]))
    assert np.ptp(top[:, 0]) < np.ptp(bottom[:, 0])


def test_sheet_bow_stays_paper_like():
    w, h = 2480, 3508
    for seed in range(20):
        sheet = fx._Sheet(np.random.default_rng(seed), w, h, 1.0)
        xs, ys = np.meshgrid(np.linspace(-w / 2, w / 2, 41),
                             np.linspace(-h / 2, h / 2, 57))
        z = sheet.height(xs, ys)
        assert z.min() >= 0.0
        assert z.max() <= 0.04 * w  # never a rendered cylinder
        gx, gy = sheet.slope(xs, ys)
        assert np.hypot(gx, gy).max() < 0.5


def test_phone_flat_sheet_has_straight_edges():
    image, alpha = synthetic_page()
    flat = Effect("phone", sheet_curl=0.0, jpeg_quality=None,
                  hand_shadow_p=0.0)
    curled = Effect("phone", sheet_curl=0.03, jpeg_quality=None,
                    hand_shadow_p=0.0)
    a = flat.apply(image, alpha, 21, 0)
    b = curled.apply(image, alpha, 21, 0)
    assert a.size == b.size
    assert a.tobytes() != b.tobytes()


@pytest.mark.parametrize("side", ["top", "bottom", "left", "right"])
def test_occluder_shadow_enters_from_the_photographer_side(side):
    w, h = 192, 256
    near = {"top": (0.0, -1.0), "bottom": (0.0, 1.0), "left": (-1.0, 0.0),
            "right": (1.0, 0.0)}[side]
    for seed in range(4):
        m = fx._occluder_mask((w, h), near, np.random.default_rng(seed))
        assert m.shape == (h, w)
        assert 0.0 <= m.min() and m.max() <= 1.0 and m.sum() > 0
        ys, xs = np.mgrid[0:h, 0:w]
        cy = float((m * ys).sum() / m.sum()) / h
        cx = float((m * xs).sum() / m.sum()) / w
        centre = {"top": cy < 0.45, "bottom": cy > 0.55, "left": cx < 0.45,
                  "right": cx > 0.55}
        assert centre[side]
        # the arm reaches out of the frame on that side
        edge = {"top": m[0], "bottom": m[-1], "left": m[:, 0],
                "right": m[:, -1]}[side]
        assert edge.max() > 0.3
        # a soft penumbra, not a hard polygon
        assert ((m > 0.05) & (m < 0.95)).sum() > 0.2 * (m > 0.5).sum()


def test_occluder_shadow_moves_away_from_the_light():
    w, h = 192, 256
    still = fx._occluder_mask((w, h), (0.0, 1.0), np.random.default_rng(2))
    moved = fx._occluder_mask((w, h), (0.0, 1.0), np.random.default_rng(2),
                              disp=(0.0, -60.0))
    ys = np.mgrid[0:h, 0:w][0]
    assert (moved * ys).sum() / moved.sum() < (still * ys).sum() / \
        still.sum() - 20


def test_light_strip_points_at_the_light():
    for mode in ("linear", "gaussian"):
        m = fx._light_strip((64, 80), np.array([1.0, 0.0]), mode,
                            np.random.default_rng(0))
        assert m.shape == (80, 64)
        assert m[:, -1].mean() > m[:, 0].mean()
        assert 0.0 <= m.min() and m.max() <= 1.0


@pytest.mark.parametrize("kind", ["white", "grey", "wood", "dark"])
def test_desk_textures(kind):
    desk = fx._desk_texture(np.random.default_rng(1), kind, 120, 90)
    assert desk.shape == (120, 90, 3) and desk.dtype == np.float32
    assert np.isfinite(desk).all() and desk.min() > 0
    rgb = np.float32(fx._DESK_COLORS[kind][0]) / 255.0
    mean = fx._srgb(desk.reshape(-1, 3).mean(axis=0))
    assert np.abs(mean - rgb).max() < 0.12


def test_photocopy_blackens_ink_and_drops_light_rules():
    quiet = dict(jpeg_quality=None, dust=0)
    # a solid patch of ink becomes solid toner (the sheet moves a few mm
    # on the glass, so only the middle of the patch is compared)
    image, alpha = synthetic_page(ink_box=(80, 120, 280, 360), rules=False)
    for seed in (8, 9):
        copy = _luma(Effect("photocopy", **quiet).apply(image, alpha, seed,
                                                        0))
        scan = _luma(Effect("scan-gray", **quiet).apply(image, alpha, seed,
                                                        0))
        mid = (slice(190, 290), slice(140, 220))
        assert np.median(copy[mid]) < np.median(scan[mid]) - 10
        assert np.median(copy[mid]) < 45
    # the pale blue rules fade on the copy
    image, alpha = synthetic_page(ink_box=(0, 0, 0, 0))

    def rule_pixels(out):
        inner = out[60:-60, 60:-60]
        return int((inner < np.median(inner) - 5).sum())

    copy = _luma(Effect("photocopy", **quiet).apply(image, alpha, 8, 0))
    scan = _luma(Effect("scan-gray", **quiet).apply(image, alpha, 8, 0))
    assert rule_pixels(scan) > 2000
    assert rule_pixels(copy) < 0.4 * rule_pixels(scan)


def test_toner_only_touches_printed_marks():
    image, alpha = synthetic_page(400, 300)
    lin = fx._to_linear(np.asarray(image))
    before = lin.copy()
    ctx = fx._Ctx(fx._resolve("print-scan", {}), 1.0, 5, 0, 300.0)
    fx._toner(ctx, lin, alpha)
    changed = np.abs(lin - before).max(axis=2) > 1e-4
    src = _luma(image)
    rules = (src < 236) & (alpha < 0.01)
    ink = alpha > 0.5
    assert changed[rules].mean() > 0.5
    assert changed[ink].mean() < 0.01
    # the halftone planes spill a pixel or two past the rules
    rim = cv2.dilate(rules.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    blank = ~rim & ~ink
    assert changed[blank].mean() < 0.05  # fog specks only


def test_printed_rules_become_a_halftone_with_the_same_density():
    img = PIL.Image.new("RGB", (400, 300), PAPER)
    draw = PIL.ImageDraw.Draw(img)
    for y in range(30, 300, 30):
        draw.line([(0, y), (399, y)], fill=(150, 205, 175), width=3)
    lin = fx._to_linear(np.asarray(img))
    before = lin.copy()
    alpha = np.zeros((300, 400), np.float32)
    ctx = fx._Ctx(fx._resolve("print-scan", {}), 1.0, 5, 0, 300.0)
    fx._toner(ctx, lin, alpha)
    absorbed = (1.0 - lin).sum(axis=(0, 1)) / (1.0 - before).sum(axis=(0, 1))
    assert np.all(np.abs(absorbed - 1.0) < 0.12), absorbed
    # along a rule the flat tint breaks into dots of toner
    row = fx._srgb(lin[91, 20:380]) * 255.0
    flat = fx._srgb(before[91, 20:380]) * 255.0
    assert row.std(axis=0).max() > 4.0 * flat.std(axis=0).max() + 2.0
    # and it is still green
    assert row[:, 1].mean() > row[:, 0].mean() + 5


def _child_render(args):
    name, seed, page_no = args
    image, alpha = synthetic_page()
    return Effect(name).apply(image, alpha, seed, page_no).tobytes()


def test_same_output_in_worker_processes():
    jobs = [(n, 77, i) for n in ("scan", "phone", "scan-app", "photocopy")
            for i in (0, 1)]
    here = [_child_render(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        there = pool.map(_child_render, jobs)
    assert here == there


def test_scan_and_phone_do_not_import_augraphy():
    code = (
        "import sys, PIL.Image\n"
        "from handright.effects import Effect\n"
        "img = PIL.Image.new('RGB', (200, 260), (240, 240, 236))\n"
        "for n in ('scan', 'adf', 'phone', 'phone-wechat', 'scan-app', "
        "'fax', 'print-scan'):\n"
        "    Effect(n, hand_shadow_p=1.0)(img, seed=1)\n"
        "print('augraphy' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True,
                         cwd=str(__import__("pathlib").Path(
                             __file__).resolve().parents[1]))
    assert out.stdout.strip() == "False"


def test_a4_phone_speed():
    image, alpha = synthetic_page(2480, 3508)
    effect = Effect("phone", hand_shadow_p=1.0)
    effect.apply(image, alpha, 1, 0)  # warm caches
    start = time.perf_counter()
    out = effect.apply(image, alpha, 1, 1)
    elapsed = time.perf_counter() - start
    assert out.size == (3024, 4032)
    # budget is 2.5 s; leave head-room for slow CI runners
    assert elapsed < 8.0, elapsed


def test_capture_records_its_jpeg_quality(page):
    image, alpha = page
    for name in ("scan", "adf", "photocopy", "phone", "phone-wechat",
                 "scan-app", "scan-app-bw"):
        effect = Effect(name)
        out = effect.apply(image, alpha, 4, 0)
        q = out.info.get("jpeg_quality")
        span = effect.params["jpeg_quality"]
        assert isinstance(q, int) and span[0] - 1 <= q <= span[1] + 1, (
            name, q)
    for name in ("scan-bw", "fax"):
        assert "jpeg_quality" not in Effect(name).apply(image, alpha, 4,
                                                        0).info
    out = Effect("phone-wechat", jpeg_quality=None, long_edge=300).apply(
        image, alpha, 4, 0)
    assert max(out.size) == 300
    assert "jpeg_quality" not in out.info  # resized after the camera JPEG


@pytest.mark.parametrize("name", ["phone", "phone-night", "phone-flash",
                                  "scan-app"])
def test_phone_ink_keeps_its_hue_and_is_never_crushed(name):
    """FX3 / golden rule 9: blue-black ink stays blue and its cores stay
    around sRGB 18-45, not 0 (no sharpening undershoot to black)."""
    image, alpha = synthetic_page(720, 960)
    for seed in (1, 2):
        out = np.asarray(Effect(name, jpeg_quality=None).apply(
            image, alpha, seed, 0).convert("RGB"), np.float32)
        y = out @ np.float32([0.299, 0.587, 0.114])
        core = y <= np.percentile(y, 1.5)
        rgb = out[core].mean(axis=0)
        assert 15.0 < float(y[core].mean()) < 50.0, rgb
        assert float(rgb[2] - rgb[0]) > 10.0, rgb  # still blue
        assert (y < 8).mean() < 1e-4


def test_edge_shadow_stops_at_the_paper_corner():
    w, h = 600, 800
    d1, d2 = 2.0, 8.0
    # just above the top edge, over the paper vs past its left corner
    over = fx._edge_shadow(np.float32([100.0]), np.float32([-2.0]), w, h,
                           d1, d2, -1)[0]
    past = fx._edge_shadow(np.float32([-30.0]), np.float32([-2.0]), w, h,
                           d1, d2, -1)[0]
    assert over > 0.5
    assert past < 0.05 * over
    # the shadow edge facing away from the lamp is the stronger one
    top = fx._edge_shadow(np.float32([300.0]), np.float32([-3.0]), w, h,
                          d1, d2, -1)[0]
    left = fx._edge_shadow(np.float32([-3.5]), np.float32([400.0]), w, h,
                           d1, d2, -1)[0]
    assert top > 2.5 * left


def test_drum_dirt_streaks_and_repeats_once_per_turn():
    h, w, mm = 3508, 2480, 300 / 25.4
    found_mark = found_streak = False
    for seed in range(12):
        dirt = fx._drum_dirt(np.random.default_rng(seed), h, w, mm, 1.0)
        assert dirt.min() >= 0.0 and dirt.max() <= 1.0
        cols = (dirt > 0.02).mean(axis=0)
        if (cols > 0.5).any():  # a streak runs along the whole feed
            found_streak = True
            assert (cols > 0.5).sum() <= 2 * 8  # a few px wide
        rows = dirt.max(axis=1)
        marks = np.nonzero(rows > 0.1)[0]
        if marks.size and not (cols > 0.5).any():
            found_mark = True
            # the same mark again one drum circumference further down
            starts = marks[np.r_[True, np.diff(marks) > 50]]
            gaps = np.diff(starts) / mm
            assert gaps.size and np.all((gaps > 70) & (gaps < 130)), gaps
    assert found_mark and found_streak


def test_flash_light_comes_from_the_camera_without_clipping():
    image, alpha = synthetic_page(600, 800, ink_box=(0, 0, 0, 0),
                                  rules=False)
    for seed in (1, 2, 3):
        effect = Effect("phone-flash", jpeg_quality=None, noise=0,
                        sheet_curl=0.0)
        out = np.asarray(effect.apply(image, alpha, seed, 0).convert("L"),
                         np.float32)
        paper = out[out > 120]
        assert np.percentile(paper, 99.5) < 252  # no clipped hot centre
        assert np.percentile(paper, 99.5) > 220
        assert (out >= 254).mean() < 0.002


def test_hairs_wander_and_taper():
    for seed in range(6):
        pts, widths, lift, blur = fx._hair_shape(
            np.random.default_rng(seed), 100.0, 1.2, 1.0)
        assert widths[0] < 0.5 * widths.max()
        assert widths[-1] < 0.5 * widths.max()
        turn = np.diff(np.unwrap(np.arctan2(*np.diff(pts, axis=0).T[::-1])))
        assert np.abs(turn).std() > 1e-3  # not a constant-curvature arc
        assert 0.0 <= lift.min() and lift.max() <= 1.0
        assert 1.0 <= blur <= 3.0


def test_wood_grain_runs_across_the_frame():
    for seed in range(4):
        desk = fx._desk_texture(np.random.default_rng(seed), "wood", 400,
                                300, 2.0)
        lum = fx._luma709(desk)
        a = float(lum.mean(axis=0).std())
        b = float(lum.mean(axis=1).std())
        assert max(a, b) > 2.5 * min(a, b)  # lines span the whole desk


def test_scan_app_bw_drops_pale_rules():
    image, alpha = synthetic_page(720, 960, rule_width=2,
                                  rule_color=(165, 188, 225))
    out = np.asarray(Effect("scan-app-bw", jpeg_quality=None).apply(
        image, alpha, 3, 0))
    gray = np.asarray(Effect("scan-app-gray", jpeg_quality=None).apply(
        image, alpha, 3, 0), np.float32)
    # pixels of the pale rules: clearly darker than the paper, far
    # lighter than the ink
    paper = np.percentile(gray, 90)
    rule = (gray < paper - 12) & (gray > 0.6 * paper)
    rule &= cv2.dilate((gray < 0.45 * paper).astype(np.uint8),
                       np.ones((9, 9), np.uint8)) == 0
    assert rule.sum() > 500
    assert (out[rule] == 0).mean() < 0.5


def test_night_noise_is_mostly_luma():
    image, alpha = synthetic_page(720, 960, ink_box=(0, 0, 0, 0),
                                  rules=False)
    out = Effect("phone-night", jpeg_quality=None, sheet_curl=0.0,
                 hand_shadow_p=0.0).apply(image, alpha, 5, 0)
    ycc = np.asarray(out.convert("YCbCr"), np.float32)
    h, w = ycc.shape[:2]
    mid = ycc[h // 3:2 * h // 3, w // 3:2 * w // 3]
    small = cv2.resize(mid, (mid.shape[1] // 8, mid.shape[0] // 8),
                       interpolation=cv2.INTER_AREA)
    detrend = small - cv2.GaussianBlur(small, (0, 0), 6.0)
    sd = detrend.reshape(-1, 3).std(axis=0)
    assert sd[1] < 0.6 * sd[0] and sd[2] < 0.6 * sd[0], sd


# -- delivered output on a real page (after the preset's own JPEG) -------------
class _Capture(object):
    """An effect that keeps the clean page and its ink coverage."""
    preset = "capture"

    def __init__(self):
        self.got = []

    def apply(self, page, coverage, entropy, num):
        self.got.append((page.copy(), np.asarray(coverage, np.float32)))
        return page


@pytest.fixture(scope="module")
def real_page():
    """An A5 lined page at 300 dpi in blue-black ballpoint (api.write)."""
    from handright import api
    from tests.util import abs_path
    font = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                    "Font-Simplified Chinese Fonts.ttf")
    cap = _Capture()
    text = ("上周五的数学作业我没有按时交上来，这件事是我的错。那天放学以后我先"
            "去打了一会儿篮球，回家吃完饭又看了半个小时的电视，等到真正坐下来"
            "写作业的时候已经九点多了。") * 2
    api.write(text, font=font, paper="lined", size="A5", seed=3,
              effect=cap, jobs=1)
    return cap.got[0]


def _lin8(u):
    u = np.asarray(u, np.float64) / 255.0
    return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)


def _enc8(v):
    v = np.clip(v, 0.0, 1.0)
    return 255.0 * np.where(v <= 0.0031308, 12.92 * v,
                            1.055 * v ** (1 / 2.4) - 0.055)


def _stroke_cores(img):
    """Luma of the stroke cores (the darkest pixel across each stroke,
    blobs left out) and the white-balanced B - R of their median."""
    a = np.asarray(img.convert("RGB"), np.float32)
    y = a @ np.float32([0.2126, 0.7152, 0.0722])
    bg = cv2.GaussianBlur(cv2.dilate(y, np.ones((31, 31), np.uint8)),
                          (0, 0), 15)
    ink = (y < 0.55 * bg) & (bg > 120)
    blob = cv2.dilate(cv2.erode(ink.astype(np.uint8), np.ones((9, 9),
                                                              np.uint8)),
                      np.ones((25, 25), np.uint8)) > 0
    ink &= ~blob
    core = ink & (y <= cv2.erode(y, np.ones((3, 3), np.uint8)) + 0.01)
    near = cv2.dilate(ink.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    paper = np.median(a[near & (y > 0.9 * bg) & (bg > 120)], axis=0)
    wb = _enc8(_lin8(np.median(a[core], axis=0)) / _lin8(paper)
               * _lin8(235.0))
    return y[core], float(wb[2] - wb[0])


@pytest.mark.parametrize("name", ["scan-app", "scan-app-gray",
                                  "phone-wechat"])
def test_delivered_stroke_cores_are_never_crushed(real_page, name):
    """Golden rule 9 on the delivered JPEG: cores stay around 25-50 sRGB,
    under 1 % of them below 10 (the JPEG's ringing has room)."""
    page, cov = real_page
    for seed in (1, 2):
        cores, _ = _stroke_cores(Effect(name).apply(page, cov, seed, 0))
        assert cores.size > 2000
        assert (cores < 10).mean() < 0.01, (seed, (cores < 10).mean())
        assert 25.0 < float(np.median(cores)) < 66.0, np.median(cores)


@pytest.mark.parametrize("name,low", [("phone", 25.0), ("phone-wechat", 15.0),
                                      ("phone-night", 15.0),
                                      ("scan-app", 20.0)])
def test_blue_black_ink_stays_blue_when_delivered(real_page, name, low):
    """Blue-black ballpoint reads navy in the delivered photo (B - R after
    white balance; the clean page has about 48)."""
    page, cov = real_page
    for seed in (1, 2):
        _, bmr = _stroke_cores(Effect(name).apply(page, cov, seed, 0))
        assert bmr > low, (seed, bmr)


def test_flash_never_clips_on_a_real_page(real_page):
    page, cov = real_page
    for seed in (2000, 2001, 2002):
        out = np.asarray(Effect("phone-flash").apply(page, cov, seed, 0)
                         .convert("RGB"), np.float32)
        y = out @ np.float32([0.2126, 0.7152, 0.0722])
        h, w = (s // 64 * 64 for s in y.shape)
        blocks = y[:h, :w].reshape(h // 64, 64, w // 64, 64)
        level = np.percentile(blocks.transpose(0, 2, 1, 3).reshape(
            h // 64, w // 64, -1), 75, axis=2)
        assert level.max() <= 249.0, level.max()
        assert (y >= 250).mean() < 0.002
        assert (out >= 255).any(axis=2).mean() < 0.004


def test_occluder_hand_is_always_one_piece():
    """The forearm pivots at the wrist: no palm or arm floats free."""
    import math
    for seed in range(240):
        rng = np.random.default_rng(seed + 11)
        ang = rng.uniform(0, 2 * math.pi)
        near = (math.cos(ang), math.sin(ang)) if seed % 2 else (0.0, 1.0)
        disp = tuple(rng.uniform(-0.15, 0.15, 2) * 504)
        mask = fx._occluder_mask((378, 504), near, np.random.default_rng(
            seed), disp, rng.uniform(0.012, 0.035))
        n, lab = cv2.connectedComponents((mask > 0.5).astype(np.uint8))
        for i in range(1, n):
            part = lab == i
            assert (part[0].any() or part[-1].any() or part[:, 0].any()
                    or part[:, -1].any()), seed


def test_letter_ruling_counts_as_blank_paper():
    """信纸 / 检讨书 sheets (rules 10 mm apart between frame rules) are
    printed on one side: their back is written as often as a blank
    sheet's (0.35), notebook ruling and grids 0.6."""
    mm = 300 / 25.4 / 4

    def ruled(pitch_mm, frame=False, grid=False):
        m = np.zeros((870, 620), bool)
        for y in np.arange(40, 830, pitch_mm * mm).astype(int):
            m[y, 40:580] = True
        if frame:
            m[30:840, 40] = m[30:840, 580] = True
        if grid:
            for x in np.arange(40, 580, pitch_mm * mm).astype(int):
                m[30:840, x] = True
        return m
    assert fx._sparse_ruling(ruled(10.0, frame=True), mm)
    assert fx._sparse_ruling(ruled(10.0), mm)
    assert not fx._sparse_ruling(ruled(8.0), mm)
    assert not fx._sparse_ruling(ruled(8.0, grid=True), mm)
    assert not fx._sparse_ruling(ruled(8.0, frame=True, grid=True), mm)


def test_back_lines_never_repeat_a_mark_in_one_column():
    """A line reused on the back starts at another place, so a blot on
    it never ghosts several times straight above itself."""
    rng = np.random.default_rng(0)
    small = np.zeros((600, 420), np.float32)
    for k in range(12):  # 12 lines of strokes, a blot on the first
        y = 40 + 45 * k
        small[y - 8:y + 8, 40:380] = (rng.random((16, 340)) < 0.25) * 0.5
    small[40 - 6:40 + 6, 200:212] = 1.0
    for seed in range(20):
        back = fx._back_page(np.random.default_rng(seed), small, 3.0, True)
        if back is None:
            continue
        cols = np.nonzero((back > 0.99).any(axis=0))[0]
        if cols.size == 0:
            continue
        runs = np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)
        rows_per_run = [int(((back[:, r] > 0.99).any(axis=1)).sum() > 13)
                        for r in runs]
        assert max(rows_per_run) == 0, seed  # one blot height per column


# -- laser toner on a printed form ---------------------------------------------
def _form_page():
    """A form-like printed page at 300 dpi: thin black type and lines, a
    grey header bar, a colour photo, a few handwritten strokes."""
    from tests.util import get_default_font
    w, h = 1240, 1300
    img = PIL.Image.new("RGB", (w, h), (251, 251, 249))
    d = PIL.ImageDraw.Draw(img)
    d.rectangle((60, 100, 1180, 190), fill=(205, 205, 205))
    font = get_default_font(44)
    for i, label in enumerate(("姓名", "性别", "出生日期", "学历", "联系电话")):
        y = 260 + 150 * i
        d.line((60, y - 40, 1180, y - 40), fill=(0, 0, 0), width=2)
        d.line((60, y + 60, 760, y + 60), fill=(0, 0, 0), width=1)
        d.text((90, y - 25), label, fill=(0, 0, 0), font=font)
    yy, xx = np.mgrid[0:420, 0:330].astype(np.float32)
    photo = np.empty((420, 330, 3), np.float32)
    photo[:] = (60, 130, 205)
    face = ((xx - 165) / 85) ** 2 + ((yy - 190) / 115) ** 2 < 1
    photo[face] = (226, 180, 150)
    photo[(yy > 300) & (np.abs(xx - 165) < 40 + (yy - 300))] = (35, 40, 55)
    img.paste(PIL.Image.fromarray(photo.astype(np.uint8)), (830, 260))
    alpha = np.zeros((h, w), np.float32)
    marks = PIL.Image.new("L", (w, h), 0)
    md = PIL.ImageDraw.Draw(marks)
    for i in range(5):
        md.line((300, 250 + 150 * i, 700, 230 + 150 * i), fill=255, width=4)
    alpha = np.asarray(marks, np.float32) / 255.0
    arr = np.asarray(img, np.float32)
    arr = arr * (1 - alpha[..., None]) + np.float32(INK) * alpha[..., None]
    return PIL.Image.fromarray(np.uint8(arr + 0.5)), alpha


def test_toner_keeps_type_solid_fills_even_and_photos_in_colour():
    image, alpha = _form_page()
    src = np.asarray(image, np.float32)
    lin = fx._to_linear(np.asarray(image))
    ctx = fx._Ctx(fx._resolve("print-scan", {}), 1.0, 5, 0, 300.0)
    fx._toner(ctx, lin, alpha)
    out = fx._srgb(lin) * 255.0
    ys = src @ np.float32([0.2126, 0.7152, 0.0722])
    yo = out @ np.float32([0.2126, 0.7152, 0.0722])
    away = cv2.dilate((alpha > 0.02).astype(np.uint8),
                      np.ones((15, 15), np.uint8)) == 0
    # black type and lines stay solid black (a laser prints solid black
    # solid), never a grey halftone
    type_px = (ys < 30) & away
    type_px[260:680, 830:1160] = False  # not the photo
    assert type_px.sum() > 3000
    assert np.median(yo[type_px]) < 12.0
    assert np.percentile(yo[type_px], 90) < 45.0
    # the grey bar: fine, even grain, no blotchy mottle
    bar = yo[110:180, 80:1160]
    low = cv2.GaussianBlur(bar, (0, 0), 4.0)
    assert abs(bar.mean() - ys[110:180, 80:1160].mean()) < 4.0
    assert (bar - low).std() > 0.5
    assert low[10:-10, 10:-10].std() < 2.0
    # the photo keeps its colours (a colour laser print)
    ph_s, ph_o = src[300:640, 850:1140], out[300:640, 850:1140]
    sat_s = (ph_s.max(axis=2) - ph_s.min(axis=2)).mean()
    sat_o = (ph_o.max(axis=2) - ph_o.min(axis=2)).mean()
    assert 0.75 * sat_s < sat_o < 1.05 * sat_s, (sat_s, sat_o)
    assert np.abs(ph_o.mean(axis=(0, 1)) - ph_s.mean(axis=(0, 1))).max() \
        < 20.0
    # the handwriting is not touched
    ink = alpha > 0.5
    assert np.abs(out[ink] - src[ink]).max() < 1.0


# -- Augraphy (optional, only when asked for) ----------------------------------
def test_augraphy_steps_are_validated_plain_data():
    pytest.importorskip("augraphy")
    e = Effect("scan", augraphy=["inkbleed", {"name": "DirtyDrum", "p": 1,
                                              "line_width_range": (1, 2)}])
    steps = e.params["augraphy"]
    assert steps == [{"name": "InkBleed", "phase": "ink"},
                     {"name": "DirtyDrum", "phase": "post", "p": 1,
                      "line_width_range": [1, 2]}]
    json.dumps(e.describe())
    assert pickle.loads(pickle.dumps(e)) == e
    assert Effect("scan", augraphy="ColorPaper").params["augraphy"][0][
        "phase"] == "paper"
    with pytest.raises(ValueError, match="did you mean InkBleed"):
        Effect("scan", augraphy=["InkBled"])
    with pytest.raises(ValueError, match="phase"):
        Effect("scan", augraphy=[{"name": "InkBleed", "phase": "wet"}])
    with pytest.raises(ValueError, match="bad arguments"):
        Effect("scan", augraphy=[{"name": "InkBleed", "colour": 3}])
    with pytest.raises(ValueError, match="lines"):
        Effect("scan", augraphy=[{"name": "Scribbles",
                                  "scribbles_type": "text"}])
    with pytest.raises(TypeError):
        Effect("scan", augraphy=[{"name": "InkBleed", "p": object()}])
    with pytest.raises(TypeError, match="list of Augraphy steps"):
        Effect("scan", augraphy=3)


def test_augraphy_is_deterministic_and_leaves_the_folder_alone(
        tmp_path, monkeypatch):
    pytest.importorskip("augraphy")
    from handright import api
    monkeypatch.chdir(tmp_path)
    opts = {"augraphy": ["LowInkRandomLines", "ColorPaper", "SubtleNoise"]}
    kw = dict(paper="lined", size="A5", dpi=80, seed=4, effect="scan",
              effect_options=opts)
    from tests.util import abs_path
    font = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                    "Font-Simplified Chinese Fonts.ttf")
    text = "\f".join(["床前明月光，疑是地上霜。举头望明月，低头思故乡。"] * 3)
    one = api.write(text, font=font, jobs=1, **kw)
    again = api.write(text, font=font, jobs=1, **kw)
    three = api.write(text, font=font, jobs=3, **kw)
    plain = api.write(text, font=font, jobs=1, **dict(kw,
                                                      effect_options=None))
    assert len(one.pages) >= 2
    a = [p.tobytes() for p in one.pages]
    assert a == [p.tobytes() for p in again.pages]
    assert a == [p.tobytes() for p in three.pages]
    assert a != [p.tobytes() for p in plain.pages]
    preset = [api.write("你好", font=font, jobs=1, paper="lined",
                        size="A5", dpi=80, seed=s, effect="augraphy")
              .pages[0].tobytes() for s in (1, 1, 2)]
    assert preset[0] == preset[1] != preset[2]
    assert os.listdir(str(tmp_path)) == []  # no fonts/, augraphy_cache/


def test_presets_never_import_augraphy_unless_asked():
    code = (
        "import sys, PIL.Image\n"
        "from handright.effects import Effect, presets, describe\n"
        "describe()\n"
        "img = PIL.Image.new('RGB', (200, 260), (240, 240, 236))\n"
        "for n in presets():\n"
        "    if n != 'augraphy':\n"
        "        Effect(n)(img, seed=1)\n"
        "print('augraphy' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True,
                         cwd=str(__import__("pathlib").Path(
                             __file__).resolve().parents[1]))
    assert out.stdout.strip() == "False"


def test_augraphy_reaches_the_cli_and_mcp_and_doctor_calls_it_optional():
    from handright import api, cli, mcp_server
    args = cli.build_parser().parse_args(
        ["render", "你好", "--augraphy", "InkBleed, DirtyDrum"])
    assert cli.render_kwargs(args)["effect_options"] == {
        "augraphy": ["InkBleed", "DirtyDrum"]}
    args = cli.build_parser().parse_args(["render", "x", "--augraphy",
                                          "default"])
    assert cli.render_kwargs(args)["effect_options"] == {
        "augraphy": "default"}
    schema = mcp_server.handwrite_tool().schema
    assert schema["properties"]["augraphy"]["type"] == "array"
    report = api.doctor()
    assert report["augraphy"]["optional"] is True
    assert not any("scan effects need" in s for s in report["suggestions"])
