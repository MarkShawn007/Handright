# coding: utf-8
import io
import json
import os

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import pytest

from handright.hand import HandProfile
from handright.hand.ingest import (analyse_cell, dropout, flat_field,
                                   ingest_photo, ingest_scan, load_image)
from handright.hand.sheet import cell_box, make_sheet, save_sheets
from tests.util import abs_path

FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                         "Font-Simplified Chinese Fonts.ttf")
CHARS = "永和九年岁在癸丑暮春之初会于稽山阴兰亭修禊事也群贤毕至少长咸集"
RED = (242, 167, 167)
# Thin strokes resampled twice give IoU ~0.45-0.8 for the right glyph and
# below 0.2 for a wrong one.
IOU_OK = 0.35


# -- synthetic sheets and photos ---------------------------------------------
def fill(sheet, rng, blanks=(), ink=(25, 28, 50), cross=()):
    """Write each cell's char with the test font, slightly moved, scaled and
    rotated. Returns the page and each cell's expected ink mask; cells in
    ``cross`` get a stroke running over the cell border."""
    page = np.asarray(sheet.image, np.float32).copy()
    m = sheet.manifest
    tint = 1.0 - np.array(ink, np.float32) / 255.0
    expected = {}
    for row, col, char in m["cells"]:
        if (row, col) in blanks:
            continue
        x0, y0, x1, y1 = cell_box(m, row, col)
        s = x1 - x0
        font = PIL.ImageFont.truetype(FONT, int(s * rng.uniform(0.6, 0.72)))
        im = PIL.Image.new("L", (s, s), 0)
        dx, dy = rng.uniform(-0.06, 0.06, 2) * s
        PIL.ImageDraw.Draw(im).text((s / 2 + dx, s / 2 + dy), char,
                                    font=font, fill=255, anchor="mm")
        im = im.rotate(rng.uniform(-6, 6), resample=PIL.Image.BICUBIC)
        a = np.asarray(im, np.float32) / 255.0
        page[y0:y1, x0:x1] *= 1.0 - a[..., None] * tint
        expected[(row, col)] = a > 0.5
        if (row, col) in cross:
            stroke = PIL.Image.new("L", page.shape[1::-1], 0)
            PIL.ImageDraw.Draw(stroke).line(
                [x0 + s * 0.5, y0 + s * 0.6, x1 + s * 0.15, y0 + s * 0.7],
                fill=255, width=max(s // 30, 3))
            a = np.asarray(stroke, np.float32) / 255.0
            page *= 1.0 - a[..., None] * tint
    return PIL.Image.fromarray(page.astype(np.uint8)), expected


def photograph(image, rng, scale=0.72, gray=False, occlude=None):
    """A phone photo: perspective, rotation, table background, uneven
    light, noise, blur and JPEG compression."""
    page = np.asarray(image).astype(np.float32)
    h, w = page.shape[:2]
    if occlude is not None:  # a thumb over one corner marker
        k = int(w * 0.13)
        x0 = 0 if occlude in (0, 3) else w - k
        y0 = 0 if occlude in (0, 1) else h - k
        page[y0:y0 + k, x0:x0 + k] = (200, 160, 140)
    pw, ph = w * scale, h * scale
    cw, ch = int(pw * 1.35), int(ph * 1.15)
    angle = np.deg2rad(rng.uniform(-7, 7))
    rot = np.array([[np.cos(angle), -np.sin(angle)],
                    [np.sin(angle), np.cos(angle)]])
    base = np.array([[-pw, -ph], [pw, -ph], [pw, ph], [-pw, ph]]) / 2
    dst = (base + rng.uniform(-0.04, 0.04, (4, 2)) * [pw, ph]) @ rot.T
    dst += [cw / 2, ch / 2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    out = np.empty((ch, cw, 3), np.float32)
    out[:] = (110, 88, 70)
    out += cv2.resize(rng.normal(0, 15, (ch // 40, cw // 40, 3)).astype(
        np.float32), (cw, ch))
    warped = cv2.warpPerspective(page, matrix, (cw, ch),
                                 flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), matrix,
                               (cw, ch))[..., None]
    out = out * (1 - mask) + warped * mask
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    out *= (0.6 + 0.42 * (xx / cw * 0.5 + yy / ch * 0.5))[..., None]
    out += rng.normal(0, 5, out.shape)
    out = cv2.GaussianBlur(np.clip(out, 0, 255), (0, 0), 0.9)
    photo = PIL.Image.fromarray(out.astype(np.uint8))
    if gray:
        photo = photo.convert("L")
    buf = io.BytesIO()
    photo.save(buf, "JPEG", quality=72)
    buf.seek(0)
    return PIL.Image.open(buf)


def iou(sample_alpha, expected):
    """IoU of a recovered sample and the expected glyph after aligning
    their ink boxes."""
    ys, xs = np.nonzero(expected)
    exp = expected[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rec = PIL.Image.fromarray(sample_alpha).resize(exp.shape[::-1],
                                                   PIL.Image.BILINEAR)
    rec = np.asarray(rec) > 127
    return (rec & exp).sum() / float(max((rec | exp).sum(), 1))


def scores(profile, report, expected):
    out = {}
    for smp in report["samples"]:
        sample = profile.samples(smp["char"])[smp["index"]]
        assert sample.source == smp["source"]
        out[(smp["row"], smp["col"])] = iou(
            profile.alpha(sample), expected[(smp["row"], smp["col"])])
    return out


@pytest.fixture
def profile(tmp_path):
    return HandProfile(tmp_path / "hand", create=True)


# -- end to end --------------------------------------------------------------
def test_photo_end_to_end(profile, tmp_path):
    rng = np.random.default_rng(7)
    sheet = make_sheet(profile, CHARS, label_font=FONT)[0]
    blanks = {(1, 3), (3, 0)}
    filled, expected = fill(sheet, rng, blanks)
    photo = photograph(filled, rng)
    report = ingest_photo(profile.path, photo, debug_dir=tmp_path / "dbg")
    assert json.loads(json.dumps(report)) == report
    assert report["ok"] and report["error"] is None, report
    assert report["sheet_id"] == sheet.sheet_id
    assert report["homography_ok"] and report["corners_found"] == [0, 1, 2,
                                                                   3]
    assert report["markers_found"] >= 4 + 7
    assert report["cells"] == len(CHARS)
    assert report["blank"] == 2
    assert sorted(tuple(c[:2]) for c in report["blank_cells"]) == \
        sorted(blanks)

    reloaded = HandProfile(profile.path)
    got = scores(reloaded, report, expected)
    assert not set(got) & blanks
    good = [k for k, v in got.items() if v >= IOU_OK]
    assert len(good) >= 0.9 * len(expected), sorted(got.values())[:5]
    assert np.median(list(got.values())) > 0.55
    # The right glyph matches far better than another cell's glyph.
    keys = sorted(got)
    wrong = [iou(reloaded.alpha(reloaded.samples(
        report["samples"][i]["char"])[report["samples"][i]["index"]]),
        expected[keys[i - 1]]) for i in range(1, 8)]
    assert max(wrong) < min(sorted(got.values())[2:])
    assert len(reloaded) == report["added"] == len(expected)
    assert reloaded.chars() == set(CHARS) - {
        c for r, k, c in report["blank_cells"]}
    for name in ("rectified.jpg", "dropout.png", "overlay.jpg",
                 "review.png"):
        assert os.path.exists(tmp_path / "dbg" / "{}-{}".format(
            sheet.sheet_id, name))
    assert report["review_image"].endswith("review.png")

    # Ingesting the same photo again replaces instead of duplicating.
    again = ingest_photo(reloaded, photo)
    assert again["replaced"] == again["added"] == report["added"]
    assert len(HandProfile(profile.path)) == report["added"]


def test_gray_photo_with_three_corners(profile):
    rng = np.random.default_rng(3)
    sheet = make_sheet(profile, CHARS[:20], dpi=200, label_font=FONT)[0]
    filled, expected = fill(sheet, rng, ink=(40, 60, 160))  # blue pen
    photo = photograph(filled, rng, scale=0.9, gray=True, occlude=2)
    report = ingest_photo(profile, photo)
    assert report["ok"], report
    assert report["corners_found"] == [0, 1, 3]
    assert report["mode"] == "gray"
    got = scores(profile, report, expected)
    assert sum(v >= IOU_OK for v in got.values()) >= 0.9 * len(expected)


def test_scan_flags_ink_over_the_border(profile, tmp_path):
    rng = np.random.default_rng(5)
    sheet = make_sheet(profile, CHARS[:12], dpi=150, label_font=FONT)[0]
    filled, expected = fill(sheet, rng, cross={(0, 2)})
    report = ingest_scan(profile, filled)
    assert report["ok"], report
    flagged = {(f["row"], f["col"]): f for f in report["flagged"]}
    assert set(flagged) == {(0, 2)}
    assert "touches_edge" in flagged[(0, 2)]["reason"]
    index = flagged[(0, 2)]["index"]
    sample = profile.samples(CHARS[2])[index]
    clean = [s.quality for s in profile.samples(CHARS[3])]
    assert sample.quality < min(clean)
    # Flagged cells can be left out instead.
    skipped = ingest_scan(profile, filled, skip_flagged=True)
    assert skipped["added"] == len(expected) - 1
    assert skipped["flagged"][0]["index"] is None


def test_scan_without_markers_needs_manifest(profile, tmp_path):
    rng = np.random.default_rng(9)
    sheet = make_sheet(None, CHARS[:8], dpi=150, label_font=FONT)[0]
    filled, expected = fill(sheet, rng)
    for marker in sheet.manifest["markers"]["corners"]:
        filled.paste((255, 255, 255), tuple(marker[1:5]))
    assert not ingest_scan(profile, filled)["ok"]
    unknown = ingest_scan(profile, filled, sheet_id=sheet.sheet_id)
    assert "not registered" in unknown["error"]
    path = save_sheets([sheet], tmp_path / "s.png", manifest_json=True)[-1]
    report = ingest_scan(profile, filled, manifest=path)
    assert report["ok"] and report["added"] == len(expected)
    got = scores(profile, report, expected)
    assert min(got.values()) >= IOU_OK


def test_photo_errors_are_reported(profile, tmp_path):
    blank = PIL.Image.new("RGB", (800, 600), (200, 190, 180))
    report = ingest_photo(profile, blank)
    assert not report["ok"] and "corner markers" in report["error"]
    missing = ingest_photo(profile, tmp_path / "nope.jpg")
    assert not missing["ok"] and "can not read" in missing["error"]
    # A sheet made for another profile is found through manifest=.
    other = make_sheet(None, CHARS[:6], dpi=150, label_font=FONT)[0]
    filled, _ = fill(other, np.random.default_rng(1))
    report = ingest_photo(profile, filled)
    assert report["sheet_id"] == other.sheet_id
    assert "not registered" in report["error"]
    report = ingest_photo(profile, filled, manifest=other.manifest)
    assert report["ok"] and report["added"] == 6


# -- units -------------------------------------------------------------------
def _grid_crop(size=120):
    rgb = np.full((size, size, 3), 255, np.uint8)
    for k in (0, size // 2, size - 4):  # printed lines in the dropout red
        rgb[k:k + 4, :] = RED
        rgb[:, k:k + 4] = RED
    rgb[20:100, 30:36] = (20, 20, 20)  # black stroke
    rgb[60:66, 40:110] = (40, 60, 170)  # blue stroke
    return rgb


def test_dropout_removes_red_lines_keeps_ink():
    rgb = _grid_crop()
    alpha = dropout(rgb)
    assert alpha[:4, 50:56].max() == 0  # horizontal line
    assert alpha[10:18, 60:64].max() == 0  # centre line
    assert alpha[30:90, 31:35].min() == 255  # black ink
    assert alpha[61:65, 70:100].min() == 255  # blue ink
    # Grayscale scan: the lines are only light grey but still vanish.
    gray = np.asarray(PIL.Image.fromarray(rgb).convert("L"))
    alpha = dropout(gray)
    assert alpha[:4, 50:56].max() == 0
    assert alpha[30:90, 31:35].min() == 255
    assert alpha[61:65, 70:100].min() > 200


def test_flat_field_evens_out_light():
    rgb = _grid_crop(400)
    shade = np.linspace(0.55, 1.0, 400, dtype=np.float32)[None, :, None]
    flat = flat_field((rgb * shade).astype(np.uint8))
    assert flat[120:180, 250:380].min() > 235  # paper is white everywhere
    assert flat[120:180, 40:80].min() > 235
    assert flat[30:90, 31:35].max() < 80  # the stroke stays dark
    line = flat[201, 250:380].astype(int)  # the red line keeps its colour
    assert (line[:, 0] - line[:, 1]).min() > 50


def test_analyse_cell():
    a = np.zeros((200, 200), np.uint8)
    assert analyse_cell(a)["blank"]
    a[40:160, 95:105] = 255  # a centred vertical stroke
    a[100:110, 50:150] = 255
    specks = a.copy()
    specks[10, 10] = specks[180:182, 30:32] = 255
    result = analyse_cell(specks, "十")
    assert not result["blank"] and result["reasons"] == []
    assert result["alpha"][10, 10] == 0 and result["alpha"][181, 31] == 0
    edge = a.copy()
    edge[100:110, 150:200] = 255  # runs into the cell border
    assert "touches_edge" in analyse_cell(edge, "十")["reasons"]
    apart = a.copy()
    apart[5:30, 5:30] = 255  # a far blob, e.g. a neighbour's stroke
    assert "scattered" in analyse_cell(apart, "十")["reasons"]
    assert "scattered" not in analyse_cell(apart, "：")["reasons"]
    faint = (a * 0.5).astype(np.uint8)
    faint[a > 0] = 150
    assert "faint" in analyse_cell(faint, "十")["reasons"]


def test_load_image_applies_exif_orientation(tmp_path):
    upright = PIL.Image.new("RGB", (60, 40), "white")
    upright.paste((0, 0, 0), (0, 0, 10, 10))  # mark the top-left corner
    stored = upright.transpose(PIL.Image.ROTATE_90)  # as a phone saves it
    exif = PIL.Image.Exif()
    exif[0x0112] = 6  # display rotated 90 degrees clockwise
    path = tmp_path / "phone.jpg"
    stored.save(path, exif=exif.tobytes(), quality=95)
    rgb = load_image(path)
    assert rgb.shape == (40, 60, 3)
    assert rgb[2:8, 2:8].max() < 60 and rgb[30:38, 50:58].min() > 200
    assert load_image(np.zeros((5, 7), np.uint8)).shape == (5, 7, 3)


# -- hardening ---------------------------------------------------------------
def _hide(image, manifest, corners):
    """Cover corner markers (a thumb, the photo's crop)."""
    image = image.copy()
    for marker in manifest["markers"]["corners"]:
        if marker[0] in corners:
            x0, y0, x1, y1 = marker[1:5]
            image.paste((205, 170, 150), (x0 - 8, y0 - 8, x1 + 8, y1 + 8))
    return image


def test_reingest_reports_right_indices_and_keeps_better(profile):
    sheet = make_sheet(profile, "永和九", repeats=3, label_font=FONT)[0]
    filled, _ = fill(sheet, np.random.default_rng(2))
    photo = photograph(filled, np.random.default_rng(4))
    first = ingest_photo(profile, photo)
    again = ingest_photo(profile, photo)
    assert again["replaced"] == again["added"] == first["added"] == 9
    for report in (first, again):
        for smp in report["samples"]:  # a replaced cell shifts the others
            got = profile.samples(smp["char"])[smp["index"]]
            assert got.source == smp["source"]
    # A worse retake (a tiny photo) does not replace the good cuts.
    before = {s.source: s.quality for c in profile.chars()
              for s in profile.samples(c)}
    tiny = photo.resize((photo.width // 4, photo.height // 4))
    worse = ingest_photo(profile, tiny)
    assert worse["ok"] and "low resolution" in worse["warning"]
    assert worse["resolution"]["cell_px"] < 60
    assert len(worse["kept"]) == 9 and worse["added"] == 0
    assert {s.source: s.quality for c in profile.chars()
            for s in profile.samples(c)} == before


def test_low_resolution_cells_are_flagged(profile):
    sheet = make_sheet(profile, CHARS[:8], label_font=FONT)[0]
    filled, _ = fill(sheet, np.random.default_rng(6))
    photo = photograph(filled, np.random.default_rng(6))
    small = photo.resize((560, int(560 * photo.height / photo.width)))
    report = ingest_photo(profile, small)
    assert report["ok"] and report["added"] == 8
    assert all("low_res" in f["reason"] for f in report["flagged"])
    assert len(report["flagged"]) == 8
    assert max(s["quality"] for s in report["samples"]) <= 0.75


def test_pencil_is_stretched_not_broken(profile):
    """Faint grainy strokes come out solid instead of as blank cells."""
    sheet = make_sheet(profile, CHARS[:12], label_font=FONT)[0]
    filled, expected = fill(sheet, np.random.default_rng(8),
                            ink=(150, 150, 155))
    page = np.asarray(filled, np.float32)
    paper = np.asarray(sheet.image, np.float32)
    grain = np.random.default_rng(1).uniform(0.4, 1.0, page.shape[:2])
    page = paper - (paper - page) * grain[..., None]  # graphite on tooth
    photo = photograph(PIL.Image.fromarray(page.astype(np.uint8)),
                       np.random.default_rng(8))
    report = ingest_photo(profile, photo)
    assert report["ok"] and report["blank"] == 0, report["blank_cells"]
    assert report["added"] == 12 and not report["flagged"]
    assert report["ink_level"] < 120 and report["levels"][0] < 60
    got = scores(profile, report, expected)
    assert np.median(list(got.values())) > 0.4


def test_ink_levels():
    from handright.hand.ingest import ink_levels, ramp_levels
    rng = np.random.default_rng(0)
    paper = rng.normal(4, 3, 20000).clip(0, 255)
    pen = np.concatenate([paper, rng.normal(215, 10, 1500)])
    assert ink_levels(28, pen)[:2] == ramp_levels(28)  # dark pen: as before
    pencil = np.concatenate([paper, rng.normal(85, 10, 1500)])
    lo, hi, ink = ink_levels(28, pencil)
    assert 35 < lo < 50 and lo + 25 <= hi < 90 and 90 < ink < 110
    assert ink_levels(28, paper)[2] is None  # a blank page: no stretching
    guides = np.concatenate([paper, np.full(500, 18.0)])  # dashed guides
    assert ink_levels(28, guides)[2] is None


@pytest.mark.parametrize("hidden", [(1, 2), (0, 1, 2, 3)])
def test_page_placed_without_corner_markers(profile, hidden):
    for _ in range(3):  # other sheets of the profile must not be confused
        make_sheet(profile, CHARS[8:14], label_font=FONT)
    sheet = make_sheet(profile, CHARS[:12], label_font=FONT)[0]
    filled, expected = fill(sheet, np.random.default_rng(3))
    photo = photograph(_hide(filled, sheet.manifest, hidden),
                       np.random.default_rng(3))
    report = ingest_photo(profile, photo)
    assert report["ok"], report["error"]
    assert report["sheet_id"] == sheet.sheet_id
    assert report["placement"] == "id_markers"
    assert "not found" in report["warning"]
    got = scores(profile, report, expected)
    assert min(got.values()) >= IOU_OK


def test_upside_down_photo_without_corners(profile):
    """Both id strips carry the same ids: the page must not come out
    mirrored or with the strips swapped."""
    sheet = make_sheet(profile, CHARS[:12], label_font=FONT)[0]
    filled, expected = fill(sheet, np.random.default_rng(5))
    hidden = _hide(filled, sheet.manifest, (0, 1, 2, 3)).rotate(180)
    report = ingest_photo(profile, photograph(hidden,
                                              np.random.default_rng(5)))
    assert report["ok"], report["error"]
    got = scores(profile, report, expected)
    assert min(got.values()) >= IOU_OK


def test_debug_images_fit_an_agent(profile, tmp_path):
    sheet = make_sheet(profile, CHARS[:6], label_font=FONT)[0]
    filled, _ = fill(sheet, np.random.default_rng(1))
    report = ingest_photo(profile, filled, debug_dir=tmp_path / "dbg")
    for key in ("overlay_image", "review_image"):
        with PIL.Image.open(report[key]) as im:
            assert max(im.size) <= 2000


def test_punctuation_cells(profile):
    marks = "，。、·"
    sheet = make_sheet(profile, marks, label_font=FONT)[0]
    page = np.asarray(sheet.image, np.float32).copy()
    for row, col, char in sheet.manifest["cells"]:
        x0, y0, x1, y1 = cell_box(sheet.manifest, row, col)
        s = x1 - x0
        cx, cy = x0 + int(s * 0.25), y0 + int(s * 0.8)
        r = max(s // 30, 3)  # a small dot where the hint box says
        page[cy - r:cy + r, cx - r:cx + r] = (30, 30, 50)
    report = ingest_scan(profile, PIL.Image.fromarray(page.astype(np.uint8)))
    assert report["ok"] and report["added"] == 4, report["blank_cells"]
    for smp in report["samples"]:
        sample = profile.samples(smp["char"])[smp["index"]]
        assert sample.quality >= 0.9  # small is right for marks
        assert sample.box[0] < 0.4 * profile.em < sample.box[1]


def test_heic_without_plugin_explains(profile, tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def no_heif(name, *args, **kwargs):
        if name == "pillow_heif":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_heif)
    path = tmp_path / "IMG_0001.HEIC"
    path.write_bytes(b"\x00\x00\x00\x18ftypheic")
    report = ingest_photo(profile, path)
    assert not report["ok"] and "JPEG" in report["error"]


def test_two_sheets_in_one_photo_are_refused(profile):
    a = make_sheet(profile, CHARS[:6], dpi=100, label_font=FONT)[0]
    b = make_sheet(profile, CHARS[6:12], dpi=100, label_font=FONT)[0]
    both = PIL.Image.new("RGB", (a.image.width * 2 + 60, a.image.height),
                         (90, 80, 70))
    both.paste(a.image, (0, 0))
    both.paste(b.image, (a.image.width + 60, 0))
    report = ingest_photo(profile, both)
    assert not report["ok"] and "more than one sheet" in report["error"]


# -- review fixes -------------------------------------------------------------
def test_a_sheet_id_never_overrides_the_photos_own(profile):
    """sheet_id= names another sheet than the photo's id markers: refused,
    not cut with the wrong characters."""
    a = make_sheet(profile, CHARS[:6], label_font=FONT)[0]
    b = make_sheet(profile, CHARS[6:12], label_font=FONT)[0]
    photo = photograph(fill(b, np.random.default_rng(2))[0],
                       np.random.default_rng(2))
    report = ingest_photo(profile, photo, sheet_id=a.sheet_id)
    assert not report["ok"] and report["added"] == 0
    assert report["photo_sheet_id"] == b.sheet_id
    assert "drop sheet_id" in report["error"]
    assert len(profile) == 0


@pytest.mark.parametrize("gain", [1.7, 1.8])
def test_washed_out_grid_does_not_shift_cells(profile, gain):
    """An over-exposed photo fades the printed grid: cells must stay where
    the markers put them instead of snapping onto strokes."""
    sheet = make_sheet(profile, CHARS[:24], label_font=FONT)[0]
    filled, expected = fill(sheet, np.random.default_rng(3))
    a = np.asarray(photograph(filled, np.random.default_rng(3)), np.float32)
    photo = PIL.Image.fromarray(np.clip(a * gain, 0, 255).astype(np.uint8))
    report = ingest_photo(profile, photo)
    assert report["ok"] and report["added"] == 24
    got = scores(profile, report, expected)
    assert min(got.values()) >= IOU_OK


def test_ink_in_the_grid_colour_is_named(profile):
    """A red pen on the pink grid comes out faint; the note says why (and
    not 'pencil')."""
    sheet = make_sheet(profile, CHARS[:12], label_font=FONT)[0]
    filled, _ = fill(sheet, np.random.default_rng(3), ink=(200, 30, 30))
    report = ingest_photo(profile, photograph(filled,
                                              np.random.default_rng(3)))
    assert report["ok"]
    notes = " ".join(report.get("notes") or ())
    assert "black or blue ink" in notes and "pencil" not in notes
    filled, _ = fill(sheet, np.random.default_rng(3), ink=(30, 40, 160))
    report = ingest_photo(profile, photograph(filled,
                                              np.random.default_rng(3)))
    assert not any("grid's colour" in n for n in report.get("notes") or ())
