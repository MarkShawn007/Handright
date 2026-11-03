# coding: utf-8
"""The whole agent loop of handright.hand on synthetic data, via the CLI.

init -> sheet --chars auto --target -> the "user" fills the sheet -> phone
photo -> ingest -> plan (coverage went up) -> render with the hand.

The user's handwriting is the test font mirrored left-right, so a rendered
character can be told apart from the same character drawn by the font.
"""
import io
import json
import os

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

from handright.hand import HandProfile
from handright.hand.cli import main
from handright.hand.sheet import cell_box
from tests.util import abs_path

FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                         "Font-Simplified Chinese Fonts.ttf")
TARGET = "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。"
HANZI = "春眠不觉晓处闻啼鸟夜来风雨声花落知多少"
ASYMMETRIC = "知啼晓"  # mirrored forms clearly differ from the font's


def cli(capsys, *argv):
    """Run a command with --json; return (exit code, parsed output)."""
    code = main([str(a) for a in argv] + ["--json"])
    out = capsys.readouterr().out
    return code, json.loads(out)


def write_mirrored(char: str, size: int) -> np.ndarray:
    """The synthetic writer's glyph: ink coverage (0..1) of ``char`` drawn
    with the test font and flipped left-right, centred in a square."""
    font = PIL.ImageFont.truetype(FONT, size)
    im = PIL.Image.new("L", (size * 2, size * 2), 0)
    PIL.ImageDraw.Draw(im).text((size, size), char, font=font, fill=255,
                                anchor="mm")
    im = im.transpose(PIL.Image.FLIP_LEFT_RIGHT)
    return np.asarray(im, np.float32) / 255.0


def fill(sheet_png: str, manifest: dict, rng) -> PIL.Image.Image:
    """Write every cell of a printed sheet in dark blue-black ink."""
    page = np.asarray(PIL.Image.open(sheet_png).convert("RGB"),
                      np.float32).copy()
    tint = 1.0 - np.array((25, 28, 60), np.float32) / 255.0
    for row, col, char in manifest["cells"]:
        x0, y0, x1, y1 = cell_box(manifest, row, col)
        s = x1 - x0
        glyph = write_mirrored(char, int(s * rng.uniform(0.62, 0.7)))
        g = glyph.shape[0]
        dx, dy = (rng.uniform(-0.04, 0.04, 2) * s).astype(int)
        ox, oy = x0 + (s - g) // 2 + dx, y0 + (s - g) // 2 + dy
        # clip the glyph square to the cell interior
        a = np.zeros((s, s), np.float32)
        sx0, sy0 = max(ox - x0, 0), max(oy - y0, 0)
        gx0, gy0 = sx0 - (ox - x0), sy0 - (oy - y0)
        w = min(g - gx0, s - sx0)
        h = min(g - gy0, s - sy0)
        a[sy0:sy0 + h, sx0:sx0 + w] = glyph[gy0:gy0 + h, gx0:gx0 + w]
        page[y0:y1, x0:x1] *= 1.0 - a[..., None] * tint
    return PIL.Image.fromarray(page.astype(np.uint8))


def photograph(image: PIL.Image.Image, rng) -> bytes:
    """Phone photo: perspective, rotation, desk, uneven light, noise,
    blur and JPEG compression."""
    page = np.asarray(image, np.float32)
    h, w = page.shape[:2]
    pw, ph = w * 0.8, h * 0.8
    cw, ch = int(pw * 1.3), int(ph * 1.15)
    angle = np.deg2rad(rng.uniform(-5, 5))
    rot = np.array([[np.cos(angle), -np.sin(angle)],
                    [np.sin(angle), np.cos(angle)]])
    base = np.array([[-pw, -ph], [pw, -ph], [pw, ph], [-pw, ph]]) / 2
    dst = (base + rng.uniform(-0.03, 0.03, (4, 2)) * [pw, ph]) @ rot.T
    dst += [cw / 2, ch / 2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    out = np.empty((ch, cw, 3), np.float32)
    out[:] = (105, 85, 70)  # wooden desk
    warped = cv2.warpPerspective(page, matrix, (cw, ch),
                                 flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), matrix,
                               (cw, ch))[..., None]
    out = out * (1 - mask) + warped * mask
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    out *= (0.65 + 0.35 * (xx / cw * 0.6 + yy / ch * 0.4))[..., None]
    out += rng.normal(0, 4, out.shape)
    out = cv2.GaussianBlur(np.clip(out, 0, 255), (0, 0), 0.8)
    buf = io.BytesIO()
    PIL.Image.fromarray(out.astype(np.uint8)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def ink_mask(path: str, side: int = 64) -> np.ndarray:
    """Binary ink of a rendered page, cropped to the ink and resized."""
    gray = np.asarray(PIL.Image.open(path).convert("L"))
    ink = gray < 150
    ys, xs = np.nonzero(ink)
    assert ys.size, "nothing was written"
    crop = PIL.Image.fromarray(
        (ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255)
        .astype(np.uint8))
    return np.asarray(crop.resize((side, side), PIL.Image.BILINEAR)) > 100


def glyph_mask(char: str, mirror: bool, side: int = 64) -> np.ndarray:
    a = write_mirrored(char, 200)
    if not mirror:
        a = a[:, ::-1]
    ys, xs = np.nonzero(a > 0.5)
    crop = PIL.Image.fromarray(
        (a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255)
        .astype(np.uint8))
    return np.asarray(crop.resize((side, side), PIL.Image.BILINEAR)) > 100


def iou(a: np.ndarray, b: np.ndarray) -> float:
    # strokes are thin: compare slightly thickened masks
    k = np.ones((3, 3), np.uint8)
    a = cv2.dilate(a.astype(np.uint8), k) > 0
    b = cv2.dilate(b.astype(np.uint8), k) > 0
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def test_agent_loop(tmp_path, capsys):
    rng = np.random.default_rng(11)
    hand = tmp_path / "my-hand"
    target = tmp_path / "poem.txt"
    target.write_text(TARGET, encoding="utf-8")

    # 1. a new profile
    code, out = cli(capsys, "init", hand, "--name", "test writer")
    assert code == 0 and out["ok"] and out["created"]
    code, before = cli(capsys, "plan", hand, "--target", target)
    assert code == 0
    assert before["coverage"]["target"]["occurrence_coverage"] == 0.0

    # 2. the first sheet, planned for the target text
    code, out = cli(capsys, "sheet", hand, "--chars", "auto", "--target",
                    target, "--batch", 30, "--dpi", 200, "--label-font",
                    FONT, "-o", tmp_path / "sheet.png")
    assert code == 0, out
    assert out["source"] == "plan" and out["pages"] == 1
    assert set(HANZI) <= set(out["chars"]), out["chars"]
    assert set(out["chars"][:len(HANZI)]) == set(HANZI)  # target first
    assert out["plan"]["tiers"]["target"] == len(HANZI)
    sheet_png = out["files"][0]
    sheet_id = out["sheets"][0]["sheet_id"]
    manifest = HandProfile(hand).sheets[sheet_id]
    assert "".join(c for _, _, c in manifest["cells"]) == out["chars"]

    # 3. the user writes it and takes a phone photo
    photo = tmp_path / "IMG_0001.jpg"
    photo.write_bytes(photograph(fill(sheet_png, manifest, rng), rng))

    # 4. ingest; review images are written for the agent to look at
    code, out = cli(capsys, "ingest", hand, photo, "--label-font", FONT)
    assert code == 0, out
    report = out["photos"][0]
    assert report["ok"] and report["sheet_id"] == sheet_id
    assert out["added"] >= len(manifest["cells"]) - 2
    assert os.path.exists(out["review_images"][0])
    assert os.path.exists(out["overlay_images"][0])
    profile = HandProfile(hand)
    assert set(HANZI) <= profile.chars()

    # 5. the plan sees the progress and moves on
    code, after = cli(capsys, "plan", hand, "--target", target)
    assert code == 0
    tgt = after["coverage"]["target"]
    assert tgt["occurrence_coverage"] > 0.95
    assert tgt["hanzi_occurrence_coverage"] == 1.0
    assert after["coverage"]["general_text_coverage"] > \
        before["coverage"]["general_text_coverage"]
    first = after["rounds"][0]
    assert first["counts"]["target"] == 0  # only variants of them left
    others = "".join(v for k, v in first["by_tier"].items()
                     if k != "variant")
    assert not set(others) & set(HANZI)
    assert after["next_sheet"]["chars"] == "".join(after["next_batch"])

    # 6. write the target text with the hand
    out_png = tmp_path / "poem.png"
    code, out = cli(capsys, "render", hand, target, "-o", out_png,
                    "--font", FONT, "--size", 64, "--compare")
    assert code == 0, out
    assert out["ink"] > 0.005
    src = out["sources"]
    assert set(src["chars"]["hand"]) >= set(HANZI)
    assert src["occurrences"]["hand"] >= len(TARGET) - 4
    assert out["hand_share"] > 0.85
    with_hand = np.asarray(PIL.Image.open(out["files"][0]).convert("L"),
                           np.float32)
    plain = np.asarray(PIL.Image.open(out["compare_files"][0]).convert("L"),
                       np.float32)
    assert with_hand.shape == plain.shape
    assert np.abs(with_hand - plain).mean() > 1.0  # different glyphs

    # 7. the rendered characters are the writer's (mirrored), not the font's
    wins = 0
    for k, ch in enumerate(ASYMMETRIC):
        path = tmp_path / "char{}.png".format(k)
        code, out = cli(capsys, "render", hand, ch, "-o", path, "--font",
                        FONT, "--size", 160, "--width", 400)
        assert code == 0 and out["sources"]["chars"]["hand"] == ch
        drawn = ink_mask(str(path))
        own = iou(drawn, glyph_mask(ch, mirror=True))
        font = iou(drawn, glyph_mask(ch, mirror=False))
        wins += own > font + 0.05
    assert wins == len(ASYMMETRIC)
