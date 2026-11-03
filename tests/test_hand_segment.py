# coding: utf-8
"""Free-form segmentation (handright.hand.segment) on synthetic pages.

Pages are written by Handright itself with the bundled test font, on white
and on ruled paper, optionally rotated and noisy; the true text of every
line is known, so line/box counts and the glyphs filed by apply_labels can
be checked without network access or system fonts.
"""
import json
import os
import re

import numpy as np
import PIL.Image
import PIL.ImageDraw
import pytest

from handright import Template, handwrite
from handright.hand import EM, BASELINE, HandProfile
from handright.hand import segment as seg
from tests.util import get_default_font

LINES = (
    "今天天气很好，我们去公园散步。",
    "春风吹过湖面，柳树发出新芽。",
    "小明说：明天再来玩吧！",
    "学习使人进步，读书让人快乐。",
    "我们一起努力，迎接美好未来。",
)
SIZE = 64
SPACING = 120
TOP = 40


def _page(ruled: bool, seed: int = 3) -> PIL.Image.Image:
    bg = PIL.Image.new("RGB", (1400, 800), "white")
    if ruled:
        draw = PIL.ImageDraw.Draw(bg)
        for k in range(1, 7):  # on the rulings the text sits on
            y = TOP + k * SPACING
            draw.line([(0, y), (1400, y)], fill=(150, 170, 220), width=2)
    template = Template(background=bg, font=get_default_font(SIZE),
                        font_size=SIZE, line_spacing=SPACING, left_margin=80,
                        top_margin=TOP, right_margin=80, bottom_margin=40)
    return list(handwrite("\n".join(LINES), template, seed=seed))[0]


def _degrade(page: PIL.Image.Image, angle: float, noise: float,
             light: float) -> PIL.Image.Image:
    page = page.convert("RGB").rotate(angle, resample=PIL.Image.BICUBIC,
                                      expand=True, fillcolor="white")
    a = np.asarray(page).astype(np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    a *= (1.0 - light * (0.7 * xx / w + 0.3 * yy / h))[..., None]
    a += np.random.default_rng(0).normal(0.0, noise, a.shape)
    return PIL.Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    work = tmp_path_factory.mktemp("plain")
    path = str(work / "plain.png")
    _page(False).save(path)
    return seg.segment_image(path, work_dir=str(work / "seg"))


@pytest.fixture(scope="module")
def ruled(tmp_path_factory):
    work = tmp_path_factory.mktemp("ruled")
    path = str(work / "notes.png")
    _degrade(_page(True), 2.0, 10.0, 0.4).save(path)
    return seg.segment_image(path, work_dir=str(work / "seg"))


def _profile(tmp_path, name="hand") -> HandProfile:
    return HandProfile(str(tmp_path / name), create=True)


def _labels() -> dict:
    return {"lines": {"L{}".format(i): t for i, t in enumerate(LINES, 1)}}


def _check_counts(session: dict) -> None:
    assert len(session["lines"]) == len(LINES)
    close = sum(abs(len(ln["boxes"]) - len(text)) <= 1
                for ln, text in zip(session["lines"], LINES))
    assert close >= 0.8 * len(LINES), [len(ln["boxes"])
                                       for ln in session["lines"]]


def _check_files(session: dict) -> None:
    work = session["work_dir"]
    assert session["contact"] and session["overlay"] == "overlay.png"
    for name in list(session["contact"]) + [session["overlay"]]:
        with PIL.Image.open(os.path.join(work, name)) as im:
            assert max(im.size) <= seg.MAX_SHEET
    for line in session["lines"]:
        for n, box in enumerate(line["boxes"], 1):
            assert box["id"] == "{}-{}".format(line["id"], n)
            x0, y0, x1, y1 = box["bbox"]
            assert x1 > x0 and y1 > y0
            with PIL.Image.open(os.path.join(work, box["crop"])) as im:
                assert im.size == (x1 - x0, y1 - y0)
    with open(os.path.join(work, "session.json"), encoding="utf-8") as f:
        assert json.load(f)["boxes"] == session["boxes"]


def test_plain_page(plain):
    _check_counts(plain)
    _check_files(plain)
    assert abs(plain["angle"]) <= 1.5  # handwritten lines drift a little
    assert plain["rules"] == {"horizontal": 0, "vertical": 0}
    assert "contact" in plain["instructions"]
    assert set(plain["labels_template"]["lines"]) == {
        "L{}".format(i) for i in range(1, len(LINES) + 1)}


def test_ruled_rotated_noisy_page(ruled):
    _check_counts(ruled)
    _check_files(ruled)
    assert ruled["rules"]["horizontal"] >= 4
    assert abs(abs(ruled["angle"]) - 2.0) <= 0.6  # the rulings are level


def _ink(mask) -> np.ndarray:
    mask = np.asarray(mask) > 100
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    small = PIL.Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (32, 32), PIL.Image.BILINEAR)
    return np.asarray(small) > 100


def _font_ink(char: str) -> np.ndarray:
    image = PIL.Image.new("L", (2 * SIZE, 2 * SIZE), 0)
    PIL.ImageDraw.Draw(image).text((SIZE // 2, int(1.5 * SIZE)), char,
                                   font=get_default_font(SIZE), fill=255,
                                   anchor="ls")
    return _ink(image)


def test_apply_labels_files_the_right_glyphs(ruled, tmp_path):
    profile = _profile(tmp_path)
    report = seg.apply_labels(profile, ruled["work_dir"], _labels())
    json.dumps(report)  # agent-friendly
    ok = [k for k, v in report["lines"].items() if v["status"] == "ok"]
    assert len(ok) >= 3
    assert {m["line"] for m in report["mismatched_lines"]} == \
        set(report["lines"]) - set(ok)
    expected = sum(len(LINES[int(k[1:]) - 1]) for k in ok)
    assert report["added"] == expected == len(profile)
    assert all(s["box"].split("-")[0] in ok for s in report["samples"])

    # every filed glyph looks most like the font's rendering of its label
    chars = sorted(set("".join(LINES)) - set("，。：！"))
    refs = {c: _font_ink(c) for c in chars}
    hits = total = 0
    for char in profile.chars():
        if char not in refs:
            continue
        for sample in profile.samples(char):
            ink = _ink(profile.alpha(sample))
            iou = {c: (ink & r).sum() / max((ink | r).sum(), 1)
                   for c, r in refs.items()}
            total += 1
            hits += max(iou, key=iou.get) == char
    assert total >= 30 and hits >= 0.8 * total

    # glyphs keep their place in the em square: commas low, ideographs on
    # the baseline
    for sample in profile.samples("，"):
        assert sample.box[1] > 0.55 * EM and sample.box[0] < 0.4 * EM
    bottoms = [s.box[3] for c in profile.chars() if c in refs
               for s in profile.samples(c)]
    assert abs(np.median(bottoms) - BASELINE * EM) < 0.08 * EM
    assert all(re.match(r"photo:notes\.png@[0-9a-f]{10}#L", s.source)
               for c in profile.chars() for s in profile.samples(c))

    # re-applying adds nothing
    again = seg.apply_labels(str(profile.path), ruled["work_dir"],
                             json.dumps(_labels()))
    assert again["added"] == 0
    assert all(s["reason"] == "already in profile"
               for s in again["skipped_boxes"])


def test_mismatched_line_is_reported_not_guessed(plain, tmp_path):
    profile = _profile(tmp_path)
    labels = _labels()
    labels["lines"]["L2"] = LINES[1].replace("湖面", "湖")  # one char short
    report = seg.apply_labels(profile, plain, labels)
    bad = [m for m in report["mismatched_lines"] if m["line"] == "L2"]
    assert bad and bad[0]["chars"] == len(LINES[1]) - 1
    assert report["lines"]["L2"]["status"] == "mismatch"
    assert not any(s["box"].startswith("L2-") for s in report["samples"])

    # forcing aligns by shape and files only plausible pairs
    forced = seg.apply_labels(profile, plain, {
        "lines": {"L2": labels["lines"]["L2"]}, "force": ["L2"]})
    assert forced["lines"]["L2"]["status"] == "forced"
    assert 0 < forced["added"] <= len(LINES[1]) - 1
    for s in forced["samples"]:
        assert s["quality"] <= 0.85 + 1e-6


def test_box_labels_override_and_skip(plain, tmp_path):
    profile = _profile(tmp_path)
    first = plain["lines"][0]["boxes"]
    report = seg.apply_labels(profile, plain["work_dir"], {
        "boxes": {first[0]["id"]: "?", first[1]["id"]: "X",
                  "L99-1": "天", first[2]["id"]: "天天"},
        "L3": LINES[2]})
    filed = {s["box"]: s["char"] for s in report["samples"]}
    assert first[0]["id"] not in filed and filed[first[1]["id"]] == "X"
    reasons = {s["id"]: s["reason"] for s in report["skipped_boxes"]}
    assert reasons["L99-1"] == "no such box"
    assert "one char" in reasons[first[2]["id"]]
    if report["lines"]["L3"]["status"] == "ok":
        assert sum(k.startswith("L3-") for k in filed) == len(LINES[2])


def test_edit_merge_and_split(tmp_path):
    path = str(tmp_path / "page.png")
    _page(False, seed=5).save(path)
    work = str(tmp_path / "seg")
    session = seg.segment_image(path, work_dir=work)
    ids = [b["id"] for b in session["lines"][0]["boxes"]]
    merged = seg.edit_session(work, merge=[[ids[1], ids[2]]])
    new = [b["id"] for b in merged["lines"][0]["boxes"]]
    assert new == [ids[0], ids[1]] + ids[3:]
    assert not os.path.exists(os.path.join(work, "crops", ids[2] + ".png"))
    back = seg.edit_session(work, split={ids[1]: 2})
    new = [b["id"] for b in back["lines"][0]["boxes"]]
    assert new[:3] == [ids[0], ids[1] + "a", ids[1] + "b"]
    for b in back["lines"][0]["boxes"][:3]:
        assert os.path.exists(os.path.join(work, b["crop"]))
    with pytest.raises(ValueError):
        seg.edit_session(work, merge=[["L1-1", "L2-1"]])
    with pytest.raises(KeyError):
        seg.edit_session(work, split={"L9-9": 2})
    # labels can carry the same edits; bad ids are reported, not raised
    report = seg.apply_labels(_profile(tmp_path), work,
                              {"merge": [["L1-1", "L7-1"]]})
    assert report["errors"] and report["added"] == 0


def test_expected_lines_and_blank_page(plain, tmp_path):
    path = os.path.join(plain["work_dir"], "work.jpg")
    forced = seg.segment_image(path, work_dir=str(tmp_path / "four"),
                               expected_lines=4)
    assert len(forced["lines"]) == 4
    assert forced["warnings"] == []
    blank = seg.segment_image(np.full((300, 400, 3), 245, np.uint8),
                              work_dir=str(tmp_path / "blank"))
    assert blank["lines"] == [] and blank["boxes"] == 0
    assert "no handwriting found" in blank["warnings"]
    assert os.path.exists(os.path.join(str(tmp_path / "blank"),
                                       "contact.png"))


def test_contact_sheets_paginate(tmp_path):
    work = str(tmp_path)
    os.makedirs(os.path.join(work, "crops"))
    PIL.Image.fromarray(np.full((40, 30), 255, np.uint8)).save(
        os.path.join(work, "crops", "x.png"))
    lines = []
    for li in range(1, 31):
        boxes = [{"id": "L{}-{}".format(li, n), "bbox": [40 * n, 0,
                                                         40 * n + 30, 40],
                  "crop": "crops/x.png", "kind": "char"}
                 for n in range(1, 25)]
        lines.append({"id": "L{}".format(li), "boxes": boxes, "em": 50.0,
                      "em_top": [-5.0, 0.0], "char_height": 40.0})
    names = seg._contact_sheets({"lines": lines}, work)
    assert len(names) >= 2
    assert names == ["contact-{}.png".format(i)
                     for i in range(1, len(names) + 1)]
    for name in names:
        with PIL.Image.open(os.path.join(work, name)) as im:
            assert max(im.size) <= seg.MAX_SHEET


def test_profile_from_photo_renders(plain, tmp_path):
    profile = _profile(tmp_path)
    seg.apply_labels(profile, plain, {"lines": list(LINES)})
    assert len(profile) > 30
    template = Template(background=PIL.Image.new("L", (600, 160), 255),
                        font=get_default_font(48), font_size=48,
                        hand=profile.path, left_margin=10, top_margin=10)
    page = list(handwrite("今天我们去公园，天气很好。", template, seed=1))[0]
    assert np.asarray(page).min() < 128


# -- hardening ---------------------------------------------------------------
def test_sideways_photo_is_turned_upright(plain, tmp_path):
    for turn, page in ((90, _page(False).rotate(90, expand=True)),
                       (270, _page(False).rotate(-90, expand=True))):
        session = seg.segment_image(page, work_dir=str(tmp_path / str(turn)))
        assert session["rotation"] == turn
        assert session["orientation"]["sure"]
        assert any("sideways" in w for w in session["warnings"])
        assert [len(ln["boxes"]) for ln in session["lines"]] == \
            [len(ln["boxes"]) for ln in plain["lines"]]
    # an explicit rotate wins (and is not second-guessed)
    session = seg.segment_image(_page(False).rotate(90, expand=True),
                                work_dir=str(tmp_path / "r"), rotate=90)
    assert session["rotation"] == 90 and not session["warnings"]
    with pytest.raises(ValueError):
        seg.segment_image(_page(False), work_dir=str(tmp_path / "x"),
                          rotate=45)


def test_upright_page_stays_upright_and_upside_down_is_noticed(plain,
                                                               tmp_path):
    assert plain["rotation"] == 0 and not plain["warnings"]
    flipped = seg.segment_image(_page(False).rotate(180),
                                work_dir=str(tmp_path / "flip"))
    if flipped["rotation"] == 180:  # sure from the periods
        assert flipped["warnings"]
    else:  # or at least a warning that tells how to fix it
        assert any("rotate=180" in w for w in flipped["warnings"])


def _copy(session: dict, tmp_path) -> str:
    import shutil
    work = str(tmp_path / "work")
    shutil.copytree(session["work_dir"], work)
    return work


def test_labels_as_agents_write_them(plain, tmp_path):
    profile = _profile(tmp_path)
    first = [b["id"] for b in plain["lines"][0]["boxes"]]
    ok_lines = [ln["id"] for ln, text in zip(plain["lines"], LINES)
                if len(ln["boxes"]) == len(text)]
    assert "L1" in ok_lines and "L5" in ok_lines
    line5 = LINES[4]
    report = seg.apply_labels(profile, _copy(plain, tmp_path), {
        "lines": {"l1": "?" + LINES[0][1:],  # lower case, unreadable box
                  "Ｌ５": line5[0] + "️" + line5[1:]},  # full width
        "boxes": {first[1].lower(): "天︀"}})  # selector dropped
    assert report["lines"]["L1"]["status"] == "ok"
    assert report["lines"]["L5"]["status"] == "ok"
    filed = {s["box"]: s["char"] for s in report["samples"]}
    assert first[0] not in filed and filed[first[1]] == "天"
    assert {"id": first[0], "char": "?",
            "reason": "marked unreadable"} in report["skipped_boxes"]
    assert sum(k.startswith("L5-") for k in filed) == len(line5)

    # broken input is reported, never a crash or a corrupt profile
    report = seg.apply_labels(profile, _copy(plain, tmp_path / "b"), {
        "boxes": {"L2-1": "\ud800", "L2-2": "é"},
        "merge": "L3-1", "split": {"L3-2": "two"}})
    assert len(report["errors"]) == 2
    filed = {s["box"]: s["char"] for s in report["samples"]}
    assert "L2-1" not in filed and filed["L2-2"] == "é"
    HandProfile(profile.path)  # profile.json is still valid
    # merges as text, the way a CLI or a model writes them
    work = _copy(plain, tmp_path / "c")
    report = seg.apply_labels(profile, work, {"merge": "L4-1, L4-2"})
    assert not report.get("errors")
    assert len(seg.load_session(work)["lines"][3]["boxes"]) == \
        len(plain["lines"][3]["boxes"]) - 1


def test_photos_with_the_same_name_are_both_filed(tmp_path):
    """Agents often save every photo as photo.jpg."""
    profile = _profile(tmp_path)
    total = 0
    for k, seed in enumerate((3, 4)):
        folder = tmp_path / "upload{}".format(k)
        folder.mkdir()
        path = str(folder / "photo.png")
        _page(False, seed=seed).save(path)
        work = str(tmp_path / "seg{}".format(k))
        seg.segment_image(path, work_dir=work)
        report = seg.apply_labels(profile, work, {"L1": LINES[0],
                                                  "force": True})
        assert report["added"] >= 10, report["skipped_boxes"]
        total += report["added"]
    assert len(profile) == total
    again = seg.apply_labels(profile, work, {"L1": LINES[0], "force": True})
    assert again["added"] == 0  # the same photo is still filed once


def test_split_separates_a_mark_written_against_a_char(plain, tmp_path):
    """好， merged into one box splits back into 好 and ， (whole pieces,
    not a cut through the middle of 好)."""
    work = _copy(plain, tmp_path)
    boxes = plain["lines"][0]["boxes"]
    ids = [b["id"] for b in boxes]
    k = LINES[0].index("，")
    assert len(boxes) == len(LINES[0])
    seg.edit_session(work, merge=[[ids[k - 1], ids[k]]])
    session = seg.edit_session(work, split={ids[k - 1]: 2})
    parts = session["lines"][0]["boxes"][k - 1:k + 1]
    assert [p["id"] for p in parts] == [ids[k - 1] + "a", ids[k - 1] + "b"]
    for part, old in zip(parts, boxes[k - 1:k + 1]):
        assert np.abs(np.subtract(part["bbox"], old["bbox"])).max() <= 2
    report = seg.apply_labels(_profile(tmp_path), work, {"L1": LINES[0]})
    assert report["lines"]["L1"]["status"] == "ok"


# -- review fixes -------------------------------------------------------------
def test_labelling_again_corrects_the_profile(plain, tmp_path):
    """A shifted transcription files nothing; the corrected one files
    every box; a box labelled again with another char, or the same ink
    labelled in a new segmentation of the photo, replaces its sample."""
    work = _copy(plain, tmp_path)
    profile = _profile(tmp_path)
    text = LINES[0]
    shifted = seg.apply_labels(profile, work, {"L1": text[1:] + text[0]})
    assert shifted["lines"]["L1"]["status"] == "suspect"
    assert shifted["added"] == 0 and len(profile) == 0
    assert "nothing filed" in shifted["suspect_lines"][0]["hint"]

    fixed = seg.apply_labels(profile, work, {"L1": text})
    assert fixed["added"] == len(text) == len(profile)
    sources = [s.source for c in profile.chars() for s in profile.samples(c)]
    assert all(re.search(r"#L1-\d+@\d+,\d+,\d+,\d+$", s) for s in sources)

    ids = [b["id"] for b in plain["lines"][0]["boxes"]]
    before = len(profile.samples(text[0]))
    relabel = seg.apply_labels(profile, work, {"boxes": {ids[0]: "令"}})
    assert relabel["replaced"] == 1 and relabel["relabelled"] == [
        {"box": ids[0], "was": text[0], "char": "令"}]
    assert len(profile.samples(text[0])) == before - 1
    assert len(profile.samples("令")) == 1 and len(profile) == len(text)

    # a new session of the same photo (another work dir) names the same
    # ink the same way
    again = seg.segment_image(plain["image"],
                              work_dir=str(tmp_path / "again"))
    assert len(again["lines"][0]["boxes"]) == len(text)
    same = seg.apply_labels(profile, again, {"L1": "令" + text[1:]})
    assert same["added"] == 0 and len(profile) == len(text)
    # merging two boxes there replaces the two samples cut from them
    merged = seg.apply_labels(profile, again, {
        "merge": [[ids[1], ids[2]]], "boxes": {ids[1]: "天"}})
    assert merged["added"] == 1 and merged["replaced"] == 2
    assert len(profile) == len(text) - 1


def test_a_failed_segmentation_keeps_the_previous_session(plain, tmp_path):
    work = _copy(plain, tmp_path)
    crops = sorted(os.listdir(os.path.join(work, "crops")))
    with pytest.raises(ValueError):
        seg.segment_image(os.path.join(work, "work.jpg"), work_dir=work,
                          rotate=45)
    with pytest.raises(OSError):
        seg.segment_image(os.path.join(work, "missing.jpg"), work_dir=work)
    assert sorted(os.listdir(os.path.join(work, "crops"))) == crops
    report = seg.apply_labels(_profile(tmp_path), work, {"L2": LINES[1]})
    assert report["added"] == len(LINES[1])


def test_edits_are_checked_before_anything_changes(plain, tmp_path):
    work = _copy(plain, tmp_path)
    ids = [b["id"] for b in plain["lines"][0]["boxes"]]
    # merge groups sharing a box are one merge
    session = seg.edit_session(work, merge=[[ids[0], ids[1]],
                                            [ids[1], ids[2]]])
    new = [b["id"] for b in session["lines"][0]["boxes"]]
    assert new == [ids[0]] + ids[3:]
    for bad in ({"merge": [[ids[3], ids[4]]], "split": {ids[4]: 2}},
                {"split": {ids[3]: 1}}, {"split": {ids[3]: "x"}}):
        with pytest.raises((ValueError, TypeError)):
            seg.edit_session(work, **bad)
        assert seg.load_session(work)["lines"][0]["boxes"] == \
            session["lines"][0]["boxes"]
    for b in session["lines"][0]["boxes"]:
        assert os.path.exists(os.path.join(work, b["crop"]))
    # a crop gone missing is reported, not a crash
    os.remove(os.path.join(work, session["lines"][1]["boxes"][0]["crop"]))
    report = seg.apply_labels(_profile(tmp_path), work, {"L2": LINES[1]})
    assert report["added"] == len(LINES[1]) - 1
    assert "crop missing" in report["skipped_boxes"][0]["reason"]


def test_small_writing_is_flagged_low_resolution(tmp_path):
    page = _page(False)
    small = page.resize((700, 400), PIL.Image.LANCZOS)
    session = seg.segment_image(small, work_dir=str(tmp_path / "s"))
    assert any("px tall" in w for w in session["warnings"])
    assert all(ln["low_res"] for ln in session["lines"])
    labels = {ln["id"]: text for ln, text in zip(session["lines"], LINES)
              if len(ln["boxes"]) == len(text)}
    report = seg.apply_labels(_profile(tmp_path), session, labels)
    assert report["added"] > 20 and "low resolution" in report["warning"]
    assert max(s["quality"] for s in report["samples"]) <= 0.75 + 1e-6
    assert not _page_session_warnings(tmp_path)


def _page_session_warnings(tmp_path):
    """A normal page (chars ~50 px) gets no resolution warning."""
    session = seg.segment_image(_page(False), work_dir=str(tmp_path / "n"))
    return [w for w in session["warnings"] if "px tall" in w]


def test_boxes_map_back_to_the_photo(plain, tmp_path):
    """Box sources are in photo pixels whatever the turn, deskew or
    downscale, so every segmentation names the same ink the same way."""
    page = _page(False)
    w, h = page.size
    base = sorted(tuple(seg._photo_bbox(plain, b["bbox"]))
                  for ln in plain["lines"] for b in ln["boxes"])
    turned = {90: (page.rotate(90, expand=True), lambda x, y: (w - y, x)),
              180: (page.rotate(180), lambda x, y: (w - x, h - y))}
    for turn, (im, back) in turned.items():
        session = seg.segment_image(im, work_dir=str(tmp_path / str(turn)))
        assert session["rotation"] == turn
        boxes = []
        for ln in session["lines"]:
            for b in ln["boxes"]:
                x0, y0, x1, y1 = seg._photo_bbox(session, b["bbox"])
                (ax, ay), (bx, by) = back(x0, y0), back(x1, y1)
                boxes.append((min(ax, bx), min(ay, by), max(ax, bx),
                              max(ay, by)))
        assert sorted(boxes) == base
