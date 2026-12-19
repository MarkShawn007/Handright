# coding: utf-8
"""Label-guided boundary check and ink moves (handright.hand.segment).

Writers often reach into the character before with a radical: the 丿 of
假's 亻 crossing 放, so the segmenter cuts in the white gap inside 假 and
its box holds only 叚. The pages here push the 亻 of 假, 们 and 作 into
the character before, glyph by glyph with the bundled handwriting font,
which is also the reference the crops are compared with (no system fonts
needed).
"""
import os
import shutil

import numpy as np
import PIL.Image
import pytest

from handright.hand import HandProfile
from handright.hand import segment as seg
from tests.test_hand_photos import SIZE, _glyph, _iou
from tests.util import abs_path

FONT = abs_path("fonts", "LXGWWenKai-Regular.ttf")
TEXT = "今天放假是他们的作业"
PUSHED = (3, 6, 8)  # 假, 们, 作: their 亻 written into 放, 他, 的


def _page(text=TEXT, pushed=PUSHED, gap=0.2, seed=3):
    """One line of ``text``; the chars at ``pushed`` start inside the one
    before. Returns the page and every char's true box."""
    rng = np.random.default_rng(seed)
    ink = np.zeros((3 * SIZE, 1300), np.float32)
    x, base, truth = 70.0, 1.8 * SIZE, []
    for i, ch in enumerate(text):
        a, dx, dy = _glyph(ch, rng)
        if i in pushed:
            # Overlap visible ink, independent of FreeType's side bearings.
            x = truth[-1][2] - dx - 0.15 * SIZE
        x0, y0 = int(round(x + dx)), int(round(base + dy))
        h, w = a.shape
        ink[y0:y0 + h, x0:x0 + w] = np.maximum(ink[y0:y0 + h, x0:x0 + w], a)
        truth.append([x0, y0, x0 + w, y0 + h])
        x = x0 + w + gap * SIZE - dx
    page = 255.0 - ink * (230.0 / 255.0)
    return PIL.Image.fromarray(page.astype(np.uint8)).convert("RGB"), truth


@pytest.fixture(scope="module")
def pushed(tmp_path_factory):
    page, truth = _page()
    work = str(tmp_path_factory.mktemp("pushed") / "seg")
    session = seg.segment_image(page, work_dir=work)
    assert [len(ln["boxes"]) for ln in session["lines"]] == [len(TEXT)]
    return session, truth


def _copy(session: dict, tmp_path) -> str:
    """A copy of a session's work dir to edit."""
    work = str(tmp_path / "copy")
    shutil.copytree(session["work_dir"], work)
    return work


def _boxes(session) -> dict:
    return {bx["id"]: seg._photo_bbox(session, bx["bbox"])
            for bx in session["lines"][0]["boxes"]}


def test_radicals_cut_into_the_char_before_are_found(pushed, tmp_path):
    session, truth = pushed
    found = _boxes(session)
    # the segmenter cut in the gap inside 假: its box misses the 亻
    assert _iou(found["L1-4"], truth[3]) < 0.75
    picture = str(tmp_path / "b.png")
    report = seg.check_boundaries(session, {"L1": TEXT}, reference=[FONT],
                                  picture=picture)
    suspects = report["suspects"]
    assert [m["chars"] for m in suspects] == ["放假", "他们", "的作"]
    assert [m["boxes"] for m in suspects] == [
        ["L1-3", "L1-4"], ["L1-6", "L1-7"], ["L1-8", "L1-9"]]
    for m in suspects:
        a, b = m["match"], m["proposed_match"]
        assert b[0] >= a[0] + seg.BOUNDARY_GAIN
        assert b[1] >= a[1] + seg.BOUNDARY_GAIN
        src, _, where = seg._move_spec(m["move"])
        assert src == m["boxes"][0]  # the char before gives the 亻 back
        x0, _, x1, _ = next(bx["bbox"] for bx in session["lines"][0]["boxes"]
                            if bx["id"] == src)
        assert x0 < where < x1
        assert m["boxes"][1] in m["what"]
    assert report["picture"] == picture
    with PIL.Image.open(picture) as im:
        assert im.size[1] >= 3 * 120
    # spaces, per-box corrections and other lines do not confuse it
    again = seg.check_boundaries(session, {"l1": "今天 放假 是 他们 的 作业"},
                                 boxes={"L1-1": "小"}, reference=[FONT])
    assert [m["move"] for m in again["suspects"]] == [
        m["move"] for m in suspects]
    assert seg.check_boundaries(session, {"L1": TEXT[:-1], "L9": TEXT},
                                reference=[FONT])["pairs"] == 0


@pytest.mark.parametrize("text", ["今天我们去公园散步明天再来",
                                  "春风吹过湖面柳树发出新芽",
                                  "学习使人进步读书让人快乐"])
def test_only_real_miscuts_are_reported(text, tmp_path):
    """Close-written lines without pushed radicals: pairs cut well are
    left alone, against the writing font itself or (when installed) the
    system's reference fonts, and whatever is reported is a real mis-cut
    that the proposed move brings closer to the truth."""
    page, truth = _page(text=text, pushed=(), gap=0.08)
    session = seg.segment_image(page, work_dir=str(tmp_path / "seg"))
    assert len(session["lines"][0]["boxes"]) == len(text)
    found = _boxes(session)
    ids = [bx["id"] for bx in session["lines"][0]["boxes"]]
    good = {ids[k] for k in range(len(text))
            if _iou(found[ids[k]], truth[k]) >= 0.9}
    for n, reference in enumerate(([FONT], None)):
        report = seg.check_boundaries(session, {"L1": text},
                                      reference=reference)
        assert reference is None or report["pairs"] >= 6
        for m in report["suspects"]:
            assert not set(m["boxes"]) <= good, m
            work = str(tmp_path / "fix{}{}".format(n, m["boxes"][0]))
            shutil.copytree(session["work_dir"], work)
            fixed = _boxes(seg.edit_session(work, move=[m["move"]]))
            k = ids.index(m["boxes"][0])
            before = min(_iou(found[ids[k + j]], truth[k + j])
                         for j in (0, 1))
            after = min(_iou(fixed[ids[k + j]], truth[k + j])
                        for j in (0, 1))
            assert after > before, m


def test_labels_hold_suspect_boxes_until_fixed(pushed, tmp_path):
    session, truth = pushed
    work = _copy(session, tmp_path)
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    labels = {"lines": {"L1": TEXT}}
    rep = seg.apply_labels(profile, work, labels, reference=[FONT])
    held = {"L1-3", "L1-4", "L1-6", "L1-7", "L1-8", "L1-9"}
    assert len(rep["suspect_boundaries"]) == 3
    assert not any(m.get("fixed") for m in rep["suspect_boundaries"])
    assert rep["added"] == 4
    assert {b["id"] for b in rep["skipped_boxes"]} == held
    assert all("suspect_boundaries" in b["reason"]
               for b in rep["skipped_boxes"])
    assert os.path.isfile(rep["boundary_check"]["picture"])
    assert "假" not in profile.chars()

    rep = seg.apply_labels(profile, work, labels, reference=[FONT],
                           boundaries="fix")
    assert all(m["fixed"] for m in rep["suspect_boundaries"])
    assert rep["added"] == 6 and {"假", "们"} <= set(profile.chars())
    fixed = seg.load_session(work)
    assert [bx["id"] for bx in fixed["lines"][0]["boxes"]] == [
        "L1-{}".format(i) for i in range(1, 11)]  # ids are kept
    boxes = _boxes(fixed)
    for k in (2, 3, 5, 6, 7, 8):
        assert _iou(boxes["L1-{}".format(k + 1)], truth[k]) >= 0.8
    assert fixed["edits"][-1]["move"] == [
        m["move"] for m in rep["suspect_boundaries"]]
    # the fixed session raises nothing; nothing is filed twice
    rep = seg.apply_labels(profile, work, labels, reference=[FONT])
    assert rep["suspect_boundaries"] == [] and rep["added"] == 0


def test_boxes_labelled_one_by_one_or_unchecked_are_filed(pushed, tmp_path):
    session, _ = pushed
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    labels = {"lines": {"L1": TEXT}, "boxes": {"L1-3": "放", "L1-4": "假"}}
    rep = seg.apply_labels(profile, session, labels, reference=[FONT])
    assert len(rep["suspect_boundaries"]) == 3
    assert rep["added"] == 6  # the two named boxes are trusted
    other = HandProfile(str(tmp_path / "other"), create=True)
    rep = seg.apply_labels(other, session, {"lines": {"L1": TEXT}},
                           boundaries="off")
    assert "suspect_boundaries" not in rep and rep["added"] == 10
    with pytest.raises(ValueError):
        seg.apply_labels(other, session, {"lines": {"L1": TEXT}},
                         boundaries="maybe")


def test_without_a_reference_font_nothing_is_held(pushed, tmp_path,
                                                  monkeypatch):
    session, _ = pushed
    monkeypatch.setattr(seg, "_reference_fonts", lambda reference=None: [])
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    rep = seg.apply_labels(profile, session, {"lines": {"L1": TEXT}})
    assert rep["suspect_boundaries"] == [] and rep["added"] == 10
    assert "no CJK reference font" in rep["boundary_check"]["note"]


# -- moving ink between boxes -------------------------------------------------
def test_move_spec_forms():
    assert seg._move_spec("L2-15>L2-16@1582") == ("L2-15", "L2-16", 1582)
    assert seg._move_spec(" l2-15 > L2-16 @ 1,2,30,40") == (
        "L2-15", "L2-16", [1, 2, 30, 40])
    assert seg._move_spec(["L1-1", "L1-2", 50]) == ("L1-1", "L1-2", 50)
    assert seg._move_spec({"from": "L1-2", "to": "L1-1",
                           "box": [1, 2, 3, 4]}) == ("L1-2", "L1-1",
                                                     [1, 2, 3, 4])
    for bad in ("L1-1>L1-2", "L1-1@5", "L1-1>L1-2@x", "L1-1>L1-2@1,2,3",
                "L1-1>L1-2@5,5,4,9", ["L1-1", "L1-2"], 7):
        with pytest.raises(ValueError):
            seg._move_spec(bad)


def test_move_keeps_ids_and_checks_the_edit(pushed, tmp_path):
    session, truth = pushed
    work = _copy(session, tmp_path)
    before = seg.load_session(work)
    a = next(bx for bx in before["lines"][0]["boxes"] if bx["id"] == "L1-3")
    move = seg.check_boundaries(work, {"L1": TEXT}, reference=[FONT])[
        "suspects"][0]["move"]
    after = seg.edit_session(work, move=[move])
    ids = [bx["id"] for bx in after["lines"][0]["boxes"]]
    assert ids == [bx["id"] for bx in before["lines"][0]["boxes"]]
    boxes = _boxes(after)
    assert _iou(boxes["L1-4"], truth[3]) >= 0.8
    assert boxes["L1-3"][2] < seg._photo_bbox(before, a["bbox"])[2]
    for crop in ("L1-3", "L1-4"):
        bx = next(b for b in after["lines"][0]["boxes"] if b["id"] == crop)
        with PIL.Image.open(os.path.join(work, bx["crop"])) as im:
            assert im.size == (bx["bbox"][2] - bx["bbox"][0],
                               bx["bbox"][3] - bx["bbox"][1])
    # a rectangle moves just the ink inside it, back again
    b = next(bx for bx in after["lines"][0]["boxes"] if bx["id"] == "L1-4")
    x = seg._move_spec(move)[2]
    rect = [x, b["bbox"][1], a["bbox"][2], b["bbox"][3]]
    back = seg.edit_session(work, move=[{"from": "L1-4", "to": "L1-3",
                                         "box": rect}])
    assert _iou(_boxes(back)["L1-3"], _boxes(before)["L1-3"]) >= 0.9
    # nothing changes when an edit is impossible
    stamp = os.path.getmtime(os.path.join(work, "session.json"))
    x0, _, x1, _ = b["bbox"]
    for bad, why in (("L1-4>L1-5@{}".format(x1 + 400), "no ink"),
                     ("L1-4>L1-5@{}".format(x0 - 5), "merge the boxes"),
                     ("L1-4>L1-4@{}".format(x0 + 5), "two boxes")):
        with pytest.raises(ValueError, match=why):
            seg.edit_session(work, move=[bad])
    with pytest.raises(ValueError, match="merged or split away"):
        seg.edit_session(work, merge=[["L1-1", "L1-2"]],
                         move=["L1-2>L1-3@{}".format(x0)])
    with pytest.raises(KeyError):
        seg.edit_session(work, move=["L1-4>L1-99@{}".format(x0 + 5)])
    assert os.path.getmtime(os.path.join(work, "session.json")) == stamp
    # moves inside labels are applied before filing
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    rep = seg.apply_labels(profile, work, {"move": [move], "lines": {
        "L1": TEXT}}, boundaries="off")
    assert "errors" not in rep and rep["added"] == 10
    rep = seg.apply_labels(profile, work, {"move": "L1-1>L1-2", "lines": {
        "L1": TEXT}}, boundaries="off")
    assert "bad move" in rep["errors"][0]


# -- splitting at a column ----------------------------------------------------
def test_part_ids_stay_printable():
    assert [seg._part_id("L3-6", n) for n in (0, 1, 25, 26, 27, 52)] == [
        "L3-6a", "L3-6b", "L3-6z", "L3-6aa", "L3-6ab", "L3-6ba"]


def test_split_at_a_column(pushed, tmp_path):
    session, _ = pushed
    work = _copy(session, tmp_path)
    assert seg._split_spec("@123") == [123]
    assert seg._split_spec("１２０, 240") == [120, 240]
    with pytest.raises(ValueError):
        seg._split_spec("@x")
    box = {"id": "L1-1", "bbox": [1500, 0, 1700, 90]}
    assert seg._split_how(box, 1582, 90.0) == [1582]  # a column, not parts
    assert seg._split_how(box, "@1582", 90.0) == [1582]
    assert seg._split_how(box, 3, 90.0) == 3
    with pytest.raises(ValueError, match="@x"):
        seg._split_how(box, 40, 90.0)
    with pytest.raises(ValueError, match="outside"):
        seg._split_how(box, [1400], 90.0)
    # a whole line merged into one box, cut at 27 columns: ids up to "ab"
    line = seg.load_session(work)["lines"][0]
    ids = [bx["id"] for bx in line["boxes"]]
    merged = seg.edit_session(work, merge=[ids])
    big = merged["lines"][0]["boxes"][0]
    bx0, _, bx1, _ = big["bbox"]
    cols = [int(c) for c in np.linspace(bx0, bx1, 29)[1:-1]]
    cut = seg.edit_session(work, split={big["id"]: cols})
    parts = [bx["id"] for bx in cut["lines"][0]["boxes"]]
    assert len(parts) >= 27 and all(p.isascii() and p.isprintable()
                                    for p in parts)
    assert parts[26] == big["id"] + "aa"
    # a single number inside the box is read as a column
    one = seg.edit_session(work, split={parts[0]: "@{}".format(
        (cut["lines"][0]["boxes"][0]["bbox"][0]
         + cut["lines"][0]["boxes"][0]["bbox"][2]) // 2)})
    assert len(one["lines"][0]["boxes"]) == len(parts) + 1


# -- agent surface ------------------------------------------------------------
def test_cli_label_reports_and_fixes_cuts(pushed, tmp_path, capsys):
    from tests.util import split_command
    from tests.test_hand_cli import cli
    session, _ = pushed
    work = _copy(session, tmp_path)
    hand = tmp_path / "hand"
    assert cli(capsys, "init", hand)[0] == 0
    label = ["label", hand, "--session", work, "--line", "L1=" + TEXT,
             "--reference", FONT, "--no-review"]
    code, out = cli(capsys, *label)
    assert code == 0 and out["added"] == 4 and not out["complete"]
    cuts = out["suspect_boundaries"]
    assert [m["chars"] for m in cuts] == ["放假", "他们", "的作"]
    assert "the cut between 放 and 假 looks wrong" in out["message"]
    assert "boundaries.png" in out["next"][0]
    assert "--fix-boundaries" in out["next"][0]
    # the proposed command applies the first fix
    argv = split_command(cuts[0]["command"])
    assert argv[argv.index("segment-edit") + 2:] == ["--move",
                                                     cuts[0]["move"]]
    code, out = cli(capsys, *argv[argv.index("segment-edit"):])
    assert code == 0, out
    code, out = cli(capsys, *(label + ["--fix-boundaries"]))
    assert code == 0 and out["complete"] and out["added"] == 6
    assert [m["chars"] for m in out["suspect_boundaries"]] == ["他们", "的作"]
    assert all(m["fixed"] for m in out["suspect_boundaries"])
    code, out = cli(capsys, *(label + ["--no-boundary-check"]))
    assert code == 0 and "suspect_boundaries" not in out


def test_cli_split_and_move_forms(pushed, tmp_path, capsys):
    from tests.test_hand_cli import cli
    session, _ = pushed
    work = _copy(session, tmp_path)
    x0, _, x1, _ = session["lines"][0]["boxes"][1]["bbox"]
    code, out = cli(capsys, "segment-edit", work, "--split",
                    "L1-2={}".format(x1 + 900))
    assert code == 2 and "@x" in out["error"]
    for bad in ("L1-2=@x", "L1-2", "=3"):
        code, out = cli(capsys, "segment-edit", work, "--split", bad)
        assert code == 2 and "BOX=@x" in out["error"], out
    code, out = cli(capsys, "segment-edit", work, "--move", "L1-2>L1-3")
    assert code == 2 and "bad --move" in out["error"]
    code, out = cli(capsys, "segment-edit", work, "--split",
                    "L1-2=@{}".format((x0 + x1) // 2))
    assert code == 0 and out["boxes"] == len(TEXT) + 1, out
    code, out = cli(capsys, "segment-edit", work, "--merge", "L1-2a,L1-2b",
                    "--move", "L1-3>L1-4@{}".format(
                        seg._move_spec(seg.check_boundaries(
                            session, {"L1": TEXT}, reference=[FONT])[
                            "suspects"][0]["move"])[2]))
    assert code == 0 and out["boxes"] == len(TEXT), out


def test_mcp_label_returns_and_fixes_cuts(pushed, tmp_path, monkeypatch):
    from handright import mcp_server
    server = mcp_server.Server()
    if "hand_label" not in server.tools():
        pytest.skip("hand tools unavailable")
    monkeypatch.setattr(seg, "_reference_fonts",
                        lambda reference=None: [(FONT, 0)])
    session, _ = pushed
    work = _copy(session, tmp_path)

    def call(**arguments):
        return server.handle({"jsonrpc": "2.0", "id": 1,
                              "method": "tools/call",
                              "params": {"name": "hand_label",
                                         "arguments": arguments}})["result"]

    assert "suspect_boundaries" in mcp_server.INSTRUCTIONS
    profile = str(tmp_path / "hand")
    HandProfile(profile, create=True)
    result = call(profile=profile, work_dir=work,
                  labels={"lines": {"L1": TEXT}})
    assert result["isError"] is False
    data = result["structuredContent"]
    assert len(data["suspect_boundaries"]) == 3 and data["added"] == 4
    assert "boundaries=\"fix\"" in data["next"]
    assert data["suspect_boundaries"][0]["move"] in data["next"]
    images = [c for c in result["content"] if c["type"] == "image"]
    assert len(images) == 2  # the new samples, the doubtful cuts
    data = call(profile=profile, work_dir=work, preview=False,
                boundaries="fix",
                labels={"lines": {"L1": TEXT}})["structuredContent"]
    assert data["added"] == 6
    assert all(m["fixed"] for m in data["suspect_boundaries"])
