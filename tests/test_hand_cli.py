# coding: utf-8
"""``handright hand`` / ``python -m handright.hand`` (handright.hand.cli)."""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
import PIL.Image
import pytest

from handright import Template, handwrite
from handright.hand import HandProfile
from handright.hand import cli as hand_cli
from handright.hand.cli import main
from tests.test_hand_e2e import FONT, fill
from tests.util import abs_path, get_default_font

ROOT = os.path.dirname(abs_path())
CHARS = "永和九年岁在"
LINES = ("今天天气很好，我们去公园散步。", "春风吹过湖面，柳树发出新芽。")


def cli(capsys, *argv, json_out=True):
    """Run a command; return (exit code, parsed JSON or stdout text)."""
    argv = [str(a) for a in argv] + (["--json"] if json_out else [])
    code = main(argv)
    captured = capsys.readouterr()
    if json_out:
        return code, json.loads(captured.out)
    return code, captured.out + captured.err


@pytest.fixture
def hand(tmp_path, capsys):
    path = tmp_path / "hand"
    assert cli(capsys, "init", path)[0] == 0
    return path


@pytest.fixture
def filled(tmp_path, capsys, hand):
    """A sheet for CHARS, written by the synthetic user and scanned."""
    code, out = cli(capsys, "sheet", hand, "--chars", CHARS, "--dpi", 120,
                    "--label-font", FONT, "-o", tmp_path / "s.png")
    assert code == 0, out
    sid = out["sheets"][0]["sheet_id"]
    manifest = HandProfile(hand).sheets[sid]
    scan = tmp_path / "scan.png"
    fill(out["files"][0], manifest, np.random.default_rng(2)).save(scan)
    return scan, sid


def test_init_is_idempotent(tmp_path, capsys):
    path = tmp_path / "mine"
    code, out = cli(capsys, "init", path, "--name", "我的字")
    assert code == 0 and out["ok"] and out["created"]
    assert out["command"] == "hand init" and out["name"] == "我的字"
    assert any("sheet" in n for n in out["next"])
    code, out = cli(capsys, "init", path, "--name", "other")
    assert code == 0 and not out["created"] and out["name"] == "我的字"
    assert "warning" in out
    code, text = cli(capsys, "init", path, json_out=False)
    assert code == 0 and "Found existing" in text


def test_usage_and_failure_exit_codes(tmp_path, capsys, hand):
    code, out = cli(capsys, "sheet", hand, "--chars", "永")  # no -o
    assert code == 2 and not out["ok"] and out["exit_code"] == 2
    assert out["command"] == "hand sheet" and "-o" in out["error"]
    code, out = cli(capsys, "sheet", hand, "--chars", "永", "--target",
                    "x.txt", "-o", tmp_path / "s.pdf")
    assert code == 2 and "--chars auto" in out["error"]
    code, out = cli(capsys, "sheet", hand, "--chars", "auto", "--target",
                    tmp_path / "missing.txt", "-o", tmp_path / "s.pdf")
    assert code == 2 and "missing.txt" in out["error"]
    code, out = cli(capsys, "remove", hand)
    assert code == 2 and "remove" in out["error"]
    code, out = cli(capsys, "remove", hand, "abc")
    assert code == 2 and "bad sample" in out["error"]
    code, out = cli(capsys, "stats", tmp_path / "nope")
    assert code == 1 and "init" in out["hint"]
    code, out = cli(capsys, "label", hand, "--session", tmp_path)
    assert code == 2 and "no labels" in out["error"]
    assert main([]) == 2
    capsys.readouterr()
    assert main(["bogus"]) == 2
    assert "invalid choice" in capsys.readouterr().err


def test_sheet_from_chars_and_file(tmp_path, capsys, hand):
    code, out = cli(capsys, "sheet", hand, "--chars", "永和 永", "--dpi", 100,
                    "--label-font", FONT, "--manifest", "-o",
                    tmp_path / "a.pdf")
    assert code == 0, out
    assert out["chars"] == "永和永" and out["cells"] == 3
    assert out["files"][0].endswith("a.pdf") and out["files"][1].endswith(
        "a.json")
    assert all(os.path.exists(f) for f in out["files"])
    assert out["sheets"][0]["sheet_id"] in HandProfile(hand).sheets
    assert out["label_font"][0] == FONT and "warning" not in out
    chars = tmp_path / "chars.txt"
    chars.write_text("春眠不觉晓\n春眠\n", encoding="utf-8")
    code, out = cli(capsys, "sheet", hand, "--chars-file", chars, "--unique",
                    "--repeats", 2, "--dpi", 100, "--label-font", FONT, "-o",
                    tmp_path / "b.png")
    assert code == 0, out
    assert out["chars"] == "春眠不觉晓" and out["cells"] == 10
    with PIL.Image.open(out["files"][0]) as im:
        assert im.size[0] < im.size[1]  # portrait page


def test_sheet_auto_follows_the_target(tmp_path, capsys, hand):
    code, out = cli(capsys, "sheet", hand, "--chars", "auto",
                    "--target-text", "鸭鸭鸭鹅鹅狗", "--batch", 8, "--dpi",
                    100, "--label-font", FONT, "-o", tmp_path / "s.png")
    assert code == 0, out
    assert out["source"] == "plan" and out["count"] == 8
    assert out["chars"].startswith("鸭鹅狗")  # by occurrences in the target
    assert out["plan"]["tiers"]["target"] == 3
    assert out["plan"]["coverage_after"]["target"] == 1.0


def test_ingest_review_remove_stats(tmp_path, capsys, hand, filled):
    scan, sid = filled
    code, out = cli(capsys, "ingest", hand, scan, "--scan", "--label-font",
                    FONT, "--debug-dir", tmp_path / "review")
    assert code == 0, out
    assert out["added"] == len(CHARS) and out["failed"] == []
    assert out["profile"]["chars"] == len(CHARS)
    report = out["photos"][0]
    assert report["sheet_id"] == sid and report["photo"] == str(scan)
    review = out["review_images"][0]
    assert review.startswith(str(tmp_path / "review"))
    with PIL.Image.open(review) as im:
        assert max(im.size) <= hand_cli.MAX_SIDE
    # Ingesting again replaces the samples of the same cells.
    code, out = cli(capsys, "ingest", hand, scan, "--scan", "--no-review")
    assert code == 0 and out["replaced"] == len(CHARS)
    assert out["review_images"] == []

    code, out = cli(capsys, "review", hand, "--chars", "永和x", "-o",
                    tmp_path / "r.png", "--font", FONT)
    assert code == 0 and out["samples"] == 2 and out["missing_chars"] == "x"
    assert [i[:2] for i in out["items"]] == [["永", 0], ["和", 0]]
    code, out = cli(capsys, "review", hand, "--cols", 2, "--rows", 2,
                    "--cell", 64, "-o", tmp_path / "p.png")
    assert code == 0 and out["pages"] == 2
    assert [os.path.basename(f) for f in out["files"]] == ["p-1.png",
                                                           "p-2.png"]
    assert out["items"][-1][3] == 2

    code, out = cli(capsys, "remove", hand, "永#0", "U+548C")
    assert code == 0 and out["count"] == 2
    assert sorted(r[0] for r in out["removed"]) == ["和", "永"]
    code, out = cli(capsys, "remove", hand, "九#5")
    assert code == 1 and "no sample #5" in out["error"]
    code, out = cli(capsys, "stats", hand)
    assert code == 0 and out["chars"] == len(CHARS) - 2
    assert out["sheets"][0]["sheet_id"] == sid
    assert out["sources"] == {"sheet": len(CHARS) - 2}
    assert out["stats"]["chars"] == len(CHARS) - 2
    assert out["coverage"]["general_text"] > 0
    code, out = cli(capsys, "remove", hand, "--source", sid)
    assert code == 0 and out["profile"]["samples"] == 0
    code, out = cli(capsys, "stats", hand)
    assert out["samples"] == 0 and out["stats"]["samples"] == 0
    assert out["pending_sheets"] == [sid]


def test_ingest_failure_is_reported(tmp_path, capsys, hand):
    junk = tmp_path / "junk.jpg"
    PIL.Image.new("RGB", (640, 480), (190, 180, 170)).save(junk)
    code, out = cli(capsys, "ingest", hand, junk, tmp_path / "gone.jpg")
    assert code == 1 and not out["ok"]
    assert len(out["failed"]) == 2 and out["added"] == 0
    assert "corner markers" in out["photos"][0]["error"]
    assert "can not read" in out["photos"][1]["error"]


def _notes_page(path) -> None:
    template = Template(background=PIL.Image.new("RGB", (1150, 330),
                                                 "white"),
                        font=get_default_font(56), font_size=56,
                        line_spacing=110, left_margin=50, top_margin=40,
                        right_margin=40, bottom_margin=20)
    list(handwrite("\n".join(LINES), template, seed=3))[0].save(path)


def test_segment_edit_and_label(tmp_path, capsys, hand):
    photo = tmp_path / "notes.png"
    _notes_page(photo)
    work = tmp_path / "seg"
    code, out = cli(capsys, "segment", photo, "--work-dir", work)
    assert code == 0, out
    assert [ln["id"] for ln in out["lines"]] == ["L1", "L2"]
    assert out["session"] == str(work / "session.json")
    assert out["contact"] and all(os.path.exists(c) for c in out["contact"])
    assert os.path.exists(out["overlay"]) and out["instructions"]
    boxes = out["lines"][0]["boxes"]

    code, out = cli(capsys, "segment-edit", work, "--merge", "L1-1,L1-2")
    assert code == 0 and out["lines"][0]["boxes"] == boxes - 1
    code, out = cli(capsys, "segment-edit", work, "--merge", "L1-1,L2-1")
    assert code == 2 and "one line" in out["error"]

    # A wrong transcription is reported, not guessed.
    code, out = cli(capsys, "label", hand, "--session", work, "--line",
                    "L1=今天")
    assert code == 0 and out["added"] == 0 and not out["complete"]
    assert out["mismatched_lines"][0]["line"] == "L1"
    # The merged box now holds 今天 as one blob: drop it, align the rest.
    code, out = cli(capsys, "label", hand, "--session", work / "session.json",
                    "--line", "L1=" + LINES[0][2:], "--line", "2=" + LINES[1],
                    "--force", "--box", "L1-1=?", "--font", FONT)
    assert code == 0, out
    assert out["added"] >= 0.7 * (len(LINES[0]) + len(LINES[1]) - 2)
    assert os.path.exists(out["review_image"])
    profile = HandProfile(hand)
    assert {"气", "很", "湖", "芽"} <= profile.chars()
    assert all(re.match(r"photo:notes\.png@[0-9a-f]{10}#L", s.source)
               for c in profile.chars() for s in profile.samples(c))
    # Labelling again (from a JSON file) files nothing twice.
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"lines": {"L2": LINES[1]}, "force": True},
                                 ensure_ascii=False), encoding="utf-8")
    code, out = cli(capsys, "label", hand, "--session", work, "--labels",
                    labels)
    assert code == 0 and out["added"] == 0
    assert any(b["reason"] == "already in profile"
               for b in out["skipped_boxes"])


def test_plan_json_and_text(tmp_path, capsys, hand):
    code, out = cli(capsys, "plan", hand, "--target-text", "天地玄黄",
                    "--batch", 10, "--rounds", 2)
    assert code == 0
    assert out["next_batch"][:4] == list("天地玄黄") or \
        set(out["next_batch"][:4]) == set("天地玄黄")
    assert len(out["rounds"]) == 2 and out["settings"]["batch"] == 10
    assert out["coverage"]["target"]["occurrence_coverage"] == 0.0
    assert "--target-text" in out["next"][0]
    code, text = cli(capsys, "plan", hand, "--target-text", "天地玄黄",
                     "--lang", "en", json_out=False)
    assert code == 0 and "Next sheet" in text and "next:" in text


def test_render_reports_glyph_sources(tmp_path, capsys, hand, filled):
    scan, _ = filled
    assert cli(capsys, "ingest", hand, scan, "--scan", "--no-review")[0] == 0
    text = tmp_path / "t.txt"
    text.write_text("永和九年，天地", encoding="utf-8")
    code, out = cli(capsys, "render", hand, text, "-o", tmp_path / "r.png",
                    "--font", FONT, "--size", 48, "--no-synth")
    assert code == 0, out
    src = out["sources"]
    assert src["chars"]["hand"] == "永和九年"
    assert src["chars"]["synthesized"] == ""
    assert set(src["chars"]["font"] + src["chars"]["pen"]) == set("，天地")
    assert src["total"] == 7 and out["hand_share"] == round(4 / 7, 4)
    assert "天地" in out["next"][-1]
    with PIL.Image.open(out["files"][0]) as im:
        assert im.width == 1600 and im.height < 400  # blank paper trimmed
    # A literal text argument works too.
    code, out = cli(capsys, "render", hand, "永年", "-o", tmp_path / "x.png",
                    "--font", FONT, "--size", 48)
    assert code == 0 and out["hand_share"] == 1.0 and out["ink"] > 0


def test_register_on_a_main_parser(tmp_path, capsys, hand):
    parser = argparse.ArgumentParser(prog="handright")
    parser.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="command")
    hand_parser = hand_cli.register(sub)
    assert hand_parser.prog == "handright hand"
    for argv in (["--json", "hand", "stats", str(hand)],
                 ["hand", "stats", str(hand), "--json"]):
        args = parser.parse_args(argv)
        assert args.func(args) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] and out["command"] == "hand stats"
        assert out["next"][0].startswith("handright hand plan ")
    args = parser.parse_args(["hand"])
    assert args.func(args) == 2


def test_module_entry_point(tmp_path, hand):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep +
               os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-m", "handright.hand", "stats",
                           str(hand), "--json"], cwd=ROOT, env=env,
                          capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.decode("utf-8"))
    assert out["ok"] and out["chars"] == 0
    assert out["next"][0].startswith("python -m handright.hand plan")
    done = subprocess.run([sys.executable, "-m", "handright.hand", "remove",
                           str(hand), "--json"], cwd=ROOT, env=env,
                          capture_output=True, timeout=120)
    assert done.returncode == 2
    assert json.loads(done.stdout.decode("utf-8"))["exit_code"] == 2


# -- hardening ---------------------------------------------------------------
def test_target_files_in_windows_encodings(tmp_path, capsys, hand):
    text = "春眠不觉晓，处处闻啼鸟。\r\n"
    for name, data in (("gbk.txt", text.encode("gb18030")),
                       ("utf16.txt", text.encode("utf-16")),
                       ("bom.txt", b"\xef\xbb\xbf" + text.encode("utf-8"))):
        path = tmp_path / name
        path.write_bytes(data)
        code, out = cli(capsys, "plan", hand, "--target", path)
        assert code == 0, out
        assert out["coverage"]["target"]["unique_chars"] == 11, name
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\xff\x00\xfe\x81\x30\x81")
    code, out = cli(capsys, "plan", hand, "--target", bad)
    assert code == 2 and "UTF-8" in out["error"]


def test_plan_json_is_short_unless_full(tmp_path, capsys, hand):
    profile = HandProfile(hand)
    block = np.zeros((30, 30), np.uint8)
    block[5:25, 12:18] = 255
    for ch in "".join(hand_cli._unique(
            c for c in open(abs_path("texts", "从百草园到三味书屋.txt"),
                            encoding="utf-8").read() if "一" <= c))[:90]:
        profile.add_glyph(ch, block, (0, 0, 30, 30), quality=0.2,
                          save=False)
    profile.save()
    target = abs_path("texts", "从百草园到三味书屋.txt")
    code, out = cli(capsys, "plan", hand, "--target", target, "--no-synth")
    assert code == 0 and out["truncated"]
    assert len(out["redo"]) == 40 and out["redo_total"] == 90
    assert out["coverage"]["low_quality_total"] == 90
    assert len(out["coverage"]["target"]["missing"]) == 150
    assert all("items" not in r and r["by_tier"] for r in out["rounds"])
    assert len(json.dumps(out, ensure_ascii=False)) < 25000
    assert "--no-synth" in out["next"][0]
    code, full = cli(capsys, "plan", hand, "--target", target, "--no-synth",
                     "--full")
    assert len(full["redo"]) == 90 and "truncated" not in full
    assert full["next_batch"] == out["next_batch"]
    # the sheet prints exactly the planned batch
    code, sheet = cli(capsys, "sheet", hand, "--chars", "auto", "--target",
                      target, "--no-synth", "--batch", 64, "--dpi", 100,
                      "--label-font", FONT, "-o", tmp_path / "s.png")
    assert code == 0 and list(sheet["chars"]) == out["next_batch"]
    code, out = cli(capsys, "sheet", hand, "--chars", "永", "--no-synth",
                    "-o", tmp_path / "x.png")
    assert code == 2 and "--chars auto" in out["error"]


def test_segment_rotate_flag(tmp_path, capsys):
    photo = tmp_path / "notes.png"
    _notes_page(photo)
    PIL.Image.open(photo).rotate(90, expand=True).save(photo)
    code, out = cli(capsys, "segment", photo, "--work-dir", tmp_path / "a")
    assert code == 0 and out["rotation"] == 90
    assert any("--rotate" in w for w in out["warnings"])
    assert [ln["id"] for ln in out["lines"]] == ["L1", "L2"]
    code, out = cli(capsys, "segment", photo, "--work-dir", tmp_path / "b",
                    "--rotate", 90)
    assert code == 0 and out["rotation"] == 90 and not out["warnings"]
    code, out = cli(capsys, "segment", photo, "--work-dir", tmp_path / "c",
                    "--rotate", 45)
    assert code == 2


def test_ingest_reports_kept_and_warnings(tmp_path, capsys, hand, filled):
    scan, sid = filled
    assert cli(capsys, "ingest", hand, scan, "--scan", "--no-review")[0] == 0
    small = tmp_path / "small.png"
    with PIL.Image.open(scan) as im:
        im.resize((im.width // 4, im.height // 4)).save(small)
    code, out = cli(capsys, "ingest", hand, small, "--scan", "--no-review")
    assert code == 0 and out["kept"] == len(CHARS) and out["added"] == 0
    assert "kept the earlier" in out["message"]
    assert any("low resolution" in w for w in out["warnings"])
    assert len(HandProfile(hand)) == len(CHARS)


def test_review_lists_are_capped(tmp_path, capsys, hand):
    profile = HandProfile(hand)
    block = np.full((20, 20), 255, np.uint8)
    for ch in plan_chars(320):
        profile.add_glyph(ch, block, (100, 100, 120, 120), save=False)
    profile.save()
    code, out = cli(capsys, "review", hand, "-o", tmp_path / "r.png",
                    "--cell", 48)
    assert code == 0 and out["samples"] == 320
    assert len(out["items"]) == 300 and out["items_total"] == 320
    code, out = cli(capsys, "review", hand, "-o", tmp_path / "r.png",
                    "--cell", 48, "--full")
    assert len(out["items"]) == 320 and "truncated" not in out


def plan_chars(n: int):
    from handright.hand.plan import frequency
    return frequency()[:n]


def test_json_flag_before_the_command(tmp_path, capsys, hand):
    code = main(["--json", "stats", str(hand)])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["ok"] and out["command"] == "hand stats"
    code = main(["--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 2 and out["error"] == "missing command"
    from handright.hand.sheet import normalize_sheet_id
    assert normalize_sheet_id("ＡＢ１２ｃｄ") == "ab12cd"


# -- review fixes -------------------------------------------------------------
def _add(profile, sources) -> None:
    block = np.zeros((30, 30), np.uint8)
    block[5:25, 12:18] = 255
    for ch, source in sources:
        profile.add_glyph(ch, block, (0, 0, 30, 30), source=source,
                          save=False)
    profile.save()


def test_remove_source_takes_whole_parts_only(capsys, hand):
    """#L1-1 is not #L1-10, r1c1 is not r1c10, L3-6 is not L3-6a."""
    photo = "photo:notes.png@7b1e496240"
    _add(HandProfile(hand), [
        ("一", photo + "#L1-1@10,10,40,40"), ("二", photo + "#L1-10"),
        ("三", photo + "#L1-11@90,10,120,40"), ("四", photo + "#L3-6a"),
        ("五", "sheet:abc123/r1c1"), ("六", "sheet:abc123/r1c10"),
        ("七", "sheet:zzz999/r0c0"), ("八", "photo:other.jpg@0123456789#L1-1")])
    code, out = cli(capsys, "remove", hand, "--source", "#L1-1")
    assert code == 1 and out["count"] == 0
    assert photo + "#L1-1@10,10,40,40" in out["error"]  # what to pass
    code, out = cli(capsys, "remove", hand, "--source", photo + "#L1-1")
    assert code == 0 and [r[0] for r in out["removed"]] == ["一"]
    code, out = cli(capsys, "remove", hand, "--source", "sheet:abc123/r1c1")
    assert [r[0] for r in out["removed"]] == ["五"]
    code, out = cli(capsys, "remove", hand, "--source", "abc123")  # bare id
    assert [r[0] for r in out["removed"]] == ["六"]
    code, out = cli(capsys, "remove", hand, "--source", "notes.png")
    assert sorted(r[0] for r in out["removed"]) == ["三", "二", "四"]
    code, out = cli(capsys, "remove", hand, "--source-contains", "L1-1")
    assert [r[0] for r in out["removed"]] == ["八"]
    code, out = cli(capsys, "review", hand, "--source", "zzz", "-o",
                    hand / "r.png")
    assert out["sources"] == ["sheet:zzz999/r0c0"]


def test_plan_next_command_prints_the_planned_batch(tmp_path, capsys, hand):
    """plan --min-quality changes the batch; its 'next' command must print
    that batch, not the default one."""
    from tests.util import split_command
    profile = HandProfile(hand)
    block = np.zeros((30, 30), np.uint8)
    block[5:25, 12:18] = 255
    for ch in "的一是了我不人在他有这个上们来到":
        profile.add_glyph(ch, block, (0, 0, 30, 30), quality=0.9,
                          save=False)
    profile.save()
    code, out = cli(capsys, "plan", hand, "--target-text", "的一是了我不人",
                    "--min-quality", 0.95, "--no-synth", "--batch", 20)
    assert code == 0 and out["next_batch"][:3] == ["的", "一", "是"]
    nxt = out["next"][0].split("#")[0]
    assert "--min-quality 0.95" in nxt
    argv = split_command(nxt)
    argv = argv[argv.index("sheet"):]
    argv[argv.index("-o") + 1] = str(tmp_path / "s.png")
    code, sheet = cli(capsys, *argv, "--dpi", 100, "--label-font", FONT)
    assert code == 0 and list(sheet["chars"]) == out["next_batch"]
    code, out = cli(capsys, "sheet", hand, "--chars", "永", "--min-quality",
                    0.9, "-o", tmp_path / "x.png")
    assert code == 2 and "--chars auto" in out["error"]


def test_one_sheet_id_for_a_batch_of_photos(tmp_path, capsys, hand):
    """--sheet-id is meant for the photo whose markers can not be read;
    another photo of the batch is cut by its own markers, never with the
    given sheet's characters."""
    from tests.test_hand_ingest import _hide, fill as fill_cells, photograph
    from handright.hand.sheet import make_sheet
    profile = HandProfile(hand)
    a = make_sheet(profile, "永和九年岁在", label_font=FONT)[0]
    b = make_sheet(profile, "癸丑暮春之初", label_font=FONT)[0]
    pa = photograph(_hide(fill_cells(a, np.random.default_rng(1))[0],
                          a.manifest, (0, 1, 2, 3)), np.random.default_rng(1))
    pb = photograph(fill_cells(b, np.random.default_rng(2))[0],
                    np.random.default_rng(2))
    pa.save(tmp_path / "a.jpg")
    pb.save(tmp_path / "b.jpg")
    code, out = cli(capsys, "ingest", hand, tmp_path / "a.jpg",
                    tmp_path / "b.jpg", "--sheet-id", a.sheet_id,
                    "--no-review")
    assert code == 0 and out["added"] == 12, out.get("error")
    assert any("its own markers" in w for w in out["warnings"])
    profile = HandProfile(hand)
    for sheet in (a, b):
        for row, col, ch in sheet.manifest["cells"]:
            assert [s.source for s in profile.samples(ch)] == [
                "sheet:{}/r{}c{}".format(sheet.sheet_id, row, col)]
    # one photo of another sheet with that id: refused, nothing filed
    code, out = cli(capsys, "ingest", hand, tmp_path / "b.jpg",
                    "--sheet-id", a.sheet_id, "--no-replace", "--no-review")
    assert code == 1 and "drop --sheet-id" in out["error"]
