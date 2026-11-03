# coding: utf-8
import os

import PIL.Image
import PIL.ImageDraw
import pytest

from handright import Template
from handright._layout import layout
from handright._rng import seed_entropy
from handright.hand import HandProfile, habits
from tests.util import get_default_font


def _session(rows):
    """A fake segmentation session: rows of (x0, y0, x1, y1) boxes."""
    lines = []
    for n, boxes in enumerate(rows, 1):
        lines.append({"id": "L{}".format(n), "boxes": [
            {"id": "L{}-{}".format(n, i + 1), "bbox": list(b),
             "kind": "char"} for i, b in enumerate(boxes)]})
    return {"lines": lines}


def _row(y, gaps, h=100, wobble=()):
    x = 0
    out = []
    for i, g in enumerate(gaps + [0]):
        dy = wobble[i] if i < len(wobble) else 0
        out.append((x, y + dy, x + h, y + h + dy))
        x += h + g
    return out


def test_word_gaps_are_measured_against_char_gaps():
    # gaps of 10 px inside words and 40 px between them (h = 100)
    row = _row(0, [10, 40, 10, 40, 10, 10])
    rep = habits.measure(_session([row]), {"L1": "老王 从学 校骑车"})
    assert rep["ok"]
    h = rep["habits"]
    assert h["gap"] == pytest.approx(0.10, abs=1e-6)
    assert h["word_gap"] == pytest.approx(0.30, abs=1e-6)
    assert rep["samples"] == {"chars": 7, "gaps": 4, "word_gaps": 2}


def test_wander_and_pitch():
    wobble = [0, 6, -6, 6, -6, 6, -6]
    rows = [_row(0, [10] * 6, wobble=wobble), _row(170, [10] * 6)]
    rep = habits.measure(_session(rows), {"L1": "春眠不觉晓处处",
                                          "L2": "闻啼鸟夜来风雨"})
    h = rep["habits"]
    assert h["wander"] > 0.02
    assert h["wander_rho"] < 0  # alternating: jittery, not smooth
    assert h["pitch"] == pytest.approx(1.7, abs=0.01)


def test_mismatched_lines_are_skipped_not_guessed():
    rep = habits.measure(_session([_row(0, [10, 10])]), {"L1": "春眠不觉"})
    assert not rep["ok"]
    assert rep["skipped"][0]["boxes"] == 3


def test_question_mark_keeps_alignment():
    row = _row(0, [10, 10, 10, 10])
    rep = habits.measure(_session([row]), {"L1": "春眠不觉?"})
    assert rep["ok"] and rep["samples"]["chars"] == 4


def test_learned_habits_drive_the_template(tmp_path):
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    cell = PIL.Image.new("L", (100, 100), 255)
    PIL.ImageDraw.Draw(cell).rectangle([20, 20, 80, 80], outline=0,
                                       width=6)
    profile.add_cell("口", cell)
    row = _row(0, [10, 60, 10, 60, 10, 10], wobble=[0, 8, 0, -8, 0, 8, 0])
    rep = habits.learn(profile, _session([row]), {"L1": "老王 从学 校骑车"})
    assert rep["ok"] and profile.habits()["word_gap"] > 0.4
    font = get_default_font(40)
    tpl = Template(background=PIL.Image.new("RGB", (900, 200), "white"),
                   font=font, hand=profile.path, line_spacing=60,
                   left_margin=10, right_margin=10, top_margin=10)
    res = tpl.resolve()
    assert res.word_gap == pytest.approx(min(profile.habits()["word_gap"],
                                             1.2))
    assert res.tightness == 1.0
    assert res.char_gap == pytest.approx(0.1, abs=1e-6)
    # without habits the template keeps its own defaults
    off = Template(background=PIL.Image.new("RGB", (900, 200), "white"),
                   font=font, hand=profile.path, hand_habits=False)
    assert off.resolve().word_gap == 0.0
    # word gaps open up where the words end
    text = "老王从学校骑车去上班"
    glyphs = next(iter(layout(text, [res], seed_entropy(1)))).glyphs
    assert len(glyphs) == len(text)


# -- learning from labelled photos (segment, CLI, MCP) ------------------------
SENTENCES = ("老王 从 学校 骑车 去 上班", "今天 天气 很 好，我们 去 公园 散步。")
PLAIN = "春风吹过湖面柳树发出新芽"  # written without word gaps
LIST = "的 一 是 不 了 人 我 在 有"  # a practice list, spaced out
LINES = SENTENCES + (PLAIN, LIST)


def _photo(root, name, lines, seed=0):
    """A photo of ``lines`` written glyph by glyph (a space leaves a word
    gap), segmented; returns its session."""
    from handright.hand import segment as seg
    from tests.test_hand_photos import _write
    page, _ = _write(lines=lines, pitch=1.6, seed=seed)
    photo = os.path.join(str(root), name)
    page.save(photo)
    session = seg.segment_image(photo, work_dir=os.path.join(str(root),
                                                             name + "-seg"))
    assert [len(ln["boxes"]) for ln in session["lines"]] == [
        len(t.replace(" ", "")) for t in lines]
    return session


@pytest.fixture(scope="module")
def sentences(tmp_path_factory):
    return _photo(tmp_path_factory.mktemp("habits"), "sentences.png", LINES)


def test_labelled_sentences_teach_habits(sentences, tmp_path):
    from handright.hand import segment as seg
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    rep = seg.apply_labels(profile, sentences["work_dir"],
                           {"lines": list(LINES)}, habits=True)
    assert rep["added"] == 46  # the samples are filed as without habits
    h = rep["habits"]
    assert h["learned"] and h["lines"] == ["L1", "L2", "L3"]
    assert h["source"].startswith("sentences.png@")
    # the list teaches no spacing: its characters stand far apart
    assert [s["line"] for s in h["skipped"]] == ["L4"]
    assert "list" in h["skipped"][0]["reason"]
    assert h["measured"] == {"chars": 35, "gaps": 20, "word_gaps": 11}
    assert 0.1 < h["photo"]["gap"] < 0.4 < h["photo"]["word_gap"]
    stored = profile.habits()
    assert stored["word_gap"] == h["photo"]["word_gap"]
    assert list(stored["pages"]) == [h["source"].split("@")[1]]
    weight = profile.raw_habits_weight()
    assert weight == 35
    # labelling the photo again re-measures it instead of counting twice
    again = seg.apply_labels(profile, sentences["work_dir"],
                             {"lines": {"L2": SENTENCES[1]}}, habits=True)
    assert again["habits"]["lines"] == ["L1", "L2", "L3"]
    assert again["habits"]["new_lines"] == ["L2"]
    assert "not counted twice" in again["habits"]["notes"][0]
    assert profile.raw_habits_weight() == weight
    assert profile.habits()["word_gap"] == stored["word_gap"]
    # and rendering follows them
    tpl = Template(background=PIL.Image.new("RGB", (900, 200), "white"),
                   font=get_default_font(40), hand=profile.path)
    assert tpl.resolve().word_gap == pytest.approx(stored["word_gap"])


def test_labels_without_spaces_or_matching_lines(sentences, tmp_path):
    from handright.hand import segment as seg
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    lines = {"L3": PLAIN, "L2": "今天天气很好"}
    rep = seg.apply_labels(profile, sentences["work_dir"], {"lines": lines},
                           habits=True)
    h = rep["habits"]
    assert h["learned"] and h["lines"] == ["L3"]
    assert h["skipped"] == [{"line": "L2", "reason": "6 chars for 15 boxes"}]
    assert h["photo"]["word_gap"] is None
    assert any("space between words" in n for n in h["notes"])
    # without habits nothing is learned
    other = HandProfile(str(tmp_path / "other"), create=True)
    rep = seg.apply_labels(other, sentences["work_dir"], {"lines": lines})
    assert "habits" not in rep and other.habits() == {}
    # nothing to learn from
    rep = seg.apply_labels(other, sentences["work_dir"],
                           {"lines": {"L4": LIST}}, habits=True)
    assert not rep["habits"]["learned"] and other.habits() == {}


def test_habits_of_several_photos_combine_and_forget(sentences, tmp_path):
    from handright.hand import segment as seg
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    # habits learned before through the API are kept as one page
    row = _row(0, [10, 40, 10, 40, 10, 10])
    habits.learn(profile, _session([row]), {"L1": "老王 从学 校骑车"})
    first = profile.habits()
    seg.learn_habits(profile, sentences["work_dir"],
                     {"L1": SENTENCES[0], "L2": SENTENCES[1]})
    pages = profile.habits()["pages"]
    assert set(pages) == {"earlier", next(k for k in pages
                                          if k != "earlier")}
    assert profile.raw_habits_weight() == 7 + 23
    key = next(k for k in pages if k != "earlier")
    gap, photo_gap = profile.habits()["gap"], pages[key]["habits"]["gap"]
    assert first["gap"] < gap < photo_gap  # weighted by sample counts
    combined, weight = seg.combine_habits(pages)
    assert combined["gap"] == gap and weight == 30
    assert seg.forget_habits(profile, "sentences.png") == [
        pages[key]["source"]]
    left = profile.habits()
    assert list(left["pages"]) == ["earlier"]
    assert left["gap"] == pytest.approx(first["gap"])
    assert seg.forget_habits(profile, "nothing like it") == []
    assert seg.forget_habits(profile) == ["learned earlier"]
    assert profile.habits() == {}


def test_cli_label_learns_and_habits_shows_or_clears(sentences, tmp_path,
                                                     capsys):
    from tests.test_hand_cli import cli
    hand = tmp_path / "hand"
    assert cli(capsys, "init", hand)[0] == 0
    work = sentences["work_dir"]
    code, out = cli(capsys, "label", hand, "--session", work, "--line",
                    "L1=" + SENTENCES[0], "--line", "L2=" + SENTENCES[1],
                    "--line", "L4=" + LIST, "--no-review")
    assert code == 0, out
    h = out["habits"]
    assert h["learned"] and h["lines"] == ["L1", "L2"]
    assert h["measured"]["word_gaps"] == 11
    assert h["skipped"][0]["line"] == "L4"
    assert "Learned writing habits from 2 lines" in out["message"]
    assert any(" habits " in n for n in out["next"])

    code, out = cli(capsys, "habits", hand, "--font-size", 48)
    assert code == 0 and out["learned"]
    assert out["habits"]["word_gap"] == h["habits"]["word_gap"]
    assert out["photos"][0]["lines"] == ["L1", "L2"]
    assert any("words sit" in d for d in out["described"])
    t = out["template"]
    assert t["font_size"] == 48
    assert t["parameters"]["word_gap"] == pytest.approx(
        h["habits"]["word_gap"])
    assert set(t["meaning"]) == set(t["parameters"])
    code, text = cli(capsys, "habits", hand, json_out=False)
    assert code == 0 and "Learned from 1 photo" in text
    code, out = cli(capsys, "stats", hand)
    assert out["habits"]["learned"] and "habits" in out["message"]

    code, out = cli(capsys, "habits", hand, "--source", "x")
    assert code == 2 and "--clear" in out["error"]
    code, out = cli(capsys, "habits", hand, "--clear", "--source", "x.jpg")
    assert code == 1 and "sentences.png@" in out["hint"]
    code, out = cli(capsys, "habits", hand, "--clear", "--source",
                    "sentences.png")
    assert code == 0 and out["cleared"][0].startswith("sentences.png@")
    assert not out["learned"] and HandProfile(hand).habits() == {}
    # --no-habits files the samples only
    code, out = cli(capsys, "label", hand, "--session", work, "--line",
                    "L1=" + SENTENCES[0], "--no-habits", "--no-review")
    assert code == 0 and "habits" not in out
    assert HandProfile(hand).habits() == {}
    code, out = cli(capsys, "habits", hand, "--clear")
    assert code == 0 and out["cleared"] == [] and "nothing" in out["message"]


def test_mcp_label_stats_and_habits(sentences, tmp_path):
    from handright import mcp_server
    server = mcp_server.Server()
    if "hand_habits" not in server.tools():
        pytest.skip("hand tools unavailable")

    def call(tool, **arguments):
        result = server.handle({"jsonrpc": "2.0", "id": 1,
                                "method": "tools/call",
                                "params": {"name": tool,
                                           "arguments": arguments}})["result"]
        assert result["isError"] is False, result["content"][0]["text"]
        return result["structuredContent"]

    assert "space between words" in mcp_server.INSTRUCTIONS
    profile = str(tmp_path / "hand")
    call("hand_init", profile=profile)
    data = call("hand_label", profile=profile,
                work_dir=sentences["work_dir"], preview=False,
                labels={"lines": {"L1": SENTENCES[0], "L2": SENTENCES[1]}})
    assert data["habits"]["learned"] and data["habits"]["photos"] == 1
    stats = call("hand_stats", profile=profile)
    assert stats["habits"]["habits"] == data["habits"]["habits"]
    shown = call("hand_habits", profile=profile, font_size=40)
    assert shown["template"]["font_size"] == 40
    assert shown["template"]["parameters"]["char_gap"] == pytest.approx(
        data["habits"]["habits"]["gap"])
    cleared = call("hand_habits", profile=profile, clear=True)
    assert cleared["cleared"] and not cleared["learned"]
    # habits=false files samples only
    data = call("hand_label", profile=profile,
                work_dir=sentences["work_dir"], preview=False, habits=False,
                labels={"lines": {"L1": SENTENCES[0]}})
    assert "habits" not in data
    assert not call("hand_stats", profile=profile)["habits"]["learned"]
