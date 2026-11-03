# coding: utf-8
"""Tests for handright.hand.plan (coverage analysis and training plans)."""
import json
import os

import numpy as np
import pytest

from handright.hand import plan
from handright.hand.profile import HandProfile
from tests.util import abs_path


def _block() -> np.ndarray:
    a = np.zeros((40, 40), dtype=np.uint8)
    a[4:36, 18:22] = 255
    a[18:22, 4:36] = 255
    return a


def _profile(path, chars="", quality=0.9) -> HandProfile:
    profile = HandProfile(str(path), create=True)
    for ch in chars:
        profile.add_glyph(ch, _block(), (100, 100, 140, 140),
                          quality=quality, save=False)
    profile.save()
    return profile


def _bad(profile: HandProfile, ch: str) -> None:
    """A clipped, tiny sample in the top-left corner (low quality)."""
    profile.add_glyph(ch, np.full((30, 30), 255, np.uint8), (0, 0, 30, 30),
                      quality=0.2)


def _all_chars(result: dict) -> list:
    return [c for r in result["rounds"] for c in r["chars"]]


def test_frequency_file():
    freq = plan.frequency()
    assert len(freq) == len(set(freq)) >= 3500
    hanzi = [c for c in freq if plan.char_kind(c) == "hanzi"]
    assert len(hanzi) == len(freq)
    assert freq[0] == "的" and plan.frequency_rank("的") == 0
    assert plan.frequency_rank("A") is None
    assert set("一是不了人我在有他这中大来上国个到说们为") <= set(freq[:200])
    freq.append("x")  # callers get a copy
    assert plan.frequency()[-1] != "x"
    table = plan._table()
    assert table.exact
    assert all(a >= b for a, b in zip(table.share, table.share[1:]))
    assert 0.99 < sum(table.share) <= 1.0


def test_char_kind():
    assert [plan.char_kind(c) for c in "字，7A￥〇"] == [
        "hanzi", "punctuation", "digit", "letter", "symbol", "hanzi"]


def test_coverage_empty(tmp_path):
    report = plan.coverage(_profile(tmp_path / "h"))
    assert report["chars_covered"] == report["samples"] == 0
    assert report["general_text_coverage"] == 0.0
    assert set(report["by_frequency_band"].values()) == {0.0}
    assert report["target"] is None and report["low_quality"] == []
    json.dumps(report)


def test_coverage_target(tmp_path):
    profile = _profile(tmp_path / "h", "我们")
    report = plan.coverage(profile, "我们学习，学习学习。\n我 们")
    target = report["target"]
    assert target["unique_chars"] == 6 and target["covered_unique"] == 2
    assert target["occurrences"] == 12
    assert target["occurrence_coverage"] == pytest.approx(4 / 12, abs=1e-4)
    assert target["hanzi_occurrence_coverage"] == pytest.approx(0.4)
    assert sorted(map(tuple, target["missing"][:2])) == [("习", 3),
                                                          ("学", 3)]
    assert {c for c, _ in target["missing"]} == set("学习，。")
    counts = [n for _, n in target["missing"]]
    assert counts == sorted(counts, reverse=True)
    # several texts are counted together
    two = plan.coverage(profile, ["我们学习，学习", "学习。\n我 们"])
    assert two["target"] == target


def test_coverage_monotone(tmp_path):
    freq = plan.frequency()
    profile = _profile(tmp_path / "h")
    text = "".join(freq[:400:3]) * 2
    last = None
    for start in range(0, 600, 150):
        for ch in freq[start:start + 150]:
            profile.add_glyph(ch, _block(), (100, 100, 140, 140),
                              quality=0.9, save=False)
        profile.save()
        report = plan.coverage(profile, text)
        values = ([report["general_text_coverage"],
                   report["target"]["occurrence_coverage"]]
                  + list(report["by_frequency_band"].values()))
        assert all(0.0 <= v <= 1.0 for v in values)
        if last is not None:
            assert all(a >= b for a, b in zip(values, last))
            assert values[0] > last[0]
        last = values
    assert report["by_frequency_band"]["top100"] == 1.0
    assert report["by_frequency_band"]["top500"] == 1.0
    assert report["target"]["occurrence_coverage"] == 1.0
    assert 0.7 < report["general_text_coverage"] < 0.95


def test_plan_orders_target_by_occurrence(tmp_path):
    profile = _profile(tmp_path / "h", "我")
    text = "鹅鹅鹅鹅鹅，曲项向天歌。白毛浮绿水，红掌拨清波。" + "歌歌歌" + "我我"
    result = plan.make_plan(profile, [text], batch=12)
    first = result["next_batch"]
    assert first[:2] == ["鹅", "歌"]
    occ = {c: text.count(c) for c in set(text)}
    hanzi = [c for c, tier in result["rounds"][0]["items"]
             if tier == "target"]
    assert [occ[c] for c in hanzi] == sorted((occ[c] for c in hanzi),
                                             reverse=True)
    assert "我" not in hanzi  # already covered
    # every missing target char is scheduled before any general char
    flat = [it for r in result["rounds"] for it in r["items"]]
    missing = {c for c, _ in result["coverage"]["target"]["missing"]}
    pos = {c: i for i, (c, t) in enumerate(flat) if t in ("target",
                                                          "symbols")}
    general = [i for i, (_, t) in enumerate(flat) if t == "general"]
    assert missing <= set(pos)
    assert max(pos[c] for c in missing) < min(general)
    rounds = result["rounds"]
    targets = [r["coverage_after"]["target"] for r in rounds]
    generals = [r["coverage_after"]["general"] for r in rounds]
    assert targets == sorted(targets) and targets[-1] == 1.0
    assert generals == sorted(generals)


def test_plan_punctuation_and_digits(tmp_path):
    profile = _profile(tmp_path / "h", "今天")
    text = "今天是2024年，天气很好！Hello。"
    result = plan.make_plan(profile, text, batch=200, max_rounds=1)
    items = dict((c, t) for c, t in result["rounds"][0]["items"])
    for ch in "，！。2041":
        assert items[ch] == "symbols"
    assert items["H"] == "symbols"
    assert set("、？“”（）《》") <= set(items)  # core marks
    chars = result["next_batch"]
    assert chars.index("，") > chars.index("气")  # after target hanzi
    off = plan.make_plan(profile, text, batch=200, max_rounds=1,
                         include_punctuation=False)
    kinds = {plan.char_kind(c) for c in off["next_batch"]}
    assert kinds <= {"hanzi", "letter"}
    assert "H" in off["next_batch"] and "，" not in off["next_batch"]


def test_plan_variants_for_frequent_chars(tmp_path):
    freq = plan.frequency()
    profile = _profile(tmp_path / "h", freq[:320])
    result = plan.make_plan(profile, batch=80, max_rounds=8,
                            include_punctuation=False)
    needed = {c: (have, want) for c, have, want in result["variants_needed"]}
    assert needed[freq[0]] == (1, 3) and needed[freq[49]] == (1, 3)
    assert needed[freq[50]] == (1, 2) and needed[freq[299]] == (1, 2)
    assert freq[300] not in needed
    rounds = result["rounds"]
    for r in rounds:
        assert len(r["chars"]) == len(set(r["chars"])) <= 80
    flat = [it for r in rounds for it in r["items"]]
    assert [t for _, t in flat[:350]] == ["variant"] * 350
    # 的 needs two more samples, on different sheets
    holding = [r["round"] for r in rounds if freq[0] in r["chars"]]
    assert len(holding) == 2
    variants = sum(r["counts"]["variant"] for r in rounds)
    assert variants == 50 * 2 + 250
    assert any(r["counts"]["general"] for r in rounds)
    # repeated target chars get variants too, if they repeat often enough
    small = _profile(tmp_path / "s", "甲乙")
    result = plan.make_plan(small, "甲甲甲甲乙", variant_goals=((50, 3),))
    needed = {c: (h, w) for c, h, w in result["variants_needed"]}
    assert needed["甲"] == (1, 3) and "乙" not in needed


def test_plan_redo_low_quality(tmp_path):
    profile = _profile(tmp_path / "h", "天地人")
    _bad(profile, "地")  # 地 has a good sample too: redo at priority 5
    _bad(profile, "日")  # 日 only has a bad sample: treated as missing
    report = plan.coverage(profile)
    assert report["low_quality"] == [["地", 1, 0.2], ["日", 0, 0.2]]
    result = plan.make_plan(profile, "日月天地", batch=10)
    redo = {(c, i): reason for c, i, reason in result["redo"]}
    assert set(redo) == {("地", 1), ("日", 0)}
    assert "border" in redo[("日", 0)] and "small" in redo[("日", 0)]
    items = result["rounds"][0]["items"]
    assert items[:2] == [["日", "target"], ["月", "target"]]
    # 日 is rewritten as a missing target char, 地 in the redo tier, which
    # comes before the general frequency list (thousands of chars) so it
    # is reachable within a few sheets
    planned = [it for r in result["rounds"] for it in r["items"]]
    assert ["日", "redo"] not in planned and ["地", "redo"] in planned
    assert plan.TIERS.index("redo") < plan.TIERS.index("general")
    assert result["tips"][0].startswith("Some samples touch the cell border")
    assert len(result["tips"]) == len(result["tips_zh"])
    assert "rewrite" in result["summary"]["en"]
    # once everything else is written, the redo item is scheduled
    tail = plan._rounds(
        [plan._Item("地", "redo")], 5, 1, plan.Counter(), {"地"})
    assert tail[0]["counts"]["redo"] == 1


def test_plan_redo_is_interleaved_with_new_chars(tmp_path):
    """Many weak samples take at most a third of each sheet while new
    characters remain, instead of whole sheets of rewrites."""
    freq = plan.frequency()
    profile = _profile(tmp_path / "h", "".join(freq[:120]))
    for ch in freq[:60]:
        profile.add_glyph(ch, np.full((30, 30), 255, np.uint8),
                          (0, 0, 30, 30), quality=0.2, save=False)
    profile.save()
    result = plan.make_plan(profile, batch=30, max_rounds=8,
                            include_punctuation=False, synthesis=False,
                            variant_goals=())
    counts = [r["counts"] for r in result["rounds"]]
    assert all(c["redo"] <= 10 for c in counts)
    assert counts[0]["redo"] == 10 and counts[0]["general"] == 20
    assert sum(c["redo"] for c in counts) == 60  # all reached in 6 sheets
    # with nothing new left, rewrites fill whole sheets
    only = plan._rounds([plan._Item(c, "redo") for c in freq[:12]], 6, 3,
                        plan.Counter(), set(freq[:12]))
    assert [r["counts"]["redo"] for r in only] == [6, 6]


def test_plan_deterministic_and_json(tmp_path):
    freq = plan.frequency()
    path = tmp_path / "h"
    profile = _profile(path, "".join(freq[:40]) + "，。")
    _bad(profile, freq[3])
    texts = ["春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。", "我们的学校"]
    a = plan.make_plan(profile, texts, batch=30, max_rounds=4)
    b = plan.make_plan(str(path), list(texts), batch=30, max_rounds=4)
    assert a == b
    assert json.loads(json.dumps(a, ensure_ascii=False)) == a
    assert a["next_batch"] == a["rounds"][0]["chars"]
    assert plan.next_chars(path, texts, batch=30) == a["next_batch"]
    assert len(a["rounds"]) == 4
    assert all(len(r["chars"]) <= 30 for r in a["rounds"])
    for key in ("summary", "coverage", "rounds", "next_batch", "redo",
                "variants_needed", "tips", "milestones"):
        assert key in a
    assert a["summary"]["en"] and a["summary"]["zh"]
    assert all(r["why"] and r["why_zh"] for r in a["rounds"])


def test_plan_empty_profile_and_milestones(tmp_path):
    profile = _profile(tmp_path / "h")
    result = plan.make_plan(profile, batch=50, max_rounds=2)
    assert result["coverage"]["target"] is None
    assert result["rounds"][0]["coverage_after"]["target"] is None
    general = [c for c, t in result["rounds"][1]["items"]]
    assert general == plan.frequency()[22:72]
    ms = result["milestones"]
    assert 0 < ms["general_80"] < ms["general_90"] < ms["general_95"] \
        < ms["general_99"] <= len(plan.frequency())
    assert "no samples" in result["summary"]["en"]
    with pytest.raises(ValueError):
        plan.make_plan(profile, batch=0)


# -- target characters worth writing ----------------------------------------
def test_plannable_characters():
    assert all(plan.plannable(c) for c in "字，A7￥〇\U00020bb7")
    for c in "︀́‍\U0001f600❤\U000e0100":
        assert not plan.plannable(c), repr(c)
    occ = plan._count(["好️😀é‍！"])
    assert dict(occ) == {"好": 1, "é": 1, "！": 1}


# -- synthesis-aware plans ----------------------------------------------------
FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                         "Font-Simplified Chinese Fonts.ttf")


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A writer with the 400 most frequent characters (the test font
    stands in for their hand)."""
    import PIL.Image
    import PIL.ImageDraw
    import PIL.ImageFont
    profile = HandProfile(str(tmp_path_factory.mktemp("w") / "hand"),
                          create=True)
    font = PIL.ImageFont.truetype(FONT, 200)
    for ch in plan.frequency()[:400]:
        im = PIL.Image.new("L", (256, 256), 0)
        PIL.ImageDraw.Draw(im).text((128, 122), ch, font=font, fill=255,
                                    anchor="mm")
        box = im.getbbox()
        profile.add_glyph(ch, np.asarray(im.crop(box)), box, quality=0.9,
                          save=False)
    profile.save()
    return profile


def test_plan_uses_synthesis_for_big_targets(written):
    text = open(abs_path("texts", "从百草园到三味书屋.txt"),
                encoding="utf-8").read()
    occ = plan._count([text])
    result = plan.make_plan(written, text, batch=20, max_rounds=4,
                            reference=FONT, synth_limit=25)
    syn = result["synthesis"]
    assert syn["available"] and syn["reference"] == FONT
    assert 0 < syn["checked"] <= 25
    tiers = {}
    for r in result["rounds"]:
        for tier, chars in r["by_tier"].items():
            for c in chars:
                tiers.setdefault(c, set()).add(tier)
    # repeated missing characters come first
    assert all(occ[c] >= 2 for c in result["rounds"][0]["chars"])
    # what synthesis builds now is written last, never as a plain target
    for c in syn["synthesizable"]:
        assert occ[c] == 1 and "target" not in tiers.get(c, ())
    for h in syn["helpers"]:
        assert h["char"] not in written.chars()
        assert len(h["unlocks"]) >= (1 if h["char"] in occ else 2)
        assert "target" not in tiers.get(h["unlocks"][0], ())
    assert result["estimate"]["sheets_for_target"] >= 4
    assert result["next_sheet"]["chars"] == "".join(result["next_batch"])
    assert any("Plan again" in t for t in result["tips"]) == bool(
        syn["synthesizable"] or syn["helpers"])
    # the checks are cached for the same profile state
    assert os.path.exists(os.path.join(written.path, ".plan-cache.json"))
    again = plan.make_plan(written.path, text, batch=20, max_rounds=4,
                           reference=FONT, synth_limit=25)
    assert again == result
    # without a reference font the plan still works, by occurrence
    none = plan.make_plan(written, text, batch=20, max_rounds=1,
                          reference=os.path.join(written.path, "no.ttf"))
    assert none["synthesis"]["available"] is False
    assert "reference font" in none["synthesis"]["reason"]
    assert none["rounds"][0]["chars"] == result["rounds"][0]["chars"]
    off = plan.make_plan(written, text, batch=20, max_rounds=1,
                         synthesis=False)
    assert off["synthesis"]["available"] is None


def test_small_targets_skip_synthesis(written):
    result = plan.make_plan(written, "鹦鹉螺壳", batch=20, reference=FONT)
    assert result["synthesis"]["available"] is None
    assert "one sheet" in result["synthesis"]["reason"]
    assert set(result["next_batch"][:4]) == set("鹦鹉螺壳")


def test_compact_plan(tmp_path):
    profile = _profile(tmp_path / "h", "".join(plan.frequency()[:60]),
                       quality=0.3)
    full = plan.make_plan(profile, "".join(plan.frequency()[:400]),
                          batch=20, synthesis=False)
    small = plan.compact(full)
    assert len(small["redo"]) == 40 and small["redo_total"] == 60
    assert small["coverage"]["low_quality_total"] == 60
    assert "items" not in small["rounds"][0] and "items" in \
        full["rounds"][0]  # the full plan is left alone
    assert small["next_batch"] == full["next_batch"]
    assert len(json.dumps(small, ensure_ascii=False)) < \
        0.6 * len(json.dumps(full, ensure_ascii=False))


def test_target_helper_needs_one_more_unlock(tmp_path, monkeypatch):
    """A helper that is itself a target serves the target anyway: it is
    chosen when it unlocks one other target (any other helper needs two)."""
    from handright.hand import synth
    tree = {"甲": ("⿰", ["丙", "丁"]), "乙": ("⿰", ["丙", "戊"])}
    monkeypatch.setattr(synth, "decompose",
                        lambda ch, depth=1: tree.get(ch))
    monkeypatch.setattr(synth, "can_synthesize",
                        lambda *a, **k: False)
    profile = _profile(tmp_path / "h", "戊")
    result = plan.make_plan(profile, "甲乙", batch=1, reference=FONT)
    helpers = result["synthesis"]["helpers"]
    assert [(h["char"], h["unlocks"]) for h in helpers] == [("甲", "乙")]


def test_synthesis_checks_survive_printing_a_sheet(written, monkeypatch):
    """Printing a sheet rewrites profile.json but changes no sample: the
    next plan reuses the cached synthesis checks."""
    from handright.hand import synth
    from handright.hand.sheet import make_sheet
    text = open(abs_path("texts", "从百草园到三味书屋.txt"),
                encoding="utf-8").read()
    plan.make_plan(written, text, batch=20, max_rounds=1, reference=FONT,
                   synth_limit=10)
    calls = []
    real = synth.can_synthesize
    monkeypatch.setattr(synth, "can_synthesize", lambda *a, **k: (
        calls.append(a[1]), real(*a, **k))[1])
    make_sheet(written, "永和九", dpi=100, label_font=FONT)
    again = plan.make_plan(written, text, batch=20, max_rounds=1,
                           reference=FONT, synth_limit=10)
    assert calls == [] and again["synthesis"]["checked"] == 10
    # a new sample does invalidate them
    written.add_glyph("龘", _block(), (100, 100, 140, 140), quality=0.9)
    try:
        plan.make_plan(written, text, batch=20, max_rounds=1,
                       reference=FONT, synth_limit=10)
        assert calls
    finally:
        written.remove("龘")
