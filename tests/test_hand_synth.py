# coding: utf-8
"""Tests for handright.hand.synth: characters a writer never wrote, built
from the components they did write.

The "writer" is the test font drawn in a different style (slanted forward
and thickened), so a synthesized glyph can be told apart from the same
char drawn by the font, which serves as the layout reference.
"""
import gzip
import os
import shutil
import warnings

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import pytest

from handright import MissingGlyphWarning, Template
from handright._layout import layout
from handright.hand import synth
from handright.hand.profile import HandProfile
from tests.util import abs_path, get_default_font

FONT = abs_path("fonts", "Bo Le Locust Tree Handwriting Pen Chinese "
                         "Font-Simplified Chinese Fonts.ttf")
CELL = 256
SLANT = 0.25  # the writer leans forward ...
GROW = 2  # ... and uses a thicker pen than the font
# what the writer wrote: every component of HELD_OUT in some role
WRITTEN = ("好她妈姓组租宜味林杏本你们问门心想明青清河李杰朵果"
           "日月木女子口未且")
# never written, each buildable from WRITTEN: side by side, stacked,
# repeated (森 = 木 over 林) and surrounded (间 = 门 around 日)
HELD_OUT = "姐妹森晴休沐间"


def user_cell(char: str, slant: float = SLANT, grow: int = GROW
              ) -> np.ndarray:
    """``char`` written in the writer's style in a CELL x CELL cell
    (alpha, 255 = ink); slant 0 and grow 0 give the plain font."""
    font = PIL.ImageFont.truetype(FONT, int(CELL * 0.7))
    im = PIL.Image.new("L", (CELL, CELL), 0)
    PIL.ImageDraw.Draw(im).text((CELL / 2, CELL / 2), char, font=font,
                                fill=255, anchor="mm")
    a = np.asarray(im)
    if slant:
        m = np.float32([[1, -slant, slant * CELL / 2], [0, 1, 0]])
        a = cv2.warpAffine(a, m, (CELL, CELL), flags=cv2.INTER_LINEAR)
    if grow:
        a = cv2.dilate(a, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return a


def make_profile(path, chars: str = WRITTEN) -> HandProfile:
    profile = HandProfile(str(path), create=True)
    for ch in chars:
        assert profile.add_cell(ch, user_cell(ch), is_alpha=True,
                                save=False) is not None
    profile.save()
    return profile


@pytest.fixture(scope="module")
def profile(tmp_path_factory) -> HandProfile:
    return make_profile(tmp_path_factory.mktemp("synth") / "hand")


def shape_mask(alpha: np.ndarray, side: int = 64) -> np.ndarray:
    """Ink cropped to its box and resized (aligns position and size)."""
    ys, xs = np.nonzero(alpha > 127)
    crop = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.dilate((small > 100).astype(np.uint8),
                      np.ones((3, 3), np.uint8)) > 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def head(source: str) -> str:
    """The written char a source was cut from ("想#1/top/left" -> 想)."""
    return source.split("/")[0].split("#")[0]


# -- decomposition data -------------------------------------------------------
def test_decompose():
    assert synth.decompose("好") == ("a", ("女", "子"))
    assert synth.decompose("想", depth=1) == ("d", ("相", "心"))
    assert synth.decompose("想") == ("d", (("a", ("木", "目")), "心"))
    # repeats are spelled out, unnamed arrangements stay nested
    assert synth.decompose("森") == ("d", ("木", ("a", ("木", "木"))))
    assert synth.decompose("森", depth=1) == ("d", ("木", ("a", ("木",
                                                                 "木"))))
    assert synth.decompose("间") == ("st", ("门", "日"))
    assert synth.decompose("这")[0] == "sbl"
    # not assembled from parts that can be cut apart
    for char in "口一乙":
        assert synth.decompose(char) is None


def test_decomposition_data():
    path = synth._DATA_FILE
    assert os.path.getsize(path) < 400 * 1024
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert len(lines) > 20000
    table = synth._decomp_table()
    assert len(table) == len(lines)
    common = [c for c in synth._frequency()[:3500]]
    assert sum(c in table for c in common) / len(common) > 0.99
    # Apache-2.0 data: its license and what was changed ship next to it
    notice = os.path.join(os.path.dirname(path), "cjk-decomp.LICENSE.txt")
    with open(notice, encoding="utf-8") as f:
        text = f.read()
    assert "amake/cjk-decomp" in text and "Gavin Grover" in text
    assert "Apache License" in text and "Version 2.0" in text


def test_data_corrections():
    # entries that would assemble a wrong char are fixed or made leaves:
    # 田 is not ⺆ over 土, 其's top is not 甘, 周 is ⺆ around 吉, 网's
    # two 乂 are not stacked
    for char in "田其疒止网":
        assert synth.decompose(char) is None
    assert synth.decompose("周", depth=1) == ("st", ("⺆", "吉"))
    assert synth.decompose("苗") == ("d", ("卄", "田"))


def test_trees_survive_broken_data(monkeypatch):
    # a cycle and a chain far deeper than the real data (10 levels)
    table = {"X": ("a", ("Y", "Z")), "Y": ("d", ("X", "Z")),
             "D0": ("d", ("D1", "Z"))}
    for i in range(1, 200):
        table["D%d" % i] = ("d", ("D%d" % (i + 1), "Z"))
    monkeypatch.setattr(synth, "_table", table)

    def depth(node):
        return 1 + max(map(depth, node.children)) if node.children else 0

    found = {}
    for order in ("XY", "YX"):
        monkeypatch.setattr(synth, "_trees", {})
        found[order] = {label: synth._tree(label) for label in order}
    # cut where the data loops back, the same whatever is built first
    assert found["XY"] == found["YX"]
    assert synth._tree("X") == synth.Node(
        "X", "a", (synth.Node("Y", "d", (synth.Node("X"), synth.Node("Z"))),
                   synth.Node("Z")))
    assert depth(synth._tree("D0")) == synth._TREE_DEPTH


def test_stroke_counts():
    # the prior for how much of a compound each part takes up
    for char, count in (("口", 3), ("十", 2), ("好", 6), ("国", 8),
                        ("营", 11), ("龘", 48)):
        assert synth._strokes(char) == count
    assert synth._node_strokes(synth._tree("森").children[1]) == \
        2 * synth._strokes("木")


def test_ideographs():
    assert synth.is_ideograph("好") and synth.is_ideograph("㐀")
    for char in ("a", "，", "1", "好好", ""):
        assert not synth.is_ideograph(char)


# -- synthesis ----------------------------------------------------------------
@pytest.mark.parametrize("char", HELD_OUT)
def test_synthesize_held_out(profile, char):
    assert char not in profile
    assert synth.can_synthesize(profile, char, reference=FONT)
    glyphs = synth.synthesize(profile, char, reference=FONT, variants=3)
    assert 1 <= len(glyphs) <= 3
    em = profile.em
    written = profile.chars()
    for g in glyphs:
        assert g.alpha.dtype == np.uint8 and g.alpha.ndim == 2
        x0, y0, x1, y1 = g.box
        assert 0 <= x0 < x1 <= em and 0 <= y0 < y1 <= em
        assert g.alpha.shape == (y1 - y0, x1 - x0)
        assert g.alpha.max() > 200
        assert synth.MIN_SCORE <= g.score <= 1.0
        assert len(g.sources) >= 2
        assert all(head(s) in written and head(s) != char
                   for s in g.sources)
    # variants differ, the first is the best
    assert len({g.alpha.tobytes() for g in glyphs}) == len(glyphs)
    assert glyphs[0].score == max(g.score for g in glyphs)


def test_sources_keep_their_roles(profile):
    # 姐 = 女 left of 且: 女 is cut from the left of a written char
    sources = synth.synthesize(profile, "姐", reference=FONT)[0].sources
    assert sources[0].endswith("/left") and head(sources[0]) in "好她妈姓"
    assert head(sources[1]) in "组租且宜"
    # 森: three 木 from three different samples, as nobody writes the same
    # component twice exactly alike
    sources = synth.synthesize(profile, "森", reference=FONT)[0].sources
    assert len(sources) == len(set(sources)) == 3
    assert sources[0].endswith("/top")


def test_synthesis_is_deterministic(profile):
    cache = os.path.join(profile.path, synth._CACHE_DIR)
    for char in "姐森间":
        a = synth.synthesize(profile, char, reference=FONT, seed=5)
        shutil.rmtree(cache)
        again = HandProfile(profile.path)  # no caches in memory either
        b = synth.synthesize(again, char, reference=FONT, seed=5)
        assert [(g.box, g.sources, g.score) for g in a] == \
            [(g.box, g.sources, g.score) for g in b]
        assert all(np.array_equal(x.alpha, y.alpha) for x, y in zip(a, b))
    a = synth.synthesize(profile, "休", reference=FONT, seed=1)
    b = synth.synthesize(profile, "休", reference=FONT, seed=2)
    assert np.array_equal(a[0].alpha, b[0].alpha)  # the best is fixed
    assert any(not np.array_equal(x.alpha, y.alpha)
               for x, y in zip(a[1:], b[1:]))


def test_disk_cache(tmp_path):
    profile = make_profile(tmp_path / "hand", "好她组租")
    built = synth.synthesize(profile, "姐", reference=FONT)
    root = os.path.join(profile.path, synth._CACHE_DIR)
    files = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs]
    assert len(files) == 1 and files[0].endswith(".npz")

    def same(a, b):
        return len(a) == len(b) and all(
            x.box == y.box and x.sources == y.sources
            and x.score == y.score and np.array_equal(x.alpha, y.alpha)
            for x, y in zip(a, b))

    # another process (a fresh profile object) reads it back ...
    assert same(synth.synthesize(HandProfile(profile.path), "姐",
                                 reference=FONT), built)
    # ... a broken file is rebuilt ...
    with open(files[0], "wb") as f:
        f.write(b"not an npz")
    assert same(synth.synthesize(HandProfile(profile.path), "姐",
                                 reference=FONT), built)
    # ... and a profile edit starts over
    old = os.listdir(root)
    profile.add_cell("且", user_cell("且"), is_alpha=True)
    assert synth.synthesize(profile, "姐", reference=FONT)
    assert not set(os.listdir(root)) & set(old)


def test_synthesized_glyphs_are_in_the_writers_style(profile):
    """Aligned to their ink boxes, synthesized glyphs overlap the writer's
    own (slanted, thick) form of the char more than the font's form."""
    wins, margins = 0, []
    for char in HELD_OUT:
        g = synth.synthesize(profile, char, reference=FONT, variants=1)[0]
        mine = shape_mask(g.alpha)
        own = iou(mine, shape_mask(user_cell(char)))
        font = iou(mine, shape_mask(user_cell(char, slant=0, grow=0)))
        wins += own > font
        margins.append(own - font)
        assert own > 0.4, char
    assert wins == len(HELD_OUT)
    assert np.mean(margins) > 0.1


def test_written_chars_are_rebuilt_without_their_own_samples(profile):
    glyphs = synth.synthesize(profile, "好", reference=FONT)
    assert glyphs  # 女 from 她 妈 姓, 子 standalone
    assert all(head(s) != "好" for g in glyphs for s in g.sources)


def test_what_cannot_be_built(profile, tmp_path):
    for char in ("a", "，", "1", "龘", "乙"):
        assert synth.synthesize(profile, char, reference=FONT) == []
        assert not synth.can_synthesize(profile, char, reference=FONT)
    assert synth.synthesize(profile, "姐", reference=FONT, variants=0) == []
    # no usable reference font: nothing is built, nothing raises
    missing = str(tmp_path / "no-such-font.ttf")
    assert synth.synthesize(profile, "姐", reference=missing) == []
    assert not synth.can_synthesize(profile, "姐", reference=missing)
    # an empty profile has no parts to cut
    empty = HandProfile(str(tmp_path / "empty"), create=True)
    assert synth.synthesize(empty, "姐", reference=FONT) == []


def test_unusual_chars_are_left_to_the_fonts(profile):
    odd = ("\U00020000", "\U0002A6D6", "\U00030000", "豈", "⺮",
           "ア", "가", "Ω", "\x00", "\ud800", "", "好好", "　")
    for char in odd:
        assert synth.synthesize(profile, char, reference=FONT) == []
        assert not synth.can_synthesize(profile, char, reference=FONT)
    totals = synth.report(profile, "".join(odd[:9]) + "好",
                          reference=FONT)["totals"]
    assert totals["written"] == 1 and totals["fallback"] == 9


def test_small_profiles_keep_the_writers_size(tmp_path):
    # too few chars to measure how the writer sizes chars against the
    # reference: the glyph still takes the size of what they wrote
    profile = make_profile(tmp_path / "hand", "女子")
    heights = [s.box[3] - s.box[1] for c in "女子" for s in profile.samples(c)]
    glyphs = synth.synthesize(profile, "好", reference=FONT)
    assert glyphs
    for g in glyphs:
        height = g.box[3] - g.box[1]
        assert 0.85 < height / np.mean(heights) < 1.15
        assert g.box[1] > 0 and g.box[3] < profile.em


def test_standalone_chars_flatten_into_place(profile):
    # 日 is only written alone (tall), 昌 needs it flat on top of 曰
    glyphs = synth.synthesize(profile, "昌", reference=FONT)
    assert glyphs and "日/whole" in glyphs[0].sources
    src = synth._Source(synth._Occurrence("日", (), ("whole",), ("", 0)),
                        None, 0, 1.0)
    part = src._replace(occ=src.occ._replace(path=(0,), roles=("top",)))
    assert synth._limit(src) > synth._limit(part)


def test_reference_cuts_keep_whole_parts():
    # 宗 = 宀 over 示: the cut falls in the narrow gap above 示's short top
    # stroke, so both parts look like the font's own 宀 and 示 (a coarse
    # search gave that stroke to 宀)
    ref = synth._reference(FONT, 256, 0.88)
    node = synth._tree("宗")
    split = synth._split(ref.glyph("宗"), node, ref)
    assert split is not None
    for child, part in zip(node.children, split.parts):
        alone = synth._signature(ref.glyph(child.label).alpha)
        assert float(synth._signature(part.alpha) @ alone) > 0.7, \
            child.label
    # 切 = 七 beside 刀: the thinnest ink near the best cut lies inside 七's
    # hook, so the cut stays where the shapes put it and no stroke is cut
    node = synth._tree("切")
    split = synth._split(ref.glyph("切"), node, ref)
    assert split is not None and split.quality > 0.95
    for child, part in zip(node.children, split.parts):
        alone = synth._signature(ref.glyph(child.label).alpha)
        assert float(synth._signature(part.alpha) @ alone) > 0.5, \
            child.label


def test_repeated_parts_take_other_cuts():
    # 多 = 夕 over 夕: the bottom 夕 has one usable cut, the top one that
    # cut and a much weaker one; the top still takes the other cut
    from handright.hand.profile import Sample

    def source(path: tuple, role: str, score: float) -> synth._Source:
        occ = synth._Occurrence("多", path, (role,), ("d", 2))
        return synth._Source(occ, Sample("多", "g/1.png", (0, 0, 9, 9), "",
                                         1.0, ""), 0, score)

    bottom, top = source((1,), "bottom", 0.9), source((0,), "top", 0.3)
    xi = synth.Node("夕")
    usable = [(0, 1.0, 1.0, 1.0), (1, 1.0, 1.0, 1.0)]

    def viable(top_sources):
        parts = (synth._Plan(xi, "top", 0.9, top_sources, (), ()),
                 synth._Plan(xi, "bottom", 0.9, (bottom,), (), ()))
        plan = synth._Plan(synth.Node("多", "d", (xi, xi)), "whole", 0.9,
                           (), parts, ())
        return synth._Viable(plan, {}, {(0,): usable[:len(top_sources)],
                                        (1,): usable[:1]}, 0.9)

    chosen, copies, ratio = synth._choose(viable((bottom, top)), {})
    assert chosen[(0,)] is top and chosen[(1,)] is bottom and not copies
    assert sorted(ratio) == pytest.approx([0.3 / 0.9, 1.0])
    # only one cut at all: it is used twice and marked to be bent
    chosen, copies, ratio = synth._choose(viable((bottom,)), {})
    assert chosen[(0,)] is chosen[(1,)] is bottom and len(copies) == 1
    assert min(ratio) == synth._COPY


def test_repeated_parts_are_not_copies(tmp_path, monkeypatch):
    # with one 木 written, both halves of 林 come from it, bent apart so
    # they are not pixel copies of each other
    profile = make_profile(tmp_path / "one", "木")
    glyph = synth.synthesize(profile, "林", reference=FONT, variants=1)[0]
    assert glyph.sources == ("木/whole", "木/whole")
    monkeypatch.setattr(synth, "_vary", lambda alpha, rng: alpha)
    state = synth._state(HandProfile(profile.path), FONT)
    plain = synth._render(state, "林", state.viable("林"), {}, None)
    assert plain.alpha.shape != glyph.alpha.shape or \
        not np.array_equal(plain.alpha, glyph.alpha)
    # a bent copy is worth a bit less
    assert glyph.score == pytest.approx(
        state.viable("林").score * synth._COPY, abs=1e-4)
    monkeypatch.undo()
    # the bend keeps the part's size, place and ink
    alpha = user_cell("木")
    bent = synth._vary(alpha, np.random.default_rng(1))
    pad = (bent.shape[0] - alpha.shape[0]) // 2
    assert pad > 0 and not np.array_equal(
        bent[pad:-pad, pad:-pad], alpha)
    assert abs(float(bent.sum()) / float(alpha.sum()) - 1.0) < 0.05
    ys, xs = np.nonzero(alpha > 127)
    bys, bxs = np.nonzero(bent > 127)
    assert abs(bys.mean() - pad - ys.mean()) < 2.0
    assert abs(bxs.mean() - pad - xs.mean()) < 2.0


def test_closed_frames_keep_their_inner_strokes():
    # 国: a dot inside the frame that touches nothing is part of 玉,
    # while around 广 (open frame) a loose dot can be the outer's
    alpha = np.zeros((60, 60), np.uint8)
    alpha[:4, :] = alpha[-4:, :] = alpha[:, :4] = alpha[:, -4:] = 255
    alpha[20:24, 15:45] = 255  # an inner stroke
    alpha[40:44, 40:44] = 255  # its dot
    labels, n, boxes = synth._components(alpha)
    loose = synth._loose("s", labels, n, boxes, 60, 60)
    frame = labels[0, 0]
    assert not loose[frame] and loose[labels[22, 30]] and loose[labels[42, 42]]
    assert not synth._loose("st", labels, n, boxes, 60, 60).any()


def test_pen_width_follows_the_writer(tmp_path):
    # this writer uses a thinner pen in complex chars: so do built glyphs
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    for char in WRITTEN:
        grow = 3 if synth._strokes(char) <= 6 else 0
        profile.add_cell(char, user_cell(char, grow=grow), is_alpha=True,
                         save=False)
    profile.save()
    state = synth._state(profile, FONT)
    assert state.pen(15) < state.pen(8) < state.pen(3)
    # an even pen stays even
    state = synth._state(make_profile(tmp_path / "even"), FONT)
    assert abs(state.pen(15) - state.pen(3)) < 0.1 * state.frame.stroke


def test_caches_are_bounded():
    lru = synth._LRU(2)
    lru["a"], lru["b"] = 1, 2
    assert lru.get("a") == 1  # now the most recent
    lru["c"] = 3
    assert lru.get("b") is None and lru.get("a") == 1 and len(lru) == 2
    assert lru.get("x", synth._MISSING) is synth._MISSING


def test_reference_face_index(profile, tmp_path):
    # "path#index" picks a face of a collection; index 0 is the default
    a = synth.synthesize(profile, "姐", reference=FONT)
    b = synth.synthesize(profile, "姐", reference=FONT + "#0")
    assert np.array_equal(a[0].alpha, b[0].alpha)


def test_templates_keep_the_reference_face(profile):
    # the hand's synthesis follows the template's font, face included (a
    # Songti.ttc face 6 must not turn into face 0)
    font = PIL.ImageFont.truetype(FONT, 40)
    state = Template(font=font, hand=profile.path).font_states[0]
    assert state.reference == FONT
    font.index = 6  # as if loaded as face 6 of a collection
    state = Template(font=font, hand=profile.path).font_states[0]
    assert state.reference == FONT + "#6"
    assert synth._split_index(state.reference) == (FONT, 6)


def test_profile_caches_and_glyph_sources(tmp_path):
    profile = make_profile(tmp_path / "hand", "好她组租")
    assert profile.glyph_sources("姐") == ()
    glyphs = profile.synthesized("姐", FONT)
    assert glyphs and profile.synthesized("姐", FONT) is glyphs
    sources = profile.glyph_sources("姐", synthesize=True, reference=FONT)
    assert [box for _, box in sources] == [g.box for g in glyphs]
    # a new sample changes the profile and drops the cached glyphs
    stamp = profile.stamp
    profile.add_cell("且", user_cell("且"), is_alpha=True)
    assert profile.stamp != stamp
    again = profile.synthesized("姐", FONT)
    assert again is not glyphs and again


# -- review and planning ------------------------------------------------------
def test_report(profile):
    result = synth.report(profile, "好姐 森龘姐", reference=FONT)
    chars = result["chars"]
    assert list(chars) == ["好", "姐", "森", "龘"]
    assert chars["好"]["status"] == "written"
    assert chars["姐"]["status"] == "synthesized"
    assert chars["姐"]["sources"] and chars["姐"]["score"] >= synth.MIN_SCORE
    fallback = chars["龘"]
    assert fallback["status"] == "fallback" and fallback["sources"] == []
    for item in fallback["missing_components"]:
        assert set(item) == {"component", "role", "write"}
        assert all(c not in profile for c in item["write"])
    totals = result["totals"]
    assert totals["chars"] == 4 and totals["written"] == 1
    assert totals["synthesized"] == 2 and totals["fallback"] == 1
    assert totals["coverage"] == 0.75


def test_report_names_what_to_write(tmp_path):
    profile = make_profile(tmp_path / "hand", "好她")  # no 且 anywhere
    entry = synth.report(profile, "姐", reference=FONT)["chars"]["姐"]
    assert entry["status"] == "fallback"
    needs = {m["component"]: m for m in entry["missing_components"]}
    assert "且" in needs and needs["且"]["role"] == "right"
    assert needs["且"]["write"]  # e.g. 组 租 or 且 itself
    assert "且" in needs["且"]["write"]  # written alone it stands in too
    chars = synth.report(profile, "师思", reference=FONT)["chars"]
    # 师's left part has no name of its own: write 师 (or a char that has
    # the part), never an id like "#37207"
    needs = {m["component"]: m for m in chars["师"]["missing_components"]}
    assert not any(c.startswith("#") for c in needs)
    assert needs["师"]["role"] == "whole" and needs["师"]["write"][0] == "师"
    # a part that is never cut apart (田) is best written alone: it then
    # serves 思 男 胃 苗 in any role
    needs = {m["component"]: m for m in chars["思"]["missing_components"]}
    assert needs["田"]["write"][0] == "田"
    # a rare component (旗's 𠂉, outside the basic block) is not something
    # to write alone; with no unwritten common char that has it, write 旗
    got = synth._describe_missing([("𠂉", "top")], frozenset(), "旗")
    assert got[0]["component"] == "𠂉" and "𠂉" not in got[0]["write"]
    have = frozenset(synth._example_index().get(("𠂉", "top"), ()))
    got = synth._describe_missing([("𠂉", "top")], have, "旗")
    assert got[0]["write"] == ["旗"]


def test_plan_components(tmp_path):
    profile = make_profile(tmp_path / "hand", "好她")
    chosen = synth.plan_components(profile, "姐姐姐妹", batch=3,
                                   reference=FONT)
    assert 1 <= len(chosen) <= 3
    assert all(c not in profile for c in chosen)
    # the first pick supplies 且 (the most needed component) in a role
    # that 姐 can use
    provides = {label for label, _ in synth._provides(chosen[0])}
    assert "且" in provides
    assert synth.plan_components(profile, "好她", reference=FONT) == []


def test_review_sheet(profile):
    sheet = synth.review_sheet(profile, "姐森 乙", reference=FONT, cell=64)
    assert sheet.mode == "RGB"
    label = max(64 // 5, 12)
    assert sheet.height == 3 * (64 + label)
    a = np.asarray(sheet.convert("L"))
    assert a[:64, :64].min() < 100  # the synthesized 姐
    assert a[64 + label:2 * 64 + label, :64].min() < 100  # 森
    # 乙 cannot be built: its first cell stays blank, its reference shows
    assert a[2 * (64 + label):2 * (64 + label) + 64, :64].min() > 200
    assert a[2 * (64 + label):, -64:].min() < 200


# -- rendering with a hand ----------------------------------------------------
def test_template_uses_synthesized_chars(profile):
    text = WRITTEN[:6] + HELD_OUT + "乙"  # 乙: no parts, the font has it
    quiet = {name: 0.0 for name, info in Template.parameters().items()
             if info["default"] == "style" and name != "tightness"}

    def placements(synthesize: bool):
        tpl = Template(background=PIL.Image.new("L", (900, 300), 255),
                       font=get_default_font(40), font_size=40,
                       left_margin=20, right_margin=20, top_margin=20,
                       bottom_margin=20, hand=profile.path,
                       hand_synthesize=synthesize, **quiet)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pages = list(layout(text, [tpl.resolve()], 7))
        assert not [w for w in caught
                    if issubclass(w.category, MissingGlyphWarning)]
        return {g.char: g.font for p in pages for g in p.glyphs}

    fonts = placements(True)
    assert set(fonts) == set(text)
    for char in WRITTEN[:6] + HELD_OUT:
        assert fonts[char] == 0, char  # the hand
    assert fonts["乙"] == 1  # the font fills in
    fonts = placements(False)
    assert all(fonts[c] == 0 for c in WRITTEN[:6])
    assert all(fonts[c] == 1 for c in HELD_OUT)


def test_report_names_digits_but_marks_unnamed_ids():
    from handright.hand import synth
    out = synth._describe_missing([("1", "whole"), ("37207", "left")])
    names = [d["component"] for d in out]
    assert names == ["1", "#37207"]
