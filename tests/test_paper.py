# coding: utf-8
"""Procedural paper (handright.paper): kinds, geometry, layout, realism."""
import functools
import json
import random
import time

import numpy as np
import PIL.Image
import PIL.ImageFilter
import PIL.ImageFont
import pytest

from handright import Template, handwrite, paper
from handright import _fonts
from handright import _layout
from handright._template import _FIELD_MAP
from tests.util import abs_path, get_default_font, visually_equal

MM = 300 / 25.4
GRID_KINDS = ("grid", "tianzige", "mizige", "manuscript-300",
              "manuscript-400", "manuscript-500")
RULED_KINDS = ("lined", "lined-margin", "letter", "cornell")
CJK = ("这几天心里颇不宁静今晚在院子里坐着乘凉忽然想起日日走过的荷塘在这满月"
       "的光里总该另有一番样子吧月亮渐渐地升高了墙外马路上孩子们的欢笑已经听"
       "不见了妻在屋里拍着闰儿迷迷糊糊地哼着眠歌我悄悄地披了大衫带上门出去")


@functools.lru_cache(maxsize=None)
def sheet(kind: str, size: str = "A4", seed=7, **kwargs) -> paper.Paper:
    return paper.make(kind, size, seed=seed, **kwargs)


TEST_FONT = abs_path("fonts/LXGWWenKai-Regular.ttf")


def captured_labels(monkeypatch):
    """Record every label a sheet prints."""
    texts = []
    original = paper._Ctx.text

    def text(self, plate, value, *args, **kwargs):
        if self.can_print(value):
            texts.append(value)
        return original(self, plate, value, *args, **kwargs)

    monkeypatch.setattr(paper._Ctx, "text", text)
    return texts


def captured(image: PIL.Image.Image, sigma: float = 1.0) -> np.ndarray:
    """A crude capture model: blur, then auto-level (p90 luma -> 255)."""
    arr = np.asarray(image.convert("RGB").filter(
        PIL.ImageFilter.GaussianBlur(sigma)), dtype=np.float64)
    white = np.percentile(arr.mean(axis=2), 90)
    return np.clip(arr * 255.0 / white, 0, 255).astype(np.uint8)


def lab_l(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    f = np.where(y > 0.008856, np.cbrt(y), 7.787 * y + 16 / 116)
    return 116 * f - 16


def ink_box(res, p):
    bm = _fonts.glyph(res.font_states[p.font], p.char, res.supersample)
    ss = float(res.supersample)
    sy = p.scale * getattr(p, "stretch", 1.0)
    x0 = p.x + bm.ox / ss * p.scale
    y0 = p.y + bm.oy / ss * sy
    return x0, y0, x0 + bm.width / ss * p.scale, y0 + bm.height / ss * sy


def placements(sh: paper.Paper, text: str = CJK):
    tpl = Template.from_paper(sh, get_default_font(sh.layout["font_size"]))
    res = tpl.resolve()
    pages = list(_layout.layout(text, [res], 12345))
    mark = getattr(_layout, "MARK", 0)
    glyphs = [p for p in pages[0].glyphs
              if not p.flags & mark and p.char.strip()]
    return res, glyphs


# -- catalogue ---------------------------------------------------------------
def test_kinds_and_descriptions_are_plain_data():
    names = paper.kinds()
    assert len(names) == len(set(names)) >= 13
    described = paper.describe_kinds()
    assert [d["kind"] for d in described] == names
    for d in described:
        assert d["name_zh"] and d["name_en"] and d["description"]
        assert d["defaults"]["layout"] in ("flow", "grid")
    full = paper.describe()
    json.dumps(full, ensure_ascii=False)
    assert set(full["parameters"]) >= {
        "kind", "size", "dpi", "seed", "color", "texture", "rule_color",
        "rule_opacity", "line_pitch_mm", "cell_mm", "margin_rule",
        "template_details", "edge", "fold", "mode"}
    assert set(paper.SIZES) == {"A4", "A5", "B5", "16K", "Letter", "Legal"}


@pytest.mark.parametrize("kind", paper.kinds())
@pytest.mark.parametrize("size", ["A4", "A5"])
def test_every_kind_renders(kind, size):
    sh = sheet(kind, size)
    w_mm, h_mm = paper.SIZES[size]
    assert sh.size_px == (round(w_mm * MM), round(h_mm * MM))
    assert sh.image.size == sh.size_px and sh.image.mode == "RGB"
    assert set(sh.layout) <= set(_FIELD_MAP)
    assert sh.layout["layout"] == ("grid" if kind in GRID_KINDS else "flow")
    tpl = Template.from_paper(sh, get_default_font(sh.layout["font_size"]))
    _layout.check_template(tpl.resolve())
    g = sh.geometry
    x0, y0, x1, y1 = g["printable"]
    assert 0 <= x0 < x1 <= sh.size_px[0] and 0 <= y0 < y1 <= sh.size_px[1]
    for y in g["baselines"]:
        assert y0 - 0.01 <= y <= y1 + 0.01
    lay = sh.layout
    # grid rows cannot follow the print's tilt (<= 0.2 deg): a few px
    tol = 0.01 if lay["layout"] == "flow" else 0.0035 * sh.size_px[1]
    assert lay["left_margin"] == pytest.approx(x0, abs=tol)
    assert lay["font_size"] <= lay["line_spacing"]
    desc = sh.describe()
    json.dumps(desc, ensure_ascii=False)
    assert desc["kind"] == kind and desc["geometry"]["cell_count"] == len(
        g["cells"])
    # something is printed on every kind but blank
    arr = np.asarray(sh.image.convert("L"), dtype=np.float64)
    printed = float((arr < np.median(arr) - 12).mean())
    assert (printed > 2e-3) == (kind != "blank")


# -- geometry ------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["lined", "lined-margin", "letter",
                                  "cornell"])
def test_ruled_line_spacing_is_the_rule_pitch(kind):
    sh = sheet(kind)
    g = sh.geometry
    rules = np.array(g["baselines"])
    pitch = np.diff(rules)
    assert np.allclose(pitch, sh.layout["line_spacing"], atol=0.01)
    assert g["line_pitch"] == pytest.approx(sh.layout["line_spacing"],
                                            abs=0.01)
    # line k of the layout sits on baselines[k]
    lay = sh.layout
    assert lay["top_margin"] + lay["line_spacing"] == pytest.approx(
        rules[0], abs=0.01)
    last = sh.size_px[1] - lay["bottom_margin"]
    assert last == pytest.approx(rules[-1], abs=0.01)
    assert lay["align"] == "bottom"
    expected = {"lined": 8.0, "lined-margin": 8.0, "letter": 10.0,
                "cornell": 8.0}[kind]
    assert lay["line_spacing"] == pytest.approx(expected * MM, rel=0.002)


def test_lined_pitch_defaults_and_override():
    assert sheet("lined", "B5").layout["line_spacing"] == pytest.approx(
        8.5 * MM, rel=0.002)
    sh = sheet("lined", line_pitch_mm=7.0)
    assert sh.layout["line_spacing"] == pytest.approx(7.0 * MM, rel=0.002)
    assert sh.options["line_pitch_mm"] == 7.0


@pytest.mark.parametrize("kind,rows", [("manuscript-300", 15),
                                       ("manuscript-400", 20),
                                       ("manuscript-500", 25)])
@pytest.mark.parametrize("size", ["A4", "A5"])
def test_manuscript_cells(kind, rows, size):
    sh = sheet(kind, size)
    g = sh.geometry
    cells = np.array(g["cells"])
    assert cells.shape == (20 * rows, 4)
    assert g["grid"]["cols"] == 20 and g["grid"]["rows"] == rows
    c = g["grid"]["cell_w"]
    assert np.allclose(cells[:, 2] - cells[:, 0], c, atol=0.01)
    assert np.allclose(cells[:, 3] - cells[:, 1], c, atol=0.01)
    # the row gaps take the spare height: 0.3-0.9 cell (500: from 0.22)
    low = 0.22 if rows > 20 else 0.3
    assert low * c - 0.05 <= g["row_gap"] <= 0.9 * c + 0.05
    lay = sh.layout
    assert lay["grid_cell"] == pytest.approx((c, c), abs=0.01)
    assert lay["line_spacing"] == pytest.approx(c + g["row_gap"], abs=0.01)
    # rows: tops step by the row pitch; columns: contiguous
    tops = cells[::20, 1]
    assert np.allclose(np.diff(tops), c + g["row_gap"], atol=0.05)
    assert np.allclose(np.diff(cells[:20, 0]), c, atol=0.05)
    x0, y0, x1, y1 = g["printable"]
    assert cells[:, 0].min() >= x0 - 2 and cells[:, 2].max() <= x1 + 2
    assert cells[:, 1].min() >= y0 - 2 and cells[:, 3].max() <= y1 + 2
    assert sh.size_px[0] - cells[:, 2].max() > 5 * MM  # room for counts
    if size == "A4":
        assert c >= 8 * MM - 0.01


@pytest.mark.parametrize("kind", ["manuscript-300", "manuscript-400",
                                  "manuscript-500"])
@pytest.mark.parametrize("size", ["A4", "16K", "B5"])
def test_manuscript_fills_the_page(kind, size):
    sh = sheet(kind, size)
    g = sh.geometry
    h_mm = sh.size_mm[1]
    x0, y0, x1, y1 = g["printable"]
    # the block fills the sheet; the fields sit near the top edge
    assert (y1 - y0) / sh.size_px[1] >= 0.78
    assert y0 / MM <= 0.12 * h_mm + 1 and (sh.size_px[1] - y1) / MM <= 25
    assert g["fields"][1] / MM <= 21
    assert g["fields"][3] < y0 - 3 * MM
    # footer and counts stay tied to the block
    assert y1 < g["footer_text"][1] < y1 + 12 * MM
    for _, x, y in g["counts"]:
        assert abs(x - x1) < 2 * MM and y0 < y <= y1 + 6 * MM
    if kind == "manuscript-500" and size == "A4":
        assert 18 * MM <= x0 <= 24 * MM  # cells near 8 mm, not shrunk


def test_grid_kinds_cell_sizes():
    assert sheet("tianzige").geometry["grid"]["cell_w"] == pytest.approx(
        14 * MM, abs=0.01)
    assert sheet("grid").geometry["grid"]["cell_w"] == pytest.approx(
        8 * MM, abs=0.01)
    sh = sheet("mizige", cell_mm=12.0)
    assert sh.layout["grid_cell"][0] == pytest.approx(12 * MM, abs=0.01)
    for kind in ("grid", "tianzige", "mizige"):
        g = sheet(kind).geometry
        assert len(g["cells"]) == g["grid"]["cols"] * g["grid"]["rows"]
        assert sheet(kind).layout["line_spacing"] == pytest.approx(
            g["grid"]["cell_h"], abs=0.01)


def test_english_staves():
    sh = sheet("english")
    g = sh.geometry
    staves = np.array(g["staves"])
    a = g["space"]
    assert a == pytest.approx(3.0 * MM, rel=0.01)
    # the red baseline is a second plate: registration within 0.2 mm
    assert np.allclose(np.diff(staves, axis=1), a, atol=0.2 * MM * 1.01)
    assert g["baselines"] == pytest.approx(list(staves[:, 2]), abs=0.01)
    lay = sh.layout
    assert lay["top_margin"] + lay["line_spacing"] == pytest.approx(
        staves[0, 2], abs=0.01)


# -- layout registration -------------------------------------------------------
@pytest.mark.parametrize("kind", ["grid", "tianzige", "manuscript-400"])
def test_grid_glyphs_fall_inside_cells(kind):
    sh = sheet(kind)
    res, glyphs = placements(sh)
    cells = np.array(sh.geometry["cells"])
    assert len(glyphs) > 40
    centres = (cells[:, :2] + cells[:, 2:]) / 2.0
    c = sh.geometry["grid"]["cell_w"]
    for p in glyphs:
        x0, y0, x1, y1 = ink_box(res, p)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        i = int(np.argmin(np.hypot(*(centres - (cx, cy)).T)))
        cell = cells[i]
        assert abs(cx - centres[i, 0]) < 0.2 * c
        assert abs(cy - centres[i, 1]) < 0.2 * c
        pad = 0.08 * c
        assert cell[0] - pad <= x0 and x1 <= cell[2] + pad
        assert cell[1] - pad <= y0 and y1 <= cell[3] + pad


@pytest.mark.parametrize("kind", ["lined", "lined-margin", "letter",
                                  "cornell", "dotted"])
def test_ruled_glyphs_sit_between_rules(kind):
    sh = sheet(kind)
    res, glyphs = placements(sh)
    lines = np.array(sh.geometry["baselines"])
    pitch = sh.layout["line_spacing"]
    assert len(glyphs) > 40
    x0p, _, x1p, _ = sh.geometry["printable"]
    for p in glyphs:
        x0, y0, x1, y1 = ink_box(res, p)
        k = int(np.argmin(np.abs(lines - y1)))
        base = lines[k]
        assert y1 <= base + 0.12 * pitch
        assert y0 >= base - pitch - 0.05 * pitch
        assert x0 >= x0p - 0.5 * pitch and x1 <= x1p + 0.6 * pitch


def test_layout_for_fits_the_font():
    font = get_default_font(40)
    for kind in ("lined", "tianzige", "english"):
        sh = sheet(kind)
        fitted = sh.layout_for(font)
        assert set(fitted) == set(sh.layout)
        if kind == "tianzige":
            assert fitted["font_size"] <= sh.layout["grid_cell"][0]
        else:
            assert fitted["font_size"] <= fitted["line_spacing"]
    sh = sheet("lined")
    size = sh.layout_for(font)["font_size"]
    probe = get_default_font(200)
    ink = (probe.getbbox("国", anchor="ls")[3]
           - probe.getbbox("国", anchor="ls")[1]) / 200
    assert size * ink == pytest.approx(sh.geometry["char_height"], rel=0.06)
    tpl = sh.template(font)
    assert tpl.font_size == size and tpl.background is sh.image
    assert sh.template(font, font_size=50).font_size == 50
    assert sh.layout_for(object()) == sh.layout


@pytest.mark.parametrize("kind", paper.kinds())
@pytest.mark.parametrize("size", ["A4", "A5"])
def test_layout_for_never_exceeds_the_pitch(kind, size):
    """Rounding the fitted size must not overflow the cell or the line
    pitch (tianzige A5: 141.73 px cells once gave font_size 142)."""
    sh = sheet(kind, size)
    font = get_default_font(40)
    fitted = sh.layout_for(font)
    assert fitted["font_size"] <= fitted["line_spacing"]
    if fitted.get("grid_cell"):
        assert fitted["font_size"] <= min(fitted["grid_cell"])
    tpl = sh.template(get_default_font(fitted["font_size"]))
    res = tpl.resolve()
    _layout.check_template(res)
    pages = list(_layout.layout(CJK[:30], [res], 1))
    assert pages and pages[0].glyphs


def test_handwriting_on_paper():
    sh = paper.make("lined", "A5", dpi=150, seed=3, label_font=False)
    tpl = Template.from_paper(sh, get_default_font(sh.layout["font_size"]))
    pages = list(handwrite("我能吞下玻璃而不伤身体。", tpl, seed=1))
    assert len(pages) == 1 and pages[0].size == sh.size_px
    before = np.asarray(sh.image.convert("L"), dtype=np.float64)
    after = np.asarray(pages[0].convert("L"), dtype=np.float64)
    changed = np.argwhere(np.abs(after - before) > 40)
    assert len(changed) > 100
    first, second = sh.geometry["baselines"][:2]
    assert first - sh.layout["line_spacing"] - 2 <= changed[:, 0].min()
    assert changed[:, 0].max() <= first + 0.3 * sh.layout["line_spacing"]
    del second


# -- printed labels ------------------------------------------------------------
def test_default_labels_are_chinese_and_bundled(monkeypatch):
    texts = captured_labels(monkeypatch)
    sh = paper.make("manuscript-400", "A5", dpi=100, seed=1)
    assert sh.options["label_font"] == "bundled"
    assert {"班级", "姓名", "学号", "日期", "第　　页", "20×20=400",
            "100"} <= set(texts)
    texts.clear()
    paper.make("tianzige", "A5", dpi=100, seed=1)
    assert {"班级", "姓名"} <= set(texts)
    texts.clear()
    paper.make("cornell", "A5", dpi=100, seed=1)
    assert {"主题", "日期", "线索", "笔记", "总结"} <= set(texts)


def test_default_labels_never_touch_system_fonts(monkeypatch):
    """The bundled glyphs make a sheet identical on every OS."""
    a = paper.make("manuscript-300", "A5", dpi=100, seed=4)

    def no_fonts(*args, **kwargs):
        raise OSError("no fonts on this machine")

    monkeypatch.setattr(PIL.ImageFont, "truetype", no_fonts)
    b = paper.make("manuscript-300", "A5", dpi=100, seed=4)
    assert visually_equal(a.image, b.image)
    assert b.geometry["fields"] is not None


def test_labels_never_print_missing_glyphs(monkeypatch, tmp_path):
    """A label font without U+00D7 gets "20x20=400", not a .notdef box."""
    from tests.test_fonts import synthetic_font
    font = synthetic_font("班级姓名学号日期第页主题线索笔记总结0123456789x=. ", 20)
    path = tmp_path / "labels.ttf"
    path.write_bytes(font.font_bytes)
    fonts = paper._LabelFonts(str(path))
    assert not fonts.has("×") and fonts.has("x") and fonts.has("班级")
    texts = captured_labels(monkeypatch)
    sh = paper.make("manuscript-400", "A5", dpi=100, seed=1,
                    label_font=str(path))
    assert "20x20=400" in texts and "20×20=400" not in texts
    assert all(fonts.has(t) for t in texts)
    assert sh.options["label_font"] == path.name
    texts.clear()
    none = paper.make("manuscript-400", "A5", dpi=100, seed=1,
                      label_font=False)
    assert texts == [] and none.geometry["fields"] is None


def test_bundled_glyphs_fill_even_odd():
    glyphs = paper._bundled_glyphs()
    assert set("班级姓名学号日期第页主题线索笔记总结0123456789×=.") <= set(
        glyphs)
    cov, left, top = paper._bundled_coverage("日", 10.0, 120.0, 100.0, "ls")
    assert 0 < cov.mean() < 0.3 and cov.max() == 1.0
    # 日: three bars down the middle column, its two counters stay empty
    column = cov[:, cov.shape[1] // 2] > 0.5
    runs = np.count_nonzero(np.diff(column.astype(np.int8)) == 1)
    assert runs == 3
    assert paper._LabelFonts(None).length("第　页", 100) == pytest.approx(
        300, abs=1)


# -- determinism and RNG hygiene -----------------------------------------------
def test_deterministic_for_a_seed():
    a = paper.make("mizige", "A5", seed="essay")
    b = paper.make("mizige", "A5", seed="essay")
    assert visually_equal(a.image, b.image)
    assert a.geometry == b.geometry and a.layout == b.layout
    c = paper.make("mizige", "A5", seed="other")
    assert not visually_equal(a.image, c.image)
    d = paper.make("dotted", "A5", label_font=False)
    assert d.seed is not None
    e = paper.make("dotted", "A5", seed=d.seed, label_font=False)
    assert visually_equal(d.image, e.image)


def test_details_do_not_move_the_ruling():
    a = sheet("lined")
    b = sheet("lined", template_details=False)
    assert a.geometry["rules_y"] == b.geometry["rules_y"]
    assert b.geometry["fields"] is None
    assert a.geometry["fields"] is not None


def test_global_rng_untouched():
    random.seed(5)
    np.random.seed(5)
    state = (random.getstate(), np.random.get_state()[1].copy())
    paper.make("letter", "A5", seed=1, fold="half", edge="torn",
               label_font=False)
    assert random.getstate() == state[0]
    assert np.array_equal(np.random.get_state()[1], state[1])


# -- realism -------------------------------------------------------------------
def test_paper_texture_is_subtle_but_present():
    sh = sheet("blank", seed=4)
    arr = np.asarray(sh.image).astype(np.float64)
    region = arr[1000:2000, 600:1600].reshape(-1, 3)
    std = region.std(axis=0)
    assert np.all(std > 0.6) and np.all(std < 1.6)
    assert np.allclose(region.mean(axis=0), (246, 245, 241), atol=1.5)
    tooth = np.asarray(sh.tooth, dtype=np.float64)
    assert tooth.shape == arr.shape[:2] and 20 < tooth.std() < 70
    flat = paper.make("blank", "A5", seed=4, texture=0, label_font=False)
    assert len(np.unique(np.asarray(flat.image).reshape(-1, 3), axis=0)) == 1


@pytest.mark.parametrize("kind,lo,hi", [("lined", 12, 25),
                                        ("manuscript-400", 25, 40),
                                        ("tianzige", 25, 40)])
def test_rule_contrast_after_capture(kind, lo, hi):
    sh = paper.make(kind, seed=5, texture=0, label_font=False,
                    template_details=False)
    blurred = sh.image.filter(PIL.ImageFilter.GaussianBlur(0.6))
    lum = lab_l(np.asarray(blurred))
    paper_l = np.median(lum)
    assert lo <= paper_l - np.percentile(lum, 0.05) <= hi


@pytest.mark.parametrize("kind", ["lined", "lined-margin"])
def test_notebook_rules_survive_capture(kind):
    """Blue-grey rules stay mid-band after a blur and an auto-level."""
    sh = paper.make(kind, seed=5, texture=0, template_details=False)
    w = sh.size_px[0]
    lum = lab_l(captured(sh.image))[:, w // 2:]
    assert 15 <= np.median(lum) - np.percentile(lum, 0.3) <= 22


def test_recycled_stock_is_mottled():
    for color, lo, hi in (("copy", 0.6, 1.6), ("recycled", 1.6, 3.2),
                          ("newsprint", 1.9, 3.5)):
        sh = paper.make("blank", seed=4, color=color, label_font=False)
        region = np.asarray(sh.image).astype(np.float64)[1000:2000,
                                                         600:1600]
        std = region.reshape(-1, 3).std(axis=0)
        assert np.all(std > lo) and np.all(std < hi), (color, std)


def test_rules_are_soft_not_aliased():
    sh = paper.make("lined", seed=5, texture=0, label_font=False)
    lum = np.asarray(sh.image.convert("L"), dtype=np.float64)
    y = int(round(sh.geometry["rules_y"][5]))
    column = lum[y - 4:y + 5, sh.size_px[0] // 2]
    background = lum[y + 30, sh.size_px[0] // 2]
    partial = (column < background - 2) & (column > column.min() + 2)
    assert partial.sum() >= 1 and column.min() < background - 20


def test_print_registration_is_tiny():
    tilts, offsets = [], []
    for seed in range(12):
        g = paper.make("grid", "A5", dpi=100, seed=seed, label_font=False,
                       texture=0).geometry
        tilts.append(g["tilt_deg"])
        offsets.extend(g["offset_px"])
    assert max(abs(t) for t in tilts) <= 0.2 and len(set(tilts)) > 6
    assert max(abs(o) for o in offsets) <= 100 / 25.4 + 1e-6


# -- wear --------------------------------------------------------------------
def test_wear_is_off_by_default():
    sh = sheet("lined")
    assert sh.mask is None and sh.relief is None
    assert sh.geometry["edge"] == "cut" and sh.geometry["folds"] == []


@pytest.mark.parametrize("edge", ["torn", "perforated", "punched"])
def test_edges_cut_into_the_sheet(edge):
    sh = paper.make("lined-margin", "A5", dpi=150, seed=2, edge=edge,
                    mode="RGBA", label_font=False)
    assert sh.image.mode == "RGBA" and sh.mask is not None
    alpha = np.asarray(sh.image.getchannel("A"))
    # tear-off pads are top-bound; tears and binder holes are on the left
    side = sh.geometry["edge_side"]
    assert side == ("top" if edge == "perforated" else "left")
    assert sh.options["edge_side"] == side
    if side == "top":
        assert alpha[-50:, :].min() == 255 and alpha[:3, :].min() == 0
    else:
        assert alpha[:, -50:].min() == 255
    if edge == "punched":
        holes = sh.geometry["holes"]
        assert len(holes) >= 10
        for x, y, r in holes:
            assert alpha[int(y), int(x)] == 0
            assert alpha[int(y), int(x + r + 3)] == 255
        assert sh.layout["left_margin"] > 12 * 150 / 25.4
    elif edge == "torn":
        assert alpha[:, :3].min() == 0
        # 1-3 deeper bites, never into the writing
        assert sh.geometry["torn_edge"]["max_depth_px"] > 2.5 * 150 / 25.4
        assert alpha[:, int(12 * 150 / 25.4):].min() == 255
    rgb = paper.make("lined-margin", "A5", dpi=150, seed=2, edge=edge,
                     label_font=False).image
    assert rgb.mode == "RGB"


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_edge_side(side):
    sh = paper.make("lined", "A5", dpi=100, seed=3, edge="punched",
                    edge_side=side, mode="RGBA", label_font=False)
    w, h = sh.size_px
    mm = 100 / 25.4
    alpha = np.asarray(sh.image.getchannel("A"))
    for x, y, r in sh.geometry["holes"]:
        assert alpha[int(y), int(x)] == 0
        inset = {"left": x, "right": w - x, "top": y, "bottom": h - y}[side]
        assert inset == pytest.approx(6.5 * mm, abs=1)
    lay = sh.layout
    clear = {"left": lay["left_margin"], "right": lay["right_margin"],
             "top": lay["top_margin"], "bottom": lay["bottom_margin"]}
    assert clear[side] > 12 * mm
    torn = paper.make("blank", "A5", dpi=100, seed=3, edge="torn",
                      edge_side=side, mode="RGBA", label_font=False)
    a = np.asarray(torn.image.getchannel("A"))
    edge = {"left": a[:, :2], "right": a[:, -2:], "top": a[:2, :],
            "bottom": a[-2:, :]}[side]
    assert edge.min() == 0 and torn.geometry["torn_edge"]["side"] == side
    with pytest.raises(ValueError):
        paper.make("blank", edge="torn", edge_side="middle")


def test_rgb_edges_show_the_lid_and_a_cast_shadow():
    """A flatbed sees the lid through holes and notches, with the sheet's
    edge casting a 1-2 px shadow away from the lamp; it survives capture."""
    sh = paper.make("lined-margin", "B5", seed=5, edge="punched",
                    label_font=False)
    lum = np.asarray(sh.image.convert("L"), dtype=np.float64)
    cap = np.asarray(PIL.Image.fromarray(captured(sh.image)).convert("L"),
                     dtype=np.float64)
    lid = np.mean(sh.geometry["backdrop"][:2])
    for x, y, r in sh.geometry["holes"][2:6]:
        x, y, r = int(round(x)), int(round(y)), r
        assert abs(lum[y, x] - lid) < 3
        yy, xx = np.mgrid[-int(r):int(r) + 1, -int(r):int(r) + 1]
        inside = np.hypot(yy, xx) < r - 1
        hole = lum[y + yy, x + xx]
        hole = np.where(inside, hole, 255)
        dy, dx = np.unravel_index(np.argmin(hole), hole.shape)
        assert hole.min() < lid - 12  # the crescent
        assert abs(dy - r) > abs(dx - r)  # cast along the scan axis
        cap_hole = np.where(inside, cap[y + yy, x + xx], 255)
        assert cap_hole.min() < cap[y, x] - 8
    torn = paper.make("lined", seed=4, edge="torn", label_font=False)
    band = int(torn.geometry["torn_edge"]["max_depth_px"]) + 4
    cap = np.asarray(PIL.Image.fromarray(captured(torn.image)).convert("L"),
                     dtype=np.float64)
    paper_l = np.median(cap[:, 400:600])
    # the ragged edge stays visible after blur and auto-level: the lid is
    # a little greyer than the paper and the edge casts a shadow
    rows = cap[:, :band].min(axis=1)
    assert np.median(paper_l - rows) >= 5
    assert np.mean(rows < paper_l - 4) > 0.9
    assert "backdrop" not in paper.make("lined", (105, 148), dpi=100, seed=4,
                                        edge="torn", mode="RGBA",
                                        label_font=False).geometry


@pytest.mark.parametrize("color", ["copy", "recycled", "cream"])
def test_the_lid_follows_the_paper(color):
    """The baked lid is the scan effect's lid (neutral, faintly cool, a
    little darker than the paper), so after auto-levels it never turns into
    a white ribbon brighter than the sheet beside the effect's lid band."""
    sh = paper.make("blank", (105, 148), dpi=150, seed=6, color=color,
                    edge="torn", label_font=False)
    lid = np.array(sh.geometry["backdrop"], dtype=np.float64)
    base = np.array(paper.PAPER_COLORS[color], dtype=np.float64)
    luma = np.array([0.299, 0.587, 0.114])
    assert base @ luma - 14 < lid @ luma < base @ luma
    assert 0 < lid[2] - lid[0] < 6  # neutral, faintly cool
    cap = captured(sh.image).astype(np.float64)
    depth = int(sh.geometry["torn_edge"]["max_depth_px"])
    alpha = np.asarray(sh.mask)
    notch = cap[alpha == 0]
    sheet = cap[:, depth + 20:].reshape(-1, 3)
    assert np.median(notch @ luma) < np.median(sheet @ luma)


@pytest.mark.parametrize("fold,n", [("half", 1), ("tri", 2)])
def test_folds_leave_creases(fold, n):
    sh = paper.make("blank", "A5", seed=9, fold=fold, label_font=False)
    folds = sh.geometry["folds"]
    assert len(folds) == n
    assert sh.relief is not None and sh.relief.shape == (
        sh.size_px[1] // 8, sh.size_px[0] // 8)
    # the crease stays visible after capture (blur + auto-level), though
    # it is pressed harder in some places than others
    lum = np.asarray(PIL.Image.fromarray(captured(sh.image)).convert("L"),
                     dtype=np.float64)
    w = sh.size_px[0]
    for f in folds:
        nominal = sh.size_px[1] * (0.5 if n == 1 else round(
            f["y"] / sh.size_px[1] * 3) / 3)
        # hand-folded: a few mm off centre, slightly skewed
        assert abs(f["y"] - nominal) <= 10 * MM and abs(f["angle_deg"]) <= 1.5
        depth = crease_depths(lum, f, w, 5)
        assert np.median(depth) > 5 and np.mean(depth > 2) > 0.8
    # the panels tilt away from the crease (mm), not a step
    r = sh.relief
    assert 0.2 < np.abs(r).max() < 2.0 * n + 0.5
    assert np.abs(np.diff(r, axis=0)).max() < 0.25


def crease_depths(lum: np.ndarray, fold, w: int, half: int = 1,
                  step: int = 25) -> np.ndarray:
    """Darkness of a crease under the paper beside it, along its length."""
    out = []
    for x in range(100, w - 100, step):
        y = int(round(fold["y"] - (x - w / 2) * np.tan(
            np.radians(fold["angle_deg"]))))
        core = lum[y - 4:y + 5, x - half:x + half + 1].mean(axis=1).min()
        far = np.median(lum[y + 60:y + 140, x - half:x + half + 1])
        out.append(far - core)
    return np.array(out)


def test_creases_vary_along_their_length():
    """Real creases are uneven: pressed harder in places, faded in others,
    not a printed grey rule of constant density (about -8..-15 levels on
    average)."""
    for seed in (3, 4, 5):
        sh = paper.make("blank", "A5", seed=seed, fold="half",
                        label_font=False)
        lum = np.asarray(sh.image.convert("L"), dtype=np.float64)
        d = crease_depths(lum, sh.geometry["folds"][0], sh.size_px[0])
        assert 6 < d.mean() < 18
        assert d.std() / d.mean() > 0.2
        assert d.max() > 1.6 * d.min()


def test_tri_folds_are_z_or_c():
    kinds = set()
    for seed in range(12):
        folds = paper.make("blank", (80, 120), dpi=60, seed=seed,
                           fold="tri", texture=0,
                           label_font=False).geometry["folds"]
        kinds.add(folds[0]["sign"] == folds[1]["sign"])
    assert kinds == {True, False}


# -- options -------------------------------------------------------------------
LABELLED = ("lined", "lined-margin", "letter", "grid", "tianzige", "mizige",
            "manuscript-300", "manuscript-400", "manuscript-500", "english",
            "cornell")


@pytest.mark.parametrize("kind", LABELLED)
def test_labels_keep_clear_of_worn_edges(kind):
    """Binder holes and tears never touch the printed labels (fields,
    counts, footers): their ink stays 1.5 mm from any cut, on every side,
    and the writing area stays out of the cut too."""
    import cv2
    dpi = 50
    mm = dpi / 25.4
    cases = [(size, side) for size in ("A5", (90, 140))
             for side in ("top", "bottom")]
    cases += [((90, 140), side) for side in ("left", "right")]
    seed = 0
    for size, side in cases:
        for edge in ("punched", "torn"):
            seed += 1
            kw = dict(dpi=dpi, seed=seed, edge=edge, edge_side=side,
                      mode="RGBA", texture=0)
            sh = paper.make(kind, size, **kw)
            bare = paper.make(kind, size, template_details=False, **kw)
            a = np.asarray(sh.image, dtype=np.int16)
            b = np.asarray(bare.image, dtype=np.int16)
            ink = np.abs(a[..., :3] - b[..., :3]).max(axis=2) > 6
            assert ink.any(), (kind, size, side, edge)
            whole = (a[..., 3] == 255).astype(np.uint8)
            clear = cv2.distanceTransform(whole, cv2.DIST_L2, 5)
            assert clear[ink].min() >= 1.5 * mm, (kind, size, side, edge)
            lay = sh.layout
            w, h = sh.size_px
            x0, y0 = int(lay["left_margin"]), int(lay["top_margin"])
            x1 = int(np.ceil(w - lay["right_margin"]))
            y1 = int(np.ceil(h - lay["bottom_margin"]))
            assert whole[y0:y1, x0:x1].all(), (kind, size, side, edge)
            margin = {"left": x0, "right": w - x1, "top": y0,
                      "bottom": h - y1}[side]
            assert margin >= 12 * mm - 1, (kind, size, side, edge)


def test_sizes_orientation_and_colours():
    sh = paper.make("blank", (100, 150), dpi=100, seed=1, label_font=False)
    assert sh.size_px == (round(100 / 25.4 * 100), round(150 / 25.4 * 100))
    land = paper.make("blank", "a5", dpi=100, orientation="landscape",
                      seed=1, label_font=False)
    assert land.size_px[0] > land.size_px[1]
    cream = paper.make("blank", "A5", dpi=100, seed=1, color="cream",
                       texture=0, label_font=False)
    assert np.asarray(cream.image)[50, 50].tolist() == [244, 240, 220]
    grey = paper.make("blank", "A5", dpi=100, seed=1, mode="L",
                      label_font=False)
    assert grey.image.mode == "L"
    blue = paper.make("grid", "A5", dpi=100, seed=1, rule_color=(0, 0, 255),
                      rule_opacity=0.5, label_font=False)
    assert blue.options["rule_color"] == [0, 0, 255]


@pytest.mark.parametrize("kwargs", [
    dict(kind="hexagon"), dict(size="A9"), dict(edge="burnt"),
    dict(fold="quad"), dict(mode="CMYK"), dict(dpi=10), dict(texture=-1),
    dict(edge_side="middle"),
    dict(rule_opacity=2), dict(cell_mm=100), dict(orientation="up"),
    dict(color="no-such-colour")])
def test_bad_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        paper.make(**kwargs)


def test_small_pages():
    sh = paper.make("cornell", (70, 70), dpi=72, seed=1, label_font=False)
    assert len(sh.geometry["baselines"]) >= 1
    with pytest.raises(ValueError, match="too small"):
        paper.make("tianzige", (60, 60), dpi=72, cell_mm=40,
                   label_font=False)
    a5 = sheet("tianzige", "A5")
    assert a5.geometry["grid"]["cell_w"] == pytest.approx(12 * MM, abs=0.01)


def test_speed():
    paper.make("manuscript-400", seed=1, label_font=False)
    start = time.perf_counter()
    paper.make("manuscript-400", seed=2, label_font=False)
    assert time.perf_counter() - start < 1.0
