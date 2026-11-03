# coding: utf-8
import gc
import io
import os
import pickle
import warnings

import numpy as np
import PIL.ImageFont
import pytest

from handright import _fonts
from tests.util import *

FONT_PATH = abs_path(
    "fonts",
    "Bo Le Locust Tree Handwriting Pen Chinese Font-Simplified Chinese "
    "Fonts.ttf")


LATIN = "".join(map(chr, range(0x21, 0x7F))) + "©é"


def bytes_font(size: int) -> PIL.ImageFont.FreeTypeFont:
    """The test font, loaded from memory instead of a path."""
    with open(FONT_PATH, "rb") as f:
        return PIL.ImageFont.truetype(io.BytesIO(f.read()), size)


def synthetic_font(chars: str, size: int) -> PIL.ImageFont.FreeTypeFont:
    """A tiny in-memory TrueType font with a box glyph for every char in
    ``chars`` (fontTools comes with augraphy's matplotlib)."""
    fontBuilder = pytest.importorskip("fontTools.fontBuilder")
    ttGlyphPen = pytest.importorskip("fontTools.pens.ttGlyphPen")
    names = {ch: "u{:04X}".format(ord(ch)) for ch in chars}
    order = [".notdef"] + list(names.values())
    glyphs = {".notdef": ttGlyphPen.TTGlyphPen(None).glyph()}
    for name in names.values():
        pen = ttGlyphPen.TTGlyphPen(None)
        pen.moveTo((150, 0))
        pen.lineTo((150, 700))
        pen.lineTo((850, 700))
        pen.lineTo((850, 0))
        pen.closePath()
        glyphs[name] = pen.glyph()
    fb = fontBuilder.FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap({ord(ch): name for ch, name in names.items()})
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({name: (1000, 150) for name in order})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "HandrightTest", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=880, sTypoDescender=-120, usWinAscent=880,
                usWinDescent=120)
    fb.setupPost()
    buffer = io.BytesIO()
    fb.save(buffer)
    return PIL.ImageFont.truetype(io.BytesIO(buffer.getvalue()), size)


def latin_font(size: int) -> PIL.ImageFont.FreeTypeFont:
    """A font without CJK glyphs that works on every supported Pillow
    (``ImageFont.load_default(size)`` needs Pillow 10.1)."""
    return synthetic_font(LATIN, size)


def test_font_state_from_path():
    state = _fonts.font_state(get_default_font(20))
    assert isinstance(state.source, str)
    assert os.path.samefile(state.source, FONT_PATH)
    assert state.size == 20
    assert state.index == 0
    assert state.key == _fonts.font_state(get_default_font(20)).key
    assert state.key != _fonts.font_state(get_default_font(21)).key


def test_font_state_from_bytes():
    state = _fonts.font_state(bytes_font(20))
    assert isinstance(state.source, bytes)
    assert state.size == 20
    # the key identifies the data, not the object holding it
    assert state.key == _fonts.font_state(bytes_font(20)).key
    assert state.key != _fonts.font_state(get_default_font(20)).key
    assert state.key != _fonts.font_state(latin_font(20)).key


def test_font_state_rejects_other_objects():
    with pytest.raises(TypeError):
        _fonts.font_state("not a font")


@pytest.mark.parametrize("make", [get_default_font, bytes_font, latin_font])
def test_font_state_pickles_and_reopens(make):
    state = _fonts.font_state(make(20))
    clone = pickle.loads(pickle.dumps(state))
    assert clone.key == state.key
    font = _fonts.open_font(clone)
    assert isinstance(font, PIL.ImageFont.FreeTypeFont)
    assert font.size == 20
    assert _fonts.open_font(clone, 33).size == 33
    assert font.getbbox("A") == make(20).getbbox("A")


def test_open_font_is_cached():
    state = _fonts.font_state(get_default_font(19))
    assert _fonts.open_font(state) is _fonts.open_font(state)


def test_has_glyph():
    cjk = _fonts.font_state(get_default_font(16))
    latin = _fonts.font_state(latin_font(16))
    assert _fonts.has_glyph(cjk, "国")
    assert _fonts.has_glyph(cjk, "A")
    assert _fonts.has_glyph(cjk, "，")
    assert not _fonts.has_glyph(cjk, "ก")
    assert not _fonts.has_glyph(cjk, "\U0001F600")
    assert _fonts.has_glyph(latin, "A")
    assert _fonts.has_glyph(latin, "©")
    assert not _fonts.has_glyph(latin, "国")
    # blanks never need a glyph
    assert _fonts.has_glyph(latin, " ")
    assert _fonts.has_glyph(latin, "\u3000")


def test_has_glyph_without_cmap(monkeypatch):
    monkeypatch.setattr(_fonts, "_cmap", lambda state: None)
    monkeypatch.setattr(_fonts, "_cmaps", {})
    monkeypatch.setattr(_fonts, "_coverage", {})
    monkeypatch.setattr(_fonts, "_notdef", {})
    cjk = _fonts.font_state(get_default_font(16))
    latin = _fonts.font_state(latin_font(16))
    assert _fonts.has_glyph(cjk, "国")
    assert _fonts.has_glyph(latin, "A")
    assert not _fonts.has_glyph(latin, "国")


def test_reading_the_cmap_closes_the_font_file():
    """No open file is left behind (a ResourceWarning; on Windows a temp
    font could not be deleted)."""
    pytest.importorskip("fontTools.ttLib")
    state = _fonts.font_state(get_default_font(17))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        assert "国" in {chr(c) for c in _fonts._cmap(state)}
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


def test_glyph_cache_returns_components():
    state = _fonts.font_state(get_default_font(24))
    g = _fonts.glyph(state, "国", 2)
    assert _fonts.glyph(state, "国", 2) is g
    assert not g.empty
    assert g.width > 0 and g.height > 0
    assert g.advance > 0
    assert g.ink > 0
    assert len(g.components) >= 1
    for comp in g.components:
        assert comp.mask.dtype == np.uint8
        assert comp.mask.any()
        assert comp.area > 0
        h, w = comp.mask.shape
        # components lie inside the glyph's ink box
        assert g.ox - 1e-6 <= comp.x0 and comp.x0 + w <= g.ox + g.width + 1e-6
        assert g.oy - 1e-6 <= comp.y0 and comp.y0 + h <= g.oy + g.height + 1e-6
        assert comp.x0 <= comp.cx <= comp.x0 + w
        assert comp.y0 <= comp.cy <= comp.y0 + h
    mass = sum(float(c.mask.sum()) for c in g.components) / 255.0
    assert 0.9 * g.ink <= mass <= g.ink + 1e-3


def test_glyph_is_anchored_on_the_baseline():
    state = _fonts.font_state(get_default_font(32))
    g = _fonts.glyph(state, "国", 1)
    # an ideograph sits mostly above the baseline, starting near the pen
    assert g.oy < 0
    assert g.oy + g.height > -0.2 * 32
    assert -0.2 * 32 < g.ox < 0.5 * 32


def test_glyph_scales_with_supersample():
    state = _fonts.font_state(get_default_font(24))
    g1 = _fonts.glyph(state, "国", 1)
    g2 = _fonts.glyph(state, "国", 2)
    assert abs(g2.width - 2 * g1.width) <= 3
    assert abs(g2.height - 2 * g1.height) <= 3
    assert g2.advance == pytest.approx(2 * g1.advance, abs=1)


def test_blank_glyph_is_empty():
    state = _fonts.font_state(get_default_font(24))
    g = _fonts.glyph(state, " ", 2)
    assert g.empty
    assert g.components == ()
    assert g.advance > 0


def test_multi_component_glyph():
    state = _fonts.font_state(get_default_font(32))
    assert len(_fonts.glyph(state, "国", 2).components) >= 2
    assert len(_fonts.glyph(state, "二", 2).components) >= 2


@pytest.mark.parametrize("make", [get_default_font, bytes_font])
def test_rasterize_stroke_radius_changes_ink(make):
    font = make(64)
    thin = _fonts.rasterize(font, "国", -1)
    normal = _fonts.rasterize(font, "国", 0)
    bold = _fonts.rasterize(font, "国", 1)
    assert thin.ink < normal.ink < bold.ink
    assert bold.width >= normal.width >= thin.width
    assert bold.height >= normal.height >= thin.height
    # strokes do not wander off: the ink boxes stay concentric
    for g in (thin, bold):
        assert abs((g.ox + g.width / 2) - (normal.ox + normal.width / 2)) <= 2
        assert abs((g.oy + g.height / 2)
                   - (normal.oy + normal.height / 2)) <= 2


def test_glyph_cache_respects_stroke_radius():
    state = _fonts.font_state(get_default_font(40))
    normal = _fonts.glyph(state, "永", 2)
    bold = _fonts.glyph(state, "永", 2, 2)
    assert bold is not normal
    assert bold.ink > normal.ink


def test_clear_caches():
    state = _fonts.font_state(get_default_font(26))
    g = _fonts.glyph(state, "国", 2)
    _fonts.clear_caches()
    again = _fonts.glyph(state, "国", 2)
    assert again is not g
    assert again.width == g.width and again.height == g.height
    assert again.ink == pytest.approx(g.ink)
    assert _fonts.has_glyph(state, "国")


def test_hand_digits_advance_by_their_ink(tmp_path):
    import PIL.ImageDraw
    from handright.hand import HandProfile
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    for ch, box in (("口", [20, 20, 80, 80]), ("1", [45, 20, 55, 80])):
        cell = PIL.Image.new("L", (100, 100), 255)
        PIL.ImageDraw.Draw(cell).rectangle(box, outline=0, width=6)
        profile.add_cell(ch, cell)
    state = profile.state(100, False, None)
    wide = _fonts.glyph(state, "口", 2)
    digit = _fonts.glyph(state, "1", 2)
    assert wide.advance == 200
    assert digit.advance < 0.5 * wide.advance
    assert digit.advance == pytest.approx(digit.width + 2 * digit.ox)
    for c in digit.components:  # strokes moved with the ink box
        assert c.x0 >= digit.ox - 1e-6
        assert c.x0 + c.mask.shape[1] <= digit.ox + digit.width + 1e-6


def test_hand_profiles_are_bounded(tmp_path):
    import PIL.ImageDraw
    from handright.hand import HandProfile
    profile = HandProfile(str(tmp_path / "hand"), create=True)
    cell = PIL.Image.new("L", (100, 100), 255)
    PIL.ImageDraw.Draw(cell).rectangle([20, 20, 80, 80], outline=0, width=6)
    profile.add_cell("口", cell)
    _fonts.clear_caches()
    for stamp in range(_fonts._MAX_HANDS + 3):  # e.g. edits between renders
        state = profile.state(100, False, None)._replace(stamp=stamp)
        _fonts._hand(state)
    assert len(_fonts._hands) == _fonts._MAX_HANDS
    _fonts.clear_caches()
