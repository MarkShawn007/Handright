# coding: utf-8
import pickle

import numpy as np
import PIL.Image
import pytest

from handright import Template, handwrite
from handright import _fonts
from handright import _ink
from handright._layout import PageDraft, layout
from handright._render import Renderer, render_layers
from handright._rng import seed_entropy
from tests.util import *

SIZE = (48, 32)
TEXT = "我能吞下玻璃而不伤身体。Hello, world!"
# every style-driven randomness switched off (tightness is not randomness)
QUIET = {name: 0.0 for name, info in Template.parameters().items()
         if info["default"] == "style" and name != "tightness"}

# mode, background, ink
MODES = [
    ("1", 1, 0),
    ("L", 255, 0),
    ("P", 0, 1),
    ("RGB", (255, 255, 255), (200, 10, 20)),
    ("RGBA", (255, 255, 255, 255), (200, 10, 20, 255)),
    ("CMYK", (0, 0, 0, 0), (0, 255, 255, 0)),
    ("LA", (255, 255), (0, 255)),
    ("I", 255, 0),
    ("F", 255.0, 0.0),
]
IDS = [m[0] for m in MODES]
BLENDING = [m for m in MODES if m[0] not in ("1", "P", "F")] + [
    pytest.param("F", 255.0, 0.0, id="F"),
    pytest.param("I", 1000, 0, id="I-1000"),
]
# PNG metadata a scanned or generated background typically carries
INFO = {"dpi": (300, 300), "gamma": 0.45455, "srgb": 0}


def background(mode, colour, size=SIZE) -> PIL.Image.Image:
    image = PIL.Image.new(mode, size, colour)
    if mode == "P":
        image.putpalette([255, 255, 255, 0, 0, 0] + [0] * 762)
    return image


def noise(mode: str, seed: int = 0) -> PIL.Image.Image:
    """Textured paper: random values in 150..255."""
    rng = np.random.default_rng(seed)
    bands = len(mode)
    shape = SIZE[::-1] + ((bands,) if bands > 1 else ())
    data = rng.integers(150, 256, size=shape, dtype=np.uint8)
    if mode == "RGBA":
        data[..., 3] = 255
    image = PIL.Image.fromarray(data)
    assert image.mode == mode
    return image


def pixels(image: PIL.Image.Image) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    return array.reshape(-1, array.shape[-1]).astype(np.float64)


def ramp(size=SIZE) -> np.ndarray:
    """Coverage rising from 0 on the left to 1 on the right."""
    width, height = size
    row = np.linspace(0.0, 1.0, width, dtype=np.float32)
    return np.repeat(row[None, :], height, axis=0)


def composite(bg, coverage, ink, antialias=True, blend="normal", depth=None):
    return _ink.composite(bg, coverage, coverage if depth is None else depth,
                          ink, antialias, blend)


def make(**kwargs) -> Template:
    params = dict(
        background=PIL.Image.new("L", (80, 60), 255),
        font=get_default_font(16),
        line_spacing=20,
        left_margin=4,
        right_margin=4,
        top_margin=4,
        bottom_margin=4,
    )
    params.update(kwargs)
    return Template(**params)


def first_draft(template: Template, text: str = TEXT, seed=1):
    entropy = seed_entropy(seed)
    resolved = template.resolve()
    draft = next(iter(layout(text, [resolved], entropy)))
    return resolved, draft, entropy


# -- compositing: shared by every blend -------------------------------------
@pytest.mark.parametrize("blend", ["normal", "subtractive"])
@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("mode, paper, ink", MODES, ids=IDS)
def test_composite_without_coverage_is_background(mode, paper, ink,
                                                  antialias, blend):
    bg = background(mode, paper)
    out = composite(bg, np.zeros(SIZE[::-1], np.float32), ink, antialias,
                    blend)
    assert out.mode == mode and out.size == SIZE
    assert out.tobytes() == bg.tobytes()


@pytest.mark.parametrize("blend", ["normal", "subtractive"])
@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_composite_keeps_textured_paper_without_coverage(mode, blend):
    bg = noise(mode)
    coverage = np.zeros(SIZE[::-1], np.float32)
    coverage[:, :4] = 1.0
    out = np.asarray(composite(bg, coverage, 0 if mode == "L" else (0, 0, 0),
                               True, blend))
    assert (out[:, 4:] == np.asarray(bg)[:, 4:]).all()


@pytest.mark.parametrize("blend", ["normal", "subtractive"])
@pytest.mark.parametrize("mode, paper, ink", MODES, ids=IDS)
def test_composite_does_not_mutate_background(mode, paper, ink, blend):
    bg = background(mode, paper)
    before = bg.tobytes()
    composite(bg, ramp(), ink, True, blend)
    composite(bg, ramp(), ink, False, blend)
    assert bg.tobytes() == before


@pytest.mark.parametrize("blend", ["normal", "subtractive"])
@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("mode, paper, ink", MODES + [
    ("RGBA", (255, 255, 255, 0), (200, 10, 20, 255))],
    ids=IDS + ["RGBA-clear"])
def test_composite_keeps_background_info(mode, paper, ink, antialias, blend,
                                         request):
    bg = background(mode, paper)
    bg.info.update(INFO)
    out = composite(bg, ramp(), ink, antialias, blend)
    assert out.tobytes() != bg.tobytes()
    assert out.info == bg.info
    assert out.info is not bg.info


@pytest.mark.parametrize("blend", ["normal", "subtractive"])
@pytest.mark.parametrize("mode, paper, ink", MODES, ids=IDS)
def test_composite_without_antialias_is_two_colours(mode, paper, ink, blend):
    out = composite(background(mode, paper), ramp(), ink, False, blend)
    values = {tuple(p) for p in pixels(out)}
    assert values == {tuple(pixels(background(mode, paper))[0]),
                      tuple(pixels(background(mode, ink))[0])}


@pytest.mark.parametrize("blend", ["normal", "subtractive"])
def test_composite_thresholds_at_half(blend):
    alpha = np.full(SIZE[::-1], 0.49, np.float32)
    alpha[:, SIZE[0] // 2:] = 0.51
    out = np.asarray(composite(background("L", 255), alpha, 0, False, blend))
    assert (out[:, :SIZE[0] // 2] == 255).all()
    assert (out[:, SIZE[0] // 2:] == 0).all()
    for antialias in (True, False):
        one = np.asarray(composite(background("1", 1), alpha, 0, antialias,
                                   blend))
        assert (one == (out == 255)).all()


# -- normal blend: "over" compositing ----------------------------------------
@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("mode, paper, ink", MODES, ids=IDS)
def test_normal_full_coverage_is_ink(mode, paper, ink, antialias):
    out = composite(background(mode, paper), np.ones(SIZE[::-1], np.float32),
                    ink, antialias)
    assert out.mode == mode and out.size == SIZE
    assert out.tobytes() == background(mode, ink).tobytes()


@pytest.mark.parametrize("mode, paper, ink", BLENDING)
def test_normal_blends_linearly(mode, paper, ink):
    out = pixels(composite(background(mode, paper), ramp(), ink))
    lo = pixels(background(mode, paper))[0]
    hi = pixels(background(mode, ink))[0]
    row = out[:SIZE[0]]
    t = np.linspace(0.0, 1.0, SIZE[0])[:, None]
    assert np.abs(row - (lo + (hi - lo) * t)).max() <= 1.5
    intermediate = {tuple(p) for p in row} - {tuple(lo), tuple(hi)}
    assert len(intermediate) >= SIZE[0] // 2


def test_normal_rgba_keeps_transparency():
    bg = PIL.Image.new("RGBA", SIZE, (0, 0, 0, 0))
    alpha = ramp()
    alpha[:, :8] = 0
    out = np.asarray(composite(bg, alpha, (255, 0, 0, 255)))
    assert (out[:, :8] == 0).all()
    # straight alpha: coverage becomes opacity, the colour stays pure ink
    assert (out[:, -1] == (255, 0, 0, 255)).all()
    inked = out[:, 8:][out[:, 8:, 3] > 0]
    assert (np.abs(inked[:, :3].astype(int) - (255, 0, 0)) <= 1).all()
    assert np.allclose(out[0, :, 3], alpha[0] * 255, atol=1)


def test_normal_fill_alpha_is_opacity():
    bg = PIL.Image.new("RGBA", SIZE, (255, 255, 255, 255))
    full = np.ones(SIZE[::-1], np.float32)
    clear = composite(bg, full, (0, 0, 0, 0))
    assert clear.tobytes() == bg.tobytes()
    half = np.asarray(composite(bg, full, (0, 0, 0, 128)))
    assert (np.abs(half[:, :, :3].astype(int) - 127) <= 1).all()
    assert (half[:, :, 3] == 255).all()
    on_clear = np.asarray(composite(PIL.Image.new("RGBA", SIZE, (0,) * 4),
                                    full, (0, 0, 0, 128)))
    assert (np.abs(on_clear[:, :, 3].astype(int) - 128) <= 1).all()


def test_normal_ignores_depth():
    # density needs a light model: plain blending lays flat ink
    full = np.ones(SIZE[::-1], np.float32)
    out = np.asarray(composite(background("L", 255), full, 0,
                               depth=full * 0.5))
    assert (out.astype(int) <= 1).all()


# -- subtractive blend: ink absorbs light -----------------------------------
def subtract(bg, coverage, ink, depth=None):
    return composite(bg, coverage, ink, True, "subtractive", depth)


@pytest.mark.parametrize("mode, ink", [("L", 0), ("RGB", (40, 38, 55)),
                                       ("RGBA", (30, 60, 165, 255))])
def test_subtractive_never_lightens_the_paper(mode, ink):
    bg = noise(mode, 1)
    rng = np.random.default_rng(2)
    coverage = rng.random(SIZE[::-1]).astype(np.float32)
    depth = coverage * rng.uniform(0.3, 2.0, SIZE[::-1]).astype(np.float32)
    out = np.asarray(subtract(bg, coverage, ink, depth)).astype(int)
    paper = np.asarray(bg).astype(int)
    assert (out <= paper + 1).all()
    assert (out < paper - 10).any()
    if mode == "RGBA":
        assert (out[..., 3] == 255).all()


def test_subtractive_darkens_with_coverage():
    row = np.asarray(subtract(background("L", 255), ramp(), 0))[0].astype(int)
    assert row[0] == 255
    assert (np.diff(row) <= 0).all()
    assert row[-1] < 64
    assert len(set(row.tolist())) >= SIZE[0] // 2


def test_subtractive_overlaps_darken():
    full = np.ones(SIZE[::-1], np.float32)
    bg = background("RGB", (255, 255, 255))
    once = np.asarray(subtract(bg, full, (30, 60, 165))).astype(int)
    twice = np.asarray(subtract(bg, full, (30, 60, 165), full * 2)).astype(int)
    assert (twice <= once).all()
    assert (twice.sum(axis=2) < once.sum(axis=2)).all()


def test_subtractive_rules_show_through_ink():
    bg = background("L", 255)
    bg.paste(150, (0, 10, SIZE[0], 12))
    out = np.asarray(subtract(bg, np.ones(SIZE[::-1], np.float32), 100))
    assert (out[10:12] < out[0]).all()
    assert (out[0] < 255).all()


@pytest.mark.parametrize("ink, channel", [((200, 10, 20), 0),
                                          ((30, 110, 60), 1),
                                          ((30, 60, 165), 2)])
def test_subtractive_keeps_the_hue(ink, channel):
    out = np.asarray(subtract(background("RGB", (255, 255, 255)),
                              np.ones(SIZE[::-1], np.float32), ink))
    pixel = out[0, 0].astype(int)
    assert pixel.argmax() == channel
    assert pixel.sum() < 3 * 255 - 150


def test_subtractive_ink_on_partly_transparent_rgba():
    """Transparent parts of the paper leave the ink on the opaque parts
    exactly as on fully opaque paper."""
    rng = np.random.default_rng(5)
    coverage = rng.random(SIZE[::-1]).astype(np.float32)
    coverage[:, ::5] = 0.0
    depth = coverage * rng.uniform(0.3, 2.0, SIZE[::-1]).astype(np.float32)
    ink = (30, 60, 165, 255)
    opaque = background("RGBA", (250, 248, 240, 255))
    notched = opaque.copy()
    notched.paste((250, 248, 240, 0), (0, 0, 12, SIZE[1]))
    keep = np.asarray(notched)[:, :, 3] == 255
    result = np.asarray(subtract(notched, coverage, ink, depth)).astype(int)
    expected = np.asarray(subtract(opaque, coverage, ink, depth)).astype(int)
    assert (result[keep] == expected[keep]).all()
    flat_ink = np.asarray(composite(opaque, coverage, ink, depth=depth))
    assert (result[keep] != flat_ink[keep]).any()
    # the notch: clear paper keeps its colour, ink keeps the ink's colour
    notch = result[~keep]
    clear = notch[:, 3] == 0
    assert clear.any() and (notch[:, 3] > 200).any()
    assert (notch[clear][:, :3] == (250, 248, 240)).all()
    assert (np.abs(notch[~clear][:, :3] - ink[:3]) <= 1).all()


def test_subtractive_on_transparent_rgba_keeps_transparency():
    bg = PIL.Image.new("RGBA", SIZE, (0, 0, 0, 0))
    out = np.asarray(subtract(bg, ramp(), (0, 0, 255, 255)))
    assert out[0, 0, 3] == 0
    assert out[0, -1, 3] > 200


# -- rendering ---------------------------------------------------------------
def test_render_layers():
    template = make(style="messy", typo_rate=0.5, stroke_width=1)
    resolved, draft, entropy = first_draft(template)
    coverage, depth = render_layers(draft, resolved, entropy)
    assert coverage.shape == depth.shape == (60, 80)
    assert coverage.dtype == np.float32
    assert coverage.min() >= 0.0 and coverage.max() <= 1.0 + 1e-6
    assert coverage.max() > 0.9
    assert depth.min() >= 0.0
    blank, blank_depth = render_layers(PageDraft(0, 0, ()), resolved,
                                       entropy)
    assert not blank.any() and not blank_depth.any()


def test_depth_covers_coverage_at_full_density():
    template = make(**QUIET)
    resolved, draft, entropy = first_draft(template)
    coverage, depth = render_layers(draft, resolved, entropy)
    # ink density varies (warm-up, pen flow, per stroke) but never vanishes
    inked = coverage > 0.5
    assert inked.any()
    assert (depth[inked] >= 0.3 * coverage[inked]).all()
    assert (depth[inked] <= 1.7 * coverage[inked] + 1e-4).all()


def test_renderer_is_picklable():
    resolved = make().resolve()
    entropy = seed_entropy("pickle")
    renderer = Renderer([resolved], entropy)
    clone = pickle.loads(pickle.dumps(renderer))
    for draft in layout(TEXT * 3, [resolved], entropy):
        assert clone(draft).tobytes() == renderer(draft).tobytes()


def test_renderer_matches_handwrite():
    template = make()
    resolved = template.resolve()
    entropy = seed_entropy(7)
    renderer = Renderer([resolved], entropy)
    pages = [renderer(d) for d in layout(TEXT * 3, [resolved], entropy)]
    assert len(pages) > 1
    assert ([p.tobytes() for p in pages]
            == [p.tobytes() for p in handwrite(TEXT * 3, template, seed=7)])


def test_pages_render_independently():
    resolved = make().resolve()
    entropy = seed_entropy(3)
    drafts = list(layout(TEXT * 4, [resolved], entropy))
    assert len(drafts) > 2
    renderer = Renderer([resolved], entropy)
    forward = [renderer(d).tobytes() for d in drafts]
    backward = [renderer(d).tobytes() for d in reversed(drafts)]
    assert forward == backward[::-1]


def ink_mass(template: Template, text: str = TEXT, seed=1) -> float:
    page = next(iter(handwrite(text, template, seed=seed)))
    return float((255 - np.asarray(page, dtype=np.float64)).sum())


def test_stroke_width_changes_ink():
    thin = ink_mass(make(stroke_width=-0.5, **QUIET))
    normal = ink_mass(make(**QUIET))
    bold = ink_mass(make(stroke_width=1, **QUIET))
    assert thin < normal < bold


def test_typos_add_ink():
    text = "春眠不觉晓处处闻啼鸟"
    paper = PIL.Image.new("L", (400, 30), 255)
    plain = ink_mass(make(background=paper), text)
    slips = ink_mass(make(background=paper, typo_rate=1.0), text)
    assert slips > 1.5 * plain


def test_glyphs_are_drawn_where_layout_puts_them():
    template = make(**QUIET)
    resolved, draft, entropy = first_draft(template, "国")
    coverage, _ = render_layers(draft, resolved, entropy)
    p = draft.glyphs[0]
    ss = resolved.supersample
    g = _fonts.glyph(resolved.font_states[p.font], p.char, ss)
    ys, xs = np.nonzero(coverage > 0.25)
    assert xs.min() == pytest.approx(p.x + g.ox / ss, abs=1.5)
    assert xs.max() + 1 == pytest.approx(p.x + (g.ox + g.width) / ss, abs=1.5)
    assert ys.min() == pytest.approx(p.y + g.oy / ss, abs=1.5)
    assert ys.max() + 1 == pytest.approx(p.y + (g.oy + g.height) / ss,
                                         abs=1.5)


def test_strikes_get_the_glyphs_own_h_and_ink(monkeypatch):
    """A crossed-out glyph's strike is sized by the ink height of the char
    as written (its calibrated height times its scale; a source without
    calibration falls back to the page's reference height, never to a
    guess from the box) and gets the glyph's ink to run over."""
    from handright import _analysis
    from handright import _marks
    from handright import _render
    calls = []
    real = _marks.render_strike

    def spy(kind, box, pen_hw, rng, **kwargs):
        calls.append(kwargs)
        return real(kind, box, pen_hw, rng, **kwargs)

    monkeypatch.setattr(_marks, "render_strike", spy)
    text = "春眠不觉晓处处闻啼鸟"
    template = make(background=PIL.Image.new("L", (400, 30), 255),
                    typo_rate=1.0)
    resolved, draft, entropy = first_draft(template, text)
    struck = [g for g in draft.glyphs if g.flags & 1]
    assert struck
    render_layers(draft, resolved, entropy)
    assert len(calls) == len(struck)
    cal = _analysis.calibrate(resolved.font_states[0], resolved.supersample)
    for kwargs, g in zip(calls, struck):
        assert kwargs["h"] == pytest.approx(cal.h * g.scale * g.stretch)
        cov, x, y = kwargs["ink"]
        assert cov.ndim == 2 and cov.max() > 0.5
    del calls[:]
    monkeypatch.setattr(_render._analysis, "calibrate", lambda *a: None)
    render_layers(draft, resolved, entropy)
    for kwargs, g in zip(calls, struck):
        assert kwargs["h"] == pytest.approx(
            0.75 * resolved.font_size * g.scale * g.stretch
            / resolved.font_adjust[g.font][1])
