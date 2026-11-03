# coding: utf-8
import copy
import json
import pickle

import numpy as np
import PIL.Image
import pytest

from handright import *
from handright import _template
from handright._layout import layout
from handright._render import Renderer, render_layers
from handright._rng import seed_entropy
from tests.test_fonts import bytes_font
from tests.util import *

BACKGROUND_COLOR = "white"
WIDTH = 64
HEIGHT = 48
SIZE = (WIDTH, HEIGHT)
SEED = "Handright"
# PNG metadata a scanned or generated background typically carries
INFO = {"dpi": (300, 300), "gamma": 0.45455, "srgb": 0}

# run here and in fresh interpreters with other hash seeds, see fresh_runs;
# kept ASCII so it passes through any command line encoding
FRESH_SCRIPT = r"""
import hashlib
import pickle
import sys

import PIL.Image
from handright import Template, handwrite
from handright._rng import seed_entropy
from tests.util import get_default_font

TEXT = "\u6211\u80fd\u541e\u4e0b\u73bb\u7483\u3002Hello, world!"
WORDS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
SET_SEEDS = (frozenset(WORDS), (1, frozenset(WORDS)),
             frozenset({frozenset(WORDS[:3]), "x", 2}))


def digest(pages):
    h = hashlib.sha256()
    for page in pages:
        h.update(page.tobytes())
    return h.hexdigest()


def results(shipped):
    template = Template(
        background=PIL.Image.new("L", (64, 48), 255),
        font=get_default_font(12), line_spacing=16, left_margin=2,
        right_margin=2, top_margin=2, bottom_margin=2, typo_rate=0.2)
    return {
        "string": digest(handwrite(TEXT * 3, template, seed="Handright")),
        "entropy": [seed_entropy(seed) for seed in SET_SEEDS],
        "set": digest(handwrite(TEXT, template, seed=SET_SEEDS[0])),
        "order": list(SET_SEEDS[0]),
        "bytes_template": digest(handwrite(TEXT * 2, shipped["template"],
                                           seed=5)),
        "bytes_renderer": digest(map(shipped["renderer"],
                                     shipped["drafts"])),
    }
"""
FRESH_MAIN = """
import json
print(json.dumps(results(pickle.load(sys.stdin.buffer))))
"""


def get_default_template(**kwargs) -> Template:
    params = dict(
        background=PIL.Image.new(mode="RGB", size=SIZE,
                                 color=BACKGROUND_COLOR),
        left_margin=3,
        top_margin=3,
        right_margin=3,
        bottom_margin=3,
        line_spacing=14,
        font=get_default_font(12),
    )
    params.update(kwargs)
    return Template(**params)


def pages(text, template, seed=SEED, **kwargs):
    return [p.tobytes() for p in handwrite(text, template, seed=seed,
                                           **kwargs)]


def test_side_effect():
    text = get_short_text()
    template = get_default_template()
    template_clone = copy.copy(template)
    background = template.get_background()
    before = background.tobytes()
    list(handwrite(text, template))
    assert text == get_short_text()
    assert template == template_clone
    assert template.get_background() is background
    assert background.tobytes() == before


def test_default_background_is_not_drawn_on():
    template = Template(font=get_default_font(24))
    images = list(handwrite(get_short_text(), template, seed=1))
    assert len(images) == 1
    assert images[0].size == (2480, 3508)
    assert images[0].getextrema() != ((255, 255),) * 3
    assert template == Template(font=get_default_font(24))
    page = _template._default_background()
    assert page.getextrema() == ((255, 255),) * 3


def test_null_text():
    assert list(handwrite("", get_default_template())) == []


@pytest.mark.parametrize("text", [" ", "\n", " \t\u3000\n"])
def test_blank_text(text):
    background = PIL.Image.new("RGB", SIZE, BACKGROUND_COLOR)
    background.info.update(INFO)  # Image.__eq__ compares info too
    template = get_default_template(background=background)
    images = list(handwrite(text, template))
    assert len(images) == 1
    assert images[0] == template.get_background()


def test_seed():
    text = get_long_text().strip()[:40]
    template = get_default_template()
    for seed in (0, "Handright", b"bytes", (1, "tuple")):
        assert pages(text, template, seed) == pages(text, template, seed)


def test_different_seeds_differ():
    text = get_short_text()
    template = get_default_template()
    results = [pages(text, template, seed) for seed in (0, 1, "0", "1")]
    for i in range(len(results)):
        for j in range(i):
            assert results[i] != results[j]


def test_seed_none_differs():
    text = get_short_text()
    template = get_default_template()
    assert pages(text, template, None) != pages(text, template, None)


@pytest.fixture(scope="module")
def fresh_runs():
    """FRESH_SCRIPT's results here and in two new interpreters with other
    hash seeds; a template and a renderer with a font loaded from memory
    are pickled over to them."""
    template = get_default_template(
        background=PIL.Image.new("L", SIZE, 255), font=bytes_font(12),
        fallback_fonts=[bytes_font(14)])
    resolved = template.resolve()
    entropy = seed_entropy(9)
    shipped = {
        "template": template,
        "renderer": Renderer([resolved], entropy),
        "drafts": list(layout(get_short_text() * 2, [resolved], entropy)),
    }
    assert len(shipped["drafts"]) > 1
    wait = start_interpreters(FRESH_SCRIPT + FRESH_MAIN,
                              pickle.dumps(shipped), ("1", "2"))
    namespace = {}
    exec(FRESH_SCRIPT, namespace)
    expected = json.loads(json.dumps(namespace["results"](shipped)))
    return expected, [json.loads(out) for out in wait()]


def test_string_seed_across_processes(fresh_runs):
    expected, runs = fresh_runs
    for run in runs:
        assert run["string"] == expected["string"]


def test_set_seeds_across_processes(fresh_runs):
    """A frozenset's repr follows hash salting; its seed must not."""
    expected, runs = fresh_runs
    # otherwise the hash seeds did not reorder the set and prove nothing
    assert runs[0]["order"] != runs[1]["order"]
    assert len(set(expected["entropy"])) == len(expected["entropy"])
    for run in runs:
        assert run["entropy"] == expected["entropy"]
        assert run["set"] == expected["set"]


def test_bytes_font_in_a_fresh_interpreter(fresh_runs):
    """A font loaded from memory reopens from its pickled data where no
    cache knows it, as in a spawned worker of ``mapper=Pool().map``."""
    expected, runs = fresh_runs
    for run in runs:
        assert run["bytes_template"] == expected["bytes_template"]
        assert run["bytes_renderer"] == expected["bytes_renderer"]


def test_line_and_page_breaks():
    """Two lines of two characters fit one page; seven need a second.

    The page is 2 cells wide plus some slack, because the writer may run a
    little into the right margin: a page exactly 2 cells wide gets 4 chars
    onto one page only most of the time."""
    template = Template(
        background=PIL.Image.new(mode="L", size=(34, 30), color="white"),
        font=get_default_font(12),
        left_margin=3,
        right_margin=3,
        top_margin=3,
        bottom_margin=3,
        word_spacing_sigma=0,
        font_size_sigma=0,
    )
    for seed in range(5):
        assert len(list(handwrite("哈" * 4, template, seed=seed))) == 1
        assert len(list(handwrite("哈" * 7, template, seed=seed))) == 2


def test_line_separators():
    texts = ("a\nb\nc\n", "a\rb\rc\r", "a\r\nb\r\nc\r\n", "a\rb\nc\r\n",
             "a\rb\nc\r", "a\r\nb\rc\r", "a\r\nb\nc\n", "a\u2028b\u2029c")
    template = get_default_template()
    results = [pages(text, template) for text in texts]
    assert all(r == results[0] for r in results)


def test_trailing_newline_creates_no_page():
    template = get_default_template()  # three lines per page
    assert len(pages("中\n文\n字", template)) == 1
    assert pages("中\n文\n字\n", template) == pages("中\n文\n字", template)
    assert pages("中文\n", template) == pages("中文", template)


def test_form_feed_breaks_page():
    template = get_default_template()
    assert len(pages("中\f文", template)) == 2
    assert pages("中\f", template) == pages("中", template)
    assert pages("中\f文\f", template) == pages("中\f文", template)


def test_zero_width_chars_are_ignored():
    template = get_default_template()
    assert (pages("中\u200b文\ufeff字\u2060", template)
            == pages("中文字", template))


def test_text_is_continued_on_next_pages():
    template = get_default_template()
    result = list(handwrite(get_long_text().strip()[:40], template,
                            seed=1))
    assert len(result) > 2
    blank = template.get_background()
    assert all(page != blank for page in result)


# -- colour modes ------------------------------------------------------------
def background(mode, colour):
    image = PIL.Image.new(mode, SIZE, colour)
    if mode == "P":
        image.putpalette([255, 255, 255, 0, 0, 0] + [0] * 762)
    return image


def flat(image):
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    return array.reshape(-1, array.shape[-1])


MODES = [
    ("1", 1, None),
    ("L", 255, None),
    ("P", 0, 1),
    ("RGB", "white", None),
    ("RGB", "white", "red"),
    ("RGBA", "white", None),
    ("RGBA", (0, 0, 0, 0), (0, 0, 255, 255)),
    ("CMYK", (0, 0, 0, 0), (0, 0, 0, 255)),
    ("LA", (255, 255), None),
    ("I", 255, None),
    ("F", 255.0, None),
    # numeric pages past one byte and off the 0..255 scale, where blending
    # byte by byte (as paste() does) goes wrong
    ("I", 1000, 0),
    ("F", 1.0, 0.25),
]
IDS = ["{}-{}".format(m[0], i) for i, m in enumerate(MODES)]


def ink_image(template: Template) -> PIL.Image.Image:
    """A page of solid ink in the template's mode."""
    resolved = template.resolve()
    assert resolved.fill is not None  # Image.new(mode, size, None) is black
    return background(resolved.background.mode, resolved.fill)


def ink_fraction(image, bg, ink) -> np.ndarray:
    """How far every value has moved from paper towards ink, per pixel and
    per channel in which paper and ink differ: 0 is paper, 1 is ink."""
    paper = flat(bg)[0].astype(np.float64)
    full = flat(ink)[0].astype(np.float64)
    differ = paper != full
    assert differ.any()
    values = flat(image).astype(np.float64)[:, differ]
    return (values - paper[differ]) / (full[differ] - paper[differ])


def page_and_coverage(template: Template, seed=1):
    """The first page of the short text and the coverage it was inked
    with."""
    text = get_short_text()
    resolved = template.resolve()
    entropy = seed_entropy(seed)
    draft = next(iter(layout(text, [resolved], entropy)))
    coverage, _ = render_layers(draft, resolved, entropy)
    page = next(iter(handwrite(text, template, seed=seed)))
    return page, coverage.reshape(-1)


@pytest.mark.parametrize("antialias", [True, False])
@pytest.mark.parametrize("mode, paper, ink", MODES, ids=IDS)
def test_colour_modes(mode, paper, ink, antialias):
    bg = background(mode, paper)
    template = get_default_template(background=bg, fill=ink,
                                    antialias=antialias)
    images = list(handwrite(get_short_text(), template, seed=1))
    assert images
    for image in images:
        assert image.mode == mode
        assert image.size == SIZE
    assert images[0].tobytes() != bg.tobytes()
    # a coarse check only (no overshoot, no NaN): test_antialias_blends and
    # test_without_antialias_only_paper_and_ink check the values themselves
    t = ink_fraction(images[0], bg, ink_image(template))
    assert t.min() >= 0.0 and t.max() <= 1.0


@pytest.mark.parametrize("mode, paper, ink", MODES, ids=IDS)
def test_without_antialias_only_paper_and_ink(mode, paper, ink):
    bg = background(mode, paper)
    template = get_default_template(background=bg, fill=ink, antialias=False)
    image = next(iter(handwrite(get_short_text(), template, seed=1)))
    allowed = {tuple(flat(bg)[0]), tuple(flat(ink_image(template))[0])}
    assert {tuple(p) for p in flat(image)} == allowed


@pytest.mark.parametrize("mode, paper, ink", [
    m for m in MODES if m[0] not in ("1", "P")],
    ids=[i for i, m in zip(IDS, MODES) if m[0] not in ("1", "P")])
def test_antialias_blends(mode, paper, ink):
    bg = background(mode, paper)
    template = get_default_template(background=bg, fill=ink)
    page, coverage = page_and_coverage(template)
    ink = ink_image(template)
    t = ink_fraction(page, bg, ink)
    assert len({tuple(p) for p in t}) >= 10
    assert t.min() >= 0.0 and t.max() <= 1.0
    # paper the pen never touched stays paper
    assert (t[coverage == 0] == 0).all()
    # and the more of a pixel the pen covers, the darker it gets
    mean = t.mean(axis=1)
    edges = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    darkness = [mean[(coverage > lo) & (coverage <= hi)].mean()
                for lo, hi in zip(edges, edges[1:])
                if ((coverage > lo) & (coverage <= hi)).any()]
    assert len(darkness) >= 4, darkness
    assert all(a < b for a, b in zip(darkness, darkness[1:])), darkness
    if mode in ("I", "F"):
        # numeric pages blend exactly; I rounds to whole numbers, half a
        # unit of the way from paper to ink
        span = abs(float(flat(ink)[0, 0]) - float(flat(bg)[0, 0]))
        tolerance = 0.51 / span if mode == "I" else 1e-4
        assert np.abs(t - coverage[:, None]).max() <= tolerance


@pytest.mark.parametrize("mode", ["1", "P"])
def test_two_colour_modes_never_blend(mode):
    paper, ink = (1, None) if mode == "1" else (0, 1)
    template = get_default_template(background=background(mode, paper),
                                    fill=ink)
    image = next(iter(handwrite(get_short_text(), template, seed=1)))
    assert len({tuple(p) for p in flat(image)}) == 2


def test_rgba_transparent_background_stays_transparent():
    bg = PIL.Image.new("RGBA", SIZE, (0, 0, 0, 0))
    template = get_default_template(background=bg, fill=(0, 0, 255, 255))
    image = np.asarray(next(iter(handwrite(get_short_text(), template,
                                           seed=1))))
    alpha = image[:, :, 3]
    assert alpha.max() > 200
    assert (alpha == 0).mean() > 0.5
    # no ink, no colour; ink keeps its colour at every opacity
    assert (image[alpha == 0] == 0).all()
    assert (np.abs(image[alpha > 0][:, :3].astype(int) - (0, 0, 255))
            <= 1).all()


def _darkest(fill, blend):
    bg = PIL.Image.new("RGBA", SIZE, "white")
    template = get_default_template(background=bg, fill=fill, blend=blend,
                                    font=get_default_font(24),
                                    line_spacing=26)
    image = next(iter(handwrite("国", template, seed=1)))
    return int(np.asarray(image)[:, :, :3].min())


def test_fill_alpha_is_ink_opacity():
    # relative to opaque ink: how dark full ink gets is the pen's business
    opaque = _darkest((0, 0, 0, 255), "normal")
    assert opaque < 128
    half = 255 - (255 - opaque) * 128 / 255.0
    assert abs(_darkest((0, 0, 0, 128), "normal") - half) <= 3
    assert _darkest((0, 0, 0, 0), "normal") == 255


def test_fill_alpha_is_ink_opacity_with_default_blend():
    assert _darkest((0, 0, 0, 0), "subtractive") == 255
    assert (_darkest((0, 0, 0, 128), "subtractive")
            > _darkest((0, 0, 0, 255), "subtractive") + 50)


def test_default_blend_ink_is_dark_and_coloured():
    bg = PIL.Image.new("RGB", SIZE, "white")
    for fill, channel in (((200, 10, 20), 0), ((30, 60, 165), 2)):
        template = get_default_template(background=bg, fill=fill,
                                        font=get_default_font(24),
                                        line_spacing=26)
        image = np.asarray(next(iter(handwrite("国", template, seed=1))))
        sums = image.astype(int).sum(axis=2)
        darkest = image[np.unravel_index(sums.argmin(), sums.shape)]
        darkest = darkest.astype(int)
        assert darkest.argmax() == channel
        assert darkest.sum() < 3 * 255 - 150


def test_ink_colour():
    template = get_default_template(fill=(200, 10, 20), antialias=False)
    image = next(iter(handwrite(get_short_text(), template, seed=1)))
    colours = {tuple(p) for p in flat(image)}
    assert colours == {(255, 255, 255), (200, 10, 20)}


def test_named_fill_on_cmyk():
    template = get_default_template(background=background("CMYK",
                                                          (0, 0, 0, 0)),
                                    fill="red", antialias=False)
    image = next(iter(handwrite(get_short_text(), template, seed=1)))
    colours = {tuple(p) for p in flat(image.convert("RGB"))}
    assert colours == {(255, 255, 255), (255, 0, 0)}


@pytest.mark.parametrize("blend", ["subtractive", "normal"])
@pytest.mark.parametrize("mode, paper, ink", MODES, ids=IDS)
def test_background_info_is_kept(mode, paper, ink, blend):
    """A page keeps its background's dpi, gamma and colour profile."""
    bg = background(mode, paper)
    bg.info.update(INFO)
    template = get_default_template(background=bg, fill=ink, blend=blend)
    page = next(iter(handwrite(get_short_text(), template, seed=1)))
    assert page.tobytes() != bg.tobytes()
    assert page.info == bg.info


def test_transparent_parts_keep_subtractive_ink_elsewhere():
    """A transparent notch (a torn corner, a sticker sheet) must not turn
    the whole page's ink into flat alpha blending."""
    opaque = PIL.Image.new("RGBA", SIZE, "white")
    notched = opaque.copy()
    notched.paste((255, 255, 255, 0), (WIDTH * 3 // 4, 0, WIDTH, HEIGHT))
    fill = (30, 60, 165, 255)

    def page(bg, blend):
        template = get_default_template(background=bg, fill=fill, blend=blend)
        return np.asarray(next(iter(handwrite(get_short_text(), template,
                                              seed=1)))).astype(int)

    keep = np.asarray(notched)[:, :, 3] == 255
    subtractive = page(opaque, "subtractive")
    result = page(notched, "subtractive")
    assert (result[keep] == subtractive[keep]).all()
    assert (result[keep] != page(opaque, "normal")[keep]).any()
    # in the notch: clear where nothing is written, ink where it is
    notch = result[~keep]
    assert (notch[:, 3] == 0).any() and (notch[:, 3] > 200).any()
    assert (np.abs(notch[notch[:, 3] > 0][:, :3] - fill[:3]) <= 1).all()


def test_float_page_matches_l_page():
    text = get_short_text()
    result = {}
    for mode in ("L", "F"):
        template = get_default_template(background=background(mode, 255),
                                        blend="normal")
        result[mode] = np.asarray(next(iter(handwrite(text, template,
                                                      seed=1))), np.float64)
    assert np.abs(result["F"] - result["L"]).max() <= 1


# -- errors ------------------------------------------------------------------
@pytest.mark.parametrize("kwargs", [
    dict(line_spacing=11),
    dict(left_margin=30, right_margin=30),
    dict(top_margin=20, bottom_margin=20),
    dict(word_spacing=-6),
])
def test_layout_error(kwargs):
    with pytest.raises(LayoutError):
        list(handwrite(get_short_text(), get_default_template(**kwargs),
                       seed=SEED))


def test_template_sequence_errors():
    with pytest.raises(ValueError):
        handwrite("中", [])
    with pytest.raises(TypeError):
        handwrite("中", [get_default_template(), "template"])


def test_missing_glyph_warning():
    with pytest.warns(MissingGlyphWarning, match="ก"):
        list(handwrite("中ก文", get_default_template()))
