# coding: utf-8
"""The Handright 8.x API keeps working."""
import PIL.Image
import pytest

import handright
from handright import (BackgroundTooLargeError, Error, Feature, LayoutError,
                       MissingGlyphWarning, Template, handwrite)
from handright._layout import layout
from handright._template import DEFAULT_END_CHARS, DEFAULT_START_CHARS
from tests.util import *

FONT_PATH = abs_path(
    "fonts",
    "Bo Le Locust Tree Handwriting Pen Chinese Font-Simplified Chinese "
    "Fonts.ttf")
SIZE = (64, 48)
TEXT = "我能吞下玻璃而不伤身体。"

LEGACY = (
    "background", "font", "line_spacing", "fill", "left_margin",
    "top_margin", "right_margin", "bottom_margin", "word_spacing",
    "line_spacing_sigma", "font_size_sigma", "word_spacing_sigma",
    "start_chars", "end_chars", "perturb_x_sigma", "perturb_y_sigma",
    "perturb_theta_sigma", "features",
)
SIGMAS = ("line_spacing_sigma", "font_size_sigma", "word_spacing_sigma",
          "perturb_x_sigma", "perturb_y_sigma", "perturb_theta_sigma")


def build_template() -> Template:
    return Template(
        background=PIL.Image.new("RGB", SIZE, "white"),
        font=get_default_font(12),
        line_spacing=14,
        left_margin=2,
        top_margin=2,
        right_margin=2,
        bottom_margin=2,
    )


def new_values():
    return dict(
        background=PIL.Image.new("RGB", (70, 50), "pink"),
        font=get_default_font(10),
        line_spacing=15,
        fill=(10, 20, 30),
        left_margin=1,
        top_margin=2,
        right_margin=3,
        bottom_margin=4,
        word_spacing=5,
        line_spacing_sigma=0.1,
        font_size_sigma=0.2,
        word_spacing_sigma=0.3,
        start_chars="(",
        end_chars=")",
        perturb_x_sigma=0.4,
        perturb_y_sigma=0.5,
        perturb_theta_sigma=0.06,
        features={Feature.GRID_LAYOUT},
    )


@pytest.mark.parametrize("name", LEGACY)
def test_getters_and_setters(name):
    template = build_template()
    value = new_values()[name]
    getattr(template, "set_" + name)(value)
    got = getattr(template, "get_" + name)()
    if name == "features":
        assert got == frozenset(value)
    else:
        assert got is value or got == value
    assert getattr(template, name) == got


@pytest.mark.parametrize("name", [n for n in LEGACY if n != "font"])
def test_setter_without_argument_restores_default(name):
    fresh = Template(font=get_default_font(12))
    template = Template(font=get_default_font(12))
    getattr(template, "set_" + name)(new_values()[name])
    getattr(template, "set_" + name)()
    assert template == fresh
    assert (getattr(template, "get_" + name)()
            == getattr(fresh, "get_" + name)())


def test_defaults():
    template = Template(font=get_default_font(12))
    assert template.get_background().size == (2480, 3508)
    assert template.get_size() == (2480, 3508)
    assert template.get_line_spacing() == 12
    assert template.get_fill() == (0, 0, 0)
    for name in ("left_margin", "top_margin", "right_margin",
                 "bottom_margin", "word_spacing"):
        assert getattr(template, "get_" + name)() == 0
    assert template.get_start_chars() == DEFAULT_START_CHARS
    assert template.get_end_chars() == DEFAULT_END_CHARS
    assert template.get_features() == frozenset()
    for name in SIGMAS:
        assert getattr(template, "get_" + name)() > 0


def test_sigma_defaults_follow_font_size():
    small = Template(font=get_default_font(12))
    large = Template(font=get_default_font(36))
    for name in SIGMAS:
        a = getattr(small, "get_" + name)()
        b = getattr(large, "get_" + name)()
        if name == "perturb_theta_sigma":
            assert a == pytest.approx(b)
        else:
            assert b == pytest.approx(3 * a), name


def test_get_size():
    assert build_template().get_size() == SIZE


def test_positional_signature():
    values = new_values()
    template = Template(*[values[name] for name in LEGACY])
    for name in LEGACY:
        got = getattr(template, "get_" + name)()
        if name == "features":
            assert got == frozenset(values[name])
        else:
            assert got is values[name] or got == values[name], name
    assert template.layout == "grid"
    assert list(handwrite(TEXT, template, seed=1))


def test_keyword_arguments_match_positional():
    values = new_values()
    assert (Template(*[values[name] for name in LEGACY])
            == Template(**values))


def test_feature_grid_layout():
    template = build_template()
    template.set_features({Feature.GRID_LAYOUT})
    assert template.layout == "grid"
    modern = build_template()
    modern.layout = "grid"
    assert (list(layout(TEXT, [template.resolve()], 5))
            == list(layout(TEXT, [modern.resolve()], 5)))
    assert ([p.tobytes() for p in handwrite(TEXT, template, seed=5)]
            == [p.tobytes() for p in handwrite(TEXT, modern, seed=5)])


def test_release_font_resource_warns():
    template = build_template()
    with pytest.warns(DeprecationWarning):
        template.release_font_resource()
    assert list(handwrite(TEXT, template, seed=1))


def test_exceptions():
    assert issubclass(BackgroundTooLargeError, Error)
    assert issubclass(LayoutError, Error)
    assert issubclass(Error, Exception)
    assert issubclass(MissingGlyphWarning, UserWarning)
    for name in ("handwrite", "Template", "Feature", "Error", "LayoutError",
                 "BackgroundTooLargeError", "MissingGlyphWarning"):
        assert name in handright.__all__
        assert hasattr(handright, name)


def test_font_path_and_font_size():
    template = Template(background=PIL.Image.new("RGB", SIZE, "white"),
                        font=FONT_PATH, font_size=12, line_spacing=14)
    assert template.get_font() == FONT_PATH
    assert template.resolve().font_size == 12
    reference = Template(background=PIL.Image.new("RGB", SIZE, "white"),
                         font=get_default_font(12), line_spacing=14)
    assert ([p.tobytes() for p in handwrite(TEXT, template, seed=2)]
            == [p.tobytes() for p in handwrite(TEXT, reference, seed=2)])


def test_font_size_overrides_font_object():
    template = Template(font=get_default_font(30), font_size=12)
    assert template.resolve().font_size == 12
    assert template.get_line_spacing() == 12


def test_background_path():
    path = abs_path("backgrounds", "letter.png")
    template = Template(background=path, font=get_default_font(12))
    with PIL.Image.open(path) as image:
        assert template.get_size() == image.size
    assert isinstance(template.get_background(), PIL.Image.Image)


def test_get_font_returns_the_font():
    font = get_default_font(12)
    template = Template(font=font)
    assert template.get_font() is font
    fonts = [font, get_default_font(14)]
    assert list(Template(font=fonts).get_font()) == fonts


def test_handwrite_positional_arguments():
    template = build_template()
    pages1 = [p.tobytes() for p in handwrite(TEXT, template, "seed", map)]
    pages2 = [p.tobytes() for p in handwrite(TEXT, template, seed="seed",
                                             mapper=map)]
    assert pages1 == pages2


def test_removing_the_font_is_rejected():
    template = build_template()
    with pytest.raises((TypeError, ValueError)):
        template.set_font()
    with pytest.raises((TypeError, ValueError)):
        template.font = None
