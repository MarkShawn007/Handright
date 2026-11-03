# coding: utf-8
import copy
import pickle

import PIL.Image
import pytest

from handright import Template, handwrite
from handright import styles
from handright._template import copy_templates
from tests.test_fonts import bytes_font, latin_font
from tests.util import *

FONT_PATH = abs_path(
    "fonts",
    "Bo Le Locust Tree Handwriting Pen Chinese Font-Simplified Chinese "
    "Fonts.ttf")
TEXT = "我能吞下玻璃，Hello!"


def build_template(**kwargs) -> Template:
    params = dict(
        background=PIL.Image.new("L", (64, 48), color=255),
        font=get_default_font(12),
        line_spacing=14,
        left_margin=2,
        right_margin=2,
        top_margin=2,
        bottom_margin=2,
    )
    params.update(kwargs)
    return Template(**params)


def render(template: Template, seed="Handright"):
    return [page.tobytes() for page in handwrite(TEXT, template, seed=seed)]


def test_eq():
    template1 = build_template()
    template2 = copy.copy(template1)
    assert template1 == template2
    assert template1 == build_template()


def test_eq_detects_differences():
    template = build_template()
    assert template != build_template(left_margin=3)
    assert template != build_template(font=get_default_font(13))
    assert template != build_template(tightness=0.1)
    assert template != "template"


def test_unhashable():
    with pytest.raises(TypeError):
        hash(build_template())


def test_copy_templates():
    templates = (build_template(),)
    templates_clone = copy_templates(templates)
    assert templates == templates_clone
    assert templates[0] is not templates_clone[0]


def test_copy_is_independent():
    template = build_template()
    clone = copy.copy(template)
    clone.left_margin = 5
    clone.set_fill(128)
    clone.style = "messy"
    clone.background = PIL.Image.new("L", (10, 10))
    assert template.left_margin == 2
    assert template.fill == 0
    assert template.style == "default"
    assert template.size == (64, 48)
    assert template == build_template()


def test_release_font_resource():
    template = build_template()
    with pytest.warns(DeprecationWarning):
        template.release_font_resource()
    pickle.dumps(template)
    assert template == build_template()


@pytest.mark.parametrize("font", [
    lambda: get_default_font(12),
    lambda: bytes_font(12),
    lambda: FONT_PATH,
    lambda: [get_default_font(12), bytes_font(12)],
], ids=["path-font", "bytes-font", "font-path", "font-list"])
def test_pickle(font):
    # a fallback font built in memory (ImageFont.load_default(size), the
    # obvious choice, needs Pillow 10.1)
    template = build_template(font=font(), font_size=12,
                              fallback_fonts=[latin_font(12)])
    clone = pickle.loads(pickle.dumps(template))
    assert clone == template
    assert clone.size == template.size
    assert clone.font_size == 12
    assert render(clone) == render(template)


def test_pickle_resolved():
    resolved = build_template(font=bytes_font(12)).resolve()
    clone = pickle.loads(pickle.dumps(resolved))
    assert clone.font_size == resolved.font_size
    assert [s.key for s in clone.font_states] == [
        s.key for s in resolved.font_states]


def test_resolve_does_not_mutate():
    template = Template(font=get_default_font(24))
    before = repr(template)
    resolved = template.resolve()
    assert resolved.size == (2480, 3508)
    assert repr(template) == before
    assert template.get_background().size == (2480, 3508)
    assert template == Template(font=get_default_font(24))


def test_resolved_values():
    resolved = build_template(fill=None).resolve()
    assert resolved.size == (64, 48)
    assert resolved.font_size == 12
    assert resolved.line_spacing == 14
    assert resolved.fill == 0
    assert resolved.layout == "flow"
    assert resolved.vertical is False
    assert resolved.antialias is True
    rgb = build_template(background=PIL.Image.new("RGB", (8, 8))).resolve()
    assert rgb.fill == (0, 0, 0)
    assert build_template(line_spacing=None).resolve().line_spacing == 12


def test_style_supplies_sigmas():
    small = build_template(font=get_default_font(12))
    large = build_template(font=get_default_font(24), line_spacing=30)
    for name, info in Template.parameters().items():
        if info["default"] != "style":
            continue
        value = getattr(small, name)
        assert value >= 0
        if name in styles.RELATIVE:
            assert getattr(large, name) == pytest.approx(2 * value), name
        else:
            assert getattr(large, name) == pytest.approx(value), name
    assert build_template(perturb_x_sigma=0.25).perturb_x_sigma == 0.25


def test_styles_differ():
    neat = build_template(style="neat")
    messy = build_template(style="messy")
    names = [name for name, info in Template.parameters().items()
             if info["default"] == "style" and name.endswith("_sigma")]
    assert all(getattr(neat, n) <= getattr(messy, n) for n in names)
    assert any(getattr(neat, n) < getattr(messy, n) for n in names)
    assert render(neat) != render(messy)


@pytest.mark.parametrize("kwargs", [
    dict(font_size_sigma=-1),
    dict(perturb_theta_sigma=-0.1),
    dict(style="bogus"),
    dict(tightness=1.5),
    dict(tightness=-0.1),
    dict(supersample=0),
    dict(supersample=5),
    dict(fatigue=-1),
    dict(typo_rate=-0.5),
    dict(layout="spiral"),
    dict(blend="bogus"),
    dict(fill=(1, 2, 3), ink=(3, 2, 1)),
])
def test_invalid_values(kwargs):
    with pytest.raises(ValueError):
        build_template(**kwargs)


def test_invalid_assignment_keeps_old_value():
    template = build_template(tightness=0.3)
    with pytest.raises(ValueError):
        template.tightness = 2
    with pytest.raises(ValueError):
        template.set_line_spacing_sigma(-1)
    assert template.tightness == 0.3
    assert template == build_template(tightness=0.3)


def test_unknown_keyword():
    with pytest.raises(TypeError):
        build_template(colour="red")


def test_unknown_attribute():
    template = build_template()
    with pytest.raises(AttributeError):
        template.colour = "red"
    with pytest.raises(AttributeError):
        template.colour
    with pytest.raises(AttributeError):
        template.get_colour()


def test_font_is_required():
    with pytest.raises(TypeError):
        Template()
    with pytest.raises(TypeError):
        Template(background=PIL.Image.new("L", (8, 8)))


def test_bad_font():
    with pytest.raises(TypeError):
        build_template(font=12)
    with pytest.raises((FileNotFoundError, OSError)):
        build_template(font=abs_path("fonts", "missing.ttf"))


def test_bad_background():
    with pytest.raises(TypeError):
        build_template(background=(64, 48))


def test_ink_is_an_alias_of_fill():
    assert build_template(ink=128).fill == 128
    assert build_template(fill=128, ink=128).fill == 128


def test_p_background_needs_palette_index():
    background = PIL.Image.new("P", (8, 8))
    with pytest.raises(ValueError):
        build_template(background=background).resolve()
    assert build_template(background=background, fill=1).resolve().fill == 1


def test_parameters():
    params = Template.parameters()
    legacy = ("background", "font", "line_spacing", "fill", "left_margin",
              "top_margin", "right_margin", "bottom_margin", "word_spacing",
              "line_spacing_sigma", "font_size_sigma", "word_spacing_sigma",
              "start_chars", "end_chars", "perturb_x_sigma", "perturb_y_sigma",
              "perturb_theta_sigma", "features")
    for name in legacy:
        assert params[name]["keyword_only"] is False, name
    for name in ("style", "font_size", "fallback_fonts", "antialias",
                 "supersample", "layout", "vertical", "grid_cell",
                 "tightness", "paragraph_spacing", "paragraph_indent",
                 "fatigue", "typo_rate", "ink"):
        assert params[name]["keyword_only"] is True, name
    assert params["line_spacing_sigma"]["default"] == "style"


def test_repr():
    text = repr(build_template(tightness=0.25))
    assert text.startswith("Template(")
    assert "tightness=0.25" in text
