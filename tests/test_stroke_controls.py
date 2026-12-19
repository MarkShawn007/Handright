# coding: utf-8
import numpy as np
import pytest
from PIL import Image

from handright import Template, handwrite, _analysis, _fonts
from tests.util import get_default_font


def render(seed=31, **options):
    tpl = Template(background=Image.new("L", (440, 110), 255),
                   font=get_default_font(64), line_spacing=84,
                   left_margin=16, top_margin=6, **options)
    return np.array(next(iter(handwrite("三月三日三", tpl, seed))))


def test_defaults_and_legacy_setters():
    tpl = Template(font=get_default_font(34))
    assert tpl.get_perturb_stretch_sigma() == tpl.get_perturb_thickness_sigma() == 0
    tpl.set_perturb_stretch_sigma(0.1)
    assert tpl.resolve().perturb_stretch_sigma == 0.1
    tpl.set_perturb_stretch_sigma()
    assert tpl.get_perturb_stretch_sigma() == 0
    assert np.array_equal(render(), render(perturb_stretch_sigma=0,
                                          perturb_thickness_sigma=0,
                                          stroke_width=0))


@pytest.mark.parametrize("pen", ["font", "ballpoint", "gel", "fountain", "pencil"])
@pytest.mark.parametrize("option,value", [
    ("perturb_stretch_sigma", 0.09), ("perturb_thickness_sigma", 1.5),
    ("stroke_width", 1), ("stroke_width", 0.5), ("stroke_width", -0.5),
])
def test_stroke_controls_are_reproducible(pen, option, value):
    before = render(pen=pen)
    actual = render(pen=pen, **{option: value})
    assert np.array_equal(actual, render(pen=pen, **{option: value}))
    assert not np.array_equal(actual, before)
    assert np.array_equal(render(pen=pen), before)
    if option == "stroke_width":
        assert (int(before.sum()) - int(actual.sum())) * value > 0
    assert ((actual > 0) & (actual < 255)).any()


@pytest.mark.parametrize("name,value", [
    ("perturb_stretch_sigma", -1), ("perturb_stretch_sigma", float("nan")),
    ("perturb_thickness_sigma", -0.1), ("perturb_thickness_sigma", True),
    ("stroke_width", float("inf")), ("stroke_width", 10000),
])
def test_invalid_stroke_values(name, value):
    with pytest.raises(ValueError, match=name):
        render(**{name: value})


def test_principal_axes():
    for size, angle in [((21, 3), 0), ((3, 21), np.pi / 2), ((1, 1), 0)]:
        bitmap = _fonts.bitmap_from_image("x", Image.new("L", size, 255),
                                          0, 0, 25)
        assert abs(_analysis.principal_angles(bitmap)[0]) == pytest.approx(angle)
