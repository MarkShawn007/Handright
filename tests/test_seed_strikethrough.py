# coding: utf-8
import random

import PIL.Image
import pytest

from handright import Template, handwrite
from tests.util import get_default_font, start_interpreters

SEED = "Handright"
TEXT = "我能吞下玻璃而不伤身体。" * 2


def get_strikethrough_template():
    return Template(
        background=PIL.Image.new(mode="L", size=(64, 64), color="white"),
        left_margin=3,
        top_margin=6,
        right_margin=3,
        bottom_margin=6,
        line_spacing=4,
        font=get_default_font(4),
        font_size_sigma=0,
        strikethrough_probability=1,
    )


def render(seed):
    images = handwrite(TEXT, get_strikethrough_template(), seed=seed)
    return [image.tobytes() for image in images]


def test_same_seed_ignores_global_random_state():
    random.seed(0)
    first = render(SEED)
    random.seed(12345)
    second = render(SEED)
    assert first == second


def test_seeded_handwrite_does_not_touch_global_random_state():
    random.seed(42)
    state = random.getstate()
    render(SEED)
    assert random.getstate() == state


def test_different_seeds_produce_different_output():
    assert render("Handright") != render("handright")


def test_output_stays_random_without_seed():
    assert render(None) != render(None)


def test_punctuation_only_always_finishes():
    tpl = get_strikethrough_template()
    assert list(handwrite(" 。！？ …", tpl, seed=SEED))


def test_process_hash_seed_does_not_change_strokes():
    wait = start_interpreters("""
import sys
from tests.test_seed_strikethrough import get_strikethrough_template, TEXT
from handright import handwrite
tpl = get_strikethrough_template()
tpl.set_perturb_stretch_sigma(0.1)
tpl.set_perturb_thickness_sigma(0.6)
for page in handwrite(TEXT, tpl, seed="笔记"):
    sys.stdout.buffer.write(page.tobytes())
""")
    a, b = wait()
    assert a and a == b


def test_diagonal_controls_and_alpha():
    tpl = Template(background=PIL.Image.new("RGBA", (620, 160), "white"),
                   font=get_default_font(36), line_spacing=55,
                   strikethrough_probability=1, strikethrough_width=1,
                   strikethrough_width_sigma=0, strikethrough_angle_sigma=0,
                   strikethrough_length_sigma=0, ink_depth_sigma=0.2)
    thin = next(iter(handwrite(TEXT, tpl, SEED)))
    tpl.set_strikethrough_width(4)
    thick = next(iter(handwrite(TEXT, tpl, SEED)))
    assert thin.tobytes() != thick.tobytes()
    assert thick.getchannel("A").getextrema() == (255, 255)
    for probability in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            tpl.set_strikethrough_probability(probability)
