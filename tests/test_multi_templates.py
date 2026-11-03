# coding: utf-8
from multiprocessing import Pool
from typing import *

import numpy as np
import PIL.Image
import PIL.ImageColor

from handright import *
from tests.util import *

WIDTH = 32
HEIGHT = 32
SIZE = (WIDTH, HEIGHT)
SEED = "Handright"


def get_default_templates() -> Tuple[Template, Template]:
    template1 = Template(
        background=PIL.Image.new(mode="RGB", size=SIZE, color="white"),
        left_margin=3,
        top_margin=6,
        right_margin=3,
        bottom_margin=6,
        line_spacing=2,
        font=get_default_font(2),
    )
    template2 = Template(
        background=PIL.Image.new(
            mode="RGB", size=SIZE, color="rgb(0, 128, 255)"
        ),
        left_margin=3,
        top_margin=7,
        right_margin=3,
        bottom_margin=6,
        line_spacing=1,
        font=get_default_font(1),
    )
    return template1, template2


def get_text(length: int = 150) -> str:
    """The start of the long text: 150 chars fill two pages, one of each
    template, and 500 fill three (rendering all of it is slow)."""
    return get_long_text().strip()[:length]


def as_bytes(images) -> List[bytes]:
    return [image.tobytes() for image in images]


def max_difference(images1, images2) -> int:
    images1 = list(images1)
    images2 = list(images2)
    assert len(images1) == len(images2)
    return max(int(np.abs(np.asarray(a, dtype=np.int64)
                          - np.asarray(b, dtype=np.int64)).max())
               for a, b in zip(images1, images2))


def test_one_background():
    text = get_text()
    template = get_default_templates()[0]
    images1 = handwrite(text, template, seed=SEED)
    images2 = handwrite(text, (template,), seed=SEED)
    assert list(images1) == list(images2)


def test_seed():
    text = get_text()
    templates = get_default_templates()
    images1 = list(handwrite(text, templates, seed=SEED))
    images2 = list(handwrite(text, templates, seed=SEED))
    assert len(images1) >= 2
    assert images1 == images2

    images1 = handwrite(text, templates, seed=None)
    images2 = handwrite(text, templates, seed=None)
    assert not list(images1) == list(images2)


def test_mapper():
    text = get_text(500)
    templates = get_default_templates()
    images1 = handwrite(text, templates, seed=SEED)
    with Pool(2) as p:
        images2 = handwrite(text, templates, seed=SEED, mapper=p.map)
    assert as_bytes(images1) == as_bytes(images2)


def test_templates_alternate():
    templates = get_default_templates()
    templates[1].set_background(PIL.Image.new("RGB", (40, 24), "pink"))
    images = list(handwrite(get_text(500), templates, seed=SEED))
    assert len(images) > 2
    for i, image in enumerate(images):
        assert image.size == (SIZE if i % 2 == 0 else (40, 24))


def test_1_image():
    """Without anti-aliasing an L page is exactly the 1-bit page."""
    text = get_text()
    templates = get_default_templates()

    background = PIL.Image.new("L", SIZE, color="white")
    for template in templates:
        template.set_background(background)
        template.set_fill()
        template.antialias = False

    criterion = handwrite(text, templates, seed=SEED)
    criterion = [image.convert("1") for image in criterion]

    background = PIL.Image.new("1", SIZE, color="white")
    for template in templates:
        template.set_background(background)

    assert as_bytes(criterion) == as_bytes(handwrite(text, templates,
                                                     seed=SEED))
    # 1-bit pages never blend, whatever antialias says
    for template in templates:
        template.antialias = True
    assert as_bytes(criterion) == as_bytes(handwrite(text, templates,
                                                     seed=SEED))


def test_l_image():
    """Alpha blending commutes with converting RGB to L (up to rounding)."""
    text = get_text()

    templates = get_default_templates()
    templates[0].set_background(PIL.Image.new("RGB", SIZE, color="yellow"))
    templates[1].set_background(PIL.Image.new("RGB", SIZE, color="black"))
    fill = (120, 100, 0)
    for template in templates:
        template.set_fill(fill)
        template.blend = "normal"
    criterion = handwrite(text, templates, seed=SEED)
    criterion = [image.convert("L") for image in criterion]

    templates[0].set_background(PIL.Image.new("L", SIZE, color="yellow"))
    templates[1].set_background(PIL.Image.new("L", SIZE, color="black"))
    fill = PIL.ImageColor.getcolor("rgb{}".format(fill), mode="L")
    for template in templates:
        template.set_fill(fill)
    images = handwrite(text, templates, seed=SEED)
    assert max_difference(criterion, images) <= 1


def test_l_image_neutral_ink():
    """With grey ink on white paper every blend treats L like RGB."""
    text = get_text()
    for blend in ("normal", "subtractive"):
        for fill in ((0, 0, 0), (128, 128, 128)):
            templates = get_default_templates()
            for template in templates:
                template.set_background(PIL.Image.new("RGB", SIZE, "white"))
                template.set_fill(fill)
                template.blend = blend
            criterion = [image.convert("L")
                         for image in handwrite(text, templates, seed=SEED)]
            for template in templates:
                template.set_background(PIL.Image.new("L", SIZE, "white"))
                template.set_fill(fill[0])
            images = handwrite(text, templates, seed=SEED)
            assert max_difference(criterion, images) <= 1, (blend, fill)


def test_rgba_image():
    """An opaque RGBA page with opaque ink is the RGB page plus alpha."""
    text = get_text()
    for blend in ("normal", "subtractive"):
        templates = get_default_templates()
        fill = (255, 0, 0)
        for template in templates:
            template.set_fill(fill)
            template.blend = blend
        templates[0].set_background(PIL.Image.new("RGB", SIZE, "white"))
        templates[1].set_background(PIL.Image.new("RGB", SIZE, "pink"))
        criterion = handwrite(text, templates, seed=SEED)

        for template in templates:
            template.set_fill(fill + (255,))
        templates[0].set_background(PIL.Image.new("RGBA", SIZE, "white"))
        templates[1].set_background(PIL.Image.new("RGBA", SIZE, "pink"))
        images = list(handwrite(text, templates, seed=SEED))
        for image in images:
            assert image.mode == "RGBA"
            assert image.getchannel("A").getextrema() == (255, 255)
        assert (as_bytes(criterion)
                == as_bytes(image.convert("RGB") for image in images)), blend
