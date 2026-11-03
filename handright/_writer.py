# coding: utf-8
"""Writer habits: document-level traits shared by every line and glyph.

Real handwriting is not independent noise per character. A writer has a
habitual slant, a way horizontal strokes rise (横画上扬), a line tilt and a
way lines bow, a margin that creeps down the page, a character aspect and a
typical gap between characters. These are drawn once per document from the
persona (stable across documents) or else from the seed, and both the
layout and the renderer derive the same values.
"""
import math
from typing import NamedTuple

import numpy as np

from handright._rng import generator

WRITER_STREAM = 2


class Writer(NamedTuple):
    slant: float  # lean of vertical strokes, shear factor (> 0 forward)
    rise: float  # target angle of horizontal strokes, rad (uphill > 0)
    rotation: float  # habitual glyph rotation, rad
    aspect: float  # horizontal scale of every glyph
    gap: float  # 0..1 position inside the style's char gap range
    tilt: float  # line tilt on blank paper, rad (> 0 climbs right)
    arc: float  # line end rises (< 0) or droops (> 0), x ink height
    creep: float  # left margin drift per line, x ink height
    rule_lift: float  # gap above a printed rule, x ink height
    grid_fill: float  # ink height / cell height on grid paper
    grid_bias: tuple  # habitual offset inside grid cells, x cell (x, y)


def writer(entropy: int) -> Writer:
    r = generator(entropy, WRITER_STREAM)
    habit = r.random()
    if habit < 0.5:
        creep = 0.0
    elif habit < 0.85:
        creep = float(r.uniform(0.005, 0.015))
    else:
        creep = -0.008
    return Writer(
        slant=math.tan(math.radians(float(np.clip(r.normal(1.5, 1.5), -3,
                                                  6)))),
        rise=math.radians(float(np.clip(r.normal(5.0, 1.5), 2.0, 8.0))),
        rotation=math.radians(float(r.normal(0.0, 0.8))),
        aspect=float(np.clip(r.normal(0.97, 0.05), 0.88, 1.06)),
        gap=float(r.random()),
        tilt=math.radians(float(r.normal(0.4, 0.6))),
        arc=float(r.normal(0.0, 0.04)),
        creep=creep,
        rule_lift=float(r.uniform(0.03, 0.10)),
        grid_fill=float(r.uniform(0.72, 0.84)),
        grid_bias=(float(r.normal(-0.01, 0.02)), float(r.normal(0.015,
                                                                0.02))),
    )


def habit_entropy(tpl, entropy: int) -> int:
    persona = getattr(tpl, "persona_entropy", None)
    return entropy if persona is None else persona


class AR1(object):
    """Stationary first-order autoregressive process.

    ``sigma`` is the stationary standard deviation, so changing ``rho``
    changes how smooth the sequence is, not how far it wanders.
    """
    __slots__ = ("rho", "value")

    def __init__(self, rho: float, value: float = 0.0) -> None:
        self.rho = rho
        self.value = value

    def step(self, rng: np.random.Generator, sigma: float) -> float:
        if sigma <= 0:
            self.value *= self.rho
            return self.value
        innovation = sigma * math.sqrt(1.0 - self.rho * self.rho)
        self.value = self.rho * self.value + float(rng.normal(0.0,
                                                              innovation))
        return self.value


PENS = {
    # width mm, width contrast gamma, monoline mix, edge softness px,
    # pressure sd, overlap saturation, grain coupling
    "ballpoint": (0.30, 0.5, 0.5, 1.0, 0.10, 1.6, 0.2),
    "gel": (0.35, 0.5, 0.4, 1.1, 0.08, 1.15, 0.1),
    "fountain": (0.38, 0.8, 0.0, 1.3, 0.25, None, 0.08),
    "pencil": (0.45, 0.6, 0.5, 1.5, 0.15, 1.4, 0.6),
}


class Pen(NamedTuple):
    width: float  # line width in page px
    gamma: float
    mono: float
    edge: float
    pressure: float
    saturation: object  # float or None (linear dye)
    grain: float


def pen(name: str, width_mm, dpi: float) -> Pen:
    w, gamma, mono, edge, pressure, sat, grain = PENS[name]
    if width_mm is not None:
        w = float(width_mm)
    return Pen(w * dpi / 25.4, gamma, mono, edge, pressure, sat, grain)
