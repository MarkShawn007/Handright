# coding: utf-8
"""Handwriting style presets.

A style supplies the value of every randomness parameter of a
:class:`handright.Template` left as ``None``, plus internal knobs of the
writer model. Lengths are multiples of the font size so a style looks the
same at any resolution; angles are in radians; the rest are ratios.

The magnitudes follow the variance budget of ``docs/dev/realism-spec.md``:
each statistic (size, rotation, gaps, baseline, ...) has one owner and a
target spread per preset, and most of it comes from correlated processes
rather than independent noise per character.
"""
from typing import Dict, Mapping

# Parameters whose style values are multiples of the font size (pixels).
RELATIVE = frozenset((
    "line_spacing_sigma",
    "font_size_sigma",
    "word_spacing_sigma",
    "perturb_x_sigma",
    "perturb_y_sigma",
    "warp_sigma",
    "baseline_drift_sigma",
    "left_margin_sigma",
))

_NEAT = dict(
    line_spacing_sigma=0.012,  # white vertical noise per char
    font_size_sigma=0.03,  # total size spread (CV)
    word_spacing_sigma=0.025,  # total gap spread
    perturb_x_sigma=0.005,  # component jitter
    perturb_y_sigma=0.005,
    perturb_theta_sigma=0.014,
    char_rotation_sigma=0.014,  # total glyph rotation
    slant_sigma=0.012,
    warp_sigma=0.004,
    ink_depth_sigma=0.032,  # per-glyph ink log-sd
    baseline_drift_sigma=0.018,  # correlated vertical wander per char
    line_tilt_sigma=0.0035,  # per-line tilt (AR process)
    left_margin_sigma=0.034,
    tightness=0.4,
    fatigue=0.07,  # speed gain over a long text
    speed=0.05,  # writing speed (0 careful .. 1 rushed)
    correction_rate=1.0,  # crossed-out slips per 1000 characters
    grid_offset_sigma=0.021,  # x cell
    # internal knobs
    fatigue_length=4000.0,
    complexity_gamma=0.18,
    line_bow=0.02,
    line_pitch_sigma=0.02,
    rise_sigma=0.014,
    squeeze_p=0.7,
    squeeze_p_other=0.05,
    right_edge_sigma=0.10,
    correction_cap=2.0,
    allograph_count=2.0,
    allograph_strength=0.03,
    taper_p=0.25,
    correction_mix=(0.40, 0.10, 0.15, 0.20, 0.0, 0.15),
    char_gap_lo=0.12,
    char_gap_hi=0.20,
    branch_density_sigma=0.05,
)

_CASUAL = dict(
    line_spacing_sigma=0.016,
    font_size_sigma=0.045,
    word_spacing_sigma=0.04,
    perturb_x_sigma=0.007,
    perturb_y_sigma=0.007,
    perturb_theta_sigma=0.021,
    char_rotation_sigma=0.021,
    slant_sigma=0.017,
    warp_sigma=0.007,
    ink_depth_sigma=0.04,
    baseline_drift_sigma=0.025,
    line_tilt_sigma=0.0052,
    left_margin_sigma=0.047,
    tightness=0.5,
    fatigue=0.12,
    speed=0.3,
    correction_rate=3.0,
    grid_offset_sigma=0.03,
    fatigue_length=1500.0,
    complexity_gamma=0.22,
    line_bow=0.03,
    line_pitch_sigma=0.03,
    rise_sigma=0.0175,
    squeeze_p=0.7,
    squeeze_p_other=0.08,
    right_edge_sigma=0.15,
    correction_cap=4.0,
    allograph_count=3.0,
    allograph_strength=0.04,
    taper_p=0.45,
    correction_mix=(0.35, 0.20, 0.15, 0.10, 0.0, 0.20),
    char_gap_lo=0.10,
    char_gap_hi=0.18,
    branch_density_sigma=0.06,
)

_MESSY = dict(
    line_spacing_sigma=0.023,
    font_size_sigma=0.06,
    word_spacing_sigma=0.06,
    perturb_x_sigma=0.013,
    perturb_y_sigma=0.013,
    perturb_theta_sigma=0.035,
    char_rotation_sigma=0.035,
    slant_sigma=0.026,
    warp_sigma=0.010,
    ink_depth_sigma=0.052,
    baseline_drift_sigma=0.036,
    line_tilt_sigma=0.0087,
    left_margin_sigma=0.06,
    tightness=0.65,
    fatigue=0.13,
    speed=0.55,
    correction_rate=6.0,
    grid_offset_sigma=0.042,
    fatigue_length=700.0,
    complexity_gamma=0.26,
    line_bow=0.04,
    line_pitch_sigma=0.04,
    rise_sigma=0.0227,
    squeeze_p=0.7,
    squeeze_p_other=0.12,
    right_edge_sigma=0.20,
    correction_cap=6.0,
    allograph_count=3.0,
    allograph_strength=0.05,
    taper_p=0.65,
    correction_mix=(0.30, 0.25, 0.15, 0.08, 0.0, 0.22),
    char_gap_lo=0.07,
    char_gap_hi=0.15,
    branch_density_sigma=0.08,
)

# order of correction_mix: confusable, partial, anticipation, caret,
# (reserved), retrace

STYLES: Dict[str, Dict[str, float]] = {
    # casual, but no slips unless asked for: a plain Template should write
    # exactly the text it was given
    "default": dict(_CASUAL, correction_rate=0.0),
    "neat": _NEAT,
    "casual": _CASUAL,
    "messy": _MESSY,
    "rushed": dict(_MESSY, speed=0.72, fatigue=0.18, fatigue_length=500.0),
}


def names():
    return tuple(STYLES)


def value(style: str, name: str) -> float:
    """Raw style value (internal knobs included)."""
    try:
        values: Mapping[str, float] = STYLES[style]
    except KeyError:
        raise ValueError("unknown style {!r}, choose from {}".format(
            style, ", ".join(STYLES))) from None
    return values.get(name, STYLES["default"][name])


def resolve(style: str, name: str, font_size: float) -> float:
    v = value(style, name)
    if name in RELATIVE:
        return v * font_size
    return v
