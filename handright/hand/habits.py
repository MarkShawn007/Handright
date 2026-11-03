# coding: utf-8
"""Writing habits measured from running text.

Single-character samples teach the shapes; a few written *sentences* teach
how the writer arranges them: how much air they leave between the
characters of a word and between words, how much their characters vary in
size, how far they bob around the line (and whether that wander is smooth or
jittery), whether they sit characters on a line or centre them, and how far
apart their lines are. All lengths are relative to the writer's own
character height, so the habits transfer to any font size.

Typical agent flow::

    session = segment.segment_image(photo, work_dir=w)      # boxes
    # look at contact.png, then transcribe with spaces between words:
    lines = {"L1": "老王 从 学校 骑车 去 上班"}
    report = habits.learn(profile, session, lines)           # stored
"""
import json
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from handright import _text

_KEYS = ("gap", "gap_sd", "word_gap", "word_gap_sd", "size_cv", "aspect",
         "wander", "wander_rho", "align", "pitch")


def _load(session) -> dict:
    if isinstance(session, dict):
        return session
    with open(session, encoding="utf-8") as f:
        return json.load(f)


def _boxes(line: dict) -> List[dict]:
    return [b for b in line.get("boxes", ())
            if b.get("kind", "char") != "skip"]


def _fit(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, float]:
    """Residuals of a robust straight-line fit and its slope."""
    if len(xs) < 3:
        return ys - ys.mean(), 0.0
    keep = np.ones(len(xs), dtype=bool)
    slope = 0.0
    for _ in range(3):
        a = np.polyfit(xs[keep], ys[keep], 1)
        slope = float(a[0])
        resid = ys - np.polyval(a, xs)
        spread = 1.4826 * np.median(np.abs(resid[keep])) + 1e-6
        keep = np.abs(resid) <= 3.0 * spread
        if keep.sum() < 3:
            break
    return resid, slope


def measure(session, lines: Mapping[str, str]) -> dict:
    """Measure habits from a segmentation session and its transcription.

    ``lines`` maps line ids to their text, with a space wherever the writer
    left a word boundary (spaces are optional; without them only the
    overall character gap is measured). Each line's characters must match
    its boxes one to one (after merges/splits); lines that don't are
    skipped and reported.
    """
    data = _load(session)
    within, between, heights, aspects, resid_all = [], [], [], [], []
    lags, bottoms_sd, centers_sd, baselines = [], [], [], []
    used, skipped = [], []
    for line in data.get("lines", ()):
        text = lines.get(line.get("id"))
        if not text:
            continue
        boxes = _boxes(line)
        chars, starts = [], set()
        word = False
        for ch in text:
            if ch.isspace():
                word = True
                continue
            if word and chars:
                starts.add(len(chars))
            word = False
            chars.append(ch)
        if len(chars) != len(boxes):
            skipped.append({"line": line.get("id"), "chars": len(chars),
                            "boxes": len(boxes)})
            continue
        bb = np.array([b["bbox"] for b in boxes], dtype=float)
        cjk = np.array([_text.is_cjk(c) and c not in _text.CJK_PUNCTUATION
                        for c in chars])
        if cjk.sum() < 3:
            skipped.append({"line": line.get("id"), "reason": "too short"})
            continue
        h = float(np.median(bb[cjk, 3] - bb[cjk, 1]))
        if h <= 0:
            continue
        used.append(line.get("id"))
        heights.extend(((bb[cjk, 3] - bb[cjk, 1]) / h).tolist())
        aspects.extend(((bb[cjk, 2] - bb[cjk, 0])
                        / np.maximum(bb[cjk, 3] - bb[cjk, 1], 1)).tolist())
        for i in range(1, len(chars)):
            if not (cjk[i] and cjk[i - 1]):
                continue
            gap = (bb[i, 0] - bb[i - 1, 2]) / h
            (between if i in starts else within).append(gap)
        cx = (bb[cjk, 0] + bb[cjk, 2]) / 2.0
        cy = (bb[cjk, 1] + bb[cjk, 3]) / 2.0
        r_center, _ = _fit(cx, cy)
        r_bottom, _ = _fit(cx, bb[cjk, 3])
        r_center /= h
        r_bottom /= h
        centers_sd.append(float(np.std(r_center)))
        bottoms_sd.append(float(np.std(r_bottom)))
        resid_all.extend(r_center.tolist())
        if len(r_center) >= 4:
            a = r_center - r_center.mean()
            denom = float((a * a).sum())
            if denom > 0:
                lags.append(float((a[1:] * a[:-1]).sum() / denom))
        baselines.append((float(np.median(bb[cjk, 3])), h))
    if not used:
        return {"ok": False, "error": "no line matched its boxes",
                "skipped": skipped}

    def stat(values, fn, default=None):
        return round(float(fn(values)), 4) if len(values) else default

    habits = {
        "gap": stat(within or between, np.median),
        "gap_sd": stat(within or between, np.std),
        "word_gap": (stat(between, np.median) - stat(within, np.median)
                     if within and between else None),
        "word_gap_sd": stat(between, np.std),
        "size_cv": stat(heights, lambda v: np.std(v) / max(np.mean(v),
                                                           1e-6)),
        "aspect": stat(aspects, np.median),
        "wander": stat(resid_all, np.std),
        "wander_rho": stat(lags, np.mean, 0.0),
        "align": ("bottom" if np.mean(bottoms_sd) < 0.8 * np.mean(centers_sd)
                  else "center"),
        "pitch": None,
    }
    if habits["word_gap"] is not None:
        habits["word_gap"] = round(habits["word_gap"], 4)
    if len(baselines) >= 2:
        ys = sorted(baselines)
        pitches = [(b[0] - a[0]) / ((a[1] + b[1]) / 2.0)
                   for a, b in zip(ys, ys[1:])]
        habits["pitch"] = round(float(np.median(pitches)), 3)
    return {"ok": True, "habits": habits, "lines": used,
            "skipped": skipped, "samples": {
                "chars": len(heights), "gaps": len(within),
                "word_gaps": len(between)}}


def merge(old: Optional[Mapping], new: Mapping, weight_old: float,
          weight_new: float) -> dict:
    """Combine habit measurements from several pages by sample weight."""
    if not old:
        return dict(new)
    out = {}
    total = max(weight_old + weight_new, 1e-9)
    for k in _KEYS:
        a, b = old.get(k), new.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            out[k] = round((a * weight_old + b * weight_new) / total, 4)
        else:
            out[k] = b if b is not None else a
    return out


def learn(profile, session, lines: Mapping[str, str]) -> dict:
    """Measure habits and store them in the profile (merged with any
    learned before, weighted by how many characters each page had)."""
    report = measure(session, lines)
    if not report.get("ok"):
        return report
    old = profile.habits()
    n_old = (profile.raw_habits_weight() if old else 0)
    n_new = report["samples"]["chars"]
    profile.set_habits(merge(old, report["habits"], n_old, n_new),
                       n_old + n_new)
    report["stored"] = profile.habits()
    return report


def template_overrides(habits: Mapping, font_size: float,
                       ink_height: float) -> Dict[str, float]:
    """Template parameter values implied by measured habits.

    ``ink_height`` is the writer's typical character height in page px at
    ``font_size``. Only parameters the habits actually determine are
    returned; anything the user sets explicitly still wins.
    """
    h = ink_height
    out: Dict[str, float] = {}
    if habits.get("gap") is not None:
        out["char_gap"] = float(np.clip(habits["gap"], -0.05, 0.8))
        out["tightness"] = 1.0  # measured gaps are ink to ink
    if habits.get("gap_sd") is not None:
        out["word_spacing_sigma"] = float(np.clip(habits["gap_sd"], 0.01,
                                                  0.4)) * h
    if habits.get("word_gap") is not None:
        out["word_gap"] = float(np.clip(habits["word_gap"], 0.0, 1.2))
    if habits.get("size_cv") is not None:
        out["font_size_sigma"] = float(np.clip(habits["size_cv"], 0.015,
                                               0.12)) * font_size
    wander = habits.get("wander")
    if wander is not None:
        rho = float(np.clip(habits.get("wander_rho") or 0.0, 0.0, 0.9))
        sd = float(np.clip(wander, 0.005, 0.12)) * h
        out["baseline_drift_sigma"] = sd * math.sqrt(rho)
        out["line_spacing_sigma"] = sd * math.sqrt(1.0 - rho)
    return out
