# coding: utf-8
"""Personal handwriting: learn a writer's own characters from samples.

Typical agent workflow (see ``skills/handright/SKILL.md``)::

    handright hand init ~/my-hand
    handright hand sheet ~/my-hand --chars auto -o sheet.pdf    # print, write
    handright hand ingest ~/my-hand photo.jpg                   # cut cells
    handright hand plan ~/my-hand --target essay.txt            # what next
    handright "正文……" --hand ~/my-hand -o out/

Free-form photos of existing handwriting can be segmented with
``handright hand segment`` and labelled by a multimodal agent.
"""
from handright.hand.profile import (BASELINE, EM, HandProfile, Sample,
                                    compute_stats, estimate_quality,
                                    to_alpha)

__all__ = (
    "HandProfile",
    "Sample",
    "to_alpha",
    "estimate_quality",
    "compute_stats",
    "EM",
    "BASELINE",
)
