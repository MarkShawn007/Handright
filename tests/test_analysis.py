# coding: utf-8
import numpy as np

from handright import _analysis, _fonts


def _square(x0, y0, size=12):
    mask = np.zeros((size, size), np.uint8)
    mask[2:-2, 2:-2] = 255
    return _fonts.Component(mask, x0, y0, x0 + size / 2.0, y0 + size / 2.0,
                            int((mask > 0).sum()))


def test_groups_with_fractional_origins():
    # hand samples sit at fractional offsets; overlapping dilated masks
    # must still be compared over the same pixels
    for dx, joined in ((0.3, True), (0.5, True), (0.7, True),
                       (13.4, False), (13.6, False)):
        comps = (_square(0.6, 0.2), _square(dx, 0.7))
        bitmap = _fonts.GlyphBitmap("口", 0.0, 0.0, 30, 30, 30.0, comps,
                                    1.0, {})
        ids, pivots = _analysis.groups(bitmap, stroke=4.0)
        assert len(ids) == 2
        assert (ids[0] == ids[1]) == joined
