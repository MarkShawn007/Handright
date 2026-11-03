# coding: utf-8
"""Tests for handright.hand.profile: the in-memory cache of synthesized
glyphs stays bounded."""
import threading
from typing import NamedTuple

import numpy as np

from handright.hand import profile as profile_mod
from handright.hand.profile import HandProfile


class Glyph(NamedTuple):
    alpha: np.ndarray


def glyphs(kb: int, n: int = 1) -> tuple:
    return tuple(Glyph(np.zeros((kb, 1024), np.uint8)) for _ in range(n))


def test_synth_cache_is_bounded_by_bytes():
    cache = profile_mod._GlyphCache(limit=300 * 1024)
    for i in range(3):
        cache.put(i, glyphs(90))
    assert len(cache) == 3 and cache.bytes <= cache.limit
    assert cache.get(0) is not None  # now the most recently used
    cache.put(3, glyphs(90))  # over the limit: 1, the oldest, goes
    assert cache.get(1) is None
    assert all(cache.get(k) is not None for k in (0, 2, 3))
    assert cache.bytes <= cache.limit
    # replacing an entry counts it once
    before = cache.bytes
    cache.put(3, glyphs(90))
    assert cache.bytes == before and len(cache) == 3
    # empty results (chars that cannot be built) are cached too, cheaply
    cache.put("x", ())
    assert cache.get("x") == ()
    # an entry bigger than the whole cache is not kept
    cache.put("big", glyphs(400))
    assert cache.get("big") is None and cache.bytes <= cache.limit


def test_synth_cache_survives_threads():
    cache = profile_mod._GlyphCache(limit=64 * 1024)

    def work(start: int) -> None:
        for i in range(start, start + 200):
            cache.put(i % 50, glyphs(4))
            cache.get((i * 7) % 50)

    threads = [threading.Thread(target=work, args=(k * 13,))
               for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert cache.bytes <= cache.limit
    assert cache.bytes == sum(cache._size(v[0])
                              for v in cache._data.values())


def test_profiles_use_a_bounded_synth_cache(tmp_path):
    prof = HandProfile(str(tmp_path / "hand"), create=True)
    assert isinstance(prof._synth_cache, profile_mod._GlyphCache)
    assert prof._synth_cache.limit == profile_mod.SYNTH_CACHE_BYTES
    # nothing to build from: the empty answer is cached and served again
    missing = str(tmp_path / "no-such-font.ttf")
    assert prof.synthesized("姐", missing) == ()
    assert len(prof._synth_cache) == 1
    assert prof.synthesized("姐", missing) == () and len(prof._synth_cache) == 1
