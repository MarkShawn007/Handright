# coding: utf-8
"""Training plans: what a writer should put on the next sample sheet.

Everything here returns plain JSON-serialisable data that an agent turns
into a human plan ("write these 64 characters next, then photograph the
sheet"). Nothing is random: the same profile and targets always yield the
same plan.

Priorities, highest first (the tier names used in ``rounds``):

1. ``target``: characters of the target texts, repeated ones by number of
   occurrences; then ``components``: characters whose parts let
   :mod:`handright.hand.synth` build two or more of the missing target
   characters used once; then the remaining target characters;
2. ``symbols``: punctuation, digits and other symbols the targets need
   (plus a small core set of common punctuation and digits);
3. ``variant``: extra samples of frequent characters so repeats differ;
4. ``target_synth``: target characters used once that can already be
   built from parts the writer wrote, or will be once the ``components``
   are written (written for real later, for the best look);
5. ``redo``: rewriting low-quality samples (characters that also have a
   good sample; the others count as missing, see below), at most a third
   of a sheet while new characters remain;
6. ``general``: everyday characters in frequency order.

A character whose only samples are low quality counts as missing when
scheduling, so it is rewritten at the priority of a missing character.

Character frequencies come from ``data/frequency.txt``: counts of the
rwstats news corpus (2017-2019, CC0) restricted to the 8105 characters of
the Table of General Standard Chinese Characters (see
``THIRD_PARTY_NOTICES.md``).
"""
import functools
import hashlib
import json
import math
import os
import unicodedata
from collections import Counter, deque
from typing import (Dict, Iterable, List, NamedTuple, Optional, Sequence,
                    Tuple, Union)

from handright._text import iter_visible_chars

FREQUENCY_BANDS = (100, 500, 1000, 2500, 3500)
MILESTONES = (0.8, 0.9, 0.95, 0.99)
MIN_QUALITY = 0.6
TIERS = ("target", "components", "symbols", "variant", "target_synth",
         "redo", "general")
#: Target characters used once that are checked for synthesis (common
#: ones first); each check costs ~10-80 ms.
SYNTH_LIMIT = 200
#: Careful writing in practice cells, characters per minute.
CHARS_PER_MINUTE = 8

# Common marks and digits worth having in any Chinese hand.
CORE_SYMBOLS = "，。、：；？！“”‘’（）《》…—·0123456789"

_UNKNOWN_RANK = 1 << 30


# -- frequency data -----------------------------------------------------------
class _Freq(NamedTuple):
    chars: Tuple[str, ...]
    rank: Dict[str, int]
    share: Tuple[float, ...]  # fraction of running hanzi text, by rank
    exact: bool  # True: from corpus counts, False: Zipf approximation


def _read_data() -> str:
    try:
        from importlib import resources
        return (resources.files("handright.hand") / "data"
                / "frequency.txt").read_text(encoding="utf-8")
    except (ImportError, AttributeError, OSError, TypeError):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data", "frequency.txt")
        with open(path, encoding="utf-8") as f:
            return f.read()


@functools.lru_cache(maxsize=1)
def _table() -> _Freq:
    chars: List[str] = []
    counts: List[Optional[int]] = []
    total = 0
    seen = set()
    for line in _read_data().splitlines():
        if line.startswith("# total\t"):
            total = int(line.split("\t")[1])
            continue
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        ch = parts[0].strip()
        if len(ch) != 1 or ch in seen:
            continue
        seen.add(ch)
        chars.append(ch)
        counts.append(int(parts[1]) if len(parts) > 1 and parts[1].strip()
                      else None)
    exact = bool(counts) and all(c is not None for c in counts)
    if exact:
        denom = float(max(total, sum(counts)))  # type: ignore[arg-type]
        share = tuple(c / denom for c in counts)  # type: ignore[operator]
    else:  # Zipf: frequency proportional to 1 / rank
        weights = [1.0 / (i + 1) for i in range(len(chars))]
        denom = sum(weights) or 1.0
        share = tuple(w / denom for w in weights)
    return _Freq(tuple(chars), {c: i for i, c in enumerate(chars)}, share,
                 exact)


def frequency() -> List[str]:
    """Simplified Chinese characters, most frequent first (~6500)."""
    return list(_table().chars)


def frequency_rank(char: str) -> Optional[int]:
    """0-based frequency rank of ``char``, or None if it is not listed."""
    return _table().rank.get(char)


# -- helpers ------------------------------------------------------------------
def _profile(profile):
    from handright.hand.profile import HandProfile
    if isinstance(profile, HandProfile):
        return profile
    return HandProfile(profile)


def _texts(texts) -> List[str]:
    if texts is None:
        return []
    if isinstance(texts, str):
        return [texts]
    return [t for t in texts if t]


def _is_hanzi(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x3FFFF
            or cp == 0x3007)


def char_kind(ch: str) -> str:
    """Classify: hanzi, punctuation, symbol, digit, letter or other."""
    if _is_hanzi(ch):
        return "hanzi"
    cat = unicodedata.category(ch)
    return {"P": "punctuation", "S": "symbol", "N": "digit",
            "L": "letter"}.get(cat[0], "other")


def _symbolic(ch: str) -> bool:
    return char_kind(ch) in ("punctuation", "symbol", "digit")


def plannable(ch: str) -> bool:
    """Whether a target character is worth writing on a sheet: not a
    combining mark, variation selector, control, private-use character
    or emoji."""
    if _is_hanzi(ch):
        return True
    cp = ord(ch)
    if cp >= 0x1F000 or 0x2600 <= cp <= 0x27BF or 0xFE00 <= cp <= 0xFE0F:
        return False  # emoji, pictographs, variation selectors
    return unicodedata.category(ch)[0] not in "MZC"


def _count(texts: Sequence[str]) -> Counter:
    counter: Counter = Counter()
    for text in texts:
        counter.update(c for c in iter_visible_chars(
            unicodedata.normalize("NFC", text)) if plannable(c))
    return counter


def _sort_key(occ: Counter):
    rank = _table().rank

    def key(ch: str):
        return (-occ.get(ch, 0), rank.get(ch, _UNKNOWN_RANK), ord(ch))
    return key


def _pct(x: Optional[float]) -> str:
    if x is None:
        return "-"
    if 0.99 <= x < 1.0:
        return "{:.1f}%".format(math.floor(x * 1000) / 10.0)
    if 0.0 < x < 0.01:
        return "<1%"
    return "{:.0f}%".format(math.floor(x * 100) if x < 1 else 100)


def _general(covered: Iterable[str]) -> float:
    t = _table()
    return min(1.0, sum(t.share[t.rank[c]] for c in set(covered)
                        if c in t.rank))


def _low_quality(profile, min_quality: float) -> List[list]:
    out = []
    for ch in sorted(profile.chars()):
        for i, s in enumerate(profile.samples(ch)):
            if s.quality < min_quality:
                out.append([ch, i, round(float(s.quality), 3)])
    out.sort(key=lambda e: (e[2], ord(e[0]), e[1]))
    return out


# -- coverage -----------------------------------------------------------------
def coverage(profile, target_text: Union[str, Sequence[str], None] = None,
             *, min_quality: float = MIN_QUALITY) -> dict:
    """How much of everyday text (and of ``target_text``) the hand covers.

    ``general_text_coverage`` estimates the fraction of hanzi in running
    Chinese text whose characters have at least one sample.
    ``by_frequency_band`` gives, for the most frequent N characters, the
    fraction that have samples. ``target`` is None without a target text.
    """
    profile = _profile(profile)
    t = _table()
    chars = profile.chars()
    bands = {}
    for n in FREQUENCY_BANDS:
        band = t.chars[:n]
        bands["top{}".format(n)] = round(
            sum(1 for c in band if c in chars) / float(len(band)), 4) \
            if band else 0.0
    result = {
        "chars_covered": len(chars),
        "hanzi_covered": sum(1 for c in chars if _is_hanzi(c)),
        "samples": len(profile),
        "by_frequency_band": bands,
        "general_text_coverage": round(_general(chars), 4),
        "frequency_source": "corpus counts" if t.exact
        else "Zipf approximation",
        "target": None,
        "low_quality": _low_quality(profile, min_quality),
    }
    texts = _texts(target_text)
    if texts:
        result["target"] = _target_report(_count(texts), chars)
    return result


def _target_report(occ: Counter, chars) -> dict:
    total = sum(occ.values())
    covered = sum(n for c, n in occ.items() if c in chars)
    hanzi = sum(n for c, n in occ.items() if _is_hanzi(c))
    hanzi_cov = sum(n for c, n in occ.items() if _is_hanzi(c) and c in chars)
    missing = sorted((c for c in occ if c not in chars), key=_sort_key(occ))
    return {
        "unique_chars": len(occ),
        "covered_unique": sum(1 for c in occ if c in chars),
        "occurrences": total,
        "occurrence_coverage": round(covered / float(total), 4)
        if total else 1.0,
        "hanzi_occurrence_coverage": round(hanzi_cov / float(hanzi), 4)
        if hanzi else 1.0,
        "missing": [[c, occ[c]] for c in missing],
    }


# -- planning -----------------------------------------------------------------
class _Item(NamedTuple):
    char: str
    tier: str  # one of TIERS


def _redo_reason(profile, sample) -> str:
    from handright._text import CJK_PUNCTUATION
    import numpy as np
    try:
        alpha = profile.alpha(sample).astype(np.float32) / 255.0
    except OSError:
        return "image file missing"
    em = profile.em
    x0, y0, x1, y1 = sample.box
    reasons = []
    if x0 <= 1 or y0 <= 1 or x1 >= em - 1 or y1 >= em - 1:
        reasons.append("touches the cell border (maybe clipped)")
    if (max(x1 - x0, y1 - y0) / float(em) < 0.25
            and not _symbolic(sample.char)
            and sample.char not in CJK_PUNCTUATION):
        reasons.append("too small")
    solid = alpha[alpha > 0.1]
    if solid.size and float(solid.mean()) < 0.45:
        reasons.append("faint or blurry")
    if alpha.size and float((alpha > 0.5).mean()) > 0.6:
        reasons.append("ink blot / smudged")
    return ", ".join(reasons) or "low quality score"


def _want(goals: Sequence[Tuple[int, int]], rank: int,
          occ: Optional[int] = None) -> int:
    want = 1
    for n, k in goals:
        if rank < n and (occ is None or occ >= k):
            want = max(want, int(k))
    return want


def _reference(reference) -> Tuple[Optional[str], Optional[str]]:
    """``(reference font for synthesis, why there is none)``; None picks
    the installed non-handwriting CJK font, as synthesis itself does."""
    import PIL.ImageFont
    if reference is None:
        try:
            from handright import fontfinder
            info = fontfinder.default_font_info(prefer_handwriting=False)
        except Exception:
            return None, ("no Chinese reference font is installed; "
                          "synthesis needs one to place the parts")
        path, index = info.path, int(info.index)
    elif isinstance(reference, (tuple, list)):
        path, index = os.fspath(reference[0]), int(reference[1])
    else:
        path, index = os.fspath(reference), 0
        head, sep, tail = path.rpartition("#")
        if sep and tail.isdigit() and not os.path.exists(path):
            path, index = head, int(tail)
    try:
        PIL.ImageFont.truetype(path, 32, index=index)
    except (OSError, ValueError):
        return None, "can not open the reference font {}".format(path)
    return (path if index == 0 else "{}#{}".format(path, index)), None


def _labels(synth, char: str, depth: int = 0, out: Optional[set] = None
            ) -> set:
    """``char`` and every component in its decomposition (all levels)."""
    out = set() if out is None else out
    out.add(char)
    tree = synth.decompose(char, 1) if depth < 4 else None
    stack = [tree] if tree is not None else []
    while stack:
        _, kids = stack.pop()
        for kid in kids:
            if isinstance(kid, tuple):
                stack.append(kid)
            elif kid not in out:
                _labels(synth, kid, depth + 1, out)
    return out


def _missing_parts(synth, char: str, parts: set, depth: int = 0
                   ) -> List[str]:
    """Components of ``char`` that no written character contains (the
    char itself when it cannot be split further)."""
    if char in parts:
        return []
    tree = synth.decompose(char, 1) if depth < 4 else None
    if tree is None:
        return [char]
    out: List[str] = []
    stack = [tree]
    while stack:
        _, kids = stack.pop()
        for kid in kids:
            if isinstance(kid, tuple):
                stack.append(kid)
            else:
                out.extend(_missing_parts(synth, kid, parts, depth + 1))
    return out


_CHECKS = ".plan-cache.json"


def _glyph_digest(profile) -> str:
    """Fingerprint of the samples synthesis builds from: printing a
    sheet, learning habits or rendering rewrite profile.json but leave
    it alone, so the cached checks survive them."""
    h = hashlib.sha1()
    for ch in sorted(profile.chars()):
        for s in profile.samples(ch):
            h.update(json.dumps([ch, s.file, list(s.box),
                                 round(s.quality, 4)]).encode("utf-8"))
    return h.hexdigest()


def _load_checks(profile, ref: str, digest: str) -> Dict[str, bool]:
    """Synthesis checks saved by an earlier plan of the same samples
    (``plan`` then ``sheet --chars auto`` check once)."""
    try:
        with open(os.path.join(profile.path, _CHECKS), encoding="utf-8") \
                as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if data.get("glyphs") != digest or data.get("reference") != ref:
        return {}
    return {str(k): bool(v) for k, v in data.get("synthesizable", {}
                                                 ).items()}


def _save_checks(profile, ref: str, digest: str,
                 checks: Dict[str, bool]) -> None:
    path = os.path.join(profile.path, _CHECKS)
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"glyphs": digest, "reference": ref,
                       "synthesizable": checks}, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:  # a read-only profile: just do not cache
        pass


def _synthesis(profile, once: Sequence[str], reference, limit: int,
               soon: Iterable[str] = ()) -> dict:
    """Which target characters used once can be synthesized already
    (``synthesizable``), and ``helpers``: ``[char, unlocked targets]``,
    common characters whose parts would let synthesis build two or more
    of the others (one more if the helper is itself a target), given that
    the characters ``soon`` are written first.

    Only characters whose components all occur in written characters are
    checked with :func:`handright.hand.synth.can_synthesize` (at most
    ``limit``, common first); helpers are chosen greedily from the
    decompositions, so they are a good guess, re-checked next time."""
    out: Dict[str, object] = {
        "available": False, "reason": None, "reference": None,
        "checked": 0, "unchecked": 0, "synthesizable": [], "helpers": []}
    try:
        from handright.hand import synth
    except ImportError:  # pragma: no cover - optional module
        out["reason"] = "synthesis is not available"
        return out
    ref, reason = _reference(reference)
    if ref is None:
        out["reason"] = reason
        return out
    out["available"] = True
    out["reference"] = ref
    rank = _table().rank

    def order(c: str):
        return rank.get(c, _UNKNOWN_RANK), ord(c)

    written = profile.chars()
    parts: set = set()
    for w in written:
        _labels(synth, w, 0, parts)
    pool = sorted(once, key=order)
    needs = {c: set(_missing_parts(synth, c, parts)) for c in pool}
    plausible = [c for c in pool if not needs[c]]
    checked = plausible[:max(int(limit), 0)]
    out["checked"] = len(checked)
    out["unchecked"] = len(plausible) - len(checked)
    digest = _glyph_digest(profile)
    known = _load_checks(profile, ref, digest)
    fresh = {c: synth.can_synthesize(profile, c, reference=ref)
             for c in checked if c not in known}
    if fresh:
        known.update(fresh)
        _save_checks(profile, ref, digest, known)
    ok = [c for c in checked if known[c]]
    out["synthesizable"] = ok
    # helpers: common chars holding every part 2+ targets still miss
    # once the ``soon`` chars are written
    soon = set(soon) - set(written)
    for c in soon:
        _labels(synth, c, 0, parts)
    needs = {t: set(_missing_parts(synth, t, parts)) for t, n in
             needs.items() if n}
    needs = {t: n for t, n in needs.items() if n and n != {t}}
    if not needs:
        return out
    wanted = set().union(*needs.values())
    targets = set(pool)
    have: Dict[str, set] = {}
    for c in list(_table().chars[:3000]) + pool:
        if c in written or c in soon or c in have or not _is_hanzi(c):
            continue
        labels = _labels(synth, c)
        if labels & wanted:
            have[c] = labels
    left = set(needs)
    while have:
        # writing a target helper serves the target anyway: it must
        # unlock one more, any other helper two
        gain = {h: sum(1 for t in left if t != h and needs[t] <= labels)
                + (h in targets) for h, labels in have.items()}
        best = max(sorted(have, key=order), key=lambda h: gain[h])
        if gain[best] < 2:
            break
        done = sorted((t for t in left if t != best
                       and needs[t] <= have[best]), key=order)
        out["helpers"].append([best, "".join(done)])
        left -= set(done)
        left.discard(best)
        del have[best]
    return out


def make_plan(profile, target_texts: Union[str, Sequence[str]] = (), *,
              batch: int = 80, max_rounds: int = 6,
              variant_goals: Sequence[Tuple[int, int]] = ((50, 3), (300, 2)),
              include_punctuation: bool = True,
              min_quality: float = MIN_QUALITY, synthesis: bool = True,
              reference=None, synth_limit: int = SYNTH_LIMIT) -> dict:
    """Plan the next sample sheets for ``profile`` (a HandProfile or path).

    ``variant_goals`` maps "the N most frequent characters" to a number of
    samples wanted: by general frequency, and by occurrences in the targets
    (where a character must occur at least that many times). Each round is
    one sheet of up to ``batch`` characters; a character appears at most
    once per round, so its variants are spread over sheets.

    With ``synthesis`` (and a ``reference`` font, by default the installed
    non-handwriting CJK font) target characters used once are checked
    (at most ``synth_limit``, common ones first): those that can be built
    from parts the writer wrote move to the ``target_synth`` tier, and the
    others are ordered to supply missing components first.
    """
    if batch < 1 or max_rounds < 1:
        raise ValueError("batch and max_rounds must be at least 1")
    profile = _profile(profile)
    t = _table()
    texts = _texts(target_texts)
    occ = _count(texts)
    key = _sort_key(occ)
    report = coverage(profile, texts or None, min_quality=min_quality)
    covered = set(profile.chars())

    good: Dict[str, int] = {}
    bad: List[Tuple[str, int, object]] = []
    for ch in sorted(covered):
        for i, s in enumerate(profile.samples(ch)):
            if s.quality >= min_quality:
                good[ch] = good.get(ch, 0) + 1
            else:
                bad.append((ch, i, s))

    def wanted(ch: str) -> bool:
        return include_punctuation or char_kind(ch) in ("hanzi", "letter")

    items: List[_Item] = []
    scheduled = set()

    def first(ch: str, tier: str) -> None:
        if ch not in scheduled and not good.get(ch):
            scheduled.add(ch)
            items.append(_Item(ch, tier))

    # 1. target hanzi: repeated ones, then characters that supply parts
    # for several others, then the rest
    by_occ = sorted(occ, key=key)
    missing = [c for c in by_occ if _is_hanzi(c) and not good.get(c)]
    synth_info = None
    deferred: set = set()  # synthesized for now, written late
    helpers: List[list] = []
    if synthesis and len(missing) > batch:  # else one sheet writes all
        synth_info = _synthesis(
            profile, [c for c in missing if occ[c] == 1 and c not in covered],
            reference, synth_limit,
            soon=[c for c in missing if occ[c] >= 2 or c in covered])
        deferred = set(synth_info["synthesizable"])
        helpers = synth_info["helpers"]
        for _, unlocked in helpers:
            deferred.update(unlocked)
    for ch in missing:  # repeated, or only written badly so far
        if occ[ch] >= 2 or ch in covered:
            first(ch, "target")
    for ch, _ in helpers:
        first(ch, "target" if ch in occ else "components")
    for ch in missing:
        if ch not in deferred:
            first(ch, "target")
    # 2. target symbols (+ core marks and digits)
    for ch in by_occ:
        if not _is_hanzi(ch) and wanted(ch):
            first(ch, "symbols")
    if include_punctuation:
        for ch in CORE_SYMBOLS:
            first(ch, "symbols")

    # 3. variants of frequent chars that are (or will be) covered
    target_rank = {c: i for i, c in enumerate(by_occ)}
    need: Dict[str, Tuple[int, int]] = {}
    for ch in set(good) | scheduled:
        if not wanted(ch):
            continue
        want = _want(variant_goals, t.rank.get(ch, _UNKNOWN_RANK))
        if ch in target_rank:
            want = max(want, _want(variant_goals, target_rank[ch], occ[ch]))
        have = good.get(ch, 0)
        if want > max(have, 1):
            need[ch] = (have, want)
    order = sorted(need, key=key)
    variants_needed = [[c, need[c][0], need[c][1]] for c in order]
    extra = {c: need[c][1] - need[c][0] - (c in scheduled) for c in order}
    for k in range(1, max(extra.values(), default=0) + 1):
        items.extend(_Item(c, "variant") for c in order if extra[c] >= k)

    # 4. target chars that synthesis already covers
    for ch in missing:
        if ch in deferred:
            first(ch, "target_synth")

    # 5. redo: every low-quality sample not rewritten by an earlier tier
    # (before the general list, which would push it out of reach)
    bad.sort(key=lambda e: (key(e[0]), e[1]))
    redo = [[ch, i, _redo_reason(profile, s)] for ch, i, s in bad]
    redo_reasons = [r[2] for r in redo]
    for ch, _, _ in bad:
        if ch not in scheduled and wanted(ch):
            scheduled.add(ch)
            items.append(_Item(ch, "redo"))

    # 6. general frequency order
    for ch in t.chars:
        first(ch, "general")

    rounds = _rounds(items, batch, max_rounds, occ, covered)
    next_batch = rounds[0]["chars"] if rounds else []
    milestones = _milestones(covered)
    target_items = sum(1 for it in items
                       if it.tier in ("target", "components")
                       or (it.tier == "symbols" and it.char in occ))
    synth_report = _synth_report(synth_info, occ, covered, by_occ, batch)
    minutes = int(math.ceil(batch / float(CHARS_PER_MINUTE))) + 2
    estimate = {
        "sheets_for_target": -(-target_items // batch) if texts else None,
        "sheets_for_target_all": -(-(target_items + len(deferred))
                                   // batch) if texts else None,
        "minutes_per_sheet": minutes,
        "chars_per_minute": CHARS_PER_MINUTE,
    }
    plan = {
        "profile": profile.path,
        "coverage": report,
        "synthesis": synth_report,
        "rounds": rounds,
        "next_batch": next_batch,
        "next_sheet": _next_sheet(rounds, minutes),
        "redo": redo,
        "variants_needed": variants_needed,
        "milestones": milestones,
        "estimate": estimate,
        "settings": {"batch": batch, "max_rounds": max_rounds,
                     "variant_goals": [list(g) for g in variant_goals],
                     "include_punctuation": include_punctuation,
                     "min_quality": min_quality, "synthesis": synthesis,
                     "synth_limit": synth_limit},
    }
    plan["summary"] = _summary(report, len(next_batch), target_items,
                               batch, len(redo), milestones, synth_report,
                               rounds[0] if rounds else None, minutes)
    plan["tips"], plan["tips_zh"] = _tips(
        redo_reasons, bool(synth_report["synthesizable"]
                           or synth_report["helpers"]))
    return plan


def _synth_report(info: Optional[dict], occ: Counter, covered: set,
                  by_occ: Sequence[str], batch: int) -> dict:
    """What synthesis does for the target, for the plan's readers."""
    if info is None:
        reason = ("no target text" if not occ else
                  "the missing target characters fit on one sheet"
                  if any(_is_hanzi(c) and c not in covered for c in occ)
                  else "no missing target characters")
        return {"available": None, "reason": reason, "reference": None,
                "checked": 0, "unchecked": 0, "synthesizable": "",
                "helpers": [], "target_occurrence_coverage": None}
    now = set(info["synthesizable"])
    total = sum(occ.values())
    own = sum(n for c, n in occ.items() if c in covered or c in now)
    return {
        "available": info["available"], "reason": info["reason"],
        "reference": info["reference"], "checked": info["checked"],
        "unchecked": info["unchecked"],
        "synthesizable": "".join(c for c in by_occ if c in now),
        "helpers": [{"char": h, "unlocks": u} for h, u in info["helpers"]],
        "target_occurrence_coverage": round(own / float(total), 4)
        if total else None,
    }


def _next_sheet(rounds: List[dict], minutes: int) -> Optional[dict]:
    if not rounds:
        return None
    r = rounds[0]
    return {"chars": "".join(r["chars"]), "count": len(r["chars"]),
            "by_tier": r["by_tier"], "why": r["why"], "why_zh": r["why_zh"],
            "minutes": minutes}


def compact(plan: dict) -> dict:
    """``plan`` for an agent's context window: long lists are cut (their
    ``*_total`` counts stay) and rounds lose ``items`` (``by_tier`` says
    the same, shorter)."""
    result = dict(plan)
    cov = dict(plan["coverage"])
    cov["low_quality_total"] = len(cov["low_quality"])
    cov["low_quality"] = cov["low_quality"][:20]
    if cov.get("target"):
        target = dict(cov["target"])
        target["missing_total"] = len(target["missing"])
        target["missing"] = target["missing"][:150]
        cov["target"] = target
    result["coverage"] = cov
    result["rounds"] = [{k: v for k, v in r.items() if k != "items"}
                        for r in plan["rounds"]]
    result["redo_total"] = len(plan["redo"])
    result["redo"] = plan["redo"][:40]
    result["variants_needed_total"] = len(plan["variants_needed"])
    result["variants_needed"] = plan["variants_needed"][:60]
    result["truncated"] = ("long lists are cut (see the *_total counts); "
                           "the full plan has every entry")
    return result


def next_chars(profile, target_texts: Union[str, Sequence[str]] = (),
               batch: int = 80, **kwargs) -> List[str]:
    """Characters for the next sample sheet (``--chars auto``); keyword
    arguments go to :func:`make_plan`."""
    return make_plan(profile, target_texts, batch=batch, max_rounds=1,
                     **kwargs)["next_batch"]


def _rounds(items: List[_Item], batch: int, max_rounds: int, occ: Counter,
            covered: set) -> List[dict]:
    t = _table()
    total_occ = sum(occ.values())
    covered = set(covered)
    occ_cov = sum(n for c, n in occ.items() if c in covered)
    general = _general(covered)
    queue = deque(items)
    rounds = []
    # rewrites fill at most a third of a sheet while new characters are
    # left, so a profile with many weak samples still grows
    redo_cap = max(1, -(-batch // 3))
    fresh = sum(1 for it in items if it.tier != "redo")
    while queue and len(rounds) < max_rounds:
        cur: List[_Item] = []
        seen = set()
        carry: List[_Item] = []
        n_redo = 0
        while queue and len(cur) < batch:
            it = queue.popleft()
            if it.char in seen:
                carry.append(it)  # one sample of a char per sheet
            elif it.tier == "redo" and n_redo >= redo_cap and fresh:
                carry.append(it)  # the next sheet's share
            else:
                seen.add(it.char)
                cur.append(it)
                if it.tier == "redo":
                    n_redo += 1
                else:
                    fresh -= 1
        queue.extendleft(reversed(carry))
        before = occ_cov / float(total_occ) if total_occ else None
        for it in cur:
            if it.char not in covered:
                covered.add(it.char)
                occ_cov += occ.get(it.char, 0)
                if it.char in t.rank:
                    general += t.share[t.rank[it.char]]
        after = occ_cov / float(total_occ) if total_occ else None
        counts = Counter(it.tier for it in cur)
        why, why_zh = _why(counts, before, after)
        by_tier: Dict[str, str] = {}
        for it in cur:
            by_tier[it.tier] = by_tier.get(it.tier, "") + it.char
        rounds.append({
            "round": len(rounds) + 1,
            "chars": [it.char for it in cur],
            "items": [[it.char, it.tier] for it in cur],
            "by_tier": by_tier,
            "counts": {k: counts.get(k, 0) for k in TIERS},
            "why": why,
            "why_zh": why_zh,
            "coverage_after": {
                "target": None if after is None else round(after, 4),
                "general": round(min(general, 1.0), 4)},
        })
    return rounds


def _why(counts: Counter, before: Optional[float], after: Optional[float]
         ) -> Tuple[str, str]:
    en, zh = [], []
    if counts["target"]:
        move = ""
        if before is not None and after is not None:
            move = " (target coverage {} -> {})".format(_pct(before),
                                                      _pct(after))
        en.append("{} characters from the target text{}".format(
            counts["target"], move))
        zh.append("目标文本中的 {} 个字{}".format(
            counts["target"], move.replace("target coverage", "目标覆盖率")
            .replace(" (", "（").replace(")", "）")))
    if counts["components"]:
        en.append("{} common characters that supply parts for building "
                  "other missing characters".format(counts["components"]))
        zh.append("{} 个常用字（提供偏旁部件，用来拼出其他缺的字）".format(
            counts["components"]))
    if counts["symbols"]:
        en.append("{} punctuation marks, digits and symbols".format(
            counts["symbols"]))
        zh.append("{} 个标点、数字和符号".format(counts["symbols"]))
    if counts["variant"]:
        en.append("{} extra variants of frequent characters so repeats "
                  "differ".format(counts["variant"]))
        zh.append("{} 个高频字的额外写法（让重复的字不完全一样）".format(
            counts["variant"]))
    if counts["target_synth"]:
        en.append("{} target characters that are already built from your "
                  "parts, written for real now".format(
                      counts["target_synth"]))
        zh.append("{} 个目前靠部件拼出的目标字，这次亲手写".format(
            counts["target_synth"]))
    if counts["general"]:
        en.append("{} common characters in frequency order".format(
            counts["general"]))
        zh.append("按字频补充 {} 个常用字".format(counts["general"]))
    if counts["redo"]:
        en.append("{} low-quality samples to rewrite".format(counts["redo"]))
        zh.append("重写 {} 个质量偏低的样本".format(counts["redo"]))
    return "; ".join(en) + ".", "；".join(zh) + "。"


def _milestones(covered: set) -> dict:
    """New characters (in frequency order) needed to reach each share of
    everyday text; None if the frequency list cannot get there."""
    t = _table()
    cov = _general(covered)
    out = {}
    added = 0
    i = 0
    for goal in MILESTONES:
        while cov < goal and i < len(t.chars):
            if t.chars[i] not in covered:
                cov += t.share[i]
                added += 1
            i += 1
        out["general_{}".format(int(round(goal * 100)))] = \
            added if cov >= goal else None
    return out


def _summary(report: dict, n_next: int, target_items: int, batch: int,
             n_redo: int, milestones: dict, synth: dict,
             first: Optional[dict], minutes: int) -> dict:
    general = report["general_text_coverage"]
    en: List[str] = []
    zh: List[str] = []
    if not report["samples"]:
        en.append("The hand has no samples yet.")
        zh.append("字库里还没有样本。")
    else:
        en.append("The hand has {} characters ({} samples), about {} of "
                  "everyday Chinese text.".format(
                      report["chars_covered"], report["samples"],
                      _pct(general)))
        zh.append("字库已有 {} 个字（{} 个样本），约覆盖日常中文的 {}。".format(
            report["chars_covered"], report["samples"], _pct(general)))
    target = report["target"]
    if target:
        missing = len(target["missing"])
        en.append("The target text has {} characters ({} distinct); {} of it "
                  "is covered and {} distinct characters are missing.".format(
                      target["occurrences"], target["unique_chars"],
                      _pct(target["occurrence_coverage"]), missing))
        zh.append("目标文本共 {} 字（{} 个不同的字），已覆盖 {}，还缺 {} 个字。"
                  .format(target["occurrences"], target["unique_chars"],
                          _pct(target["occurrence_coverage"]), missing))
        n_synth = len(synth.get("synthesizable") or "")
        if n_synth:
            en.append("{} of the missing characters can already be built "
                      "from parts the writer wrote (with them {} of the "
                      "text is in the writer's hand); they are written last."
                      .format(n_synth,
                              _pct(synth["target_occurrence_coverage"])))
            zh.append("其中 {} 个字已能用写过的部件拼出（算上它们，{} 的文字是"
                      "本人笔迹），排在最后再写。".format(
                          n_synth, _pct(synth["target_occurrence_coverage"])))
        helpers = synth.get("helpers") or []
        if helpers:
            unlocked = sum(len(h["unlocks"]) for h in helpers)
            chars = "".join(h["char"] for h in helpers)
            en.append("Writing {} ({} characters that supply parts) lets "
                      "{} more be built from parts.".format(
                          chars, len(helpers), unlocked))
            zh.append("先写 {}（{} 个提供部件的字），就能再拼出 {} 个字。"
                      .format(chars, len(helpers), unlocked))
        if target_items:
            sheets = max(1, -(-target_items // batch))
            en.append("About {} sheet{} of {} characters would cover the "
                      "rest of the target.".format(
                          sheets, "s" if sheets > 1 else "", batch))
            zh.append("大约 {} 张（每张 {} 字）就能写完目标文本所需的字。".format(
                sheets, batch))
    goal = next(((k, v) for k, v in sorted(milestones.items())
                 if v), None)
    if goal:
        share = goal[0].split("_")[1] + "%"
        en.append("{} more common characters would reach {} of everyday "
                  "text.".format(goal[1], share))
        zh.append("再写 {} 个常用字可覆盖日常中文的 {}。".format(goal[1], share))
    if n_next:
        en.append("Next sheet: {} characters (about {} minutes).".format(
            n_next, minutes))
        zh.append("下一张练习纸：{} 个字（约 {} 分钟）。".format(n_next, minutes))
        helpers = (first or {}).get("by_tier", {}).get("components")
        if helpers:
            en.append("It includes {} that supply missing parts.".format(
                helpers))
            zh.append("其中 {} 用来提供缺少的部件。".format(helpers))
    if n_redo:
        en.append("{} sample{} look{} poor; rewrite or remove {}.".format(
            n_redo, *(("s", "", "them") if n_redo > 1 else ("", "s", "it"))))
        zh.append("有 {} 个样本质量偏低，建议重写或删除。".format(n_redo))
    return {"en": " ".join(en), "zh": "".join(zh)}


_TIPS = (
    ("Use the pen you normally write with (a black 0.5 mm gel pen scans "
     "best) and keep it for every sheet so stroke weight stays consistent.",
     "用平时写字的笔（黑色 0.5 mm 中性笔扫描效果最好），每张都用同一支，"
     "笔画粗细才一致。"),
    ("Write at your normal speed and size: no tracing, no calligraphy. The "
     "goal is your everyday hand.",
     "按平时的速度和大小写，不要描字，也不要刻意写成书法，要的就是日常的字。"),
    ("Keep each character inside its cell with a small margin; put "
     "punctuation where you naturally would (a comma sits low-left).",
     "每个字写在格子里，四周稍留空白；标点写在习惯的位置（逗号偏左下）。"),
    ("Photograph in even daylight without shadows, phone parallel to the "
     "page and every corner marker in frame, or scan at 300 dpi.",
     "在均匀的自然光下拍照，避免阴影，手机与纸面平行，所有角上的定位标记都要"
     "拍进去；也可以 300 dpi 扫描。"),
    ("Write repeated characters fresh each time instead of copying the "
     "previous one; spreading sheets over a few days varies them naturally.",
     "同一个字要多写时，每次都重新自然地写，不要照着上一个临摹；"
     "分几天写会更自然。"),
    ("After each import, look over the contact sheet and remove samples "
     "that were cut wrongly or are smudged.",
     "每次导入后看一遍样本总览图，删掉切错或弄脏的样本。"),
)

_REASON_TIPS = (
    ("border", "Some samples touch the cell border: write a little smaller "
               "and keep clear of the lines.",
     "有些字碰到了格子边框：写小一点，别压线。"),
    ("small", "Some characters are very small: fill about 70-80% of the "
              "cell.",
     "有些字写得太小：大约占格子的七八成为宜。"),
    ("faint", "Some samples are faint: use a darker pen, press a little "
              "harder or photograph in brighter light.",
     "有些字太淡：换颜色深一点的笔、稍用力，或在更亮的光线下拍。"),
    ("blot", "Some samples look smudged: let the ink dry before touching "
             "the page and make sure the photo is in focus.",
     "有些字像墨团：等墨迹干了再碰纸面，拍照时注意对焦。"),
    ("missing", "Some sample images are missing from the profile folder: "
                "rewrite those characters.",
     "字库文件夹里缺少部分样本图片：请重写这些字。"),
)


_SYNTH_TIP = (
    "Plan again after every sheet: each new character also brings parts "
    "that let more characters be built, so the list gets shorter.",
    "每写完一张就重新生成计划：新写的字也带来了部件，能拼出更多字，"
    "要写的字会越来越少。")


def _tips(reasons: Sequence[str], synthesis: bool = False
          ) -> Tuple[List[str], List[str]]:
    joined = " ".join(reasons)
    en: List[str] = []
    zh: List[str] = []
    for word, tip_en, tip_zh in _REASON_TIPS:
        if word in joined:
            en.append(tip_en)
            zh.append(tip_zh)
    if synthesis:
        en.append(_SYNTH_TIP[0])
        zh.append(_SYNTH_TIP[1])
    for tip_en, tip_zh in _TIPS:
        en.append(tip_en)
        zh.append(tip_zh)
    return en, zh
