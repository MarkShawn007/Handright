# coding: utf-8
"""Turn a photo or scan of a filled sample sheet into profile samples.

:func:`ingest_photo` finds the ArUco markers printed by
:mod:`handright.hand.sheet`, reads the sheet id, rectifies the page,
flattens the lighting, removes the light printed grid (*dropout*), cuts
every cell and adds the written characters to the profile::

    report = ingest_photo("~/my-hand", "photo.jpg", debug_dir="review/")
    report["added"], report["flagged"], report["review_image"]

Every function returns plain JSON-serialisable data so an agent can run it
from a CLI, then verify the result by looking at the review images.
"""
import os
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import PIL.ImageOps

from handright.hand import sheet as _sheet
from handright.hand.profile import HandProfile, estimate_quality

# Ink darkness (0 = paper, 255 = black) is mapped to coverage with a ramp
# that starts just above the measured darkness of the printed grid lines.
_RAMP_WIDTH = 80
# Fraction of the cell side that blobs may be apart and still belong to
# one character (radical gaps are much smaller).
_GROUP_RADIUS = 0.1


class Marker(NamedTuple):
    id: int
    corners: np.ndarray  # (4, 2) float32, clockwise from the marker's TL

    @property
    def center(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    @property
    def side(self) -> float:
        c = self.corners
        return float(np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1)))


# -- loading -----------------------------------------------------------------
def load_image(image) -> np.ndarray:
    """RGB uint8 array from a path, Pillow image or array, with the EXIF
    orientation applied."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[..., :3]
        return np.ascontiguousarray(arr.astype(np.uint8))
    if isinstance(image, PIL.Image.Image):
        image = PIL.ImageOps.exif_transpose(image)
    else:
        path = os.path.expanduser(os.fspath(image))
        heif_opener(path)
        with PIL.Image.open(path) as im:
            image = PIL.ImageOps.exif_transpose(im)
            image.load()
    if image.mode in ("RGBA", "LA", "P"):
        background = PIL.Image.new("RGBA", image.size, "white")
        background.alpha_composite(image.convert("RGBA"))
        image = background
    return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


HEIF_HINT = ("HEIC/HEIF photos (the iPhone default) need converting to "
             "JPEG first, e.g. 'sips -s format jpeg IMG.HEIC --out IMG.jpg' "
             "on macOS, or 'pip install pillow-heif'")


def heif_opener(path: str) -> bool:
    """Let Pillow read ``.heic``/``.heif`` files when pillow-heif is
    installed; True if it is (or the file is not HEIF)."""
    if not str(path).lower().endswith((".heic", ".heif")):
        return True
    try:
        import pillow_heif
    except ImportError:
        return False
    pillow_heif.register_heif_opener()
    return True


def _gray(rgb: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# -- markers -----------------------------------------------------------------
_detector_cache: list = []


def _detector():
    if not _detector_cache:
        import cv2
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.adaptiveThreshWinSizeMax = 53
        params.adaptiveThreshWinSizeStep = 10
        dictionary = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_4X4_50)
        _detector_cache.append(cv2.aruco.ArucoDetector(dictionary, params))
    return _detector_cache[0]


def _variants(gray: np.ndarray):
    """(image, scale) pairs to try, cheapest first."""
    import cv2
    yield gray, 1.0
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    yield clahe.apply(gray), 1.0
    longest = max(gray.shape)
    if longest < 2400:
        yield cv2.resize(gray, None, fx=2, fy=2,
                         interpolation=cv2.INTER_CUBIC), 2.0
    if longest > 4500:
        yield cv2.resize(gray, None, fx=0.5, fy=0.5,
                         interpolation=cv2.INTER_AREA), 0.5
    yield cv2.GaussianBlur(gray, (0, 0), 1.5), 1.0


def _merge(found: List[Marker], new: Sequence[Marker]) -> None:
    for m in new:
        if not any(o.id == m.id and np.linalg.norm(o.center - m.center)
                   < 0.5 * max(o.side, 1.0) for o in found):
            found.append(m)


def detect_markers(image, thorough: bool = False) -> List[Marker]:
    """ArUco ``DICT_4X4_50`` markers in an image (path, Pillow or array).

    Tries the grayscale image, then contrast-equalised, rescaled and
    smoothed versions until the four corners and a readable sheet id are
    found (or all of them with ``thorough``)."""
    if isinstance(image, np.ndarray) and image.ndim == 2:
        gray = image.astype(np.uint8)
    else:
        gray = _gray(load_image(image))
    found: List[Marker] = []
    detector = _detector()
    for img, scale in _variants(gray):
        corners, ids, _ = detector.detectMarkers(img)
        if ids is not None:
            _merge(found, [Marker(int(i), np.asarray(c, np.float32)
                                  .reshape(4, 2) / scale)
                           for c, i in zip(corners, ids.ravel())])
        if not thorough and _corner_markers(found).keys() >= set(
                _sheet.CORNER_IDS) and read_sheet_id(found) is not None:
            break
    return found


def _corner_markers(markers: Sequence[Marker]) -> Dict[int, Marker]:
    best: Dict[int, Marker] = {}
    for m in markers:
        if m.id in _sheet.CORNER_IDS and (
                m.id not in best or m.side > best[m.id].side):
            best[m.id] = m
    return best


def _corner_quad(corners: Dict[int, Marker]) -> Optional[np.ndarray]:
    """Centres of the four corner markers; a missing one is estimated as
    the fourth corner of the parallelogram of the other three."""
    if len(corners) < 3:
        return None
    pts = {i: corners[i].center for i in corners}
    for i in _sheet.CORNER_IDS:
        if i not in pts:
            pts[i] = pts[(i - 1) % 4] + pts[(i + 1) % 4] - pts[(i + 2) % 4]
    return np.array([pts[i] for i in _sheet.CORNER_IDS], np.float32)


def read_sheet_id(markers: Sequence[Marker]) -> Optional[str]:
    """The sheet id spelled by the id markers, or None."""
    return _decode_strips(markers, _corner_quad(_corner_markers(markers)))


def _placed_sheet_id(markers: Sequence[Marker], h: np.ndarray,
                     manifest: dict) -> Optional[str]:
    """The sheet id spelled by the id markers of a photo placed by ``h``
    (photo -> page px) without corner markers: the corners are where
    ``h`` puts the manifest's corner markers."""
    import cv2
    centres = np.array([[(c[1] + c[3]) / 2.0, (c[2] + c[4]) / 2.0]
                        for c in sorted(manifest["markers"]["corners"])],
                       np.float32)
    try:
        quad = cv2.perspectiveTransform(centres[None], np.linalg.inv(h))[0]
    except (cv2.error, np.linalg.LinAlgError):
        return None
    return _decode_strips(markers, quad)


def _decode_strips(markers: Sequence[Marker], quad: Optional[np.ndarray]
                   ) -> Optional[str]:
    """Read both id strips between the corner marker centres ``quad``
    (top-left, top-right, bottom-right, bottom-left, photo px)."""
    import cv2
    if quad is None:
        return None
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    try:
        h = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), unit)
    except cv2.error:
        return None
    symbols = [m for m in markers if _sheet.SYMBOL_BASE <= m.id <
               _sheet.SYMBOL_BASE + len(_sheet.ALPHABET)]
    if not symbols:
        return None
    centers = np.array([m.center for m in symbols], np.float32)
    uv = cv2.perspectiveTransform(centers[None], h)[0]
    slots = np.array(_sheet.ID_SLOTS_U)
    tol = 0.4 * float(slots[1] - slots[0])
    strips: Dict[str, List[Optional[int]]] = {
        "top": [None] * len(slots), "bottom": [None] * len(slots)}
    for m, (u, v) in zip(symbols, uv):
        strip = "top" if abs(v) < 0.05 else "bottom" if abs(v - 1) < 0.05 \
            else None
        k = int(np.argmin(np.abs(slots - u)))
        if strip is None or abs(slots[k] - u) > tol:
            continue
        strips[strip][k] = m.id
    merged = [a if a is not None else b
              for a, b in zip(strips["top"], strips["bottom"])]
    for candidate in (strips["top"], strips["bottom"], merged):
        sheet_id = _sheet.decode_sheet_id(candidate)
        if sheet_id is not None:
            return sheet_id
    return None


def identify_sheet(image) -> dict:
    """Which sheet a photo shows: ``{sheet_id, markers_found,
    corners_found}`` (sheet_id is None when unreadable)."""
    markers = detect_markers(image)
    return {"sheet_id": read_sheet_id(markers),
            "markers_found": len(markers),
            "corners_found": sorted(_corner_markers(markers))}


# -- homography --------------------------------------------------------------
def _box_corners(x0, y0, x1, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def _layout_boxes(manifest: dict) -> Dict[int, List[Tuple[int, ...]]]:
    """Page boxes of every printed marker, by marker id (an id symbol is
    printed once per strip, or more often when it repeats in the id)."""
    layout = manifest["markers"]
    boxes: Dict[int, List[Tuple[int, ...]]] = {}
    for c in layout["corners"]:
        boxes.setdefault(int(c[0]), []).append(tuple(c[1:5]))
    for c in layout.get("ids", ()):
        boxes.setdefault(int(c[0]), []).append(tuple(c[1:5]))
    return boxes


def _id_spacing(manifest: dict) -> float:
    layout = manifest["markers"]
    return (layout["centers_x"][1] - layout["centers_x"][0]) * (
        layout["slot_u"][1] - layout["slot_u"][0])


def _match_boxes(markers: Sequence[Marker], boxes, h: np.ndarray,
                 tol: float) -> List[Tuple[Marker, Tuple[int, ...]]]:
    """Each marker with the printed box of its id nearest to where ``h``
    puts it (within ``tol`` page px); a box is used once."""
    import cv2
    pairs, used = [], set()
    cands = [m for m in markers if m.id in boxes]
    if not cands:
        return pairs
    centers = np.array([m.center for m in cands], np.float32)
    proj = cv2.perspectiveTransform(centers[None], h)[0]
    options = []
    for m, p in zip(cands, proj):
        for b in boxes[m.id]:
            d = float(np.hypot(p[0] - (b[0] + b[2]) / 2.0,
                               p[1] - (b[1] + b[3]) / 2.0))
            if d < tol:
                options.append((d, id(m), m, b))
    taken = set()
    for d, key, m, b in sorted(options, key=lambda o: o[:2]):
        if key in taken or b in used:
            continue
        taken.add(key)
        used.add(b)
        pairs.append((m, b))
    return pairs


def _spread_ok(pairs, manifest: dict) -> bool:
    """Matched boxes must span the page, or the fit extrapolates."""
    if len(pairs) < 3:
        return False
    pts = np.array([[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0]
                    for _, b in pairs])
    page = manifest["page"]
    return (np.ptp(pts[:, 0]) >= 0.3 * page["width"]
            and np.ptp(pts[:, 1]) >= 0.5 * page["height"])


def _fit_pairs(pairs) -> Optional[np.ndarray]:
    import cv2
    src = np.concatenate([m.corners for m, _ in pairs])
    dst = np.concatenate([_box_corners(*b) for _, b in pairs])
    h, _ = cv2.findHomography(src, dst, 0)
    return h if h is not None and _upright(h, [m for m, _ in pairs]) \
        else None


def _upright(h: np.ndarray, markers: Sequence[Marker]) -> bool:
    """Whether ``h`` maps every marker without mirroring it. Both id
    strips carry the same ids, so a map that swaps the strips "through
    infinity" (the horizon between them) fits them too; its Jacobian
    ``det H / w**3`` changes sign between the strips."""
    det = float(np.linalg.det(h))
    if not det:
        return False
    centers = np.array([m.center for m in markers], np.float64)
    w = centers @ h[2, :2] + h[2, 2]
    return bool(np.all(det * w > 0))


def _search_homography(markers: Sequence[Marker], manifest: dict
                       ) -> Optional[np.ndarray]:
    """A rough homography without three corner markers: hypotheses from
    pairs of distant markers (each with every printed box of its id),
    scored by how many other markers land on a box of their own id."""
    boxes = _layout_boxes(manifest)
    cands = [m for m in markers if m.id in boxes]
    if len(cands) < 3:
        return None
    tol = 0.45 * _id_spacing(manifest)
    page_h = float(manifest["page"]["height"])
    order = sorted(cands, key=lambda m: -m.side)[:24]
    best, best_key = None, None
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if np.linalg.norm(a.center - b.center) < 4.0 * max(a.side,
                                                                b.side):
                continue  # too close to pin down the page
            for ba in boxes[a.id]:
                for bb in boxes[b.id]:
                    # one marker near the top, one near the bottom
                    if abs((ba[1] + ba[3]) - (bb[1] + bb[3])) / 2.0 \
                            < 0.5 * page_h:
                        continue
                    h = _fit_pairs([(a, ba), (b, bb)])
                    if h is None:
                        continue
                    pairs = _match_boxes(cands, boxes, h, tol)
                    for _ in range(2):  # refine on what matched
                        if len(pairs) < 3:
                            break
                        h2 = _fit_pairs(pairs)
                        if h2 is None:
                            break
                        h = h2
                        pairs = _match_boxes(cands, boxes, h, tol)
                    if not _spread_ok(pairs, manifest):
                        continue
                    key = len(pairs)
                    if best_key is None or key > best_key:
                        best, best_key = h, key
    return best


def page_homography(markers: Sequence[Marker], manifest: dict
                    ) -> Tuple[Optional[np.ndarray], dict]:
    """Homography from image px to the manifest's page px, fitted to the
    corners of every matched marker. Three corner markers place the page;
    without them the id strips (and any corner) are matched by search.
    Returns ``(H or None, info)``."""
    import cv2
    layout = manifest["markers"]
    corners = _corner_markers(markers)
    info = {"corners_found": sorted(corners), "matched_markers": 0,
            "reprojection_px": None, "method": None}
    if len(corners) >= 3:
        cboxes = {c[0]: c[1:5] for c in layout["corners"]}
        h0, _ = cv2.findHomography(
            np.concatenate([m.corners for m in corners.values()]),
            np.concatenate([_box_corners(*cboxes[i]) for i in corners]), 0)
        info["method"] = "corners"
    else:
        h0 = _search_homography(markers, manifest)
        info["method"] = "id_markers"
    if h0 is None:
        return None, info
    pairs = _match_boxes(markers, _layout_boxes(manifest), h0,
                         0.45 * _id_spacing(manifest))
    if len(corners) < 3 and not _spread_ok(pairs, manifest):
        return None, info
    if len(pairs) < 3:
        return None, info
    src_pts = np.concatenate([m.corners for m, _ in pairs])
    dst_pts = np.concatenate([_box_corners(*b) for _, b in pairs])
    dpi = manifest["page"]["dpi"]
    h, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,
                                 max(3.0, 6.0 * dpi / 300.0))
    if h is None:
        return None, info
    inliers = mask.ravel().astype(bool)
    proj = cv2.perspectiveTransform(src_pts[None], h)[0]
    err = np.linalg.norm(proj - dst_pts, axis=1)[inliers]
    info["matched_markers"] = len(pairs)
    info["reprojection_px"] = round(float(np.sqrt(np.mean(err ** 2))), 2)
    w, ph = manifest["page"]["width"], manifest["page"]["height"]
    page = cv2.perspectiveTransform(_box_corners(0, 0, w, ph)[None],
                                    np.linalg.inv(h))[0]
    if not cv2.isContourConvex(page.astype(np.float32)) or \
            info["reprojection_px"] > 3.0 * dpi / 300.0 + 2.0 or \
            not _upright(h, [m for m, _ in pairs]):
        return None, info
    return h, info


def _cell_scales(h: np.ndarray, manifest: dict
                 ) -> Dict[Tuple[int, int], float]:
    """Photo px per page px at the centre of every cell (from the
    Jacobian of the page -> photo map, ``det H / w**3``)."""
    inv = np.linalg.inv(np.asarray(h, np.float64))
    det = abs(float(np.linalg.det(inv)))
    out = {}
    for row, col, _ in manifest["cells"]:
        x0, y0, x1, y1 = _sheet.cell_box(manifest, row, col)
        w = float(inv[2] @ [(x0 + x1) / 2.0, (y0 + y1) / 2.0, 1.0])
        out[(row, col)] = float(np.sqrt(det / max(abs(w) ** 3, 1e-12)))
    return out


# -- image processing --------------------------------------------------------
def flat_field(rgb: np.ndarray) -> np.ndarray:
    """Divide out uneven lighting: the paper becomes white everywhere while
    ink and printed lines keep their colour."""
    import cv2
    h, w = rgb.shape[:2]
    f = 4 if min(h, w) >= 400 else 1
    small = cv2.resize(rgb, (max(w // f, 1), max(h // f, 1)),
                       interpolation=cv2.INTER_AREA)
    k = max(5, int(round(min(small.shape[:2]) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), k)
    background = cv2.resize(background, (w, h),
                            interpolation=cv2.INTER_LINEAR)
    background = np.maximum(background, 1)
    return cv2.divide(rgb, background, scale=255)


def _channel(dropout_color) -> int:
    rgb = _parse_color(dropout_color)
    return int(np.argmax(rgb))


def _parse_color(color) -> Tuple[int, int, int]:
    import PIL.ImageColor
    if isinstance(color, str):
        return PIL.ImageColor.getrgb(color)[:3]
    return tuple(int(v) for v in color)[:3]


def darkness(rgb: np.ndarray, dropout_color="#f2a7a7") -> np.ndarray:
    """Ink darkness (uint8, 0 = paper) in the channel where the dropout
    colour is brightest, so light red grid lines nearly vanish while black
    and blue ink stay dark. For grayscale input this is plain darkness."""
    return 255 - rgb[..., _channel(dropout_color)]


def ramp_levels(line_darkness: float) -> Tuple[float, float]:
    """``(lo, hi)`` darkness ramp for coverage, starting safely above the
    darkness of the printed lines."""
    lo = float(np.clip(line_darkness * 1.25 + 25.0, 40.0, 150.0))
    return lo, min(lo + _RAMP_WIDTH, 245.0)


def dropout(rgb: np.ndarray, dropout_color="#f2a7a7",
            line_darkness: Optional[float] = None) -> np.ndarray:
    """Ink coverage (uint8, 255 = ink) of a flat-fielded RGB crop with the
    printed grid removed.

    ``line_darkness`` is the measured darkness of the printed lines in
    :func:`darkness` units; by default it is predicted from the dropout
    colour (and the crop being colour or grayscale)."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    if line_darkness is None:
        color = np.array(_parse_color(dropout_color), np.float32)
        if _is_grayscale(rgb):
            line_darkness = 255.0 - float(color @ np.array(
                [0.299, 0.587, 0.114], np.float32))
        else:
            line_darkness = 255.0 - float(color.max())
    lo, hi = ramp_levels(line_darkness)
    d = darkness(rgb, dropout_color).astype(np.float32)
    return _coverage(d, lo, hi)


def _is_grayscale(rgb: np.ndarray) -> bool:
    sample = rgb[::4, ::4].astype(np.int16)
    spread = sample.max(axis=2) - sample.min(axis=2)
    return float(np.percentile(spread, 99)) < 14


def _coverage(d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    alpha = (d - lo) * (255.0 / max(hi - lo, 1.0))
    return np.clip(alpha, 0, 255).astype(np.uint8)


def _line_profile_peak(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                       axis: int) -> Optional[float]:
    """Peak of the mean across a thin band (along ``axis``)."""
    h, w = img.shape[:2]
    x0, x1 = max(x0, 0), min(x1, w)
    y0, y1 = max(y0, 0), min(y1, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    band = img[y0:y1, x0:x1].astype(np.float32)
    return float(band.mean(axis=axis).max())


def _line_levels(maps: Sequence[np.ndarray], manifest: dict,
                 limit: int = 48) -> List[float]:
    """Median darkness of the printed cell borders in each map."""
    g = manifest["grid"]
    s, lw = g["cell"], g["line_width"]
    reach = lw + max(6, s // 12)
    cells = manifest["cells"]
    step = max(len(cells) // limit, 1)
    peaks: List[List[float]] = [[] for _ in maps]
    for row, col, _ in cells[::step]:
        x0, y0, x1, y1 = _sheet.cell_box(manifest, row, col)
        a, b = int(s * 0.2), int(s * 0.8)
        bands = [
            (x0 + a, y0 - reach, x0 + b, y0 + lw + reach, 1),  # top
            (x0 + a, y1 - lw - reach, x0 + b, y1 + reach, 1),  # bottom
            (x0 - reach, y0 + a, x0 + lw + reach, y0 + b, 0),  # left
            (x1 - lw - reach, y0 + a, x1 + reach, y0 + b, 0),  # right
        ]
        for bx0, by0, bx1, by1, axis in bands:
            for k, img in enumerate(maps):
                p = _line_profile_peak(img, bx0, by0, bx1, by1, axis)
                if p is not None:
                    peaks[k].append(p)
    return [float(np.median(p)) if p else 0.0 for p in peaks]


_BLOCKS = 8


def _along(band: np.ndarray, axis: int) -> np.ndarray:
    """Line response of a band, robust to ink: the band is cut into
    :data:`_BLOCKS` pieces along ``axis`` and the median of their means is
    taken, so a printed line (present all along) counts while a stroke
    that crosses it or runs beside it for part of its length does not.
    Short pieces keep a slightly tilted line whole."""
    n = band.shape[axis]
    k = min(_BLOCKS, max(n // 4, 1))
    edges = np.linspace(0, n, k + 1).astype(int)
    means = [band[edges[i]:edges[i + 1]].mean(axis=0, dtype=np.float32)
             if axis == 0 else
             band[:, edges[i]:edges[i + 1]].mean(axis=1, dtype=np.float32)
             for i in range(k)]
    return np.median(np.stack(means), axis=0).astype(np.float32)


def _profiles(line_map: np.ndarray, box, m: int, oy: int, ox: int
              ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Line response across the cell's vertical borders (``prof_x``) and
    horizontal borders (``prof_y``) in a window ``m`` px larger than the
    cell, sampled at the cell shifted by ``(ox, oy)``; see
    :func:`_along`."""
    x0, y0, x1, y1 = box
    s = x1 - x0
    h, w = line_map.shape
    if x0 - m < 0 or y0 - m < 0 or x1 + m > w or y1 + m > h:
        return None
    win = line_map[y0 - m:y1 + m, x0 - m:x1 + m]
    a, b = int(s * 0.15), int(s * 0.85)
    oy = int(np.clip(oy, -m, m))
    ox = int(np.clip(ox, -m, m))
    prof_x = _along(win[m + oy + a:m + oy + b, :], 0)
    prof_y = _along(win[:, m + ox + a:m + ox + b], 1)
    return prof_x, prof_y


def _smooth(prof: np.ndarray, width: int) -> np.ndarray:
    width = max(int(width), 1)
    return np.convolve(prof, np.ones(width, np.float32) / width, "same")


def _widen(prof: np.ndarray, width: int) -> np.ndarray:
    """Sliding maximum: peaks keep their height but get ``width`` wide."""
    half = max(int(width), 1) // 2
    padded = np.pad(prof, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    return windows.max(axis=1)


def _snap(line_map: np.ndarray, box, line: int, reach: Tuple[int, int],
          level: float, guess: Sequence[int] = (0, 0, 0, 0)
          ) -> Tuple[Tuple[int, int, int, int], bool]:
    """Offsets ``(left, top, right, bottom)`` of the cell's printed border
    lines from their nominal place; corrects paper curl and lens
    distortion, which shift and also stretch cells.

    First the whole cell is moved within ``reach`` (x, y) of ``guess``
    against a blurred line response (both opposite borders must show a
    line), then each border is refined on its own by a few px. ``level``
    is the line map value of a printed line. Returns ``(offsets,
    found)``; without clear lines, or when the borders found would
    stretch the cell by more than a few %, the guess (or the coarse move)
    is kept and ``found`` is False.
    """
    guess = tuple(int(g) for g in guess)
    if level <= 2:
        return guess, False
    x0, y0, x1, y1 = box
    s = x1 - x0
    fine = max(2 * line, int(round(0.06 * s)))
    gl, gt, gr, gb = guess
    gx, gy = (gl + gr) // 2, (gt + gb) // 2
    rx, ry = reach
    m = max(rx, ry) + fine + line + max(abs(g) for g in guess)
    profs = _profiles(line_map, box, m, gy, gx)
    if profs is None:
        return guess, False
    near, far = line // 2, s - 1 - line // 2
    # Coarse: translate the cell; widened peaks tolerate +-fine stretch.
    coarse = []
    for prof, r, g, lo_g, hi_g in ((profs[0], rx, gx, gl, gr),
                                   (profs[1], ry, gy, gt, gb)):
        p = _widen(_smooth(prof, line), 2 * fine + 1)
        d = np.arange(-r, r + 1)
        lo_p, hi_p = p[m + near + lo_g + d], p[m + far + hi_g + d]
        # a line on each side: one strong stroke plus nothing is not a
        # cell border (faded grid, ink in the grid colour)
        scores = np.where(np.minimum(lo_p, hi_p) >= 0.5 * level,
                          lo_p + hi_p, -1.0)
        top = float(scores.max())
        ties = d[scores >= top - 1e-6]
        best = int(ties[np.argmin(np.abs(ties))])
        if top < level or top < (lo_p[r] + hi_p[r]) * 1.05:
            best = 0
        coarse.append(best)
    cx, cy = coarse
    profs = _profiles(line_map, box, m, gy + cy, gx + cx)
    # Fine: each border on its own.
    d = np.arange(-fine, fine + 1)
    out, found = [], True
    for prof, nominal, g in ((profs[0], near, gl + cx),
                             (profs[1], near, gt + cy),
                             (profs[0], far, gr + cx),
                             (profs[1], far, gb + cy)):
        scores = _smooth(prof, line)[m + nominal + g + d]
        top = float(scores.max())
        ties = d[scores >= top - 1e-6]
        best = int(ties[np.argmin(np.abs(ties))])
        if top < 0.5 * level or top < scores[fine] * 1.05:
            best = 0
            found = found and scores[fine] >= 0.5 * level
        out.append(g + best)
    stretch = max(line, int(round(0.05 * s)))
    if abs(out[2] - out[0]) > stretch or abs(out[3] - out[1]) > stretch:
        # borders this far apart are a stroke taken for a line
        return (gl + cx, gt + cy, gr + cx, gb + cy), False
    return (out[0], out[1], out[2], out[3]), found


def _cell_shifts(line_map: np.ndarray, manifest: dict, max_shift: int,
                 level: float, limit: Optional[int] = None
                 ) -> Dict[Tuple[int, int], Tuple[int, ...]]:
    """Snap every cell, row by row. A cell starts from the median offsets
    of its already snapped neighbours and moves at most ``max_shift`` from
    there, so smooth deformations larger than that (a curled page) are
    followed; a cell without snapped neighbours searches farther. No
    border moves more than ``limit`` px from where the page placement put
    it: a snap beyond that locked onto ink, not the grid, so the cell
    keeps its (clamped) guess instead."""
    grid = manifest["grid"]
    line = grid["line_width"]
    seed = (int(0.4 * grid["pitch_x"] - line),
            int(0.4 * grid["pitch_y"] - line))
    if limit is None:
        limit = int(0.4 * grid["cell"])
    seed = (min(seed[0], limit), min(seed[1], limit))
    shifts: Dict[Tuple[int, int], Tuple[int, ...]] = {}
    good = set()
    for row, col, _ in sorted(manifest["cells"], key=lambda c: c[:2]):
        near = [shifts[k] for k in ((row - 1, col), (row, col - 1),
                                    (row - 1, col - 1), (row - 1, col + 1))
                if k in good]
        if near:
            guess = tuple(int(np.median([n[i] for n in near]))
                          for i in range(4))
            reach = (max_shift, max_shift)
        else:
            guess, reach = (0, 0, 0, 0), seed
        box = _sheet.cell_box(manifest, row, col)
        offsets, found = _snap(line_map, box, line, reach, level, guess)
        if max(abs(v) for v in offsets) > limit:
            offsets = tuple(int(np.clip(g, -limit, limit)) for g in guess)
            found = False
        shifts[(row, col)] = offsets
        if found:
            good.add((row, col))
    # A warped sheet moves adjacent cells together. Reject isolated locks
    # on a pen stroke when the printed grid has faded away.
    for (row, col), offsets in list(shifts.items()):
        if max(map(abs, offsets)) <= max_shift:
            continue
        nearby = [shifts[k] for k in ((row - 1, col), (row + 1, col),
                                      (row, col - 1), (row, col + 1))
                  if k in shifts]
        if len(nearby) >= 2 and all(max(map(abs, s)) <= max_shift
                                    for s in nearby):
            shifts[row, col] = tuple(int(v) for v in np.median(nearby, axis=0))
    return shifts


# -- cells -------------------------------------------------------------------
def _is_punctuation(char: str) -> bool:
    if char.isascii():
        return not char.isalnum()
    try:
        from handright._text import CJK_PUNCTUATION
        if char in CJK_PUNCTUATION:
            return True
    except ImportError:  # pragma: no cover
        pass
    import unicodedata
    return unicodedata.category(char).startswith("P")


def analyse_cell(alpha: np.ndarray, char: str = "") -> dict:
    """Clean one cell's coverage and judge it.

    Removes specks (small connected components) and fringe away from the
    kept strokes. Returns ``{"alpha": cleaned uint8, "blank": bool,
    "reasons": [...], "ink": px}``; reasons are "touches_edge", "faint",
    "scattered", "blot" or "tiny"."""
    import cv2
    alpha = np.asarray(alpha, dtype=np.uint8)
    h, w = alpha.shape
    side = float(min(h, w))
    area = float(h * w)
    punctuation = bool(char) and _is_punctuation(char)
    binary = (alpha > 96).astype(np.uint8)
    # Pieces 1-2 px apart (grainy pencil, a broken gel line) count as one
    # stroke; the size of a piece is its own ink, not the bridged area.
    joined = cv2.dilate(binary, np.ones((3, 3), np.uint8))
    n, labels = cv2.connectedComponents(joined, connectivity=8)
    sizes = np.bincount(labels[binary > 0], minlength=n)
    min_area = max(8, int(round(area * 0.00025)))
    keep = sizes >= min_area
    keep[0] = False
    mask = (keep[labels] & (binary > 0)).astype(np.uint8)
    reach = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    clean = (alpha * reach).astype(np.uint8)
    ink = int((clean > 127).sum())
    result = {"alpha": clean, "blank": False, "reasons": [], "ink": ink}
    # small marks (、 · ．) are real samples, a speck on paper is not
    if ink < (max(16, area * 0.0003) if punctuation
              else max(40, area * 0.0012)):
        result["blank"] = True
        return result

    reasons = []
    strong = clean > 127
    edge = np.zeros_like(strong)
    edge[:2, :] = edge[-2:, :] = True
    edge[:, :2] = edge[:, -2:] = True
    if int((strong & edge).sum()) >= 4:
        reasons.append("touches_edge")
    visible = clean[clean > 24].astype(np.float32)
    if visible.size and float(np.percentile(visible, 90)) < 190:
        reasons.append("faint")
    if not punctuation:
        r = max(int(round(side * _GROUP_RADIUS)), 1)
        grown = cv2.dilate(mask, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        g, glabels = cv2.connectedComponents(grown, connectivity=8)
        if g > 2:
            weights = np.bincount(glabels[strong], minlength=g)[1:]
            weights = np.sort(weights)[::-1]
            if weights[1] >= max(0.08 * ink, 60):
                reasons.append("scattered")
    if float((clean > 127).mean()) > 0.4:
        reasons.append("blot")
    ys, xs = np.nonzero(strong)
    extent = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) / side
    if extent < 0.18 and not punctuation:
        reasons.append("tiny")
    result["reasons"] = reasons
    return result


_PENALTY = {"faint": 0.15, "scattered": 0.35, "blot": 0.3, "tiny": 0.2,
            "low_res": 0.25}


def _quality(alpha: np.ndarray, em: int, reasons: Sequence[str],
             char: str = "") -> float:
    image = PIL.Image.fromarray(alpha).resize((em, em), PIL.Image.LANCZOS)
    box = image.getbbox()
    if box is None:
        return 0.0
    q = estimate_quality(np.asarray(image.crop(box)), box, em)
    if char and _is_punctuation(char) and \
            max(box[2] - box[0], box[3] - box[1]) < 0.25 * em:
        q += 0.3  # estimate_quality calls small ink a fault; 。，、 are small
    for r in reasons:
        q -= _PENALTY.get(r, 0.0)
    return round(max(0.0, min(1.0, q)), 3)


# -- ingest ------------------------------------------------------------------
def _open_profile(profile) -> HandProfile:
    if isinstance(profile, HandProfile):
        return profile
    return HandProfile(os.path.expanduser(os.fspath(profile)))


def _report(sheet_id=None) -> dict:
    return {"ok": False, "error": None, "sheet_id": sheet_id,
            "markers_found": 0, "corners_found": [], "homography_ok": False,
            "reprojection_px": None, "cells": 0, "added": 0, "replaced": 0,
            "blank": 0, "flagged": [], "samples": [], "blank_cells": [],
            "kept": [],
            "mode": None, "warning": None, "review_image": None,
            "overlay_image": None, "debug_files": []}


def _resolve_manifest(profile: HandProfile, sheet_id: Optional[str],
                      manifest, decoded: Optional[str]
                      ) -> Tuple[Optional[dict], Optional[str]]:
    """``(manifest, error)``."""
    if manifest is not None:
        candidates = _sheet.load_manifests(manifest)
        want = sheet_id or decoded
        if want is not None:
            for m in candidates:
                if m.get("sheet_id") == want:
                    return m, None
        if len(candidates) == 1:
            return candidates[0], None
        if want is None:
            return None, ("could not read the sheet id from the markers; "
                          "pass sheet_id= to pick one of the {} manifests"
                          .format(len(candidates)))
        return None, ("none of the {} manifests matches sheet {}".format(
            len(candidates), want))
    want = sheet_id or decoded
    if want is None:
        return None, ("could not read the sheet id from the markers; pass "
                      "sheet_id= (printed next to 'ID' at the top of the "
                      "sheet) or manifest=")
    try:
        want = _sheet.normalize_sheet_id(want)
    except ValueError as e:
        return None, str(e)
    found = profile.sheets.get(want)
    if found is None:
        return None, ("sheet {} is not registered in profile {}; pass "
                      "manifest= (the JSON written by save_sheets) or "
                      "ingest into the profile the sheet was made for"
                      .format(want, profile.path))
    return found, None


def ingest_photo(profile, image_or_path, *, sheet_id: Optional[str] = None,
                 manifest=None, debug_dir=None, skip_flagged: bool = False,
                 replace: bool = True) -> dict:
    """Add the characters written on a photographed sample sheet.

    ``profile`` is a HandProfile or profile path. The sheet is identified
    by its id markers (or ``sheet_id``), and its manifest is taken from
    ``profile.sheets`` unless ``manifest`` (dict, list or JSON path) is
    given. Flagged cells are still added (unless ``skip_flagged``) so the
    agent can review and :meth:`HandProfile.remove` them; ``replace``
    drops earlier samples cut from the same cell, unless the new cut is
    clearly worse (``report["kept"]``). With ``debug_dir`` the
    rectified page, the dropout result, an overlay of every cell's status
    and a review contact sheet are written there.

    Returns a JSON-serialisable report; ``report["error"]`` explains a
    failure instead of raising.
    """
    prof = _open_profile(profile)
    report = _report(sheet_id)
    rgb = _load(image_or_path, report)
    if rgb is None:
        return report
    return _ingest_markers(prof, rgb, detect_markers(rgb), report, sheet_id,
                           manifest, debug_dir, skip_flagged, replace)


def _load(image, report: dict) -> Optional[np.ndarray]:
    try:
        return load_image(image)
    except (OSError, ValueError) as e:
        report["error"] = "can not read image: {}".format(e)
        if isinstance(image, (str, os.PathLike)) and not heif_opener(
                os.fspath(image)):
            report["error"] += "; " + HEIF_HINT
        return None


def _ingest_markers(prof: HandProfile, rgb: np.ndarray,
                    markers: List[Marker], report: dict,
                    sheet_id: Optional[str], manifest, debug_dir,
                    skip_flagged: bool, replace: bool) -> dict:
    import cv2
    corners = _corner_markers(markers)
    report["markers_found"] = len(markers)
    report["corners_found"] = sorted(corners)
    seen = [m for m in markers if m.id in _sheet.CORNER_IDS]
    if len(seen) > len({m.id for m in seen}) + 1:
        report["error"] = ("the photo shows more than one sheet (corner "
                           "markers repeat); photograph one page at a time")
        return report
    if len(corners) < 3:
        found, h, info, error = _place_without_corners(
            prof, markers, sheet_id, manifest)
        if h is not None:
            decoded = _placed_sheet_id(markers, h, found)
            error = _mismatch(decoded, found, sheet_id is not None
                              or manifest is not None)
            if error:
                report["photo_sheet_id"] = decoded
                h = None
        if h is None:
            report["sheet_id"] = sheet_id
            report["error"] = error
            return report
        missing = [i for i in _sheet.CORNER_IDS if i not in corners]
        report["warning"] = (
            "corner marker{} {} not found; the page was placed from the "
            "other {} markers instead: check the overlay image".format(
                "s" if len(missing) > 1 else "",
                ", ".join(_CORNER_NAMES[i] for i in missing),
                info["matched_markers"]))
    else:
        decoded = read_sheet_id(markers)
        found, error = _resolve_manifest(prof, sheet_id, manifest, decoded)
        if found is not None:
            error = _mismatch(decoded, found)
            if error:
                report["photo_sheet_id"] = decoded
        if error:
            report["sheet_id"] = decoded or sheet_id
            report["error"] = error
            return report
        h, info = page_homography(markers, found)
    report["sheet_id"] = found["sheet_id"]
    report["reprojection_px"] = info["reprojection_px"]
    report["placement"] = info["method"]
    if h is None:
        report["error"] = ("could not map the photo onto the sheet "
                           "(markers inconsistent); retake the photo")
        return report
    report["homography_ok"] = True
    page = found["page"]
    rectified = cv2.warpPerspective(rgb, h, (page["width"], page["height"]),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
    return _ingest_page(prof, rectified, found, report, debug_dir,
                        skip_flagged, replace, _cell_scales(h, found))


_CORNER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left")


def _mismatch(decoded: Optional[str], found: dict, given: bool = True
              ) -> Optional[str]:
    """An error when the photo's own id markers name another sheet than
    the manifest that was picked (``given``: a ``sheet_id=`` or
    ``manifest=`` meant for another photo): cutting it with that manifest
    would file every glyph under the wrong character."""
    if decoded is None or decoded == found.get("sheet_id"):
        return None
    if not given:
        return ("the id markers spell sheet {} but the page fit sheet {}; "
                "retake the photo with all four corner markers in view"
                .format(decoded, found.get("sheet_id")))
    return ("the photo shows sheet {}, not {}; drop sheet_id= (it is only "
            "needed when the id can not be read from the photo)".format(
                decoded, found.get("sheet_id")))


def _place_without_corners(prof: HandProfile, markers: Sequence[Marker],
                           sheet_id: Optional[str], manifest):
    """``(manifest, H, info, error)`` for a photo showing fewer than three
    corner markers: the id strips (both carry the sheet id) and any
    corner still pin the page down. Without ``sheet_id``/``manifest``
    the profile's sheets are tried, best matching id strip first."""
    retake = ("found {} of the 4 corner markers and could not place the "
              "page from the other markers; retake the photo with the whole "
              "page in view, flat and sharp".format(
                  len(_corner_markers(markers))))
    if sheet_id is not None or manifest is not None:
        found, error = _resolve_manifest(prof, sheet_id, manifest, None)
        if found is None:
            return None, None, None, error
        h, info = page_homography(markers, found)
        return found, h, info, None if h is not None else retake
    seen = {m.id for m in markers if m.id >= _sheet.SYMBOL_BASE}
    ranked = []
    for m in prof.sheets.values():
        try:
            ids = set(_sheet.encode_sheet_id(m["sheet_id"]))
        except (KeyError, ValueError):
            continue
        overlap = len(ids & seen)
        if overlap >= 3:
            ranked.append((-overlap, m["sheet_id"], m))
    ranked.sort(key=lambda r: r[:2])
    fits = []
    for _, _, m in ranked[:6]:
        h, info = page_homography(markers, m)
        if h is not None:
            fits.append((info["matched_markers"], m, h, info))
    if not fits:
        return None, None, None, retake
    fits.sort(key=lambda f: -f[0])
    if len(fits) > 1 and fits[1][0] == fits[0][0]:
        return None, None, None, (
            "found {} of the 4 corner markers and the id markers fit "
            "sheets {}; pass sheet_id= (printed next to 'ID' at the top of "
            "the sheet)".format(len(_corner_markers(markers)), ", ".join(
                f[1]["sheet_id"] for f in fits[:3])))
    return fits[0][1], fits[0][2], fits[0][3], None


def ingest_scan(profile, image_or_path, *, sheet_id: Optional[str] = None,
                manifest=None, debug_dir=None, skip_flagged: bool = False,
                replace: bool = True) -> dict:
    """Like :func:`ingest_photo` for an already straight page (flatbed
    scan, PDF export). Uses the markers when they are readable; otherwise
    the image is taken as the whole page of the given sheet."""
    import cv2
    prof = _open_profile(profile)
    report = _report(sheet_id)
    rgb = _load(image_or_path, report)
    if rgb is None:
        return report
    markers = detect_markers(rgb)
    done = None
    if markers:
        done = _ingest_markers(prof, rgb, markers, _report(sheet_id),
                               sheet_id, manifest, debug_dir, skip_flagged,
                               replace)
        if done["ok"] or done.get("photo_sheet_id") or (
                sheet_id is None and manifest is None
                and len(_corner_markers(markers)) >= 3):
            return done
    report["markers_found"] = len(markers)
    decoded = read_sheet_id(markers)
    found, error = _resolve_manifest(prof, sheet_id, manifest, decoded)
    if found is not None:
        error = _mismatch(decoded, found)
        if error:
            report["photo_sheet_id"] = decoded
            found = None
    if found is None:
        if done is not None and done.get("error"):
            return done
        report["error"] = error
        return report
    page = found["page"]
    ih, iw = rgb.shape[:2]
    if abs(iw / float(ih) - page["width"] / float(page["height"])) > 0.03:
        report["error"] = ("image aspect {:.3f} does not match the page "
                           "({:.3f}); crop the scan to the paper edge or "
                           "use ingest_photo".format(
                               iw / float(ih),
                               page["width"] / float(page["height"])))
        return report
    report["sheet_id"] = found["sheet_id"]
    report["homography_ok"] = True
    report["placement"] = "whole_image"
    page_rgb = cv2.resize(rgb, (page["width"], page["height"]),
                          interpolation=cv2.INTER_AREA
                          if iw > page["width"] else cv2.INTER_CUBIC)
    scale = iw / float(page["width"])
    return _ingest_page(prof, page_rgb, found, report, debug_dir,
                        skip_flagged, replace,
                        {(r, c): scale for r, c, _ in found["cells"]})


def _cell_darkness(dark: np.ndarray, manifest: dict, inset: int,
                   limit: int = 64) -> np.ndarray:
    """Darkness of the writing area of up to ``limit`` cells."""
    cells = manifest["cells"]
    step = max(len(cells) // limit, 1)
    parts = []
    for row, col, _ in cells[::step]:
        x0, y0, x1, y1 = _sheet.cell_box(manifest, row, col)
        part = dark[max(y0 + inset, 0):y1 - inset,
                    max(x0 + inset, 0):x1 - inset]
        parts.append(part[::2, ::2].ravel())
    return np.concatenate(parts) if parts else np.zeros(0, np.uint8)


def _ink_in_grid_colour(dark: np.ndarray, lum: np.ndarray, manifest: dict,
                        inset: int, line_lum: float) -> bool:
    """Whether the strokes are written in the dropout hue (a red pen on
    a pink grid): clearly darker than the printed lines in luminance but
    mostly gone in the dropout channel."""
    lc = _cell_darkness(lum, manifest, inset).astype(np.float32)
    dc = _cell_darkness(dark, manifest, inset).astype(np.float32)
    strong = lc > max(line_lum + 20.0, 60.0)
    if strong.sum() < max(0.002 * lc.size, 30):
        return False
    return float(np.median(dc[strong] / lc[strong])) < 0.6


def ink_levels(line_darkness: float, cell_darkness: np.ndarray
               ) -> Tuple[float, float, Optional[float]]:
    """``(lo, hi, ink)`` coverage ramp for a page.

    Starts from :func:`ramp_levels`; when the writing is faint (pencil,
    a light pen, an over-exposed photo) the ramp follows the measured ink
    darkness ``ink`` down, staying above the paper noise and the printed
    guides, so strokes come out solid instead of broken. ``ink`` is None
    for a page without writing."""
    lo, hi = ramp_levels(line_darkness)
    values = np.asarray(cell_darkness, np.float32).ravel()
    if values.size == 0:
        return lo, hi, None
    med = float(np.median(values))
    noise = 1.4826 * float(np.median(np.abs(values - med)))
    # guides print at 65 % of the border colour; keep well above both
    floor = max(0.85 * line_darkness + 3.0 * noise + 6.0, med + 18.0, 24.0)
    strong = values[values > floor]
    if strong.size < max(0.002 * values.size, 30):
        return lo, hi, None
    ink = float(np.percentile(strong, 95))
    if ink < hi + 20.0:
        lo = max(floor, min(lo, 0.45 * ink))
        hi = lo + float(np.clip(0.75 * (ink - lo), 25.0, _RAMP_WIDTH))
    return lo, hi, ink


#: Cells narrower than this many photo px are flagged ``low_res``; the
#: report warns below :data:`GOOD_CELL_PX`.
MIN_CELL_PX = 60
GOOD_CELL_PX = 90
#: Re-ingesting a sheet replaces the samples cut from the same cells
#: unless the new cut scores this much lower (then the old one is kept).
REPLACE_MARGIN = 0.1


def _ingest_page(prof: HandProfile, rectified: np.ndarray, manifest: dict,
                 report: dict, debug_dir, skip_flagged: bool,
                 replace: bool,
                 scales: Optional[Dict[Tuple[int, int], float]] = None
                 ) -> dict:
    import cv2
    color = manifest.get("dropout_color", "#f2a7a7")
    grid = manifest["grid"]
    s, lw = grid["cell"], grid["line_width"]
    inset = grid.get("inset", lw + 3)
    sid = manifest["sheet_id"]

    flat = flat_field(rectified)
    dark = darkness(flat, color)
    lum = 255 - _gray(flat)
    chroma = cv2.subtract(lum, dark)  # coloured lines, ink suppressed
    line_d, line_lum, line_chroma = _line_levels([dark, lum, chroma],
                                                 manifest)
    colour = line_lum - line_d > 18
    report["mode"] = "colour" if colour else "gray"
    lo, hi, ink = ink_levels(line_d, _cell_darkness(dark, manifest, inset))
    report["levels"] = [round(lo, 1), round(hi, 1)]
    report["ink_level"] = None if ink is None else round(ink, 1)
    if colour and _ink_in_grid_colour(dark, lum, manifest, inset, line_lum):
        report["notes"] = report.get("notes", []) + [
            "the writing is in (nearly) the grid's colour, which is "
            "removed with the grid, so strokes come out faint and thin: "
            "write in black or blue ink"]
    elif ink is not None and ink < 110:
        report["notes"] = report.get("notes", []) + [
            "faint writing (pencil or a light pen): coverage was "
            "stretched to the ink's own darkness"]
    if colour:
        line_map, level = chroma, line_chroma
    else:
        line_map = np.minimum(lum, int(min(line_lum * 1.3, 255)))
        level = line_lum
    dpi = manifest["page"]["dpi"]
    gap = grid["pitch_x"] - s
    max_shift = int(min(0.6 * gap, 2.5 * dpi / 25.4))
    cell_px = {k: s * v for k, v in (scales or {}).items()}
    if cell_px:
        median = float(np.median(list(cell_px.values())))
        report["resolution"] = {
            "cell_px": int(round(median)),
            "px_per_mm": round(median / grid.get("cell_mm", 20.0), 2)}
        if median < GOOD_CELL_PX:
            report["warning"] = "; ".join(filter(None, [
                report.get("warning"),
                "the photo is low resolution: each cell is about {} px "
                "across (aim for {}+); move closer or use the camera's "
                "full resolution".format(int(round(median)),
                                         2 * GOOD_CELL_PX)]))

    page_alpha = np.zeros(rectified.shape[:2], np.uint8) if debug_dir \
        else None
    statuses = []
    # The markers place cells to within a px or two; a curled sheet adds a
    # few mm at most (6 mm at 20 mm cells is far beyond a sheet lying on
    # a desk).
    shifts = _cell_shifts(line_map, manifest, max_shift, level,
                          int(round(0.3 * s)))
    for row, col, char in manifest["cells"]:
        box = _sheet.cell_box(manifest, row, col)
        dl, dt, dr, db = shifts[(row, col)]
        x0, y0, x1, y1 = (box[0] + dl + inset, box[1] + dt + inset,
                          box[2] + dr - inset, box[3] + db - inset)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1 = min(x1, dark.shape[1])
        y1 = min(y1, dark.shape[0])
        d = dark[y0:y1, x0:x1].astype(np.float32)
        result = analyse_cell(_coverage(d, lo, hi), char)
        if page_alpha is not None:
            page_alpha[y0:y1, x0:x1] = result["alpha"]
        source = "sheet:{}/r{}c{}".format(sid, row, col)
        if result["blank"]:
            report["blank"] += 1
            report["blank_cells"].append([row, col, char])
            statuses.append(((x0, y0, x1, y1), "blank", ""))
            continue
        reasons = list(result["reasons"])
        if cell_px.get((row, col), MIN_CELL_PX) < MIN_CELL_PX:
            reasons.append("low_res")
        flag = {"row": row, "col": col, "char": char,
                "reason": ",".join(reasons), "index": None} \
            if reasons else None
        if reasons and skip_flagged:
            report["flagged"].append(flag)
            statuses.append(((x0, y0, x1, y1), "skipped", flag["reason"]))
            continue
        q = _quality(result["alpha"], prof.em, reasons, char)
        if replace:
            old = [i for i, smp in enumerate(prof.samples(char))
                   if smp.source == source]
            best = max((prof.samples(char)[i].quality for i in old),
                       default=None)
            if best is not None and q < best - REPLACE_MARGIN:
                # a worse retake (blurry, low-res) keeps the earlier cut
                report["kept"].append({"row": row, "col": col,
                                       "char": char, "quality": q,
                                       "kept_quality": best})
                statuses.append(((x0, y0, x1, y1), "kept", "kept earlier"))
                continue
            for i in reversed(old):
                prof.remove(char, i, save=False)
            report["replaced"] += len(old)
        sample = prof.add_cell(char, result["alpha"], source=source,
                               quality=q, is_alpha=True, save=False)
        if sample is None:
            report["blank"] += 1
            report["blank_cells"].append([row, col, char])
            statuses.append(((x0, y0, x1, y1), "blank", ""))
            continue
        report["added"] += 1
        report["samples"].append({"char": char, "index": None,
                                  "quality": float(sample.quality),
                                  "source": source, "row": row,
                                  "col": col})
        if flag is not None:
            report["flagged"].append(flag)
            statuses.append(((x0, y0, x1, y1), "flagged", flag["reason"]))
        else:
            statuses.append(((x0, y0, x1, y1), "added", ""))
    # Indices only now: replacing a later cell of the same char shifts the
    # samples added before it.
    where: Dict[Tuple[str, str], int] = {}
    for ch in {smp["char"] for smp in report["samples"]}:
        for i, x in enumerate(prof.samples(ch)):
            where[(ch, x.source)] = i
    for smp in report["samples"]:
        smp["index"] = where.get((smp["char"], smp["source"]))
    by_cell = {(x["row"], x["col"]): x["index"] for x in report["samples"]}
    for flag in report["flagged"]:
        flag["index"] = by_cell.get((flag["row"], flag["col"]))
    report["cells"] = len(manifest["cells"])
    report["max_shift_px"] = int(max(
        (max(abs(v) for v in o) for o in shifts.values()), default=0))
    if report["max_shift_px"] > 0.1 * s:
        report["warning"] = "; ".join(filter(None, [
            report.get("warning"),
            "some cells sat up to {:.1f} mm from where the markers put them "
            "(curled paper, or a faint grid): check the overlay image"
            .format(report["max_shift_px"] * grid.get("cell_mm", 20.0)
                    / float(s))]))
    prof.save()
    report["ok"] = True
    if debug_dir:
        _write_debug(prof, debug_dir, sid, rectified, page_alpha, statuses,
                     manifest, report)
    return report


_STATUS_COLORS = {"added": (40, 170, 70), "flagged": (240, 140, 0),
                  "skipped": (220, 40, 40), "blank": (170, 170, 170),
                  "kept": (60, 110, 220)}


#: Longest side of the overlay and review images written for agents.
MAX_SIDE = 2000


def _write_debug(prof: HandProfile, debug_dir, sid: str,
                 rectified: np.ndarray, page_alpha: np.ndarray, statuses,
                 manifest: dict, report: dict) -> None:
    debug_dir = os.path.expanduser(os.fspath(debug_dir))
    os.makedirs(debug_dir, exist_ok=True)

    def path(name: str) -> str:
        return os.path.join(debug_dir, "{}-{}".format(sid, name))

    files = []
    PIL.Image.fromarray(rectified).save(path("rectified.jpg"), quality=90)
    files.append(path("rectified.jpg"))
    PIL.Image.fromarray(255 - page_alpha).save(path("dropout.png"))
    files.append(path("dropout.png"))

    # The overlay is for looking at: at most MAX_SIDE px, labels readable.
    overlay = PIL.Image.fromarray(rectified).convert("RGB")
    f = min(1.0, MAX_SIDE / float(max(overlay.size)))
    if f < 1.0:
        overlay = overlay.resize((int(overlay.width * f),
                                  int(overlay.height * f)),
                                 PIL.Image.LANCZOS)
    draw = PIL.ImageDraw.Draw(overlay)
    width = max(2, int(round(manifest["grid"]["line_width"] * f * 1.5)))
    size = max(int(manifest["grid"]["cell"] * f * 0.16), 11)
    try:
        font = PIL.ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        font = PIL.ImageFont.load_default()
    for (x0, y0, x1, y1), status, reason in statuses:
        c = _STATUS_COLORS[status]
        draw.rectangle([x0 * f, y0 * f, x1 * f, y1 * f], outline=c,
                       width=width)
        if reason:
            draw.text((x0 * f + width + 2, y0 * f + width + 1),
                      reason.replace(",", "\n"), fill=c, font=font)
    overlay.save(path("overlay.jpg"), quality=88)
    files.append(path("overlay.jpg"))
    report["overlay_image"] = path("overlay.jpg")

    items = [(x["char"], x["index"]) for x in report["samples"]
             if x["index"] is not None]
    if items:
        from handright.hand.cli import review_sheets
        notes = {(fl["char"], fl["index"]): fl["reason"]
                 for fl in report["flagged"] if fl.get("index") is not None}
        pages = review_sheets(prof, items, notes=notes,
                              title="sheet {}".format(sid),
                              max_side=MAX_SIDE)
        for k, page in enumerate(pages):
            name = path("review.png" if len(pages) == 1
                        else "review-{}.png".format(k + 1))
            page.save(name)
            files.append(name)
        report["review_image"] = path("review.png" if len(pages) == 1
                                      else "review-1.png")
    report["debug_files"] = files
