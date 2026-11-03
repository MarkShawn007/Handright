# coding: utf-8
"""Capture models: make a page look printed, written on, then scanned,
copied, faxed or photographed.

A rendered page is a perfect digital composite, but every real document
reaches its reader through a device. :class:`Effect` simulates that last
step (realism spec §8: FX1 flatbed and ADF scanners, FX2 phone camera
with a bowed, curled sheet on a desk, FX3 phone lighting and camera ISP,
FX4 scanner-app "enhance", FX7 output channels) plus the faint mirrored
ghost of a written back side (PP2). Every built-in step is physically
based numpy / OpenCV in linear light.

Augraphy (https://github.com/sparkfish/augraphy) is integrated as an
option: the ``augraphy`` parameter adds any of its augmentations to a
capture (ink and paper phases on the written page, post phase on the
captured image) and the ``augraphy`` preset runs its default pipeline on
the clean page. It is imported only when asked for (the import costs 2-3
s); no other preset uses it, since its versions of drum dirt, copier
speckle, flash glare and paper mottling did not model the defects as
well as the native ones.

Usage::

    from handright import handwrite
    from handright.effects import Effect, apply_effect, presets

    pages = handwrite(text, template, seed=1, effect=Effect("print-scan"))
    photo = Effect("phone", strength=0.8)(page_image, seed=7)
    copy = apply_effect(page_image, "photocopy", seed=7, jpeg_quality=80)

``presets()`` lists the named presets with Chinese and English descriptions
and their parameters; ``describe()`` documents every parameter. Both return
plain JSON-compatible dicts.

Every effect is deterministic for ``(seed, page)``: device traits (scanner
tone, glass dust, ADF streaks, copier drum dirt, lighting, white balance)
are drawn once per document, while skew, shadows and noise change from page
to page. The global ``random`` and ``numpy.random`` states are left
untouched (Augraphy steps seed and use them, then they are restored).
"""
import io
import math
import random
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw

from handright._rng import generator, seed_entropy

__all__ = ("Effect", "apply_effect", "presets", "describe")

_DEVICE_STREAM = 5  # spec §0.4 (layout and render use 0 and 1)
_N_LUT = 16384  # linear-light quantization for the output curves
_LIN_MAX = 1.25  # headroom above paper white for gains before the tone curve

_DEVICES = ("none", "flatbed", "adf", "copier", "fax", "phone", "scan-app")
_MODES = ("color", "gray", "bw")
_DESKS = ("random", "white", "grey", "wood", "dark")
_LIGHTS = ("daylight", "lamp", "flash")
_BALANCES = ("auto", "neutral", "warm", "cool")
_FAX_MODES = ("fine", "standard")

# per-document / per-page random keys (one generator per component, so a
# page-dependent branch never shifts a document-level draw)
(_K_TONE, _K_DUST, _K_GAIN, _K_LID, _K_LIGHT, _K_DESK, _K_ISP, _K_SHOW,
 _K_TONER, _K_AGE, _K_COPY, _K_FAX, _K_APP, _K_GEOM, _K_NOISE,
 _K_AUG) = range(1, 17)


# -- parameters ----------------------------------------------------------------
class _Param(object):
    __slots__ = ("name", "default", "kind", "unit", "doc", "choices")

    def __init__(self, name: str, default: Any, kind: str, unit: str,
                 doc: str, choices: Sequence[str] = ()) -> None:
        self.name = name
        self.default = default
        self.kind = kind
        self.unit = unit
        self.doc = doc
        self.choices = tuple(choices)


_PARAMS = (
    _Param("device", "flatbed", "choice", "",
           "capture device: none (clean page), flatbed scanner, adf "
           "(sheet-fed scanner), copier (photocopy, then scanned), fax, "
           "phone camera, scan-app (phone scanner app 'enhance')",
           _DEVICES),
    _Param("mode", "color", "choice", "",
           "output colour: color (RGB), gray (L) or bw (L, pure black and "
           "white)", _MODES),
    _Param("page_dpi", None, "number?", "dpi",
           "resolution of the input page; None reads image.info['dpi'] or "
           "assumes 300"),
    _Param("dpi", None, "number?", "dpi",
           "output resolution of scanners and copiers; None keeps page_dpi"),
    _Param("jpeg_quality", [85, 92], "range?", "",
           "quality of the final JPEG round trip, an int or [lo, hi] drawn "
           "once per document; None skips JPEG (lossless output)"),
    _Param("show_through", [0.02, 0.04], "range", "",
           "strength of the mirrored, blurred ghost of the writing on the "
           "back of the sheet (a different page in the same hand, when "
           "the back is written, see back_written); 80 g/m² copy paper "
           "0.02-0.035, notebook paper 0.04-0.07, thin draft paper "
           "0.08-0.12; a photographed sheet shows 0.15-0.55x of it; 0 "
           "disables"),
    _Param("show_through_shift", None, "number?", "lines",
           "vertical offset of the back side's writing in text-line "
           "pitches (0 = on the front's lines); None: 0 on ruled or grid "
           "paper (the same rules on both sides), random on blank paper"),
    _Param("back_written", None, "number?", "p",
           "chance (per document) that the back of the sheet is written "
           "on, so its ghost shows through; None: 0.6 on notebook ruling "
           "or grids, 0.35 on blank paper and letter-type sheets (信纸, "
           "检讨书 paper: sparse or framed rules, printed on one side)"),
    _Param("skew_deg", 0.4, "number", "deg",
           "spread of the page skew on the glass: never exactly square "
           "(at least 0.3x this), median about this value, at most 1.2 "
           "degrees"),
    _Param("lid", True, "bool", "",
           "flatbed: the sheet stops 0.4-4 mm short of the platen corner, "
           "so a band of lid shows along two edges with the paper-edge "
           "shadow (False: only the skew wedges)"),
    _Param("dust", 1.0, "number", "x",
           "amount of dust specks and hairs on the scanner glass (same "
           "image position on every page of a document)"),
    _Param("noise", 1.0, "number", "x", "sensor noise multiplier"),
    _Param("sharpen", 1.0, "number", "x", "device sharpening multiplier"),
    _Param("background_removal", 0.4, "number", "p",
           "chance (per document) that the scanner drives the paper to "
           "white instead of keeping its tone"),
    _Param("streaks", 0.0, "number", "",
           "adf: expected number of vertical streaks from dirt on the scan "
           "glass (fixed columns per document)"),
    _Param("toner", 0.0, "number", "x",
           "laser-printer look of the printed (non-handwritten) marks: "
           "light rules as a halftone with toner grain, solid black type "
           "kept solid, grey fills with fine grain, colour photos as a "
           "colour laser print, stray toner dots and faint fog (0 = off)"),
    _Param("age", 0.0, "number", "0-1",
           "paper ageing: yellowing (stronger at the edges), foxing spots "
           "and faded ink (0 = off)"),
    _Param("fax_mode", "fine", "choice", "",
           "fax resolution: fine 204x196 dpi or standard 204x98 dpi",
           _FAX_MODES),
    _Param("camera_pitch_deg", [3, 18], "range", "deg",
           "phone: camera tilt, small tilts the most likely; the top of "
           "the page recedes 85% of the time"),
    _Param("roll_deg", 4.0, "number", "deg", "phone: maximum camera roll"),
    _Param("sheet_curl", 0.008, "number", "xW",
           "phone: how far the loose sheet bows and curls off the desk, "
           "as a share of its width (0 = perfectly flat)"),
    _Param("fill", [0.85, 0.98], "range", "",
           "phone: share of the frame height covered by the page"),
    _Param("frame", None, "size?", "px",
           "phone: [width, height] of the photo; None gives a 3:4 frame "
           "about 1.15x the page height (3024x4032 for A4 at 300 dpi)"),
    _Param("desk", "random", "choice", "",
           "phone: surface under the sheet", _DESKS),
    _Param("light", "daylight", "choice", "",
           "phone: daylight (soft room light), lamp (desk lamp at night) "
           "or flash", _LIGHTS),
    _Param("light_gradient", [0.05, 0.2], "range", "",
           "phone: illumination falloff across the page"),
    _Param("vignette", [0.05, 0.15], "range", "",
           "phone: lens vignetting at the corners"),
    _Param("hand_shadow_p", 0.4, "number", "p",
           "phone: chance of the soft shadow of the photographer's hand or "
           "phone, entering from the photographer's side; it lands on the "
           "sheet only when the light is behind the photographer (never "
           "with flash)"),
    _Param("chromatic_aberration", 2.5e-4, "number", "",
           "phone: maximum lateral chromatic aberration (R/B scale "
           "difference)"),
    _Param("white_balance", "auto", "choice", "",
           "phone: white-balance error, auto / neutral / warm / cool",
           _BALANCES),
    _Param("long_edge", None, "range?", "px",
           "phone: resize the photo so its long edge is this (int or "
           "[lo, hi]) and re-encode, as chat apps do; None keeps the frame"),
    _Param("dewarp_residual_px", [1, 4], "range", "px",
           "scan-app: residual waviness left by the app's dewarp"),
    _Param("app_width", [1240, 2480], "range", "px",
           "scan-app: width of the exported page"),
    _Param("augraphy", None, "augraphy?", "",
           "Augraphy augmentations on top of the capture (needs the "
           "optional augraphy package, imported only when this is set): "
           "a list of steps, each a class name such as \"InkBleed\" or "
           "{\"name\": \"InkBleed\", \"phase\": \"ink\", ...keyword "
           "arguments}; ink and paper steps act on the written page before "
           "the capture, post steps on the captured image (default phase: "
           "Augraphy's own grouping); \"default\" runs Augraphy's default "
           "pipeline; seeded from the document seed and page"),
)
_PARAM_MAP = {p.name: p for p in _PARAMS}
_BASE = {p.name: p.default for p in _PARAMS}

# name -> (description_zh, description_en, overrides of _BASE)
_PRESETS = {
    "clean": (
        "不加任何采集效果，直接输出纸面合成图。",
        "No capture at all: the clean paper composite.",
        {"device": "none"}),
    "scan": (
        "平板扫描仪 300 dpi 彩色扫描存 JPEG：轻微歪斜、纸没推到角落而露出一条扫描盖和纸边阴影、"
        "光学模糊、CIS 色边、灯管与传感器不均、噪声、色调曲线、锐化、玻璃灰尘。",
        "Flatbed colour scan at 300 dpi saved as JPEG: slight skew, the "
        "sheet stopping short of the platen corner so a band of lid shows "
        "with the paper-edge shadow, optics blur, CIS colour fringe, lamp "
        "and sensor unevenness, noise, tone curve, sharpening, glass dust.",
        {}),
    "scan-gray": (
        "平板扫描仪灰度扫描。",
        "Flatbed greyscale scan.",
        {"mode": "gray"}),
    "scan-bw": (
        "平板扫描仪黑白（二值）扫描，浅色格线会断断续续。",
        "Flatbed black-and-white (1-bit look) scan; light rules break up.",
        {"mode": "bw", "jpeg_quality": None}),
    "adf": (
        "一体机自动进纸器（ADF）扫描：纸边外露出白、灰或黑色的进纸器衬板，"
        "进纸方向轻微拉伸，玻璃脏污造成的竖条纹固定在同一列。",
        "Sheet-fed (ADF) scan: the feeder's white, grey or black backing "
        "shows around the skewed sheet, a slight stretch along the feed and "
        "vertical streaks from glass dirt in fixed columns.",
        {"device": "adf", "skew_deg": 0.5, "lid": False, "streaks": 1.2,
         "jpeg_quality": [80, 90]}),
    "mfp-pdf": (
        "办公一体机扫成 PDF 的典型效果：200 dpi 灰度 JPEG"
        "（可用 handright.io.save_pdf 装进 PDF）。",
        "Office multifunction scan-to-PDF look: 200 dpi greyscale JPEG "
        "(wrap it with handright.io.save_pdf).",
        {"device": "adf", "mode": "gray", "dpi": 200, "skew_deg": 0.5,
         "lid": False, "streaks": 0.8, "jpeg_quality": [70, 85]}),
    "photocopy": (
        "复印件再扫描：字迹变黑变粗，浅色格线变淡或断成点，墨粉颗粒和散落的墨粉点，"
        "原件纸边印成黑线（盖子没盖时是黑边），边缘一圈印不到的白边，"
        "硒鼓脏污：顺着走纸方向的细条纹和每转一圈重复一次的污点，每页位置相同。",
        "A photocopy, then scanned: black, slightly heavy text, light rules "
        "fading or breaking into dots, toner grain and stray specks, the "
        "original's edge printed as a dark line (a black band when the lid "
        "was left open), an unprinted margin, drum dirt in the same place "
        "on every page: a thin streak along the feed and marks repeated "
        "once per drum turn.",
        {"device": "copier", "mode": "gray", "jpeg_quality": [80, 90],
         "background_removal": 0.7, "show_through": 0.0}),
    "fax": (
        "传真件：204×196 dpi 文本模式二值化，浅色格线基本消失，"
        "偶有传输噪声线。",
        "Fax: 204x196 dpi text-mode black and white, light rules vanish, "
        "occasional transmission line noise.",
        {"device": "fax", "mode": "bw", "jpeg_quality": None,
         "skew_deg": 0.6, "show_through": 0.0}),
    "phone": (
        "手机拍照：透视（顶部后倾）、纸张微微拱起和卷边、桌面（白、灰、木纹、深色）"
        "和接触阴影、光照渐变和暗角、偶有手或手机的软阴影、色差、ISP 降噪锐化、JPEG。",
        "Phone photo: perspective (top receding), a sheet that bows and "
        "curls a little, a desk (white, grey, wood or dark) with contact "
        "shadow, light falloff and vignetting, occasional soft hand or "
        "phone shadow, chromatic aberration, ISP denoise and sharpening, "
        "JPEG.",
        {"device": "phone", "jpeg_quality": [88, 95]}),
    "phone-flash": (
        "开闪光灯拍照：光从镜头旁打下，离镜头越远越暗，镜头正下方偶有反光，"
        "纸边只在远离镜头一侧有细阴影，白平衡偏冷，没有手影。",
        "Phone photo with flash: light from beside the lens falling off "
        "with distance from the camera, occasional glare straight below "
        "the lens, a thin shadow rim on the sheet's far edges, cool white "
        "balance, no hand shadow.",
        {"device": "phone", "light": "flash", "hand_shadow_p": 0.0,
         "jpeg_quality": [88, 95]}),
    "phone-night": (
        "夜里台灯下拍照：暖色偏色，侧光衰减明显，噪点和涂抹感更重。",
        "Phone photo under a desk lamp at night: warm cast, strong side "
        "falloff, heavier noise and denoise smearing.",
        {"device": "phone", "light": "lamp", "noise": 1.8,
         "hand_shadow_p": 0.6, "light_gradient": [0.12, 0.28],
         "jpeg_quality": [86, 93]}),
    "phone-wechat": (
        "手机拍照后经微信等聊天软件发送：长边 1280–1920 px，再压缩一次 JPEG。",
        "Phone photo sent through a chat app: long edge 1280-1920 px, "
        "re-encoded as JPEG.",
        {"device": "phone", "long_edge": [1280, 1920],
         "jpeg_quality": [75, 82]}),
    "scan-app": (
        "手机扫描 App 的“增强”效果（交作业、检讨书最常见）：透视矫正留有残差，"
        "背景提白但阴影边缘留灰，对比度和饱和度提高，锐化，JPEG。不带任何水印。",
        "Phone scanner-app 'enhance' look, the usual way homework is "
        "handed in: imperfect dewarp, paper pushed to white with grey "
        "residue at shadow edges, boosted contrast and saturation, "
        "sharpening, JPEG. Never any app branding.",
        {"device": "scan-app", "jpeg_quality": [70, 85]}),
    "scan-app-gray": (
        "手机扫描 App 灰度增强。",
        "Phone scanner-app greyscale enhance.",
        {"device": "scan-app", "mode": "gray", "jpeg_quality": [70, 85]}),
    "scan-app-bw": (
        "手机扫描 App 黑白增强。",
        "Phone scanner-app black-and-white enhance.",
        {"device": "scan-app", "mode": "bw", "jpeg_quality": [70, 85]}),
    "print-scan": (
        "打印出来的横线/格子纸或表格，手写后再用平板扫描：浅色格线是带墨粉颗粒的网点，"
        "黑色印刷字保持实黑，灰色底纹细匀的颗粒，彩色照片按彩色激光打印，"
        "零星墨粉点和极淡底灰，笔迹是真实墨水，最后彩色扫描。",
        "A printed ruled or grid template or form, written on by hand, "
        "then flatbed-scanned: light rules as a toner halftone with grain, "
        "solid black type kept solid, fine even grain in grey fills, "
        "colour photos as a colour laser print, stray toner dots and faint "
        "fog, real pen ink on top, colour scan.",
        {"toner": 1.0, "show_through": [0.015, 0.03],
         "background_removal": 0.7}),
    "aged": (
        "旧文件扫描：纸张泛黄（边缘更重）、少量霉斑、墨迹褪色，再彩色扫描。",
        "An old document, scanned: yellowed paper (more at the edges), a "
        "few foxing spots, faded ink, colour scan.",
        {"age": 1.0, "background_removal": 0.0}),
    "augraphy": (
        "Augraphy 库的默认流水线（墨迹、纸张、后期三个阶段随机组合的"
        "文档退化），直接作用在干净页面上，不经过本库的扫描或拍照模型；"
        "需要安装 augraphy，同一种子结果相同。",
        "Augraphy's default pipeline (random ink, paper and post-phase "
        "document degradations) on the clean page, without Handright's "
        "own scan or photo model; needs the augraphy package; the same "
        "seed gives the same result.",
        {"device": "none", "augraphy": "default", "jpeg_quality": None}),
}

def _check_number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value,
                                                 (int, float, np.number)):
        raise TypeError("{} must be a number, got {!r}".format(name, value))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("{} must be finite".format(name))
    return value


def _check_param(name: str, value):
    """Validate one parameter and return its JSON-friendly normal form."""
    spec = _PARAM_MAP.get(name)
    if spec is None:
        raise TypeError("unknown effect parameter {!r}; valid: {}".format(
            name, ", ".join(sorted(_PARAM_MAP))))
    kind = spec.kind
    if kind.endswith("?"):
        if value is None:
            return None
        kind = kind[:-1]
    if kind == "choice":
        if value not in spec.choices:
            raise ValueError("{} must be one of {}, got {!r}".format(
                name, ", ".join(spec.choices), value))
        return value
    if kind == "bool":
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError("{} must be True or False".format(name))
        return bool(value)
    if kind == "number":
        return _check_number(name, value)
    if kind == "range":
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError("{} range must be [lo, hi]".format(name))
            lo = _check_number(name, value[0])
            hi = _check_number(name, value[1])
            if hi < lo:
                raise ValueError("{} range must have lo <= hi".format(name))
            return [lo, hi]
        return _check_number(name, value)
    if kind == "augraphy":
        return _check_augraphy(value)
    if kind == "size":
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(int(v) != v or v < 16 for v in value)):
            raise ValueError("{} must be [width, height] in px".format(name))
        return [int(value[0]), int(value[1])]
    raise AssertionError(kind)


def _resolve(preset: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    if preset not in _PRESETS:
        raise ValueError("unknown effect preset {!r}, choose from {}".format(
            preset, ", ".join(_PRESETS)))
    params = dict(_BASE)
    params.update(_PRESETS[preset][2])
    for name, value in overrides.items():
        params[name] = _check_param(name, value)
    return {k: _check_param(k, v) for k, v in params.items()}


def presets() -> Dict[str, Dict[str, Any]]:
    """Named presets: ``{name: {description_zh, description_en, defaults}}``.

    ``defaults`` holds every parameter of the preset (see :func:`describe`).
    """
    out = {}
    for name, (zh, en, _) in _PRESETS.items():
        out[name] = {"description_zh": zh, "description_en": en,
                     "defaults": _resolve(name, {})}
    return out


def describe() -> Dict[str, Any]:
    """JSON-compatible reference of the effect parameters and presets."""
    params = {}
    for p in _PARAMS:
        entry = {"default": p.default, "type": p.kind, "doc": p.doc}
        if p.unit:
            entry["unit"] = p.unit
        if p.choices:
            entry["choices"] = list(p.choices)
        params[p.name] = entry
    return {
        "usage": "Effect(preset='scan', strength=1.0, **params); "
                 "handwrite(..., effect=Effect(...)) or "
                 "Effect(...)(image, seed=1) or "
                 "apply_effect(image, preset, seed, **params)",
        "strength": "0 = (almost) untouched input, 1 = calibrated defaults, "
                    "2 = heavy; magnitudes are clipped at the realism "
                    "limits, so no strength produces a broken device",
        "ranges": "a parameter typed 'range' takes a number or [lo, hi]; "
                  "ranges are drawn once per document (device traits) or "
                  "per page (placement, light, noise)",
        "params": params,
        "presets": presets(),
        "augraphy": {
            "installed": _augraphy_installed(),
            "phases": {"ink": list(_AUG_INK), "paper": list(_AUG_PAPER),
                       "post": "every other Augraphy augmentation"},
            "usage": "Effect('scan', augraphy=['InkBleed', {'name': "
                     "'DirtyDrum', 'phase': 'post', 'p': 1}]) or "
                     "Effect('augraphy') for Augraphy's default pipeline; "
                     "Scribbles runs with scribbles_type='lines' only and "
                     "nothing is downloaded",
        },
    }


# -- the public class ----------------------------------------------------------
class Effect(object):
    """A capture model: how the page reached its reader.

    ``preset`` names a starting point (see :func:`presets`), ``strength``
    scales every magnitude (0 = almost untouched, 1 = calibrated, 2 =
    heavy, never past the realism limits), and keyword arguments override
    single parameters (see :func:`describe`).

    The instance only stores plain parameters, so it pickles cheaply for
    ``multiprocessing``.
    """

    __slots__ = ("_preset", "_strength", "_overrides", "_params")

    def __init__(self, preset: str = "scan", strength: float = 1.0,
                 **overrides) -> None:
        strength = _check_number("strength", strength)
        if strength < 0:
            raise ValueError("strength must be >= 0")
        self._preset = preset
        self._strength = min(strength, 3.0)
        self._overrides = {k: _check_param(k, v)
                           for k, v in overrides.items()}
        self._params = _resolve(preset, self._overrides)

    # pickling: plain data only
    def __getstate__(self):
        return {"preset": self._preset, "strength": self._strength,
                "overrides": self._overrides}

    def __setstate__(self, state) -> None:
        self.__init__(state["preset"], state["strength"],
                      **state["overrides"])

    def __repr__(self) -> str:
        extra = "".join(", {}={!r}".format(k, v)
                        for k, v in sorted(self._overrides.items()))
        return "Effect({!r}, strength={}{})".format(self._preset,
                                                   self._strength, extra)

    def __eq__(self, other) -> bool:
        return (isinstance(other, Effect)
                and self.__getstate__() == other.__getstate__())

    def __hash__(self) -> int:
        return hash((self._preset, self._strength,
                     tuple(sorted(map(repr, self._overrides.items())))))

    @property
    def preset(self) -> str:
        return self._preset

    @property
    def strength(self) -> float:
        return self._strength

    @property
    def params(self) -> Dict[str, Any]:
        """Resolved parameters (a copy)."""
        return dict(self._params)

    def describe(self) -> Dict[str, Any]:
        """Plain-dict summary: preset, strength, parameters, pipeline."""
        p = self._params
        return {
            "preset": self._preset,
            "strength": self._strength,
            "params": dict(p),
            "pipeline": _pipeline_steps(p),
            "augraphy": list(_augraphy_steps(p)),
        }

    def apply(self, image: PIL.Image.Image, ink_alpha: Optional[np.ndarray],
              entropy: int, page: int) -> PIL.Image.Image:
        """Capture ``image`` (renderer contract).

        ``ink_alpha`` is the float32 HxW ink coverage in 0..1 (None
        estimates it from darkness), ``entropy`` the document seed and
        ``page`` the page number. Returns a new PIL image whose size and
        mode depend on the device (RGB for colour, L for gray/bw).
        """
        if not isinstance(image, PIL.Image.Image):
            raise TypeError("image must be a PIL image")
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            return _capture(self._params, self._strength, image, ink_alpha,
                            int(entropy), int(page))
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    def __call__(self, image: PIL.Image.Image, seed=None,
                 page: int = 0) -> PIL.Image.Image:
        """Capture any image; the ink coverage is estimated from darkness.

        ``seed`` (any hashable) makes the result reproducible; None draws a
        fresh one.
        """
        return self.apply(image, None, seed_entropy(seed), page)


def apply_effect(image: PIL.Image.Image, preset: str = "scan", seed=None,
                 strength: float = 1.0, page: int = 0,
                 **overrides) -> PIL.Image.Image:
    """One-call helper: ``Effect(preset, strength, **overrides)(image)``."""
    return Effect(preset, strength, **overrides)(image, seed=seed, page=page)


def _pipeline_steps(p: Dict[str, Any]):
    device = p["device"]
    aug = p["augraphy"]
    if device == "none":
        if aug == "default":
            return ["Augraphy default pipeline: ink phase on the page, "
                    "paper phase on a fresh sheet, ink printed onto it, "
                    "post phase"]
        return ["Augraphy {} phase: {}".format(ph, ", ".join(names))
                for ph, names in _aug_by_phase(aug)] if aug else []
    steps = ["Augraphy {} phase on the page: {}".format(ph, ", ".join(n))
             for ph, n in _aug_by_phase(aug) if ph != "post"] if aug else []
    if p["age"] > 0:
        steps.append("paper ageing: yellowing, mottling, foxing, ink fade")
    if p["toner"] > 0:
        steps.append("laser print: light rules as a clustered-dot halftone "
                     "per toner plane with misregistration, solid type "
                     "solid, grey fills and colour photos with fine toner "
                     "grain, stray dots, fog")
    if _show_strength_max(p) > 0 and device != "fax":
        steps.append("show-through of a written back side, when there is "
                     "one (PP2)")
    if device in ("flatbed", "adf"):
        steps += ["place and skew" + (", lid band, paper-edge shadow, "
                                      "platen edge"
                                      if device == "flatbed" and p["lid"]
                                      else ", feed stretch, backing"
                                      if device == "adf" else ""),
                  "glass dust and hairs (fixed per document)",
                  "optics blur in linear light (MTF)",
                  "CIS colour misregistration",
                  "lamp and sensor gain profile" +
                  (", glass streaks" if device == "adf" else ""),
                  "sensor noise and column pattern",
                  "scanner tone curve", "unsharp mask"]
    elif device == "copier":
        steps += ["original on the copier glass (lid band or black "
                  "band, edge line)",
                  "copier optics and tone (paper dropped, ink to toner)",
                  "toner grain and fog specks", "drum dirt: streaks along "
                  "the feed and marks repeated every drum turn (fixed per "
                  "document)", "unprinted margin",
                  "flatbed scan of the copy"]
    elif device == "fax":
        steps += ["sheet-fed skew", "fax resampling 204 dpi",
                  "text-mode threshold", "transmission line noise"]
    elif device in ("phone", "scan-app"):
        flash = p["light"] == "flash"
        steps += ["camera perspective, sheet bow and curl",
                  "desk (wood grain, felt or laminate) with contact and "
                  "lift shadows" + (" thrown away from the flash"
                                    if flash else ""),
                  ("flash falloff from the camera, glare at the lens's "
                   "mirror point" if flash else "light falloff") +
                  ", curvature shading, vignette"]
        if not flash:
            steps.append("shadow of the photographer's hand or phone when "
                         "the light is behind them")
        steps += ["white balance, local tone map",
                  "lens: chromatic aberration, depth of field, blur",
                  "sensor noise (denoised, low frequency)",
                  "filmic tone curve, chroma smoothing, luma sharpening" +
                  (", night-mode waxy denoise" if p["noise"] > 1.4
                   else "")]
        if device == "scan-app":
            steps += ["corner detection and imperfect dewarp",
                      "background normalization with grey residue",
                      "levels, saturation, strong unsharp mask"]
        elif p["long_edge"] is not None:
            steps += ["camera JPEG", "chat-app resize"]
    steps.append("colour mode: " + p["mode"])
    if p["dpi"] is not None and device in ("flatbed", "adf", "copier"):
        steps.append("resample to {:g} dpi".format(p["dpi"]))
    if p["jpeg_quality"] is not None:
        steps.append("JPEG round trip")
    if aug:
        steps += ["Augraphy post phase on the capture: " + ", ".join(n)
                  for ph, n in _aug_by_phase(aug) if ph == "post"]
    return steps


def _augraphy_steps(p: Dict[str, Any]):
    """The Augraphy steps an effect runs (plain dicts with name and
    phase): none for the native presets."""
    aug = p["augraphy"]
    if aug == "default":
        return [{"name": "default_augraphy_pipeline",
                 "phase": "ink, paper, post"}]
    return [dict(step) for step in aug or ()]


def _aug_by_phase(steps):
    """[(phase, [names])] in phase order."""
    out = []
    for ph in _AUG_PHASES:
        names = [st["name"] for st in steps if st["phase"] == ph]
        if names:
            out.append((ph, names))
    return out


def _show_strength_max(p) -> float:
    v = p["show_through"]
    return max(v) if isinstance(v, list) else v


# -- shared helpers ------------------------------------------------------------
_LIN_LUT = None


def _lin_lut() -> np.ndarray:
    global _LIN_LUT
    if _LIN_LUT is None:
        v = np.arange(256, dtype=np.float64) / 255.0
        _LIN_LUT = np.where(v <= 0.04045, v / 12.92,
                            ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _LIN_LUT


def _srgb(lin):
    """Linear light -> sRGB-encoded 0..1 (float, vectorized)."""
    lin = np.clip(lin, 0.0, None)
    return np.where(lin <= 0.0031308, lin * 12.92,
                    1.055 * np.power(lin, 1 / 2.4) - 0.055)


def _lin(enc):
    """sRGB-encoded 0..1 -> linear light."""
    enc = np.clip(enc, 0.0, None)
    return np.where(enc <= 0.04045, enc / 12.92,
                    np.power((enc + 0.055) / 1.055, 2.4))


def _to_linear(u8: np.ndarray) -> np.ndarray:
    return cv2.LUT(u8, _lin_lut())


def _encode(lin: np.ndarray, luts: np.ndarray, scale: float) -> np.ndarray:
    """Quantize linear ``lin`` (HxW or HxWxC) / ``scale`` into ``_N_LUT``
    steps and look up one uint8 curve per channel in ``luts`` (C x N)."""
    idx = np.empty(lin.shape, np.float32)
    np.multiply(lin, (_N_LUT - 1) / scale, out=idx)
    np.add(idx, 0.5, out=idx)
    np.clip(idx, 0, _N_LUT - 1, out=idx)
    idx = idx.astype(np.uint16)
    if lin.ndim == 2 or luts.shape[0] == 1:
        return np.take(luts[0], idx)
    out = np.empty(lin.shape, np.uint8)
    for c in range(lin.shape[2]):
        out[..., c] = np.take(luts[c], idx[..., c])
    return out


def _lut_grid(scale: float) -> np.ndarray:
    return np.linspace(0.0, scale, _N_LUT, dtype=np.float64)


def _draw(rng: np.random.Generator, value) -> float:
    if isinstance(value, list):
        return float(rng.uniform(value[0], value[1]))
    return float(value)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _fbm1d(rng: np.random.Generator, n: int, scale: float,
           octaves: int = 3) -> np.ndarray:
    """Unit-variance 1-D fractal noise with features about ``scale`` px."""
    out = np.zeros(n, np.float64)
    amp = 1.0
    total = 0.0
    x = np.arange(n, dtype=np.float64)
    for _ in range(octaves):
        s = max(scale, 2.0)
        k = int(n / s) + 3
        pts = rng.standard_normal(k)
        t = x / s
        i = np.floor(t).astype(np.int64)
        f = _smoothstep(t - i)
        out += amp * (pts[i] * (1 - f) + pts[i + 1] * f)
        total += amp * amp
        amp *= 0.5
        scale /= 2.0
    out /= math.sqrt(total) * 0.8  # smooth interpolation shrinks the sd
    return out.astype(np.float32)


def _field(rng: np.random.Generator, h: int, w: int, cell: float,
           aniso: float = 1.0) -> np.ndarray:
    """Unit-variance smooth 2-D noise with cells of ``cell`` px (stretched
    ``aniso`` times along x)."""
    gw = max(int(w / (cell * aniso)) + 3, 3)
    gh = max(int(h / cell) + 3, 3)
    g = rng.standard_normal((gh, gw)).astype(np.float32)
    up = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    sd = float(up.std())
    return up / sd if sd > 1e-6 else up


def _background(img: np.ndarray, factor: int = 8,
                blur: float = 6.0) -> np.ndarray:
    """Paper estimate: downscale, max filter, blur, upscale (FX4 step 3).

    ``blur`` is in downscaled pixels.
    """
    h, w = img.shape[:2]
    sw, sh = max(w // factor, 4), max(h // factor, 4)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, np.ones((5, 5), np.uint8))
    small = cv2.GaussianBlur(small, (0, 0), blur)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _luma709(lin: np.ndarray) -> np.ndarray:
    return lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722


def _usm(u8: np.ndarray, sigma: float, amount: float, threshold: float,
         under: Optional[float] = None, over: Optional[float] = None,
         floor: Optional[int] = None,
         ceil: Optional[int] = None) -> np.ndarray:
    """Unsharp mask on uint8 (like PIL's UnsharpMask, with OpenCV).

    ``under`` / ``over`` cap the undershoot / overshoot in levels, the halo
    control of camera ISPs: without it a thin dark stroke is driven to 0
    and loses its colour. ``floor`` / ``ceil`` are the lowest / highest
    levels a halo may reach (a stroke core is not pushed below the
    tone curve's toe, bright paper beside a stroke never clips to 255).
    """
    if amount <= 0 or sigma <= 0:
        return u8
    blur = cv2.GaussianBlur(u8, (0, 0), sigma)
    out = cv2.addWeighted(u8, 1.0 + amount, blur, -amount, 0)
    if threshold > 0:
        keep = cv2.absdiff(u8, blur) < threshold
        np.copyto(out, u8, where=keep)
    if under is not None:
        # dark pixels lose at most a quarter of their level (no black
        # cores)
        lo = np.maximum(cv2.subtract(u8, np.full_like(u8, int(under))),
                        cv2.multiply(u8, np.full_like(u8, 3), scale=1 / 4))
        np.maximum(out, lo, out=out)
    if over is not None:
        np.minimum(out, cv2.add(u8, np.full_like(u8, int(over))), out=out)
    if floor is not None:
        np.maximum(out, np.minimum(u8, np.uint8(floor)), out=out)
    if ceil is not None:
        np.minimum(out, np.maximum(u8, np.uint8(ceil)), out=out)
    return out


def _jpeg(img: PIL.Image.Image, quality: int) -> PIL.Image.Image:
    """JPEG round trip; the quality is recorded in ``info['jpeg_quality']``
    so the page can be saved again with the same tables (one compression,
    not two)."""
    buf = io.BytesIO()
    kwargs = {"quality": int(quality)}
    if img.mode == "RGB":
        kwargs["subsampling"] = 2  # 4:2:0
    img.save(buf, "JPEG", **kwargs)
    buf.seek(0)
    with PIL.Image.open(buf) as decoded:
        out = decoded.convert(img.mode)
    out.info["jpeg_quality"] = int(quality)
    return out


def _jpeg_quality(ctx: "_Ctx", value, key: int = 0) -> Optional[int]:
    """Document-level JPEG quality scaled by strength (None = skip)."""
    if value is None:
        return None
    q = _draw(ctx.doc(_K_ISP + 100 + key), value)
    q = 100.0 - (100.0 - q) * ctx.s
    q = int(round(min(max(q, 55.0), 100.0)))
    return None if q >= 99 else q


def _as_rgb(image: PIL.Image.Image) -> np.ndarray:
    if image.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
            image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white = PIL.Image.new("RGBA", image.size, (255, 255, 255, 255))
        white.alpha_composite(rgba)
        image = white
    if image.mode in ("I", "I;16", "F"):
        arr = np.asarray(image, dtype=np.float32)
        if image.mode != "F" or arr.max() > 1.0:
            arr = arr / max(float(arr.max()), 1.0)
        image = PIL.Image.fromarray(np.clip(arr * 255 + 0.5, 0, 255)
                                    .astype(np.uint8))
    return np.asarray(image.convert("RGB"))


def _estimate_alpha(u8: np.ndarray) -> np.ndarray:
    """Ink coverage guessed from darkness relative to the local paper."""
    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = np.maximum(_background(gray), 1.0)
    dark = 1.0 - gray / bg
    return np.clip((dark - 0.2) / 0.4, 0.0, 1.0).astype(np.float32)


class _Ctx(object):
    """Per-call state: parameters, strength and the device generators."""
    __slots__ = ("p", "s", "entropy", "page", "px_mm", "page_dpi")

    def __init__(self, p, s, entropy, page, page_dpi) -> None:
        self.p = p
        self.s = s
        self.entropy = entropy
        self.page = page
        self.page_dpi = page_dpi
        self.px_mm = page_dpi / 25.4

    def doc(self, key: int) -> np.random.Generator:
        """Generator for a device trait shared by every page."""
        return generator(self.entropy, _DEVICE_STREAM, 0, key)

    def pager(self, key: int) -> np.random.Generator:
        """Generator for a per-page draw."""
        return generator(self.entropy, _DEVICE_STREAM, 1, self.page, key)

    @property
    def k300(self) -> float:
        """Page pixels per pixel at 300 dpi (spec px values are at 300)."""
        return self.page_dpi / 300.0

    def t(self) -> float:
        """Interpolation weight toward the calibrated look (<= 1)."""
        return min(self.s, 1.0)


# -- dispatcher ----------------------------------------------------------------
def _capture(p, s, image, ink_alpha, entropy, page) -> PIL.Image.Image:
    device = p["device"]
    mode = p["mode"]
    out_mode = "RGB" if mode == "color" else "L"
    if s <= 0 or (device == "none" and not p["augraphy"]):
        if device == "none":
            return image.copy()
        return image.convert(out_mode) if image.mode != out_mode else \
            image.copy()
    page_dpi = p["page_dpi"]
    if page_dpi is None:
        dpi = image.info.get("dpi")
        try:
            page_dpi = float(dpi[0]) if dpi else 300.0
        except (TypeError, ValueError, IndexError):
            page_dpi = 300.0
        if not 50.0 <= page_dpi <= 2400.0:
            page_dpi = 300.0
    ctx = _Ctx(p, s, entropy, abs(page), page_dpi)
    if device == "none":  # Augraphy alone, on the clean page
        return _augraphy_only(ctx, image)
    u8 = _as_rgb(image)
    if p["augraphy"]:  # Augraphy's ink and paper phases on the page
        u8 = _augraphy_page(ctx, u8)
    h, w = u8.shape[:2]
    if ink_alpha is None:
        alpha = _estimate_alpha(u8)
    else:
        alpha = np.asarray(ink_alpha, dtype=np.float32)
        if alpha.shape != (h, w):
            alpha = cv2.resize(alpha, (w, h),
                               interpolation=cv2.INTER_LINEAR)
        alpha = np.clip(alpha, 0.0, 1.0)
    lin = _to_linear(u8)
    del u8
    if p["age"] > 0:
        _age(ctx, lin, alpha)
    if p["toner"] > 0:
        _toner(ctx, lin, alpha)
    if device != "fax":
        _show_through(ctx, lin, alpha)
    if device in ("flatbed", "adf"):
        out = _scanner(ctx, lin, adf=device == "adf")
    elif device == "copier":
        out = _copier(ctx, lin)
    elif device == "fax":
        out = _fax(ctx, lin)
    elif device == "phone":
        out = _phone(ctx, lin)
    else:
        out = _scan_app(ctx, lin)
    if p["augraphy"]:  # and its post phase on the captured image
        out = _augraphy_post(ctx, out)
    return out


# -- PP2 show-through ----------------------------------------------------------
def _line_pitch(profile: np.ndarray, px_mm: float) -> float:
    """Text-line pitch from the autocorrelation of the ink row profile."""
    fallback = 8.5 * px_mm
    p = profile.astype(np.float64) - profile.mean()
    n = p.size
    if n < 16 or p.std() < 1e-6:
        return fallback
    spec = np.fft.rfft(p, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    ac /= max(ac[0], 1e-12)
    lo = max(int(3 * px_mm), 2)
    hi = min(int(30 * px_mm), n // 2)
    if hi <= lo + 2:
        return fallback
    # first minimum after the central lobe, then the highest peak
    d = np.diff(ac[:hi])
    start = lo
    neg = np.nonzero(d[1:] > 0)[0]
    if neg.size:
        start = max(lo, int(neg[0]) + 1)
    if start >= hi - 1:
        return fallback
    lag = start + int(np.argmax(ac[start:hi]))
    if ac[lag] < 0.15:
        return fallback
    return float(lag)


def _line_phase(profile: np.ndarray, pitch: float) -> float:
    """Row offset (0..pitch) of the text-line centres: the comb through
    the ink row profile with the most ink."""
    n = profile.size
    best, phase = -1.0, 0.0
    for ph in np.arange(0.0, pitch, max(pitch / 24.0, 0.5)):
        rows = np.arange(ph, n, pitch)
        score = float(np.interp(rows, np.arange(n), profile).sum())
        if score > best:
            best, phase = score, float(ph)
    return phase


def _runs(on: np.ndarray) -> np.ndarray:
    """Centres of the runs of True in a 1-D mask."""
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return (starts + ends - 1) / 2.0


def _sparse_ruling(printed: np.ndarray, mm: float) -> bool:
    """Letter-type ruling (信纸, 检讨书 paper) in a mask of printed pixels:
    horizontal rules 9.3 mm or more apart, or closed by a frame rule on
    both sides, and no grid. Notebook rules are 6-9 mm apart."""
    h, w = printed.shape
    rows = _runs(printed.mean(axis=1) > 0.3)
    cols = _runs(printed.mean(axis=0) > 0.3)
    if rows.size < 3 or cols.size >= 4:  # dots or a grid
        return False
    pitch = float(np.median(np.diff(rows))) / max(mm, 1e-6)
    framed = cols.size == 2 and cols[0] < 0.25 * w and cols[1] > 0.75 * w
    return pitch >= 9.3 or framed


def _desk_kind(ctx: _Ctx) -> str:
    """The desk under a photographed sheet (the draw ``_phone_frame``
    makes, repeated here without disturbing it)."""
    desk = ctx.p["desk"]
    pick = _DESK_NAMES[int(ctx.doc(_K_DESK).choice(4, p=_DESK_P))]
    return pick if desk == "random" else desk


# show-through seen from the front of a sheet lying on a desk: only light
# reflected back through the paper reaches the back's ink
_DESK_SHOW = {"white": 0.55, "grey": 0.45, "wood": 0.4, "dark": 0.15}


def _back_page(rng: np.random.Generator, small: np.ndarray,
               mm: float, ruled: bool) -> Optional[np.ndarray]:
    """Ink coverage of a plausible back side, built from this page's own
    text-line strips (so it has the same hand and size) but laid out
    afresh: other lines, other line lengths and paragraph breaks, its own
    margin, starting and ending on other lines. Returned unmirrored, in
    the coordinates of ``small``; None when the page has no text lines.
    """
    sh, sw = small.shape
    prof = small.mean(axis=1)
    pitch = _line_pitch(prof, mm)
    if pitch < 2.0:
        return None
    phase = _line_phase(prof, pitch)
    half = pitch / 2.0
    centres = np.arange(phase, sh, pitch)
    strips = []  # (centre row, x0, x1, ink)
    for c in centres:
        y0, y1 = int(round(c - half)), int(round(c + half))
        if y0 < 0 or y1 > sh:
            continue
        cols = small[y0:y1].sum(axis=0)
        ink = float(cols.sum())
        on = np.nonzero(cols > 0.02 * max(float(cols.max()), 1e-6))[0]
        if on.size == 0:
            continue
        strips.append((c, int(on[0]), int(on[-1]) + 1, ink))
    if not strips:
        return None
    top_ink = max(s[3] for s in strips)
    strips = [s for s in strips if s[3] > 0.15 * top_ink]
    bx0 = int(np.percentile([s[1] for s in strips], 30))
    bx1 = int(np.percentile([s[2] for s in strips], 70))
    width = max(bx1 - bx0, 1)
    # only full lines are reused: never a signature, a date or a short
    # paragraph end in its own place
    src = [s for s in strips if s[2] - s[1] >= 0.75 * width] or strips
    rows = [k for k, c in enumerate(centres)
            if c - half >= 0 and c + half <= sh]
    if not rows:
        return None
    first = min(int(np.argmin(np.abs(centres - s[0]))) for s in strips)
    last = max(int(np.argmin(np.abs(centres - s[0]))) for s in strips)
    lo_row, hi_row = rows[0], rows[-1]
    if ruled:  # the paper's first writable line, or a line or two on
        start = first + int(rng.choice(3, p=(0.45, 0.35, 0.2)))
    else:
        start = first + int(rng.choice([-2, -1, 1, 2, 0],
                                       p=[0.15, 0.3, 0.25, 0.15, 0.15]))
        start = max(start, int(np.ceil((0.06 * sh - phase) / pitch)))
    start = min(max(start, lo_row), hi_row)
    if rng.random() < 0.55:  # the back is a full page
        end = hi_row - int(rng.integers(0, 3))
    else:
        end = start + int(rng.integers(3, max(last - first, 4) + 4))
    hi_row = min(hi_row, int((0.94 * sh - phase) / pitch))
    end = min(max(end, start), hi_row)
    if end == last and start == first:
        end = max(start, end - 1)
    back = np.zeros_like(small)
    margin = rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 8.0) * mm
    margin = min(max(margin, 4.0 * mm - bx0), sw - 4.0 * mm - bx1)
    indent = 2.0 * pitch * rng.uniform(0.8, 1.0)
    rows_h = int(round(2 * half))
    order = []
    para_first = rng.random() < 0.4  # else it goes on from the front
    for k in range(start, end + 1):
        if not order:  # every source line once before any comes back
            order = list(rng.permutation(len(src)))
        c, x0, x1, _ = src[int(order.pop())]
        is_end = k == end or rng.random() < 0.15
        left = bx0 + margin + rng.normal(0.0, 0.6 * mm)
        if para_first:
            left += indent
        right = bx1 + margin - abs(rng.normal(0.0, 1.5 * mm))
        if is_end:  # the last line of a paragraph stops short
            right = left + (right - left) * rng.uniform(0.15, 0.9)
        para_first = is_end
        y0 = int(round(c - half))
        # the line's text starts at a random place (rolled round), so a
        # line used twice never puts its marks in the same columns
        seg = small[y0:y0 + rows_h, x0:x1]
        seg = np.roll(seg, -int(rng.integers(0, max(x1 - x0, 1))), axis=1)
        moved = np.zeros((seg.shape[0], sw), np.float32)
        a = int(round(left))
        lo, hi = max(a, 0), min(a + seg.shape[1], int(min(max(right, 0),
                                                         sw)))
        if hi > lo:
            moved[:, lo:hi] = seg[:, lo - a:hi - a]
        cy = int(round(centres[k] - half + rng.normal(0.0, 0.3 * mm)))
        ya, yb = max(cy, 0), min(cy + moved.shape[0], sh)
        if yb > ya:
            np.maximum(back[ya:yb], moved[ya - cy:yb - cy], out=back[ya:yb])
    return back


def _show_through(ctx: _Ctx, lin: np.ndarray, alpha: np.ndarray) -> None:
    """Multiply a faint mirrored ghost of the back side into ``lin``.

    Whether the back is written is decided once per document; the back
    is a different page in the same hand (see :func:`_back_page`), never
    this page's own layout mirrored. A photographed sheet lying on a desk
    is lit from the front only, so its ghost is fainter (darker desks
    reflect less light back through the paper).
    """
    doc = ctx.doc(_K_SHOW)
    rng = ctx.pager(_K_SHOW)
    strength = _draw(doc, ctx.p["show_through"])
    written = doc.random()
    strength = min(strength * ctx.s, 0.15)
    if strength <= 0 or float(alpha.max()) < 0.05:
        return
    if ctx.p["device"] in ("phone", "scan-app"):
        strength *= _DESK_SHOW[_desk_kind(ctx)]
    h, w = alpha.shape
    sub_a = alpha[::4, ::4]
    sub = lin[::4, ::4]
    ink = sub[sub_a > 0.85]
    paper = sub[sub_a < 0.02]
    if len(ink) < 8 or len(paper) < 8:
        return
    ink_c = np.median(ink, axis=0)
    paper_c = np.maximum(np.median(paper, axis=0), 1e-4)
    k = -np.log(np.clip(ink_c / paper_c, 1e-3, 1.0))
    k = 0.4 * k + 0.6 * k.mean()  # desaturated through the paper
    if float(k.max()) <= 0.05:
        return
    # printed rules or grid: notebook-type paper, written on both sides
    # more often than a letter or a blank sheet; a letter or 检讨书 sheet
    # (sparse rules, printed on one side) counts as blank
    y = _luma709(paper)
    ruled = float((y < 0.93 * np.median(y)).mean()) > 0.004
    if ruled:
        printed = (_luma709(sub) < 0.93 * float(np.median(y))) & (
            sub_a < 0.02)
        ruled = not _sparse_ruling(printed, ctx.px_mm / 4.0)
    p_back = ctx.p["back_written"]
    if p_back is None:
        p_back = 0.6 if ruled else 0.35
    if written >= p_back:
        return
    f = 2
    sw, sh = max(w // f, 2), max(h // f, 2)
    small = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
    mm = ctx.px_mm / f
    back = _back_page(rng, small, mm, ruled)
    if back is None:
        return
    pitch = _line_pitch(small.mean(axis=1), mm)
    shift = ctx.p["show_through_shift"]
    if shift is None:  # ruled both sides: the same lines; else anywhere
        shift = 0.0 if ruled else float(doc.uniform(0.0, 1.0))
    dy = shift * pitch + rng.normal(0.0, 0.4 * mm)
    dx = rng.normal(0.0, 1.0 * mm)
    rot = math.radians(rng.normal(0.0, 0.15))
    cx, cy = (sw - 1) / 2.0, (sh - 1) / 2.0
    ca, sa = math.cos(rot), math.sin(rot)
    # mirror about the vertical axis, rotate about the centre, shift
    m = np.array([[-ca, -sa, 0.0], [-sa, ca, 0.0]], np.float64)
    m[0, 2] = cx + dx - (m[0, 0] * cx + m[0, 1] * cy)
    m[1, 2] = cy + dy - (m[1, 0] * cx + m[1, 1] * cy)
    back = cv2.warpAffine(back, m, (sw, sh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    sigma = rng.uniform(0.25, 0.4) * mm
    back = cv2.GaussianBlur(back, (0, 0), sigma)
    if float(back.max()) <= 1e-4:
        return
    tr = np.empty((sh, sw, 3), np.float32)
    for c in range(3):
        tr[..., c] = np.exp(-k[c] * strength * back)
    tr = cv2.resize(tr, (w, h), interpolation=cv2.INTER_LINEAR)
    lin *= tr


# -- paper ageing and laser toner (before capture) -----------------------------
def _paper_estimate(lin: np.ndarray) -> np.ndarray:
    return np.maximum(_background(lin), 1e-4)


def _age(ctx: _Ctx, lin: np.ndarray, alpha: np.ndarray) -> None:
    """Yellowed paper (more at the edges), mottling, foxing, faded ink."""
    age = min(ctx.p["age"] * ctx.s, 1.6)
    doc = ctx.doc(_K_AGE)
    h, w = alpha.shape
    mm = ctx.px_mm
    est = _paper_estimate(lin)
    # faded ink: transmittance relative to the paper raised to < 1
    fade = doc.uniform(0.12, 0.22) * age
    t = np.clip(lin / est, 1e-4, 1.0)
    expo = 1.0 - fade * alpha
    lin[...] = est * np.power(t, expo[..., None])
    # yellowing tint, stronger within ~1.5 cm of the edges
    ys = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
    xs = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
    band = doc.uniform(10, 20) * mm
    edge = np.exp(-np.minimum(ys[:, None], xs[None, :]) / band)
    base = np.array([1.0, 0.985, 0.93], np.float32)
    rim = np.array([1.0, 0.965, 0.86], np.float32)
    lowh, loww = max(h // 8, 8), max(w // 8, 8)
    tint = np.empty((lowh, loww, 3), np.float32)
    edge_s = cv2.resize(edge, (loww, lowh), interpolation=cv2.INTER_AREA)
    for c in range(3):
        tint[..., c] = (base[c] ** age) * (rim[c] ** (age * edge_s))
    # mottling (cloudy, a few cm to a few mm) and fine grain, as fractal
    # noise fields at 1/4 resolution
    qh, qw = max(h // 4, 16), max(w // 4, 16)
    q_mm = mm / 4.0
    mott = (_field(doc, qh, qw, 12.0 * q_mm)
            + 0.6 * _field(doc, qh, qw, 5.0 * q_mm)
            + 0.35 * _field(doc, qh, qw, 2.0 * q_mm))
    mott = cv2.GaussianBlur(mott, (0, 0), 2.0)
    mott /= max(float(mott.std()), 1e-6)
    grain = doc.standard_normal((qh, qw), dtype=np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.7)
    grain /= max(float(grain.std()), 1e-6)
    texture = 1.0 + age * (0.012 * mott + 0.004 * grain)
    texture = cv2.resize(texture, (loww * 2, lowh * 2),
                         interpolation=cv2.INTER_AREA)
    tint = cv2.resize(tint, (loww * 2, lowh * 2),
                      interpolation=cv2.INTER_CUBIC) * texture[..., None]
    lin *= cv2.resize(tint, (w, h), interpolation=cv2.INTER_CUBIC)
    # foxing: a few soft brown spots
    n = int(min(doc.poisson(3.0 * age), 10))
    od = np.array([0.03, 0.06, 0.12], np.float32)
    for _ in range(n):
        r = doc.uniform(0.6, 3.0) * mm
        x0, y0 = doc.uniform(0, w), doc.uniform(0, h)
        dens = doc.uniform(0.4, 1.2) * age
        size = int(r * 4) + 3
        x1, y1 = int(x0) - size, int(y0) - size
        yy, xx = np.mgrid[0:2 * size + 1, 0:2 * size + 1].astype(np.float32)
        d2 = ((xx - size - (x0 - int(x0))) ** 2
              + (yy - size - (y0 - int(y0))) ** 2) / (r * r)
        spot = np.exp(-d2) * (1.0 + 0.5 * doc.standard_normal(d2.shape))
        spot = np.clip(cv2.GaussianBlur(spot.astype(np.float32), (0, 0),
                                        max(r / 4, 0.7)), 0, None)
        _multiply_patch(lin, x1, y1, np.exp(-spot[..., None] * od * dens))


def _multiply_patch(lin: np.ndarray, x: int, y: int,
                    patch: np.ndarray) -> None:
    h, w = lin.shape[:2]
    ph, pw = patch.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + pw, w), min(y + ph, h)
    if x1 <= x0 or y1 <= y0:
        return
    lin[y0:y1, x0:x1] *= patch[y0 - y:y1 - y, x0 - x:x1 - x]


def _toner(ctx: _Ctx, lin: np.ndarray, alpha: np.ndarray) -> None:
    """Make the printed (non-ink) marks look laser printed; what happens
    depends on what was printed:

    * thin light or mid-tone lines (ruling, grid, light grey type) are
      rebuilt as a clustered-dot halftone (:func:`_halftone`) with toner
      grain and density drift along them;
    * solid black type and dark lines stay solid (a laser prints solid
      black solid): grain and noise only at their anti-aliased edges;
    * large grey fills (table header bars) get fine, even toner grain;
    * large colour areas (a photo) print like a colour laser: slightly
      desaturated, their blacks limited to the toner's maximum density,
      fine C, M and Y grain, never a grey halftone.

    Stray toner dots land beside the lines and type, a faint fog of
    specks on the blank paper. Handwriting is never touched.
    """
    amount = min(ctx.p["toner"] * ctx.s, 2.0)
    rng = ctx.pager(_K_TONER)
    h, w = alpha.shape
    mm = ctx.px_mm
    near_ink = cv2.dilate((alpha > 0.02).astype(np.uint8),
                          np.ones((5, 5), np.uint8))
    flat = lin.reshape(-1, 3)
    paper_rgb = _paper_rgb(lin)
    areas = _print_areas(ctx, lin, paper_rgb, near_ink)
    if areas is not None:
        _toner_areas(ctx, flat, paper_rgb, areas, near_ink, amount)
    luma = cv2.transform(lin, np.float32([[0.2126, 0.7152, 0.0722]]))
    est = np.maximum(_background(luma), 1e-4)
    ratio = luma / est
    del luma
    cand = (ratio < 0.985) & (near_ink == 0)
    if areas is not None:
        cand &= areas == 0
    idx = np.flatnonzero(cand)
    if idx.size == 0:
        return
    od_l = -np.log(np.clip(ratio.ravel()[idx], 1e-3, 1.0))
    printed = _smoothstep((od_l - 0.02) / 0.06)
    keep = printed > 0
    idx, od_l, printed = idx[keep], od_l[keep], printed[keep]
    if idx.size == 0:
        return
    ys, xs = np.divmod(idx, w)
    pix = flat[idx]
    # the paper under the mark: local brightness, page-wide colour
    tint = paper_rgb / float(paper_rgb @ np.float32([0.2126, 0.7152,
                                                     0.0722]))
    paper = est.ravel()[idx][:, None] * tint[None, :]
    od = -np.log(np.clip(pix / np.maximum(paper, 1e-4), 1e-4, 1.0))
    # solid type and dark lines with their anti-aliased edges
    img = np.zeros(h * w, np.uint8)
    img[idx[od_l > 1.2]] = 1
    r = max(int(round(2 * ctx.k300)), 1)
    solid = cv2.dilate(img.reshape(h, w), np.ones((2 * r + 1,) * 2,
                                                  np.uint8)).ravel()[idx] > 0
    # toner grain (fine) and density drift along the lines (mm scale),
    # fading out in solid toner: only the edges of black type get noisy
    fine = rng.standard_normal(idx.size).astype(np.float32)
    lw, lh = max(w // 8, 4), max(h // 8, 4)
    drift = _field(rng, lh, lw, 3.0 * mm / 8.0)
    drift = drift[np.minimum(ys // 8, lh - 1), np.minimum(xs // 8, lw - 1)]
    wt = np.where(solid, np.clip((1.4 - od_l) / 1.2, 0.05, 1.0), 1.0)
    gain = 1.0 + amount * (0.25 * fine + 0.06 * drift) * wt
    np.clip(gain, 0.25, 1.9, out=gain)
    od *= (1.0 + (gain - 1.0) * printed)[:, None]
    flat[idx] = paper * np.exp(-od)
    screen = ~solid & (printed > 0.4)
    _halftone(ctx, flat, h, w, idx[screen], od[screen], near_ink)
    # stray toner dots beside the printed lines and type, faint fog
    core = np.zeros(h * w, np.uint8)
    core[idx[printed > 0.5]] = 1
    core = core.reshape(h, w)
    if not core.any():
        return
    direction = np.minimum(np.median(od[printed > 0.5], axis=0), 2.0)
    strength = float(direction.mean())
    direction = direction / max(strength, 1e-6)
    ring = cv2.dilate(core, np.ones((7, 7), np.uint8)) - cv2.dilate(
        core, np.ones((3, 3), np.uint8))
    ring[near_ink > 0] = 0
    rys, rxs = np.nonzero(ring)
    if rys.size == 0:
        return
    n = int(min(rys.size * 0.006 * amount, 4000))
    pick = rng.integers(0, rys.size, n)
    fog_n = int(h * w / (mm * mm) / 100.0 * rng.uniform(0.5, 2.0) * amount)
    dy = np.concatenate([rys[pick], rng.integers(0, h, fog_n)])
    dx = np.concatenate([rxs[pick], rng.integers(0, w, fog_n)])
    dv = np.concatenate([rng.uniform(0.15, 0.6, n) * strength,
                         rng.uniform(0.04, 0.15, fog_n)]).astype(np.float32)
    # splat each dot as a small gaussian (sigma 0.5 px at 300 dpi)
    sig = 0.5 * ctx.k300
    r = max(int(math.ceil(2.5 * sig)), 1)
    k1 = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    kern = (np.outer(k1, k1) / (2 * math.pi * sig * sig) * 2.2).astype(
        np.float32)
    for oy in range(-r, r + 1):
        for ox in range(-r, r + 1):
            yy, xx = dy + oy, dx + ox
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            f = np.exp(-dv[ok] * kern[oy + r, ox + r])
            sel = yy[ok] * w + xx[ok]
            flat[sel] *= np.power(f[:, None], direction[None, :])


def _print_areas(ctx: _Ctx, lin: np.ndarray, paper: np.ndarray,
                 near_ink: np.ndarray) -> Optional[np.ndarray]:
    """Large printed areas (what survives an opening of about 1.2 mm),
    HxW int8: 2 a grey fill, 3 a colour area (a photo), 0 elsewhere; None
    when there are none. Found at quarter resolution against the page's
    paper colour; colour is where the channels' densities differ
    (handwriting left out)."""
    h, w = lin.shape[:2]
    f = 4
    sw, sh = max(w // f, 1), max(h // f, 1)
    sub = cv2.resize(lin, (sw, sh), interpolation=cv2.INTER_AREA)
    od = -np.log(np.clip(sub / paper[None, None, :], 1e-4, 1.0))
    odl = od @ np.float32([0.2126, 0.7152, 0.0722])
    side = max(int(round(1.2 * ctx.px_mm / f)), 3)
    big = cv2.morphologyEx((odl > 0.06).astype(np.uint8), cv2.MORPH_OPEN,
                           np.ones((side, side), np.uint8))
    if not big.any():
        return None
    clear = cv2.resize(near_ink, (sw, sh),
                       interpolation=cv2.INTER_NEAREST) == 0
    # colour areas of at least (4 mm)^2, closed over their neutral parts
    # (a dark suit, a white collar); the rest of the large areas is fill
    col = ((big > 0) & clear & (od.max(axis=2) - od.min(axis=2) > 0.15)
           ).astype(np.uint8)
    out = big * np.uint8(2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(col)
    keep = stats[:, cv2.CC_STAT_AREA] >= (4.0 * ctx.px_mm / f) ** 2
    keep[0] = False
    if keep.any():
        k = int(round(3.0 * ctx.px_mm / f)) | 1
        photo = cv2.morphologyEx(keep[lab].astype(np.uint8),
                                 cv2.MORPH_CLOSE, cv2.getStructuringElement(
                                     cv2.MORPH_ELLIPSE, (k, k)))
        out[(photo > 0) & (big > 0)] = 3
    # the anti-aliased rim and a photo's frame belong to the area
    out = cv2.dilate(out, np.ones((3, 3), np.uint8))
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
    return out.astype(np.int8)


def _toner_areas(ctx: _Ctx, flat: np.ndarray, paper: np.ndarray,
                 areas: np.ndarray, near_ink: np.ndarray,
                 amount: float) -> None:
    """Large fills and colour areas of :func:`_toner`, against the page's
    paper colour: grain in the toner coverage (strongest in the
    mid-tones, nothing on paper white or in a solid); colour areas also
    desaturated and limited to the toner's maximum density."""
    rng = ctx.pager(_K_TONER + 3)
    doc = ctx.doc(_K_TONER + 3)
    idx = np.flatnonzero((areas.ravel() > 0) & (near_ink.ravel() == 0))
    if idx.size == 0:
        return
    ratio = flat[idx] / paper[None, :]
    keep = ratio.min(axis=1) < 1.0  # paper-white specks stay as they are
    idx, ratio = idx[keep], ratio[keep]
    od = -np.log(np.clip(ratio, 1e-4, 1.0))
    printed = _smoothstep((od.mean(axis=1) - 0.02) / 0.06)
    photo = areas.ravel()[idx] == 3
    if photo.any():
        o = od[photo]
        m = o.mean(axis=1, keepdims=True)
        o = m + (o - m) * doc.uniform(0.85, 0.92)
        knee, top = 2.0, doc.uniform(3.4, 3.9)
        hi = o > knee
        o[hi] = knee + (top - knee) * np.tanh((o[hi] - knee) / (top - knee))
        od[photo] = o
    cov = 1.0 - np.exp(-od)
    spread = 4.0 * cov * (1.0 - cov)
    noise = np.repeat(rng.standard_normal((idx.size, 1), dtype=np.float32),
                      3, axis=1)
    if photo.any():  # C, M and Y toner grain apart
        noise[photo] += 0.8 * rng.standard_normal((int(photo.sum()), 3),
                                                  dtype=np.float32)
    cov = np.clip(cov + amount * 0.06 * spread * noise * printed[:, None],
                  0.0, 0.9999)
    flat[idx] = paper[None, :] * (1.0 - cov)


_SPOT = None


def _spot_threshold(cover: np.ndarray) -> np.ndarray:
    """Threshold of the round clustered-dot spot function
    ``(cos 2pi u + cos 2pi v) / 2`` that inks the area share ``cover``."""
    global _SPOT
    if _SPOT is None:
        g = (np.arange(256) + 0.5) / 256.0
        f = 0.5 * (np.cos(2 * np.pi * g)[:, None]
                   + np.cos(2 * np.pi * g)[None, :])
        f = np.sort(f.ravel())[::-1]
        _SPOT = np.append(f[::64], f[-1]).astype(np.float32)  # 1025
    n = _SPOT.size - 1
    x = np.clip(cover, 0.0, 1.0).astype(np.float32) * n
    i = np.minimum(x.astype(np.int64), n - 1)
    frac = x - i
    return _SPOT[i] * (1.0 - frac) + _SPOT[i + 1] * frac


def _halftone(ctx: _Ctx, flat: np.ndarray, h: int, w: int, idx: np.ndarray,
              od: np.ndarray, near_ink: np.ndarray) -> None:
    """Rebuild light printed marks as a clustered-dot screen (106-175 lpi)
    per separation: C, M and Y at 15, 75 and 0 degrees, shifted against
    each other by up to about 0.1 mm (misregistration), for coloured rules; K
    alone at 45 degrees for grey rules from a mono laser. The mean
    density is kept; what changes is the dot structure a 300 dpi scan
    resolves as mottle, broken edges and colour fringes."""
    doc = ctx.doc(_K_TONER)
    pg = ctx.pager(_K_TONER + 1)
    mm = ctx.px_mm
    if idx.size < 16:
        return
    region = np.zeros(h * w, np.uint8)
    region[idx] = 1
    region = cv2.dilate(region.reshape(h, w), np.ones((5, 5), np.uint8))
    region[near_ink > 0] = 0
    reg = np.flatnonzero(region)
    ry, rx = np.divmod(reg, w)
    ry = ry.astype(np.float32)
    rx = rx.astype(np.float32)
    pos = np.full(h * w, -1, np.int64)
    pos[idx] = np.arange(idx.size)
    j = pos[reg]
    have = j >= 0
    od_now = np.zeros((reg.size, 3), np.float32)
    od_now[have] = od[j[have]]
    direction = np.maximum(np.median(od[od.mean(axis=1) > np.median(
        od.mean(axis=1))], axis=0), 1e-4)
    mono = float(direction.max()) < 1.35 * float(direction.min())
    period = ctx.page_dpi / doc.uniform(106.0, 175.0)
    planes = ((None, 45.0, 1.4),) if mono else (
        (0, 15.0, 1.1), (1, 75.0, 1.1), (2, 0.0, 1.0))
    od_new = np.zeros_like(od_now)
    src = np.zeros(h * w, np.float32)
    # each plane's registration error (the printer's, fixed per document):
    # 0.02-0.07 mm, centred so the mark as a whole stays in place
    ang_r = doc.uniform(0, 2 * math.pi, len(planes))
    mag = doc.uniform(0.02, 0.07, len(planes)) * mm
    shifts = np.stack([np.cos(ang_r) * mag, np.sin(ang_r) * mag], axis=1)
    shifts -= shifts.mean(axis=0)
    for (c, ang, solid), (dx, dy) in zip(planes, shifts):
        src[:] = 0.0
        src[idx] = od.mean(axis=1) if c is None else od[:, c]
        img = src.reshape(h, w)
        val = _bilinear(img, rx - dx, ry - dy)
        # dot area that reflects as much as the flat tint (Murray-Davies)
        r_solid = math.exp(-solid)
        thr = _spot_threshold((1.0 - np.exp(-val)) / (1.0 - r_solid))
        a = math.radians(ang + doc.normal(0.0, 1.0))
        ca, sa = math.cos(a), math.sin(a)
        pu, pv = pg.uniform(0, 1, 2)
        acc = np.zeros(reg.size, np.float32)
        # stratified, jittered samples: a screen near the pixel pitch
        # must not alias into a biased density
        for ox, oy in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25),
                       (0.25, 0.25)):
            x = pg.random(reg.size, dtype=np.float32)
            x *= 0.5
            x += rx + (ox - 0.25)
            y = pg.random(reg.size, dtype=np.float32)
            y *= 0.5
            y += ry + (oy - 0.25)
            k2 = np.float32(2 * np.pi / period)
            f = np.cos((x * ca + y * sa) * k2 + np.float32(2 * np.pi * pu))
            f += np.cos((y * ca - x * sa) * k2 + np.float32(2 * np.pi * pv))
            f *= 0.5
            f -= thr
            f *= 1.0 / 0.3
            f += 0.5
            acc += _smoothstep(f)
        dots = -np.log(1.0 - (0.25 * acc) * (1.0 - r_solid))
        dots[val <= 1e-4] = 0.0
        if mono:
            od_new += dots[:, None] * (direction / direction.mean())[None, :]
        else:
            od_new[:, c] += dots
    flat[reg] *= np.exp(-(od_new - od_now))


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``img`` sampled at the points (x, y), zero outside."""
    h, w = img.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    out = np.zeros(x.shape, np.float32)
    for oy, wy in ((0, 1.0 - fy), (1, fy)):
        for ox, wx in ((0, 1.0 - fx), (1, fx)):
            yy, xx = y0 + oy, x0 + ox
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            out[ok] += (wy * wx)[ok] * img[yy[ok], xx[ok]]
    return out


# -- FX1 flatbed and ADF scanner -----------------------------------------------
def _dust_patches(ctx: _Ctx, h: int, w: int):
    """Glass dust and hairs: same image position on every page."""
    rng = ctx.doc(_K_DUST)
    amount = ctx.p["dust"] * min(ctx.s, 1.5)
    if amount <= 0:
        return []
    k = ctx.k300
    patches = []
    n = int(min(rng.poisson(rng.uniform(3, 12) * amount), 30))
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = float(np.clip(rng.lognormal(math.log(0.5), 0.5), 0.25, 2.5)) * k
        dark = rng.uniform(0.2, 0.7)
        blobs = [(rng.normal(0, r * 0.6), rng.normal(0, r * 0.6),
                  r * rng.uniform(0.6, 1.2), r * rng.uniform(0.6, 1.2))
                 for _ in range(int(rng.integers(1, 4)))]
        patches.append(("speck", x, y, dark, blobs))
    nh = int(min(rng.poisson(0.12 * amount), 3))
    for _ in range(nh):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        patches.append(("hair", x, y, rng.uniform(0.55, 0.85),
                        _hair_shape(rng, rng.uniform(3.5, 14.0) * ctx.px_mm,
                                    rng.uniform(0.8, 1.5) * k, k)))
    return patches


def _hair_shape(rng: np.random.Generator, length: float, width: float,
                k: float):
    """A hair on the glass: a polyline whose curvature wanders (with 1-2
    kinks), tapering to 40 % at the ends; the stretches lifted off the
    glass are lighter and blurred. Returns (points, widths, lift, blur)
    with points about the hair's centre."""
    n = 48
    ds = length / (n - 1)
    turn = rng.normal(0.0, 1.2 / length) + _fbm1d(rng, n, 12.0) * (
        1.5 / length)
    for i in rng.integers(4, n - 4, int(rng.integers(1, 3))):
        turn[i] += math.radians(rng.normal(0.0, 30.0)) / ds
    theta = rng.uniform(0, 2 * math.pi) + np.cumsum(turn * ds)
    pts = np.stack([np.cumsum(np.cos(theta) * ds),
                    np.cumsum(np.sin(theta) * ds)], axis=1)
    pts -= pts.mean(axis=0)
    t = np.linspace(0.0, 1.0, n)
    widths = width * (0.4 + 0.6 * np.sqrt(np.sin(math.pi * t)))
    lift = np.clip(0.35 + 0.6 * _fbm1d(rng, n, 16.0), 0.0, 1.0)
    return pts, widths, lift, rng.uniform(1.0, 3.0) * k


def _apply_dust(lin: np.ndarray, patches) -> None:
    ss = 4
    for kind, x, y, dark, shape in patches:
        if kind == "speck":
            ext = max(max(abs(bx) + rx, abs(by) + ry)
                      for bx, by, rx, ry in shape) + 2
            size = int(math.ceil(ext))
            img = PIL.Image.new("L", ((2 * size + 1) * ss,) * 2, 0)
            draw = PIL.ImageDraw.Draw(img)
            fx, fy = x - int(x), y - int(y)
            for bx, by, rx, ry in shape:
                cx = (size + fx + bx) * ss
                cy = (size + fy + by) * ss
                draw.ellipse((cx - rx * ss, cy - ry * ss, cx + rx * ss,
                              cy + ry * ss), fill=255)
            x0, y0 = int(x) - size, int(y) - size
        else:
            pts, widths, lift, blur = shape
            size = int(np.abs(pts).max() + 3 * blur + 4)
            x0, y0 = int(x) - size, int(y) - size
            fx, fy = x - int(x), y - int(y)
            lay = []
            for part in (1.0 - lift, lift):  # on the glass / lifted off
                img = PIL.Image.new("L", ((2 * size + 1) * ss,) * 2, 0)
                draw = PIL.ImageDraw.Draw(img)
                q = (pts + np.float64([size + fx, size + fy])) * ss
                for i in range(len(q) - 1):
                    val = int(round(255 * part[i] * (1.0 - 0.55 * lift[i])))
                    wd = max(int(round(widths[i] * ss)), 1)
                    draw.line([tuple(q[i]), tuple(q[i + 1])], fill=val,
                              width=wd)
                    r = wd / 2.0
                    draw.ellipse((q[i + 1][0] - r, q[i + 1][1] - r,
                                  q[i + 1][0] + r, q[i + 1][1] + r),
                                 fill=val)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                n = arr.shape[0] // ss
                lay.append(arr.reshape(n, ss, n, ss).mean(axis=(1, 3)))
            arr = np.clip(lay[0] + cv2.GaussianBlur(lay[1], (0, 0), blur),
                          0.0, 1.0)
            _multiply_patch(lin, x0, y0, (1.0 - dark * arr)[..., None])
            continue
        arr = np.asarray(img, dtype=np.float32) / 255.0
        n = arr.shape[0] // ss
        arr = arr.reshape(n, ss, n, ss).mean(axis=(1, 3))
        _multiply_patch(lin, x0, y0, (1.0 - dark * arr)[..., None])


def _skew(rng: np.random.Generator, sd: float, s: float) -> float:
    """Placement skew in degrees: never exactly square, at most 1.2."""
    sd = sd * s
    if sd <= 1e-6:
        return 0.0
    mag = min(0.3 * sd + abs(rng.normal(0.0, sd)), 1.2)
    return float(mag if rng.random() < 0.5 else -mag)


def _paper_rgb(lin: np.ndarray) -> np.ndarray:
    """Linear RGB of the paper: the median of the bright half."""
    sub = lin[::16, ::16].reshape(-1, 3)
    luma = sub @ np.float32([0.2126, 0.7152, 0.0722])
    bright = sub[luma >= np.percentile(luma, 50)]
    return np.maximum(np.median(bright, axis=0), 1e-3).astype(np.float32)


# registration corner of the flatbed platen: (x side, y side), -1 = left/top
_CORNERS = ((-1, -1), (1, -1), (-1, 1), (1, 1))
_ADF_BACKING = ("white", "grey", "black")


def _place(ctx: _Ctx, lin: np.ndarray, adf: bool, skew_sd: float,
           key: int = 0, outside: Optional[float] = None) -> np.ndarray:
    """Put the sheet on the platen or through the feeder (FX1 step 1).

    Flatbed: the sheet is pushed toward a registration corner but stops a
    little short, so a band of lid shows along those two edges (wedge
    shaped when the sheet is skewed) while the opposite edges run off the
    scan. The paper edge throws a thin shadow on the lid, strongest on the
    edge facing away from the lamp. ADF: the sheet is centred by the side
    guides, its lead edge arrives a little late and it is stretched along
    the feed; the scanner's backing (white, grey or black) shows around it.

    ``key`` separates a second placement (the copy of a photocopy) from
    the first; ``outside`` forces the level around the sheet as a share of
    the paper level (a copier with its lid left open sees black).
    """
    p = ctx.p
    s = ctx.s
    sg = min(s, 1.5)
    h, w = lin.shape[:2]
    k = ctx.k300
    mm = ctx.px_mm
    rng = ctx.pager(_K_GEOM + key)
    doc = ctx.doc(_K_LID + key)
    theta = _skew(rng, skew_sd, s)
    lid = (not adf) and p["lid"]
    corner = _CORNERS[int(doc.choice(4, p=(0.55, 0.2, 0.15, 0.1)))]
    backing = _ADF_BACKING[int(doc.choice(3, p=(0.55, 0.3, 0.15)))]
    shadow_y = -1 if doc.random() < 0.5 else 1  # edge away from the lamp
    paper = _paper_rgb(lin)
    if adf:
        stretch = 1.0 + rng.normal(0.0, 0.004 * s)
        gx = rng.normal(0.0, 0.6) * mm * sg
        gy = rng.uniform(0.0, 1.5) * mm * sg
    else:
        stretch = 1.0
        gx = rng.uniform(0.4, 4.0) * mm * sg if lid else 0.0
        gy = rng.uniform(0.4, 4.0) * mm * sg if lid else 0.0
        if lid and rng.random() < 0.3:  # pushed tight against one guide
            if rng.random() < 0.5:
                gx *= 0.1
            else:
                gy *= 0.1
    if abs(theta) < 1e-6 and abs(gx) < 0.05 and abs(gy) < 0.05 \
            and stretch == 1.0:
        return lin
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    m = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
    m = np.vstack([m, [0.0, 0.0, 1.0]])
    st = np.array([[1, 0, 0], [0, stretch, cy * (1 - stretch)], [0, 0, 1]])
    m = st @ m
    box = np.array([[-0.5, -0.5, 1], [w - 0.5, -0.5, 1], [w - 0.5, h - 0.5, 1],
                    [-0.5, h - 0.5, 1]], np.float64) @ m[:2].T
    if adf:
        m[0, 2] += gx
        m[1, 2] += gy - 0.5 - box[:, 1].min()
    elif lid:
        if corner[0] < 0:
            m[0, 2] += gx - 0.5 - box[:, 0].min()
        else:
            m[0, 2] += (w - 0.5 - gx) - box[:, 0].max()
        if corner[1] < 0:
            m[1, 2] += gy - 0.5 - box[:, 1].min()
        else:
            m[1, 2] += (h - 0.5 - gy) - box[:, 1].max()
    m2 = m[:2].astype(np.float64)
    warped = cv2.warpAffine(lin, m2, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpAffine(np.ones((h, w), np.float32), m2, (w, h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    idx = np.flatnonzero(mask.ravel() < 0.9999)
    if idx.size == 0:
        return warped
    # backing colour: a lid pad a little whiter and cooler than the paper,
    # or the feeder's white / grey / black backing
    if outside is not None:
        base = paper.mean() * np.full(3, outside, np.float32)
        edge_dark = 0.0 if outside < 0.5 else rng.uniform(0.3, 0.5) * min(
            s, 1.3)
    elif adf and backing != "white":
        lo, hi = (150, 200) if backing == "grey" else (25, 60)
        level = float(_lin(doc.uniform(lo, hi) / 255.0))
        level = float(paper.mean()) + (level - float(paper.mean())) * min(
            s, 1.0)
        base = np.full(3, level, np.float32)
        edge_dark = 0.0
    else:
        # the lid pad sits a hair above the glass beside the sheet: it
        # scans a little greyer or whiter than the paper
        ratio = 1.0 + (doc.uniform(0.84, 1.08) - 1.0) * min(s, 1.0)
        base = paper.mean() * ratio * np.float32([0.985, 1.0, 1.02])
        edge_dark = rng.uniform(0.15, 0.35) * min(s, 1.3)
    ys, xs = np.divmod(idx, w)
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)
    inv = cv2.invertAffineTransform(m2)
    u = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
    v = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
    shade = np.ones(idx.size, np.float32)
    if edge_dark > 0:
        d1 = rng.uniform(1.0, 2.5) * k
        d2 = rng.uniform(4.0, 10.0) * k
        shade -= (edge_dark * _edge_shadow(u, v, w, h, d1, d2, shadow_y)
                  ).astype(np.float32)
        np.clip(shade, 0.3, 1.0, out=shade)
    lw, lh = max(w // 8, 4), max(h // 8, 4)
    tex = _field(doc, lh, lw, 3.0)
    tex = 1.0 + 0.006 * min(s, 1.5) * tex[np.minimum(ys.astype(np.int64) // 8,
                                                     lh - 1),
                                          np.minimum(xs.astype(np.int64) // 8,
                                                     lw - 1)]
    a = mask.ravel()[idx][:, None]
    flat = warped.reshape(-1, 3)
    flat[idx] = flat[idx] * a + (1.0 - a) * (
        (shade * tex)[:, None] * base[None, :])
    return warped


def _edge_shadow(u: np.ndarray, v: np.ndarray, w: int, h: int, d1: float,
                 d2: float, shadow_y: int) -> np.ndarray:
    """Paper-edge shadow on the lid at page coordinates (u, v) outside the
    sheet (0..1.45). It depends on the distance to the paper rectangle,
    not to each edge's infinite line (which would run the shadow on past
    the corners as a crosshair); the edge facing away from the lamp
    (``shadow_y``: -1 top, 1 bottom) casts the stronger shadow."""
    du_lo, du_hi = -0.5 - u, u - (w - 0.5)
    dv_lo, dv_hi = -0.5 - v, v - (h - 0.5)
    du = np.maximum(np.maximum(du_lo, du_hi), 0.0)
    dv = np.maximum(np.maximum(dv_lo, dv_hi), 0.0)
    wv = np.where(dv_lo > dv_hi, 1.0 if shadow_y < 0 else 0.3,
                  1.0 if shadow_y > 0 else 0.3)
    dd = np.hypot(du, dv)
    side = np.where(dd > 1e-6, (0.3 * du * du + wv * dv * dv)
                    / np.maximum(dd * dd, 1e-12),
                    np.where(np.maximum(dv_lo, dv_hi)
                             > np.maximum(du_lo, du_hi), wv, 0.3))
    return side * (np.exp(-dd / d1) + 0.45 * np.exp(-dd / d2))


def _platen_edge(ctx: _Ctx, lin: np.ndarray) -> None:
    """A thin dark line where the glass meets the platen frame (some
    flatbeds show it along the registration edge, every page)."""
    doc = ctx.doc(_K_LID + 100)
    if doc.random() >= 0.3:
        return
    corner = _CORNERS[int(ctx.doc(_K_LID).choice(4, p=(0.55, 0.2, 0.15,
                                                        0.1)))]
    h, w = lin.shape[:2]
    width = doc.uniform(1.0, 3.5) * ctx.k300 * min(ctx.s, 1.5)
    dark = doc.uniform(0.25, 0.6) * min(ctx.s, 1.0)
    n = int(math.ceil(width * 3)) + 1
    prof = dark * np.exp(-(np.arange(n, dtype=np.float32) / width) ** 2)
    along = 1.0 + 0.15 * _fbm1d(doc, max(w, h), 300.0 * ctx.k300)
    if doc.random() < 0.6:  # the edge across the scan (top or bottom)
        band = 1.0 - prof[:, None] * np.clip(along[None, :w], 0.5, 1.5)
        if corner[1] < 0:
            lin[:n] *= band[..., None]
        else:
            lin[h - n:] *= band[::-1, :, None]
    else:
        band = 1.0 - prof[None, :] * np.clip(along[:h, None], 0.5, 1.5)
        if corner[0] < 0:
            lin[:, :n] *= band[..., None]
        else:
            lin[:, w - n:] *= band[:, ::-1, None]


def _scanner_optics(ctx: _Ctx, lin: np.ndarray, adf: bool,
                    skew_sd: Optional[float] = None) -> np.ndarray:
    """FX1 steps 1-5 in linear light; returns linear float32 HxWx3."""
    p = ctx.p
    s = ctx.s
    k = ctx.k300
    sb = min(s, 1.4)
    if skew_sd is None:
        skew_sd = p["skew_deg"]
    lin = _place(ctx, lin, adf, skew_sd)
    if not adf:
        _platen_edge(ctx, lin)
    h, w = lin.shape[:2]
    _apply_dust(lin, _dust_patches(ctx, h, w))
    doc = ctx.doc(_K_GAIN)
    # 2. optics blur (sigma 0.55 px across, 0.7 px along the scan at 300;
    # cheap CIS units are softer than CCD flatbeds)
    soft = doc.uniform(0.95, 1.3)
    sx, sy = 0.55 * k * sb * soft, 0.70 * k * sb * soft
    if sx > 0.05:
        cv2.GaussianBlur(lin, (0, 0), sx, dst=lin, sigmaY=sy)
    # 3. CIS misregistration along the scan axis (<= 0.5 px)
    delta = min(doc.uniform(0.1, 0.35) * sb, 0.5)
    for c, shift in ((0, 1), (2, -1)):
        ch = lin[..., c]
        rolled = np.roll(ch, shift, axis=0)
        ch *= 1.0 - delta
        ch += delta * rolled
    # 4. column gain (fixed per device), row banding (per page), streaks
    col = 1.0 + 0.006 * s * _fbm1d(doc, w, 200.0 * k)
    x = np.arange(w, dtype=np.float32) / max(w - 1, 1)
    edge = 0.04
    fall = (np.clip(1 - x / edge, 0, 1) ** 2
            + np.clip(1 - (1 - x) / edge, 0, 1) ** 2)
    col *= 1.0 - doc.uniform(0.015, 0.03) * min(s, 1.5) * fall
    if doc.random() < 0.3:
        c0 = int(doc.integers(0, w))
        col[c0:c0 + int(doc.integers(1, 3))] *= 1.0 - doc.uniform(
            0.02, 0.05) * min(s, 1.5)
    if adf:
        n = int(min(doc.poisson(p["streaks"] * min(s, 1.5)), 6))
        for _ in range(n):
            c0 = int(doc.integers(0, w))
            width = max(int(round(doc.uniform(1, 3) * k)), 1)
            if doc.random() < 0.25:
                col[c0:c0 + width] *= 1.0 + doc.uniform(0.02, 0.04)
            else:
                col[c0:c0 + width] *= 1.0 - doc.uniform(0.06, 0.2) * min(
                    s, 1.5)
    rng = ctx.pager(_K_NOISE)
    row = 1.0 + 0.003 * s * _fbm1d(rng, h, rng.uniform(30, 80) * k)
    lin *= col[None, :, None]
    lin *= row[:, None, None]
    # 5. sensor noise (shot-noise shaped) and fixed column pattern
    nsd = 0.008 * p["noise"] * min(s, 2.0)
    if nsd > 0:
        level = np.clip(lin[::2, ::2].mean(axis=2), 0, 1)
        sd = nsd * np.sqrt(0.15 + 0.85 * level)
        sd = cv2.resize(sd, (w, h), interpolation=cv2.INTER_LINEAR)
        noise = rng.standard_normal((h, w), dtype=np.float32)
        noise *= sd
        lin += noise[..., None]
        chroma = rng.standard_normal((max(h // 2, 1), max(w // 2, 1), 3),
                                     dtype=np.float32) * (0.5 * nsd)
        lin += cv2.resize(chroma, (w, h), interpolation=cv2.INTER_LINEAR)
        fpn = doc.standard_normal(w).astype(np.float32) * (
            0.0033 * p["noise"] * min(s, 2.0))
        lin += fpn[None, :, None]
    return lin


def _soft_clip(y: np.ndarray, knee: float) -> np.ndarray:
    """Identity below ``knee``, then a tanh shoulder that reaches 1."""
    y = np.clip(y, 0.0, None)
    if knee >= 1.0:
        return np.minimum(y, 1.0)
    room = 1.0 - knee
    return np.where(y <= knee, y,
                    knee + room * np.tanh((y - knee) / room))


def _scanner_tone(ctx: _Ctx, lin: np.ndarray, gray: bool = False
                  ) -> np.ndarray:
    """FX1 step 6: encode to sRGB through the scanner's tone curve."""
    doc = ctx.doc(_K_TONE)
    t = ctx.t()
    remove = doc.random() < ctx.p["background_removal"]
    target = doc.uniform(228, 246)
    gamma = doc.uniform(0.9, 1.1)
    curve = doc.uniform(0.1, 0.2)
    warm = doc.uniform(0.0, 1.0)
    # background removal rolls the paper off into 250-255 through a soft
    # shoulder (a hard clip leaves a flat 255 page: a digital export look)
    knee = doc.uniform(0.9, 0.94) if remove else 0.975
    knee = 1.0 - (1.0 - knee) * t
    sub = lin[::6, ::6]
    enc = _srgb(np.clip(sub, 0, _LIN_MAX)) * 255.0
    luma = enc[..., 0] * 0.299 + enc[..., 1] * 0.587 + enc[..., 2] * 0.114
    if remove:
        white = doc.uniform(0.93, 0.96) * np.percentile(luma, 90)
        scale = np.full(3, 255.0 / max(white, 1.0))
    else:
        cast = np.array([1.0 + 0.012 * warm, 1.0, 1.0 - 0.03 * warm])
        cast /= cast @ np.array([0.299, 0.587, 0.114])
        scale = target / max(float(np.median(luma)), 1.0) * cast
    scale = 1.0 + (scale - 1.0) * t
    gamma = 1.0 + (gamma - 1.0) * t
    curve *= t
    grid = _srgb(_lut_grid(_LIN_MAX))
    luts = np.empty((3, _N_LUT), np.uint8)
    for c in range(3):
        y = _soft_clip(grid * scale[c], knee) ** gamma
        y = y + curve * y * (1 - y) * (2 * y - 1)
        luts[c] = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if gray:
        luts[:] = luts[1]
    return _encode(lin, luts, _LIN_MAX)


def _scanner_finish(ctx: _Ctx, u8: np.ndarray, out_dpi: Optional[float],
                    mode: str, sharpen_range=(40, 70)) -> PIL.Image.Image:
    """FX1 steps 7, 9, 10: sharpen, colour mode, resample, JPEG."""
    p = ctx.p
    doc = ctx.doc(_K_TONE + 50)
    radius = doc.uniform(1.2, 1.8) * ctx.k300
    pct = min(doc.uniform(*sharpen_range) * p["sharpen"] * min(ctx.s, 1.5),
              100.0)
    u8 = _usm(u8, radius, pct / 100.0, 2, under=12)  # ink never 0
    if u8.ndim == 3 and mode != "color":
        u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
    h, w = u8.shape[:2]
    if out_dpi is not None and abs(out_dpi - ctx.page_dpi) > 0.5:
        f = out_dpi / ctx.page_dpi
        size = (max(int(round(w * f)), 1), max(int(round(h * f)), 1))
        interp = cv2.INTER_AREA if f < 1 else cv2.INTER_LANCZOS4
        u8 = cv2.resize(u8, size, interpolation=interp)
    if mode == "bw":
        u8 = _binarize(ctx, u8)
    img = PIL.Image.fromarray(u8, "RGB" if u8.ndim == 3 else "L")
    q = _jpeg_quality(ctx, p["jpeg_quality"])
    if q is not None:
        img = _jpeg(img, q)
    dpi = out_dpi if out_dpi is not None else ctx.page_dpi
    img.info["dpi"] = (dpi, dpi)
    return img


def _binarize(ctx: _Ctx, gray: np.ndarray) -> np.ndarray:
    """B/W scan: blur 0.6 px, 2 levels of noise, threshold 0.55 x paper."""
    rng = ctx.pager(_K_NOISE + 50)
    g = gray.astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.6 * ctx.k300)
    g += rng.standard_normal(g.shape, dtype=np.float32) * 2.0
    paper = float(np.percentile(g[::4, ::4], 90))
    level = ctx.doc(_K_NOISE + 50).uniform(0.5, 0.6)
    return np.where(g < level * paper, 0, 255).astype(np.uint8)


def _scanner(ctx: _Ctx, lin: np.ndarray, adf: bool) -> PIL.Image.Image:
    lin = _scanner_optics(ctx, lin, adf)
    u8 = _scanner_tone(ctx, lin)
    del lin
    return _scanner_finish(ctx, u8, ctx.p["dpi"], ctx.p["mode"])


# -- copier --------------------------------------------------------------------
def _copier(ctx: _Ctx, lin: np.ndarray) -> PIL.Image.Image:
    """A photocopy (glass placement, optics, toner tone curve, toner
    grain, fog, drum dirt, unprintable margin), then flatbed-scanned.

    A copy is recognised by its black, slightly heavy text, light rules
    that fade or break into dots, scattered toner specks, the original's
    edge printed as a dark line (or a black band when the lid was left
    open) and a blank margin the copier can not print into.
    """
    s = ctx.s
    t = ctx.t()
    doc = ctx.doc(_K_COPY)
    rng = ctx.pager(_K_COPY)
    k = ctx.k300
    mm = ctx.px_mm
    h, w = lin.shape[:2]
    # 1. the original on the copier glass
    lid_open = doc.random() < 0.25
    placed = _place(ctx, lin, False, 0.5, key=500,
                    outside=0.02 if lid_open else None)
    y = _luma709(placed)
    del placed
    # 2. copier optics (scan at 600 dpi, print, both a little soft)
    cv2.GaussianBlur(y, (0, 0), doc.uniform(0.8, 1.2) * k * min(s, 1.4),
                     dst=y)
    # 3. tone: auto exposure drops the paper, ink becomes solid toner,
    # light rules (about 0.85 of the paper) fade or break up
    enc = _srgb(np.clip(y, 0, 1)).astype(np.float32)
    paper = max(float(np.percentile(enc[::4, ::4], 90)), 0.2)
    enc /= paper
    white = doc.uniform(0.84, 0.92)
    black = doc.uniform(0.35, 0.5)
    gamma = doc.uniform(0.8, 1.0)
    dens = np.clip((white - enc) / (white - black), 0.0, 1.0) ** gamma
    dens = (1.0 - enc) * (1.0 - t) + dens * t
    # 4. toner: stochastic coverage at mid densities, grain in the solids
    grain = rng.standard_normal((h, w), dtype=np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.6 * k)
    grain /= max(float(grain.std()), 1e-6)
    spread = 0.35 * min(s, 1.5)
    dens += grain * spread * (np.sqrt(dens * (1.0 - dens)) + 0.06)
    np.clip(dens, 0.0, 1.0, out=dens)
    # fog: sparse toner specks on the blank paper
    fog_n = int(h * w / (mm * mm) / 100.0 * doc.uniform(1.0, 4.0) * s)
    if fog_n > 0:
        specks = np.zeros((h, w), np.float32)
        specks[rng.integers(0, h, fog_n), rng.integers(0, w, fog_n)] = \
            rng.uniform(0.3, 1.0, fog_n)
        specks = cv2.GaussianBlur(specks, (0, 0), 0.5 * k) * 2.5
        np.maximum(dens, np.minimum(specks, 1.0), out=dens)
    # drum dirt sits on the drum, so it prints in the same place on every
    # copy: a thin streak along the feed where the cleaning blade lets
    # toner by, fading in and out, and marks repeated once per turn
    if doc.random() < 0.7 * min(s, 1.0) + 0.1:
        dirt = _drum_dirt(doc, h, w, mm, k) * min(s, 1.5)
        dens = 1.0 - (1.0 - dens) * (1.0 - np.clip(dirt, 0.0, 1.0))
    u8 = np.clip((1.0 - dens) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    del dens, enc, grain, y
    # 5. the copier can not print the outer 2-4 mm of the copy sheet
    margin = [int(round(doc.uniform(1.5, 4.0) * mm * t)) for _ in range(4)]
    if margin[0]:
        u8[:margin[0]] = 255
    if margin[1]:
        u8[h - margin[1]:] = 255
    if margin[2]:
        u8[:, :margin[2]] = 255
    if margin[3]:
        u8[:, w - margin[3]:] = 255
    # 6. the copy (bright copy paper, black toner) is scanned
    level = _lin(np.float32(doc.uniform(0.9, 0.96)))
    copy_lin = _to_linear(u8) * level
    copy_lin = np.repeat(copy_lin[..., None], 3, axis=2)
    out = _scanner_optics(ctx, copy_lin, adf=False)
    u8 = _scanner_tone(ctx, out, gray=True)
    return _scanner_finish(ctx, u8, ctx.p["dpi"], ctx.p["mode"])


def _drum_dirt(doc: np.random.Generator, h: int, w: int, mm: float,
               k: float) -> np.ndarray:
    """Toner density added by a dirty copier drum (fixed per document):
    0-2 continuous streaks along the feed, 1-3 px wide, density
    0.2-0.45, fading in and out along their length; 0-2 marks repeated
    every drum circumference (75-125 mm) at the same x, same shape."""
    dirt = np.zeros((h, w), np.float32)
    for _ in range(int(doc.choice(3, p=(0.25, 0.5, 0.25)))):
        x0 = doc.uniform(0.04, 0.96) * w
        half = doc.uniform(0.5, 1.5) * k
        dens = doc.uniform(0.2, 0.45)
        along = _fbm1d(doc, h, doc.uniform(15.0, 50.0) * mm, octaves=3)
        along = np.clip(0.65 + 0.45 * along, 0.0, 1.0) ** 1.5
        along *= doc.uniform(0.45, 1.0, h).astype(np.float32)  # grainy
        r = int(math.ceil(3 * half)) + 1
        c0 = int(x0)
        xs = np.arange(c0 - r, c0 + r + 1)
        ok = (xs >= 0) & (xs < w)
        prof = np.exp(-0.5 * ((xs - x0) / half) ** 2)[ok].astype(np.float32)
        band = dirt[:, xs[ok]]
        np.maximum(band, dens * along[:, None] * prof[None, :], out=band)
        dirt[:, xs[ok]] = band
    for _ in range(int(doc.choice(3, p=(0.45, 0.4, 0.15)))):
        period = math.pi * doc.uniform(24.0, 40.0) * mm
        x0 = doc.uniform(0.05, 0.95) * w
        y0 = doc.uniform(0.0, period)
        size = int(doc.uniform(1.5, 4.0) * mm) + 4
        yy, xx = np.mgrid[-size:size + 1, -size:size + 1].astype(np.float32)
        mark = np.zeros_like(yy)
        for _ in range(int(doc.integers(2, 6))):  # a small irregular smudge
            cx, cy = doc.normal(0, 0.25 * size, 2)
            rx = doc.uniform(0.15, 0.6) * mm + 0.5
            ry = rx * doc.uniform(0.5, 2.5)  # drawn out along the feed
            mark += doc.uniform(0.12, 0.4) * np.exp(
                -0.5 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        # loose toner: a grainy smudge, not a solid blot
        grain = doc.uniform(0.3, 1.0, mark.shape).astype(np.float32)
        mark = np.clip(mark * grain, 0.0, 0.6)
        y = y0
        while y - size < h:
            ya, xa = int(y) - size, int(x0) - size
            y_lo, x_lo = max(ya, 0), max(xa, 0)
            y_hi, x_hi = min(ya + 2 * size + 1, h), min(xa + 2 * size + 1, w)
            if y_hi > y_lo and x_hi > x_lo:
                part = dirt[y_lo:y_hi, x_lo:x_hi]
                np.maximum(part, mark[y_lo - ya:y_hi - ya,
                                      x_lo - xa:x_hi - xa], out=part)
            y += period
    return dirt


# -- fax -----------------------------------------------------------------------
def _fax(ctx: _Ctx, lin: np.ndarray) -> PIL.Image.Image:
    """Sheet-fed fax scan at 204 dpi, binarized, with line noise."""
    s = ctx.s
    rng = ctx.pager(_K_FAX)
    h, w = lin.shape[:2]
    theta = _skew(rng, ctx.p["skew_deg"], s)
    m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), theta, 1.0)
    y = _luma709(lin)
    y = cv2.warpAffine(y, m, (w, h), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0.92)
    gray = np.clip(_srgb(np.clip(y, 0, 1)) * 255.0 + 0.5, 0,
                   255).astype(np.uint8)
    fine = ctx.p["fax_mode"] == "fine"
    w_mm, h_mm = w / ctx.px_mm, h / ctx.px_mm
    fw = max(int(round(w_mm * 204 / 25.4)), 8)
    fh = max(int(round(h_mm * (196 if fine else 98) / 25.4)), 8)
    small = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)
    # text-mode fax: a fixed threshold at a share of the paper level, with
    # the sensor's noise deciding the pixels right at the threshold
    g = small.astype(np.float32)
    g += rng.standard_normal(g.shape, dtype=np.float32) * 3.0
    paper = float(np.percentile(g[::4, ::4], 90))
    level = ctx.doc(_K_FAX).uniform(0.52, 0.65)
    bw = np.where(g < level * paper, 0, 255).astype(np.uint8)
    # transmission noise: dropped rows (white) and a few short black runs
    rate = 0.004 * min(s, 2.0)
    rows = np.nonzero(rng.random(fh) < rate)[0]
    for r in rows:
        x0 = int(rng.integers(0, fw))
        x1 = min(fw, x0 + int(rng.integers(fw // 8, fw)))
        if rng.random() < 0.75:
            bw[r, x0:x1] = 255
        else:
            run = int(rng.integers(2, 12))
            bw[r, x0:min(x0 + run, fw)] = 0
    if not fine:
        bw = np.repeat(bw, 2, axis=0)
    img = PIL.Image.fromarray(bw, "L")
    if ctx.p["mode"] != "bw":
        img = img.convert("RGB") if ctx.p["mode"] == "color" else img
    q = _jpeg_quality(ctx, ctx.p["jpeg_quality"])
    if q is not None:
        img = _jpeg(img, q)
    img.info["dpi"] = (204, 196)
    return img


# -- FX2 + FX3 phone -----------------------------------------------------------
# sRGB base colour, texture contrast, kind of texture
_DESK_COLORS = {
    "white": ((219, 216, 209), 0.012, "smooth"),
    "grey": ((146, 146, 143), 0.035, "felt"),
    "wood": ((184, 146, 104), 0.07, "grain"),
    "dark": ((58, 58, 63), 0.06, "felt"),
}
_DESK_NAMES = ("white", "grey", "wood", "dark")
_DESK_P = (0.35, 0.2, 0.33, 0.12)


def _rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class _Camera(object):
    """Pinhole phone camera over the sheet (FX2).

    Page coordinates are centred: ``X`` right, ``Y`` down, in page pixels,
    with the sheet's edges at ``+-w/2`` and ``+-h/2``; ``lift`` is the
    height of the sheet above the desk toward the camera. Frame
    coordinates are pixel centres of the photo.
    """

    def __init__(self, w: int, h: int, fw: int, fh: int, pitch: float,
                 roll: float, yaw: float, fill: float,
                 offset: Tuple[float, float]) -> None:
        self.f = 0.6 * math.hypot(fw, fh)
        self.r = _rot("z", roll) @ _rot("x", -pitch) @ _rot("y", yaw)
        pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2],
                        [-w / 2, h / 2]], np.float64)
        self.dist = self.f * h / (fill * fh)
        self.shift = np.zeros(2)
        fill_w = min(fill + 0.06, 0.99) if fill < 1.0 else fill
        for _ in range(4):
            uv = self.project(pts[:, 0], pts[:, 1])
            height = uv[:, 1].max() - uv[:, 1].min()
            width = uv[:, 0].max() - uv[:, 0].min()
            self.dist *= max(height / (fill * fh), width / (fill_w * fw))
        uv = self.project(pts[:, 0], pts[:, 1])
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        room = np.maximum((np.array([fw, fh]) - (hi - lo)) / 2, 0)
        self.shift = (np.array([fw / 2, fh / 2]) - (lo + hi) / 2
                      + room * np.array(offset) - 0.5)

    def project(self, x, y, lift=None) -> np.ndarray:
        """Page points (arrays) -> frame coordinates, shape (..., 2)."""
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        z = -np.asarray(lift, np.float64) if lift is not None else 0.0 * x
        r = self.r
        cx = r[0, 0] * x + r[0, 1] * y + r[0, 2] * z
        cy = r[1, 0] * x + r[1, 1] * y + r[1, 2] * z
        cz = r[2, 0] * x + r[2, 1] * y + r[2, 2] * z + self.dist
        return np.stack([self.f * cx / cz + self.shift[0],
                         self.f * cy / cz + self.shift[1]], axis=-1)

    def unproject(self, u, v, sheet: Optional["_Sheet"] = None,
                  iters: int = 4):
        """Frame points -> page ``(x, y, lift)`` on the (curved) sheet.

        The ray is intersected with the desk plane, then with the plane at
        the sheet height found there, a few times (fixed point).
        """
        rt = self.r.T
        dx = (np.asarray(u, np.float64) - self.shift[0]) / self.f
        dy = (np.asarray(v, np.float64) - self.shift[1]) / self.f
        # ray in page coordinates: origin o + t * d
        o = rt @ np.array([0.0, 0.0, -self.dist])
        d0 = rt[0, 0] * dx + rt[0, 1] * dy + rt[0, 2]
        d1 = rt[1, 0] * dx + rt[1, 1] * dy + rt[1, 2]
        d2 = rt[2, 0] * dx + rt[2, 1] * dy + rt[2, 2]
        lift = np.zeros_like(d0)
        for _ in range(iters if sheet is not None else 1):
            t = (-lift - o[2]) / d2
            x = o[0] + t * d0
            y = o[1] + t * d1
            if sheet is None:
                break
            lift = sheet.height(x, y)
        return x, y, lift


class _Sheet(object):
    """Height field of a loose sheet lying on a desk (FX2 v2).

    A gentle cylindrical bow (edges up, or tented), 0-2 curled edges and
    sometimes a lifted corner. Heights are in page pixels; the spec keeps
    the bow under 1.2 % of the width, so it reads as paper, not as a
    rendered cylinder.
    """

    def __init__(self, rng: np.random.Generator, w: int, h: int,
                 amount: float) -> None:
        self.w, self.h = float(w), float(h)
        a = amount * w
        self.axis = 0 if rng.random() < 0.6 else 1
        self.bow = rng.uniform(0.0, 0.012) * a
        self.tent = rng.random() < 0.3
        self.curls = []
        for _ in range(int(rng.choice(3, p=(0.35, 0.45, 0.2)))):
            self.curls.append((int(rng.integers(0, 4)),
                               rng.uniform(0.04, 0.1) * w,
                               rng.uniform(0.002, 0.01) * a))
        self.corner = None
        if rng.random() < 0.4:
            self.corner = (int(rng.integers(0, 4)),
                           rng.uniform(0.15, 0.3) * w,
                           rng.uniform(0.004, 0.015) * a)

    def height(self, x, y) -> np.ndarray:
        w2, h2 = self.w / 2.0, self.h / 2.0
        xn = np.clip(x / w2, -1.0, 1.0)
        yn = np.clip(y / h2, -1.0, 1.0)
        t = xn if self.axis == 0 else yn
        z = self.bow * ((1.0 - t * t) if self.tent else t * t)
        for side, band, amp in self.curls:
            if side == 0:
                d = x + w2
            elif side == 1:
                d = w2 - x
            elif side == 2:
                d = y + h2
            else:
                d = h2 - y
            z = z + amp * np.clip(1.0 - d / band, 0.0, 1.0) ** 2
        if self.corner is not None:
            c, radius, amp = self.corner
            cx = -w2 if c in (0, 3) else w2
            cy = -h2 if c in (0, 1) else h2
            r = np.hypot(x - cx, y - cy)
            z = z + amp * np.clip(1.0 - r / radius, 0.0, 1.0) ** 2
        return z

    def slope(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        e = max(self.w, self.h) * 2e-3
        gx = (self.height(x + e, y) - self.height(x - e, y)) / (2 * e)
        gy = (self.height(x, y + e) - self.height(x, y - e)) / (2 * e)
        return gx, gy


def _desk_texture(rng: np.random.Generator, kind: str, lh: int, lw: int,
                  mm: float = 1.0) -> np.ndarray:
    """Linear-RGB desk surface at half the frame resolution (the desk lies
    in the sheet's focal plane, so the lens blur after compositing makes
    it exactly as soft as the paper). ``mm`` is desk pixels per mm.

    Smooth laminate and felt get fine 1-px fibre noise over a broad
    unevenness; wood is grain along a warped coordinate, so the lines run
    across the whole frame and wave together, with thin dark latewood
    lines, pores stretched along the grain, per-board colour and seams
    (no procedural rings).
    """
    rgb, amp, texture = _DESK_COLORS[kind]
    base = _lin(np.array(rgb, np.float64) / 255.0).astype(np.float32)
    if texture == "grain":
        return _wood(rng, lh, lw, mm)
    low = _field(rng, lh, lw, max(lh / 6.0, 2.0))
    fine = rng.standard_normal((lh, lw), dtype=np.float32)
    fine = cv2.GaussianBlur(fine, (0, 0), 0.6)
    fine /= max(float(fine.std()), 1e-6)
    if texture == "felt":
        fib = _field(rng, lw, lh, 1.0, aniso=4.0).T + _field(
            rng, lh, lw, 1.0, aniso=4.0)
        tex = 1.0 + amp * (0.5 * low + 0.6 * fine + 0.35 * fib)
    else:
        tex = 1.0 + amp * (0.7 * low + 0.35 * fine)
    return (base[None, None, :] * tex[..., None]).astype(np.float32)


def _wood(rng: np.random.Generator, lh: int, lw: int,
          mm: float) -> np.ndarray:
    """Wood desk: see :func:`_desk_texture`."""
    vertical = rng.random() < 0.5
    h, w = (lw, lh) if vertical else (lh, lw)  # grain along x here
    mm = max(mm, 0.2)
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    # across-grain coordinate, warped at the scale of the frame
    warp_l = rng.uniform(0.3, 0.6) * w
    warp = _field(rng, max(h // 8, 4), max(w // 8, 4), warp_l / 8.0,
                  aniso=2.5)
    warp = cv2.resize(warp, (w, h), interpolation=cv2.INTER_CUBIC)
    v = ys + xs * math.tan(math.radians(rng.normal(0.0, 2.0))) + \
        rng.uniform(2.0, 6.0) * mm * warp
    v -= float(v.min())
    # boards along the grain, each with its own colour and grain phase
    board_w = rng.uniform(90.0, 160.0) * mm if rng.random() < 0.7 \
        else 1e9
    board = np.floor((v + rng.uniform(0, board_w)) / board_w)
    edge = (v + 0.0) - (board * board_w - 0.0)
    n = int(float(v.max())) + 4
    bands = _fbm1d(rng, 3 * n, rng.uniform(2.0, 5.0) * mm, octaves=4)
    vb = v + np.mod(board * 0.37 * n, 2 * n)
    g = np.interp(vb, np.arange(3 * n, dtype=np.float32), bands)
    # thin dark latewood lines with a wandering spacing
    spacing = rng.uniform(2.5, 6.0) * mm
    ring = vb / spacing + 0.35 * g
    frac = ring - np.floor(ring)
    late = np.exp(-((np.minimum(frac, 1.0 - frac) * spacing)
                    / max(0.25 * mm, 0.6)) ** 2)
    pores = _field(rng, h, w, 1.0, aniso=rng.uniform(8.0, 15.0))
    low = _field(rng, h, w, max(h / 5.0, 2.0))
    tone = 1.0 + 0.06 * rng.standard_normal(64).astype(np.float32)
    bt = tone[np.mod(board, 64).astype(np.int64)]
    mix = np.clip(0.5 + 0.15 * g + 0.08 * low - 0.22 * late, 0.0, 1.0)
    light = _lin(np.array((204, 166, 122)) / 255.0).astype(np.float32)
    dark = _lin(np.array((146, 104, 66)) / 255.0).astype(np.float32)
    out = dark[None, None, :] + (light - dark)[None, None, :] * \
        mix[..., None]
    out *= (bt * (1.0 + 0.035 * pores))[..., None]
    if board_w < 1e8:  # seams between boards: a thin dark gap
        d = np.minimum(np.mod(edge, board_w), board_w - np.mod(edge,
                                                               board_w))
        seam = np.exp(-(d / max(0.4 * mm, 0.7)) ** 2)
        out *= (1.0 - 0.45 * seam)[..., None]
    out = out.astype(np.float32)
    if vertical:
        out = np.ascontiguousarray(out.transpose(1, 0, 2))
    return out


def _light_strip(size: Tuple[int, int], toward: np.ndarray, mode: str,
                 rng: np.random.Generator) -> np.ndarray:
    """Illumination falloff away from a light beyond the frame edge on the
    ``toward`` side: linear (daylight from a window) or gaussian (a lamp
    or ceiling light); 1 on the light side, 0 on the far side."""
    w, h = size
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xs - cx) * float(toward[0]) + (ys - cy) * float(toward[1])
    reach = 0.5 * math.hypot(w, h) + 0.15 * max(w, h)
    d = reach - proj  # distance from the light line
    if mode == "gaussian":
        sigma = rng.uniform(0.6, 1.1) * math.hypot(w, h)
        m = np.exp(-0.5 * (d / sigma) ** 2)
    else:
        m = -d
    lo, hi = float(m.min()), float(m.max())
    if hi - lo < 1e-6:
        return np.ones((h, w), np.float32)
    return ((m - lo) / (hi - lo)).astype(np.float32)


def _rounded_poly(length: float, width: float, radius: float,
                  taper: float = 1.0, n: int = 5):
    """Outline of a rounded rectangle (``taper`` < 1 narrows the end at
    ``-length / 2``) as (along, across) points about its centre."""
    radius = min(radius, 0.5 * width * min(taper, 1.0), 0.5 * length)
    pts = []
    for (sa, sb, a0) in ((1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0),
                         (1, -1, 270.0)):
        half = width / 2.0 * (taper if sa < 0 else 1.0)
        ca = sa * (length / 2.0 - radius)
        cb = sb * (half - radius)
        for i in range(n):
            t = math.radians(a0 + 90.0 * i / (n - 1))
            pts.append((ca + radius * math.cos(t), cb + radius * math.sin(t)))
    return pts


def _occluder_mask(size: Tuple[int, int], near: Tuple[float, float],
                   rng: np.random.Generator,
                   disp: Tuple[float, float] = (0.0, 0.0),
                   blur: float = 0.025) -> np.ndarray:
    """Soft shadow of the photographer's phone-holding hand or of a hand
    reaching in (FX3 step 2), entering from the photographer's side.

    ``near`` is the unit vector (frame coordinates) from the frame centre
    toward the photographer, ``disp`` the shift of the shadow away from
    the light in frame pixels and ``blur`` the penumbra as a share of the
    frame width. A phone is a rounded slab with fingers curled over its
    long edges, held by a hand on a tapering forearm; a hand is a palm
    with four fingers and a thumb on a forearm. Parts higher above the
    sheet (the forearm) get a wider penumbra, fingertips a sharper one.
    """
    w, h = size
    nx, ny = near
    big = int(math.ceil(math.hypot(w, h))) + 2
    c = big / 2.0
    across = abs(w * ny) + abs(h * nx)  # frame extent across / along
    along = abs(w * nx) + abs(h * ny)
    ss = 2
    low = PIL.Image.new("L", (big * ss, big * ss), 0)
    high = PIL.Image.new("L", (big * ss, big * ss), 0)
    d_low, d_high = PIL.ImageDraw.Draw(low), PIL.ImageDraw.Draw(high)
    right = rng.random() < 0.85  # right-handed: the arm comes from the right
    tilt = math.radians(rng.uniform(5.0, 28.0) * (1 if right else -1))
    da, db = disp[0] * nx + disp[1] * ny, disp[0] * ny - disp[1] * nx
    ax = c + rng.uniform(-0.18, 0.18) * across + db
    ay = c + along / 2.0 - rng.uniform(0.05, 0.3) * along + da
    ua = (math.sin(tilt), -math.cos(tilt))  # into the page
    va = (math.cos(tilt), math.sin(tilt))

    def put(draw, pts, cu=0.0, cv=0.0, rot=0.0):
        cr, sr = math.cos(rot), math.sin(rot)
        out = []
        for a, b in pts:
            a, b = a * cr - b * sr + cu, a * sr + b * cr + cv
            out.append(((ax + a * ua[0] + b * va[0]) * ss,
                        (ay + a * ua[1] + b * va[1]) * ss))
        draw.polygon(out, fill=255)
        if draw is d_low:  # the high layer holds the whole silhouette
            d_high.polygon(out, fill=255)

    def capsule(draw, u0, v0, ang, length, width):
        pts = _rounded_poly(length, width, width / 2.0)
        put(draw, pts, u0 + math.cos(ang) * length / 2.0,
            v0 + math.sin(ang) * length / 2.0, ang)

    def forearm(u0, width, bend):
        # from the wrist at u0 back toward the photographer, widening; the
        # narrow end sits at the wrist and the arm bends about it, so the
        # hand never comes off the arm
        length = 1.2 * along
        pts = _rounded_poly(length, width / 0.6, width * 0.3, taper=0.6)
        put(d_high, [(-a - length / 2.0, b) for a, b in pts], u0, 0.0, bend)

    side = 1.0 if right else -1.0
    if rng.random() < 0.7:  # the phone, held flat above the sheet
        pw = rng.uniform(0.26, 0.36) * across
        pl = pw * rng.uniform(1.9, 2.15)
        put(d_low, _rounded_poly(pl, pw, 0.12 * pw))
        fw = 0.2 * pw
        for i in range(int(rng.integers(2, 5))):  # fingers over one edge
            u0 = -0.3 * pl + i * fw * rng.uniform(1.0, 1.15)
            capsule(d_low, u0, -side * (pw / 2.0 - 0.25 * fw),
                    math.radians(-side * rng.uniform(80, 100)),
                    rng.uniform(0.07, 0.2) * pw + 0.25 * fw, fw)
        capsule(d_low, -0.28 * pl, side * (pw / 2.0 - 0.3 * fw),
                math.radians(side * rng.uniform(55, 85)),
                rng.uniform(0.05, 0.15) * pw + 0.3 * fw, 1.15 * fw)
        # palm under the near end, then the wrist and forearm
        put(d_low, _rounded_poly(0.45 * pl, 0.85 * pw, 0.3 * pw),
            -0.42 * pl, side * 0.12 * pw)
        forearm(-0.6 * pl, 0.72 * pw, math.radians(rng.normal(0, 8)))
    else:  # a hand reaching in, fingers toward the page
        pw = rng.uniform(0.22, 0.3) * across  # palm width
        plen = pw * rng.uniform(0.95, 1.1)
        put(d_low, _rounded_poly(plen, pw, 0.25 * pw, taper=0.8))
        curl = rng.uniform(0.4, 0.85)  # a relaxed hand, fingers together
        fw = 0.23 * pw
        for i, rel in enumerate((0.8, 0.95, 0.9, 0.7)):
            v0 = (i - 1.5) * 0.24 * pw * side
            ang = math.radians(rng.normal(0, 2) + (i - 1.5) * 1.5 * side)
            capsule(d_low, plen / 2.0 - fw / 2.0, v0, ang,
                    rel * 0.85 * plen * curl + fw / 2.0, fw)
        capsule(d_low, -0.15 * plen, -side * 0.4 * pw,
                math.radians(-side * rng.uniform(35, 60)),
                0.55 * plen * max(curl, 0.7), 1.2 * fw)
        forearm(-0.4 * plen, 0.75 * pw, math.radians(rng.normal(0, 8)))
    sig = max(blur * w, 0.7)
    out = None
    for img, k in ((low, 1.0), (high, 1.5)):
        m = np.asarray(img, np.float32) / 255.0
        m = cv2.resize(m, (big, big), interpolation=cv2.INTER_AREA)
        m = cv2.GaussianBlur(m, (0, 0), sig * k)
        out = m if out is None else np.maximum(out, m)
    rot = np.float32([[ny, nx, 0.0], [-nx, ny, 0.0]])
    rot[:, 2] = np.float32([w / 2.0, h / 2.0]) - rot[:, :2] @ np.float32(
        [c, c])
    out = cv2.warpAffine(out, rot, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _phone_map(cam: _Camera, sheet: Optional[_Sheet], w: int, h: int,
               fw: int, fh: int, lw: int, lh: int):
    """Frame -> page sampling maps for ``cv2.remap``.

    The flat homography is evaluated per pixel; the (smooth) correction
    for the sheet's curvature is computed on the ``lw`` x ``lh`` grid and
    upsampled. Also returns the grid's page coordinates and lift.
    """
    gx = (np.arange(lw) + 0.5) * fw / lw - 0.5
    gy = (np.arange(lh) + 0.5) * fh / lh - 0.5
    gu, gv = np.meshgrid(gx, gy)
    fx, fy, _ = cam.unproject(gu, gv)
    x, y, lift = cam.unproject(gu, gv, sheet)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = cam.project(src[:, 0] + 0.5 - w / 2.0,
                      src[:, 1] + 0.5 - h / 2.0).astype(np.float32)
    inv = cv2.getPerspectiveTransform(dst, src).astype(np.float32)
    us = np.arange(fw, dtype=np.float32)
    vs = np.arange(fh, dtype=np.float32)[:, None]
    den = inv[2, 0] * us + inv[2, 1] * vs + inv[2, 2]
    np.reciprocal(den, out=den)
    mx = inv[0, 0] * us + inv[0, 1] * vs + inv[0, 2]
    mx *= den
    my = inv[1, 0] * us + inv[1, 1] * vs + inv[1, 2]
    my *= den
    del den
    if sheet is not None:
        ddx = (x - fx).astype(np.float32)
        ddy = (y - fy).astype(np.float32)
        mx += cv2.resize(ddx, (fw, fh), interpolation=cv2.INTER_LINEAR)
        my += cv2.resize(ddy, (fw, fh), interpolation=cv2.INTER_LINEAR)
    return mx, my, (x, y, lift)


def _phone_frame(ctx: _Ctx, lin: np.ndarray, zoom: float = 1.0):
    """Camera, sheet, desk, light, lens and sensor of a phone photo.

    Returns ``(frame, corners, mask)``: the linear HxWx3 frame before the
    ISP tone curve, the page corners in frame pixels and the paper mask.
    """
    p = ctx.p
    s = ctx.s
    t = ctx.t()
    if zoom < 0.999:
        h0, w0 = lin.shape[:2]
        lin = cv2.resize(lin, (max(int(round(w0 * zoom)), 8),
                               max(int(round(h0 * zoom)), 8)),
                         interpolation=cv2.INTER_AREA)
    h, w = lin.shape[:2]
    geom = ctx.pager(_K_GEOM)
    light_doc = ctx.doc(_K_LIGHT)
    light_pg = ctx.pager(_K_LIGHT)
    # -- frame and camera: most shots are taken from the bottom edge with
    # the top of the sheet receding, the phone held fairly square
    if p["frame"] is not None:
        fw, fh = p["frame"]
    else:
        long_side = max(int(round(1.15 * max(w, h) / 8.0)) * 8, 16)
        short = int(round(long_side * 0.75))
        fw, fh = (short, long_side) if h >= w else (long_side, short)
        fw = int(round(w + (fw - w) * t))
        fh = int(round(h + (fh - h) * t))
    fill = 1.0 + (_draw(geom, p["fill"]) - 1.0) * t
    if p["frame"] is None:
        fill = min(fill, 1.0)
    recede = 1.0 if geom.random() < 0.85 else -1.0
    lo, hi = (p["camera_pitch_deg"] if isinstance(p["camera_pitch_deg"],
                                                   list)
              else (p["camera_pitch_deg"],) * 2)
    pitch = min((lo + (hi - lo) * geom.random() ** 2) * s, 25.0) * recede
    roll = geom.uniform(-1.0, 1.0) * p["roll_deg"] * min(s, 1.5)
    yaw = geom.normal(0.0, 2.0) * min(s, 1.5)
    offset = (geom.uniform(-0.6, 0.6), geom.uniform(-0.6, 0.6))
    cam = _Camera(w, h, fw, fh, pitch, roll, yaw, fill, offset)
    curl = p["sheet_curl"] * min(s, 1.5) / 0.008
    sheet = _Sheet(ctx.pager(_K_GEOM + 300), w, h, curl) \
        if curl > 1e-3 else None
    lw, lh = max(fw // 8, 8), max(fh // 8, 8)
    mx, my, (gx, gy, glift) = _phone_map(cam, sheet, w, h, fw, fh, lw, lh)
    # the page is replicated past its edge: the mask alone antialiases it
    frame = cv2.remap(lin, mx, my, interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.remap(np.ones((h, w), np.float32), mx, my,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    del mx, my, lin
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2],
                    [-w / 2, h / 2]], np.float64)
    lift_c = sheet.height(pts[:, 0], pts[:, 1]) if sheet is not None \
        else None
    corners = cam.project(pts[:, 0], pts[:, 1], lift_c).astype(np.float32)
    # lateral chromatic aberration: R and B scaled about the frame centre
    kappa = geom.uniform(0.0, p["chromatic_aberration"]) * min(s, 1.5)
    if kappa > 1e-6:
        for c, sc in ((0, 1.0 + kappa), (2, 1.0 - kappa)):
            ch = np.ascontiguousarray(frame[..., c])
            a = np.float32([[sc, 0, (1 - sc) * (fw - 1) / 2],
                            [0, sc, (1 - sc) * (fh - 1) / 2]])
            frame[..., c] = cv2.warpAffine(ch, a, (fw, fh),
                                           flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE)
    # -- light direction (document) with a per-page jitter
    phi = light_doc.uniform(0, 2 * math.pi) + math.radians(
        light_pg.normal(0, 10))
    toward = np.array([math.cos(phi), math.sin(phi)])
    elev = math.radians(light_doc.uniform(25.0, 55.0))  # from vertical
    light = p["light"]
    # the camera centre over the page (page coordinates, z toward the
    # desk) and the point of the sheet straight below it
    cam_o = cam.r.T @ np.array([0.0, 0.0, -cam.dist])
    nadir = cam.project(cam_o[0], cam_o[1])
    # -- desk with contact and lift shadows, composited under the paper
    desk = p["desk"]
    desk_rng = ctx.doc(_K_DESK)
    pick = _DESK_NAMES[int(desk_rng.choice(4, p=_DESK_P))]
    if desk == "random":
        desk = pick
    dw, dh = max(fw // 2, 8), max(fh // 2, 8)
    k_fp = float(corners[:, 1].max() - corners[:, 1].min()) / h
    desk_low = _desk_texture(desk_rng, desk, dh, dw, ctx.px_mm * k_fp / 2.0)
    mask_low = cv2.resize(mask, (lw, lh), interpolation=cv2.INTER_AREA)
    lift_px = (np.where(mask_low > 0.5, glift, 0.0) * k_fp / 8.0
               if sheet is not None else np.zeros_like(mask_low))
    shadow = np.zeros((lh, lw), np.float32)
    reach = math.tan(elev)
    # a flash next to the lens throws every shadow straight away from
    # the camera: radially out from the point below it, a thin rim
    nad = nadir / 8.0
    height = cam.dist * math.cos(math.radians(pitch)) * k_fp / 8.0
    for frac in (0.0, 0.25, 0.5, 0.75):
        if frac == 0.0:
            caster = mask_low
            d = 0.004 * lw
        else:
            top = float(lift_px.max())
            if top <= 0.3:
                break
            caster = mask_low * (lift_px >= frac * top)
            d = 0.004 * lw + frac * top * reach
        if light == "flash":
            zoom = 1.0 + (0.0015 * lw + frac * float(lift_px.max())) / \
                max(height, 1.0)
            mat = np.float32([[zoom, 0, (1 - zoom) * nad[0]],
                              [0, zoom, (1 - zoom) * nad[1]]])
            d = 0.0015 * lw
        else:
            mat = np.float32([[1, 0, -toward[0] * d],
                              [0, 1, -toward[1] * d]])
        sh = cv2.warpAffine(caster.astype(np.float32), mat, (lw, lh),
                            borderMode=cv2.BORDER_CONSTANT)
        sh = cv2.GaussianBlur(sh, (0, 0), max(0.006 * lw + 0.5 * d, 0.6))
        np.maximum(shadow, sh * (1.0 if frac == 0.0 else 0.8), out=shadow)
    cs = light_pg.uniform(0.04, 0.12) * min(s, 1.5)
    shadow = 1.0 - cs * 1.6 * shadow * (1.0 - mask_low)
    shadow = cv2.resize(shadow, (dw, dh), interpolation=cv2.INTER_LINEAR)
    desk_low *= np.clip(shadow, 0.3, 1.0)[..., None]
    desk_up = cv2.resize(desk_low, (fw, fh), interpolation=cv2.INTER_CUBIC)
    frame *= mask[..., None]
    desk_up *= (1.0 - mask)[..., None]
    frame += desk_up
    # -- illumination gain field at 1/8 resolution
    ys, xs = np.mgrid[0:lh, 0:lw].astype(np.float32)
    cx, cy = (lw - 1) / 2.0, (lh - 1) / 2.0
    r = np.hypot(xs - cx, ys - cy) / max(math.hypot(cx, cy), 1.0)
    gain = np.ones((lh, lw), np.float32)
    g = _draw(light_pg, p["light_gradient"]) * s
    g = min(g, 0.32) * (0.3 if light == "flash" else 1.0)  # room light
    if g > 0:
        mode = "linear" if light == "daylight" else "gaussian"
        strip = _light_strip((lw, lh), toward, mode, light_pg)
        gain *= 1.0 - g * (1.0 - strip)
    v = min(_draw(light_pg, p["vignette"]) * s, 0.25)
    if light == "flash":
        # a point light at the camera: irradiance cos(incidence) / d^2
        # from the real camera-to-sheet distance of every point
        vx, vy, vz = gx - cam_o[0], gy - cam_o[1], -glift - cam_o[2]
        d2 = vx * vx + vy * vy + vz * vz
        e = vz / (d2 * np.sqrt(d2))
        on = mask_low > 0.5
        fall = e / max(float(e[on].max() if on.any() else e.max()), 1e-30)
        gain *= (1.0 + (fall - 1.0) * min(s, 1.5)).astype(np.float32)
    elif light == "lamp":
        d0 = light_pg.uniform(0.8, 1.6) * math.hypot(lw, lh)
        lx = cx + toward[0] * 0.8 * math.hypot(lw, lh)
        ly = cy + toward[1] * 0.8 * math.hypot(lw, lh)
        fall = 1.0 / (1.0 + (np.hypot(xs - lx, ys - ly) / d0) ** 2)
        gain *= 1.0 + (fall / fall.max() - 1.0) * min(s, 1.5)
    gain *= 1.0 - v * r ** 2.2
    gain *= 1.0 + light_pg.normal(0, 0.05) * min(s, 1.0)  # exposure
    # curvature shading: the sheet's slopes toward / away from the light
    if sheet is not None:
        sx_, sy_ = sheet.slope(gx, gy)
        if light == "flash":  # lit from the camera, point by point
            vx, vy, vz = cam_o[0] - gx, cam_o[1] - gy, cam_o[2] + glift
            norm = np.sqrt(vx * vx + vy * vy + vz * vz)
            lz = -vz / norm
            dot = (-sx_ * vx / norm - sy_ * vy / norm + lz) / np.sqrt(
                1.0 + sx_ ** 2 + sy_ ** 2)
            shade = 1.0 + 0.7 * (dot / lz - 1.0)
        else:
            lxy = math.sin(elev)
            dot = (-sx_ * toward[0] * lxy - sy_ * toward[1] * lxy
                   + math.cos(elev)) / np.sqrt(1.0 + sx_ ** 2 + sy_ ** 2)
            shade = 1.0 + 0.7 * (dot / math.cos(elev) - 1.0)
        shade = np.clip(shade, 0.75, 1.15).astype(np.float32)
        gain *= 1.0 + (shade - 1.0) * mask_low
    gains = np.repeat(gain[..., None], 3, axis=2)
    # the shadow of the photographer's hand or phone: it enters from the
    # photographer's side and lands on the sheet only when the light is
    # behind the photographer; it falls away from the light
    if light != "flash" and light_pg.random() < p["hand_shadow_p"]:
        c0 = cam.project(0.0, 0.0)
        c1 = cam.project(0.0, (h / 2.0) * (1.0 if pitch >= 0 else -1.0))
        near = (c1 - c0) / max(float(np.hypot(*(c1 - c0))), 1e-6)
        if float(toward @ near) > 0.34:
            reach = light_pg.uniform(0.08, 0.3) * lh * math.tan(elev)
            disp = (-toward[0] * reach, -toward[1] * reach)
            sm = _occluder_mask((lw, lh), (float(near[0]), float(near[1])),
                                light_pg, disp,
                                light_pg.uniform(0.012, 0.035))
            lo_d, hi_d = (0.3, 0.5) if light == "lamp" else (0.15, 0.35)
            depth = light_pg.uniform(lo_d, hi_d) * min(s, 1.3)
            tint = np.array([1.02, 1.0, 0.96], np.float32)
            gains *= np.clip(1.0 - depth * sm[..., None] * tint, 0.3, 1.0)
    # white balance (document), sometimes mixed light across the page
    wb = _white_balance(light_doc, p["white_balance"], light, s)
    if light_doc.random() < 0.3 and light != "flash":
        wb2 = _white_balance(light_doc, "auto", light, s)
        mix_dir = light_doc.uniform(0, 2 * math.pi)
        proj = ((xs - cx) * math.cos(mix_dir) + (ys - cy) * math.sin(
            mix_dir)) / max(lw, lh)
        wmix = _smoothstep(proj + 0.5)[..., None]
        gains *= wb[None, None, :] * (1 - wmix) + wb2[None, None, :] * wmix
    else:
        gains *= wb[None, None, :]
    # local tone map (shadow lift) from the lit frame at low resolution
    frame_low = cv2.resize(frame, (lw, lh), interpolation=cv2.INTER_AREA)
    lum = _luma709(frame_low * gains)
    blur = cv2.GaussianBlur(lum, (0, 0), max(0.05 * lw, 0.8))
    inside = mask_low > 0.98
    ref = float(np.median(blur[inside])) if inside.any() else float(
        blur.mean())
    tm = np.power(np.maximum(blur, 1e-4) / max(ref, 1e-4), -0.25 * t)
    gains *= tm[..., None]
    up = cv2.resize(gains, (fw, fh), interpolation=cv2.INTER_CUBIC,
                    dst=desk_up)
    frame *= up
    del up, desk_up
    # flash glare: the sheen of the paper at the mirror point of the lens,
    # straight below the camera, round on the sheet (so it follows the
    # perspective); it leaves the sheet as the camera tilts
    if light == "flash" and abs(pitch) < 14.0 and light_pg.random() < 0.6:
        w_pg = float(w)
        r2 = ((gx - cam_o[0]) ** 2 + (gy - cam_o[1]) ** 2) / (w_pg * w_pg)
        sig = light_pg.uniform(0.07, 0.14)
        gm = np.exp(-0.5 * r2 / (sig * sig))
        gm += light_pg.uniform(0.0, 0.8) * np.exp(-0.5 * r2 / (
            0.3 * sig) ** 2)
        amp = light_pg.uniform(0.03, 0.08) * min(s, 1.3) * (
            1.0 - abs(pitch) / 14.0) ** 0.5
        lvl = float(np.median(_luma709(frame_low * gains)[inside])) \
            if inside.any() else 1.0
        add = (gm * mask_low * amp * lvl).astype(np.float32)
        add = cv2.resize(add, (fw, fh), interpolation=cv2.INTER_CUBIC)
        frame += add[..., None]
    # -- lens: global softness, depth of field toward the far edge, shake
    # (a scanner app's photo is taken at full resolution and reduced
    # after: its blur in output pixels shrinks with the reduction)
    lens = ctx.pager(_K_ISP)
    sg = lens.uniform(0.5, 0.7) * min(s, 1.4) * zoom
    if sg > 0.05:
        cv2.GaussianBlur(frame, (0, 0), sg, dst=frame)
    far = lens.uniform(0.4, 1.2) * abs(pitch) / 18.0 * min(s, 1.4) * zoom
    if far > 0.15:
        top = corners[:, 1].min() if pitch > 0 else corners[:, 1].max()
        span = 0.45 * (corners[:, 1].max() - corners[:, 1].min())
        if pitch > 0:
            y0, y1 = 0, int(min(fh, top + span))
        else:
            y0, y1 = int(max(0, top - span)), fh
        if y1 - y0 > 8:
            part = np.ascontiguousarray(frame[y0:y1])
            soft = cv2.GaussianBlur(part, (0, 0), far)
            yy = np.arange(y0, y1, dtype=np.float32)
            wgt = np.clip((top + span - yy) / span if pitch > 0
                          else (yy - (top - span)) / span, 0, 1) ** 1.5
            frame[y0:y1] = part + (soft - part) * wgt[:, None, None]
    if lens.random() < 0.05 * min(s, 2.0):
        ang = lens.uniform(0, math.pi)
        n = int(lens.integers(3, 5))
        kernel = np.zeros((9, 9), np.float32)
        for i in range(n):
            d = (i - (n - 1) / 2.0) * 0.8
            kernel[int(round(4 + d * math.sin(ang))),
                   int(round(4 + d * math.cos(ang)))] += 1.0
        kernel /= kernel.sum()
        cv2.filter2D(frame, -1, kernel, dst=frame)
    # -- sensor noise in the raw domain; the ISP's denoiser leaves a faint
    # fine residue and low-frequency luma / chroma blotches
    nz = ctx.pager(_K_NOISE)
    nd = ctx.doc(_K_NOISE)
    a = nd.uniform(2e-4, 6e-4)
    b = nd.uniform(2e-6, 8e-6)
    strength = p["noise"] * min(s, 2.0)
    if strength > 0:
        dark = p["noise"] > 1.4
        nw, nh = max(fw // 2, 2), max(fh // 2, 2)
        low = np.clip(cv2.resize(frame, (nw, nh),
                                 interpolation=cv2.INTER_AREA), 0, None)
        sd = np.sqrt(a * low.mean(axis=2) + b) * strength
        sd *= 1.0 + 0.8 * np.clip(1.0 - low.mean(axis=2) / 0.15, 0, 1)
        fine = nz.standard_normal((nh, nw), dtype=np.float32)
        n = (0.45 if dark else 0.6) * fine * sd
        bw_, bh_ = max(fw // (10 if dark else 7), 2), max(
            fh // (10 if dark else 7), 2)
        # the ISP removes chroma noise first: the blotches are mostly
        # luma, their colour about a third of it
        blot = nz.standard_normal((bh_, bw_, 3), dtype=np.float32) * 0.35
        blot += nz.standard_normal((bh_, bw_, 1), dtype=np.float32)
        blot = cv2.resize(blot, (nw, nh), interpolation=cv2.INTER_CUBIC)
        n = n[..., None] + (0.6 if dark else 0.7) * blot * sd[..., None]
        frame += cv2.resize(n, (fw, fh), interpolation=cv2.INTER_LINEAR)
    return frame, corners, mask


def _white_balance(rng: np.random.Generator, choice: str, light: str,
                   s: float) -> np.ndarray:
    warm = np.array([1.06, 1.0, 0.86])
    cool = np.array([0.96, 1.0, 1.06])
    u = rng.uniform(0, 1)
    gm = rng.uniform(-0.02, 0.02)
    if choice == "neutral":
        wb = np.ones(3)
    elif choice == "warm":
        wb = warm + (cool - warm) * u * 0.3
    elif choice == "cool":
        wb = cool + (warm - cool) * u * 0.3
    elif light == "lamp":
        wb = np.array([1.10, 1.0, 0.80]) + (warm - np.array(
            [1.10, 1.0, 0.80])) * u
    elif light == "flash":
        wb = np.array([0.98, 1.0, 1.03]) + (np.ones(3) - np.array(
            [0.98, 1.0, 1.03])) * u
    else:
        wb = warm + (cool - warm) * u
    wb = wb * np.array([1.0, 1.0 + gm, 1.0])
    wb = 1.0 + (wb - 1.0) * min(s, 1.5)
    return (wb / wb[1]).astype(np.float32)


def _isp(ctx: _Ctx, frame: np.ndarray, mask: np.ndarray,
         ink_ref: Optional[np.ndarray] = None,
         chain: Sequence[Tuple[str, float]] = ()) -> np.ndarray:
    """FX3 steps 7-8: filmic curve, chroma smoothing, luma sharpening.

    ``ink_ref`` is the ink's colour against the paper before capture
    (:func:`_ink_tint`): the camera's colour rendering keeps most of it,
    so blue-black ballpoint reads navy (a little less under a lamp), not
    black, in the delivered JPEG; ``chain`` lists the JPEG and resize
    steps the photo still goes through (see :func:`_smooth_chroma`).
    """
    t = ctx.t()
    s = ctx.s
    doc = ctx.doc(_K_ISP)
    light = ctx.p["light"]
    if light == "flash":
        tp = doc.uniform(205, 238)
    elif light == "lamp":
        tp = doc.uniform(185, 222)
    else:
        tp = doc.uniform(195, 235)
    tk = doc.uniform(36, 50)
    sat = doc.uniform(1.05, 1.12)
    sub = frame[::8, ::8]
    msub = mask[::8, ::8] > 0.99
    lum = _luma709(sub)[msub] if msub.any() else _luma709(sub).ravel()
    if light == "flash":
        # the flash hotspot must not clip: expose for the brightest paper
        paper = max(float(np.percentile(lum, 97)), 1e-3)
        tp = doc.uniform(232, 244)
    else:
        paper = max(float(np.median(lum)), 1e-3)
    # the ink tone is set on a typical stroke core (the darker part of
    # the clearly dark pixels), not on the darkest overlap; a page with
    # hardly any writing gets the usual ballpoint contrast
    dark = lum[lum < 0.3 * paper]
    if dark.size < 30:  # a few lines of writing: look closer
        lum2 = _luma709(frame[::2, ::2])[mask[::2, ::2] > 0.99]
        dark = lum2[lum2 < 0.45 * paper]
    ink = float(np.percentile(dark, 20.0)) if dark.size >= 30 else \
        0.06 * paper
    kappa = min(max(ink / paper, 0.005), 0.5)
    tp_lin = float(_lin(tp / 255.0))
    tk_lin = float(_lin(tk / 255.0))
    gamma = math.log(tk_lin / tp_lin) / math.log(kappa)
    gamma = min(max(gamma, 0.8), 1.6)
    top = 2.5
    u = _lut_grid(top)
    o = tp_lin * np.power(u, gamma)
    # shoulder: highlights roll off toward white; with flash the sheet's
    # hotspot and glare stop short of it (the camera exposes for them)
    white = float(_lin(247 / 255.0)) if light == "flash" else 1.0
    hi = o > tp_lin
    o[hi] = tp_lin + (white - tp_lin) * (1 - np.exp(-(o[hi] - tp_lin)
                                                    / (white - tp_lin)))
    # toe: the darkest overlap stays near 20-25, never 0 (JPEG ringing
    # still has room below it)
    floor = float(_lin(20 / 255.0))
    o = floor + (1 - floor) * o
    o = u * paper + (o - u * paper) * t
    lut = np.clip(_srgb(o) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    u8 = _encode(frame, lut[None, :], top * paper)
    # YCrCb: edge-aware chroma smoothing, saturation, luma-only sharpening
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    cs = doc.uniform(1.5, 2.0) * min(s, 1.3)
    k = 1.0 + (sat - 1.0) * t
    keep = doc.uniform(*((0.45, 0.6) if light == "lamp" else (0.65, 0.8)))
    tint = None
    if ink_ref is not None and ctx.p["mode"] == "color":
        tint = 1.0 + (np.asarray(ink_ref, np.float32) - 1.0) * keep * t
    _smooth_chroma(ycc, cs, tk, k, tint, chain)
    radius = doc.uniform(1.2, 2.0)
    pct = min(doc.uniform(60, 120) * ctx.p["sharpen"] * min(s, 1.3), 150.0)
    if ctx.p["noise"] > 1.4:  # night mode: waxy paper, firmer halos
        _waxy(ycc, doc.uniform(0.6, 0.85) * t)
        pct = min(pct * 1.25, 170.0)
    ycc[..., 0] = _usm(np.ascontiguousarray(ycc[..., 0]), radius,
                       pct / 100.0, doc.uniform(2, 4),
                       under=doc.uniform(4, 7), over=doc.uniform(18, 28),
                       ceil=244 if light == "flash" else 252)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def _waxy(ycc: np.ndarray, amount: float) -> None:
    """Night-mode multi-frame denoise: flat paper is replaced by an
    edge-preserving smoothing at half resolution (the fine paper texture
    is lost, the page looks waxy) while strokes and edges stay crisp."""
    if amount <= 0:
        return
    y = ycc[..., 0]
    h, w = y.shape
    hw, hh = max(w // 2, 2), max(h // 2, 2)
    yd = cv2.resize(y, (hw, hh), interpolation=cv2.INTER_AREA)
    yb = cv2.bilateralFilter(yd, 5, 10.0, 3.0)
    gx = cv2.Sobel(yd, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(yd, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 1.5)
    flat = np.exp(-(grad / 40.0) ** 2) * amount
    ys = cv2.resize(yb, (w, h), interpolation=cv2.INTER_LINEAR)
    flat = cv2.resize(flat, (w, h), interpolation=cv2.INTER_LINEAR)
    yf = y.astype(np.float32)
    yf += (ys.astype(np.float32) - yf) * flat
    ycc[..., 0] = np.clip(yf + 0.5, 0, 255).astype(np.uint8)


def _smooth_chroma(ycc: np.ndarray, sigma: float, ink_level: float,
                   sat: float, tint: Optional[np.ndarray] = None,
                   chain: Sequence[Tuple[str, float]] = ()) -> None:
    """Chroma denoise that keeps the stroke colour inside the strokes.

    A plain blur spreads the thin strokes' chroma into the paper, so blue
    ink turns grey. Here each pixel averages the chroma of its own class:
    the ink-weighted mean for dark pixels, the paper-weighted mean for
    light ones (a two-bin bilateral filter guided by the luma). ``sat``
    scales the result.

    ``tint`` is the colour the stroke cores should keep, white-balanced
    on their paper (see :func:`_ink_tint`): the lens blur mixes paper
    into thin strokes in linear light and the tone curve compresses the
    darks, so the camera's colour rendering lifts the ink's chroma back
    toward it (never lowering it). ``chain`` is what happens to the photo
    before anyone sees it (``("jpeg", quality)`` and ``("resize",
    factor)`` steps): the colour is set so that it survives the 2x2
    chroma subsampling and quantization of those JPEGs on thin strokes.
    """
    if sigma <= 0.1 and abs(sat - 1.0) < 1e-6 and tint is None:
        return
    y = ycc[..., 0].astype(np.float32)
    bg = np.maximum(_background(y, 8, 4.0), ink_level + 20.0)
    d = np.clip((bg - y) / (bg - ink_level), 0.0, 1.0)
    d = _smoothstep(d).astype(np.float32)
    sigma = max(sigma, 0.3)
    wd = d * d * d + 1e-3
    wl = (1.0 - d) * (1.0 - d) + 1e-3
    nd = cv2.GaussianBlur(wd, (0, 0), sigma)
    nl = cv2.GaussianBlur(wl, (0, 0), sigma)
    inks, paps = [], []
    for c in (1, 2):
        ch = ycc[..., c].astype(np.float32) - 128.0
        ink = cv2.GaussianBlur(ch * wd, (0, 0), sigma) / nd
        pap = cv2.GaussianBlur(ch * wl, (0, 0), sigma) / nl
        ink -= pap
        inks.append(ink)
        paps.append(pap)
    gain = 1.0
    core = d[::2, ::2] > 0.95
    target = _tint_target(ycc, d, tint) if tint is not None else None
    norm = float(np.hypot(*target)) if target is not None else 0.0
    if norm > 2.0 and int(core.sum()) >= 50:
        have = np.float32([float(i[::2, ::2][core].mean()) for i in inks])
        have *= sat
        gain = min(max(float(target @ have) / max(float(have @ have), 1e-6),
                       1.0), 3.0)
        if chain:
            kept = _chroma_kept(ycc, d, inks, paps, gain, sat,
                                target / norm, chain)
            gain = min(gain / min(max(kept, 0.25), 1.0), 4.0)
    for c, ink, pap in zip((1, 2), inks, paps):
        ink *= d * gain
        ink += pap
        ycc[..., c] = np.clip(ink * sat + 128.5, 0, 255).astype(np.uint8)


def _stroke_chroma(ycc: np.ndarray, d: np.ndarray, u: np.ndarray) -> float:
    """Chroma of the stroke cores (the inkiest 30 % by ``d``) against the
    paper around them, along the unit (Cr, Cb) direction ``u``."""
    f = ycc.astype(np.float32)
    proj = (f[..., 1] - 128.0) * float(u[0]) + (f[..., 2] - 128.0) * float(
        u[1])
    paper = d < 0.05
    ink = d > 0.3
    if int(paper.sum()) < 10 or int(ink.sum()) < 10:
        return 0.0
    core = d >= max(float(np.percentile(d[ink], 70.0)), 0.3)
    return float(np.mean(proj[core]) - np.median(proj[paper]))


def _chroma_kept(ycc: np.ndarray, d: np.ndarray, inks, paps, gain: float,
                 sat: float, u: np.ndarray,
                 chain: Sequence[Tuple[str, float]]) -> float:
    """Share of the strokes' chroma (along ``u``) that survives the
    delivery ``chain``, tried on the densest 512 px window of writing."""
    win = _dense_window(d > 0.95)
    crop = ycc[win].copy()
    dc = d[win]
    for i, (ink, pap) in enumerate(zip(inks, paps)):
        v = (pap[win] + ink[win] * dc * gain) * sat + 128.5
        crop[..., i + 1] = np.clip(v, 0, 255).astype(np.uint8)
    before = _stroke_chroma(crop, dc, u)
    if before <= 1e-3:
        return 1.0
    img = PIL.Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_YCrCb2RGB))
    for step, value in chain:
        img = _jpeg(img, int(value)) if step == "jpeg" else _downscale(
            img, float(value))
    dd = cv2.resize(dc, img.size, interpolation=cv2.INTER_AREA)
    after = _stroke_chroma(cv2.cvtColor(np.asarray(img),
                                        cv2.COLOR_RGB2YCrCb), dd, u)
    return after / before


def _tint_target(ycc: np.ndarray, d: np.ndarray,
                 tint: np.ndarray) -> Optional[np.ndarray]:
    """(Cr, Cb) of the stroke cores minus their paper's that renders
    ``tint`` (ink / paper in linear light, unit luminance) at the cores'
    luma on this image's paper; None without enough cores or paper."""
    sub = ycc[::4, ::4].reshape(-1, 3).astype(np.float32)
    ds = d[::4, ::4].ravel()
    core, paper = sub[ds > 0.95], sub[ds < 0.05]
    if len(core) < 20 or len(paper) < 20:
        return None
    py, pcr, pcb = np.median(paper, axis=0) - np.float32([0, 128, 128])
    rgb = np.float32([py + 1.402 * pcr, py - 0.344136 * pcb - 0.714136 * pcr,
                      py + 1.772 * pcb])
    p_lin = _lin(np.clip(rgb, 1.0, 255.0) / 255.0)
    k = float(_lin(np.median(core[:, 0]) / 255.0)) / max(
        float(_lin(py / 255.0)), 1e-4)
    want = _srgb(p_lin * k * tint) * 255.0
    return _crcb(want) - _crcb(rgb)


def _phone(ctx: _Ctx, lin: np.ndarray) -> PIL.Image.Image:
    p = ctx.p
    q = _jpeg_quality(ctx, p["jpeg_quality"])
    chain = []  # what the photo goes through after the ISP
    if p["long_edge"] is not None:
        first = _jpeg_quality(ctx, [88, 95], key=1)
        if first is not None:
            chain.append(("jpeg", first))
        target = _draw(ctx.doc(_K_ISP + 200), p["long_edge"])
    ink_ref = _ink_tint(lin)
    frame, _, mask = _phone_frame(ctx, lin)
    del lin
    if p["long_edge"] is not None:
        long_side = max(frame.shape[:2])
        target = long_side + (target - long_side) * ctx.t()
        if target < long_side - 1:
            chain.append(("resize", target / long_side))
    if q is not None:
        chain.append(("jpeg", q))
    u8 = _isp(ctx, frame, mask, ink_ref, chain)
    del frame
    if p["mode"] != "color":
        u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
    if p["mode"] == "bw":
        u8 = _binarize(ctx, u8)
    img = PIL.Image.fromarray(u8, "RGB" if u8.ndim == 3 else "L")
    for step, value in chain:
        img = _jpeg(img, int(value)) if step == "jpeg" else _downscale(
            img, float(value))
    return img


def _downscale(img: PIL.Image.Image, f: float) -> PIL.Image.Image:
    """Chat-app resize: a box filter in the encoded values (the fast
    scalers chat apps use), so a thin dark stroke averages with the paper
    around it and never undershoots to black (nor paper to a white
    halo), as a Lanczos filter's ringing would."""
    size = (max(int(round(img.width * f)), 1),
            max(int(round(img.height * f)), 1))
    out = cv2.resize(np.asarray(img), size, interpolation=cv2.INTER_AREA)
    return PIL.Image.fromarray(out)  # the 8x8 grid is gone


# -- FX4 scanner app -----------------------------------------------------------
def _scan_app(ctx: _Ctx, lin: np.ndarray) -> PIL.Image.Image:
    """Phone photo -> corner detection, dewarp, background flattening."""
    p = ctx.p
    s = ctx.s
    t = ctx.t()
    doc = ctx.doc(_K_APP)
    rng = ctx.pager(_K_APP)
    h, w = lin.shape[:2]
    out_w = min(_draw(doc, p["app_width"]), w)  # never upsample the page
    out_w = int(round(w + (out_w - w) * t))
    out_h = int(round(out_w * h / w))
    zoom = min(1.0, out_w / (0.95 * w)) if t > 0 else 1.0
    ink_bmr = _ink_blue(lin)
    ink_ref = _ink_tint(lin)
    frame, corners, mask = _phone_frame(ctx, lin, zoom=zoom)
    del lin
    u8 = _isp(ctx, frame, mask, ink_ref)
    del frame
    # residual waviness the flat dewarp does not remove
    amp = _draw(rng, p["dewarp_residual_px"]) * min(s, 1.5)
    side = math.hypot(*(corners[1] - corners[0]))
    found = _detect_quad(mask, corners, rng, min(s, 1.5),
                         1.5 + 0.5 * amp * side / out_w)
    del mask
    dst = np.float32([[-0.5, -0.5], [out_w - 0.5, -0.5],
                      [out_w - 0.5, out_h - 0.5], [-0.5, out_h - 0.5]])
    inv = cv2.getPerspectiveTransform(dst, found)
    gx = np.linspace(0, out_w - 1, max(out_w // 8, 2) + 1, dtype=np.float32)
    gy = np.linspace(0, out_h - 1, max(out_h // 8, 2) + 1, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    wave = _fbm1d(rng, out_w, 0.35 * out_w, octaves=2) * amp / 2.0
    yy = yy + np.interp(gx, np.arange(out_w), wave)[None, :]
    pts = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ inv.T
    mx = (pts[..., 0] / pts[..., 2]).astype(np.float32)
    my = (pts[..., 1] / pts[..., 2]).astype(np.float32)
    mx = cv2.resize(mx, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize(my, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    page = cv2.remap(u8, mx, my, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    del u8, mx, my
    # background normalization: the estimate lags at shadow edges
    img = page.astype(np.float32) / 255.0
    # the app estimates the paper on a coarse grid (about 120 cells across),
    # so it lags behind shadow edges and leaves grey residue there
    coarse = max(8, int(round(out_w / 120.0)))
    est = np.maximum(_background(img, coarse), 1e-3)
    flat = np.clip(img / (0.92 * est), 0.0, 1.0)
    img = img + (flat - img) * t
    black = doc.uniform(0.08, 0.15) * t
    white = 1.0 - 0.1 * t
    gamma = 1.0 + (doc.uniform(1.1, 1.3) - 1.0) * t
    sat = 1.0 + (doc.uniform(1.2, 1.3) - 1.0) * t
    pct = min(doc.uniform(120, 150) * p["sharpen"] * min(s, 1.2), 160.0)
    q = _jpeg_quality(ctx, p["jpeg_quality"])
    if p["mode"] == "bw":
        u8 = _app_bw(ctx, page, coarse)
    else:
        u8 = _app_levels(ctx, img, ink_bmr, (black, white, gamma, sat),
                         pct, p["mode"] == "color", q)
        del img
    out = PIL.Image.fromarray(u8, "RGB" if u8.ndim == 3 else "L")
    if q is not None:
        out = _jpeg(out, q)
    return out


def _detect_quad(mask: np.ndarray, corners: np.ndarray,
                 rng: np.random.Generator, s: float,
                 margin: float) -> np.ndarray:
    """FX4 step 1: the app's page outline, hugging the sheet.

    The app fits a straight line to each edge of the sheet as it appears
    in the photo (``mask``, bowed by curl and perspective) and crops just
    inside it: the line clears 95 % of the edge by ``margin`` frame px
    (the lens blur of the paper edge plus the dewarp residual), so the
    desk shows at most as a sliver where a curled corner bows inward.
    Each edge then lands a little further in, by a different amount at
    each end (the detector's error, never outward). Returns the four
    corners (TL, TR, BR, BL) in frame px.
    """
    fh, fw = mask.shape
    lines = []
    n_t, n_o = 64, 48
    for i in range(4):
        a, b = corners[i].astype(np.float64), corners[(i + 1) % 4]
        d = b - a
        size = max(float(np.hypot(*d)), 1.0)
        nrm = np.array([-d[1], d[0]]) / size  # into the sheet
        reach = 0.03 * size + 4.0
        ts = np.linspace(0.03, 0.97, n_t)
        os_ = np.linspace(-reach, reach, n_o)
        px = a[0] + ts[:, None] * d[0] + os_[None, :] * nrm[0]
        py = a[1] + ts[:, None] * d[1] + os_[None, :] * nrm[1]
        m = cv2.remap(mask, px.astype(np.float32), py.astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                      borderValue=0)
        inside = m >= 0.5
        ok = inside.any(axis=1)
        first = np.argmax(inside, axis=1)
        # the edge of the paper: where the mask crosses 0.5
        j = np.clip(first, 1, n_o - 1)
        r = np.arange(n_t)
        m0, m1 = m[r, j - 1], m[r, j]
        frac = np.clip((0.5 - m0) / np.maximum(m1 - m0, 1e-6), 0.0, 1.0)
        edge = os_[j - 1] + frac * (os_[1] - os_[0])
        edge = np.where(first == 0, os_[0], edge)
        if int(ok.sum()) >= 8:
            fit = np.polyfit(ts[ok], edge[ok], 1)
            line = np.polyval(fit, ts[ok])
            off = float(np.percentile(edge[ok] - line, 95.0))
            o0 = float(np.polyval(fit, 0.0)) + max(off, 0.0)
            o1 = float(np.polyval(fit, 1.0)) + max(off, 0.0)
        else:
            o0 = o1 = 0.0
        err = np.abs(rng.normal(0.0, 0.0012 * size * s, 2))
        o0 += margin + float(err[0])
        o1 += margin + float(err[1])
        lines.append((a + o0 * nrm, b + o1 * nrm))
    out = np.empty((4, 2), np.float32)
    for i in range(4):  # corner i: the previous edge meets this one
        (p0, p1), (q0, q1) = lines[i - 1], lines[i]
        u, v = p1 - p0, q1 - q0
        den = u[0] * v[1] - u[1] * v[0]
        if abs(den) < 1e-9:
            out[i] = q0
            continue
        k = ((q0[0] - p0[0]) * v[1] - (q0[1] - p0[1]) * v[0]) / den
        out[i] = p0 + k * u
    return out


def _crcb(rgb: np.ndarray) -> np.ndarray:
    """(Cr, Cb) - 128 of an sRGB 0..255 colour (JPEG YCbCr)."""
    r, g, b = (float(v) for v in rgb)
    return np.float32([0.5 * r - 0.4187 * g - 0.0813 * b,
                       -0.1687 * r - 0.3313 * g + 0.5 * b])


def _ink_tint(lin: np.ndarray) -> Optional[np.ndarray]:
    """Colour of the page's ink cores before capture, white-balanced on
    the paper (linear ink / paper per channel) and normalized to unit
    luminance: (1, 1, 1) is neutral, blue-black ink about (0.4, 0.9,
    3.2). None when the page has no dark ink."""
    sub = lin[::3, ::3]
    y = _luma709(sub)
    paper = _paper_rgb(lin)
    ink = sub[y < 0.25 * float(paper @ np.float32([0.2126, 0.7152,
                                                    0.0722]))]
    if len(ink) < 20:
        return None
    yi = _luma709(ink)
    r = np.median(ink[yi <= np.percentile(yi, 30.0)], axis=0) / paper
    lum = float(r @ np.float32([0.2126, 0.7152, 0.0722]))
    return (r / max(lum, 1e-4)).astype(np.float32) if lum > 1e-4 else None


def _ink_blue(lin: np.ndarray) -> float:
    """B - R (sRGB, 0..1) of the page's ink cores before capture (the
    darkest 30 % of the clearly dark pixels); 0 when the page has no dark
    ink."""
    sub = lin[::3, ::3]
    y = _luma709(sub)
    paper = float(_paper_rgb(lin) @ np.float32([0.2126, 0.7152, 0.0722]))
    dark = y < 0.25 * paper
    if int(dark.sum()) < 20:
        return 0.0
    yd = y[dark]
    enc = _srgb(np.median(sub[dark][yd <= np.percentile(yd, 30.0)],
                          axis=0))
    return max(float(enc[2] - enc[0]), 0.0)


def _app_levels(ctx: _Ctx, img: np.ndarray, ink_bmr: float, curve,
                pct: float, color: bool, q: Optional[int]) -> np.ndarray:
    """FX4 steps 4-5: levels with a soft toe on the luma, saturation that
    keeps the ink's colour and leaves the near-white residue grey, a
    strong luma unsharp mask. ``curve`` is (black, white, gamma, sat) and
    ``q`` the quality of the JPEG the page is exported with."""
    black, white, gamma, sat = curve
    doc = ctx.doc(_K_APP + 50)
    t = ctx.t()
    ycc = cv2.cvtColor(np.ascontiguousarray(img, np.float32),
                       cv2.COLOR_RGB2YCrCb)
    y = ycc[..., 0]
    lum = y[::4, ::4]
    # auto levels on the luma: a typical stroke core (the median of the
    # darkest pixel across each stroke) lands at 50-56 and the darkest
    # overlaps, through a soft toe, at about 40; the export JPEG's ringing
    # on thin strokes takes up to 25 levels off them, so the delivered
    # cores sit at about 25-45, never crushed to 0
    p90 = float(np.percentile(lum, 90))
    low = y <= cv2.erode(y, np.ones((3, 3), np.uint8))
    core_m = (y < 0.55 * p90) & low
    sparse = int(core_m.sum()) < 30
    if sparse:  # a few thin lines (a signature) come out lighter
        core_m = (y < 0.8 * p90) & low
    strokes = y[core_m]
    toe = doc.uniform(38.0, 42.0) / 255.0 * t
    if strokes.size >= 30:
        core = float(np.median(strokes))
        want = doc.uniform(50.0, 56.0) / 255.0
        v = math.sqrt(max(want * want - toe * toe, 1e-6))
        k = v ** (1.0 / gamma)
        black = min(max((core - white * k) / (1.0 - k), 0.0),
                    0.55 if sparse else 0.4)
    else:
        black = min(black, max(float(np.percentile(lum, 0.2))
                               - doc.uniform(0.04, 0.07) * t, 0.0))
    black *= t
    yl = np.clip((y - black) / (white - black), 0.0, 1.0)
    np.power(yl, gamma, out=yl)
    yl = np.sqrt(yl * yl + toe * toe) * 255.0
    yu = np.clip(yl + 0.5, 0, 255).astype(np.uint8)
    # sharpening may not take the cores under the toe (it would only feed
    # the JPEG's ringing)
    yu = _usm(yu, 1.5, pct / 100.0, 1, under=doc.uniform(4, 7),
              over=doc.uniform(30, 45), floor=int(toe * 255.0) - 2)
    if not color:
        return yu
    # chroma gain per pixel: blue ink keeps 60-80 % of its B - R (spec
    # FX4: never crushed to black), mid tones get the app's saturation,
    # near-white residue at shadow edges is desaturated
    d = _smoothstep((160.0 - yl) / 120.0)
    wfac = 0.4 + 0.6 * _smoothstep((250.0 - yl) / 45.0)
    cr = ycc[..., 1] - 0.5
    cb = ycc[..., 2] - 0.5
    sat_ink = sat
    have = float(np.median(1.772 * cb[core_m] - 1.402 * cr[core_m])) * sat \
        if strokes.size >= 30 else 0.0
    if ink_bmr > 0.03 and have > 1e-3:
        want_bmr = doc.uniform(0.6, 0.8) * ink_bmr
        sat_ink = min(max(sat, want_bmr / have * sat), 2.5)
    # the smooth tint of light areas (shadow residue the background
    # estimate lagged behind) is taken out before the saturation boost,
    # so it stays grey; thin coloured rules hardly move the local mean
    light = _smoothstep((yl - 150.0) / 60.0).astype(np.float32)
    sig = max(img.shape[1] / 300.0, 2.0)
    norm = cv2.GaussianBlur(light, (0, 0), sig) + 1e-3
    for v in (cr, cb):
        tint = cv2.GaussianBlur(v * light, (0, 0), sig) / norm
        v -= 0.85 * tint * light
    del light, norm, ycc, y

    def render(s_ink):
        gain = ((sat + (s_ink - sat) * d) * wfac).astype(np.float32)
        out = np.stack([yu.astype(np.float32) / 255.0, cr * gain + 0.5,
                        cb * gain + 0.5], axis=-1)
        out = cv2.cvtColor(out, cv2.COLOR_YCrCb2RGB)
        return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)

    u8 = render(sat_ink)
    if q is not None and sat_ink > sat:
        # the export's 2x2 chroma subsampling halves the colour of thin
        # strokes: the app's saturation is what keeps them blue there
        kept = _jpeg_kept(u8, d, q)
        if kept < 0.95:
            u8 = render(min(sat_ink / max(kept, 0.35), 3.2))
    return u8


def _dense_window(dense: np.ndarray, n: int = 512):
    """Slices of the ``n`` x ``n`` window (at most the image) holding the
    most of the 0..1 map ``dense``, located on a 64 px grid."""
    h, w = dense.shape
    n = min(n, h, w)
    cell = 64
    gh, gw = max(h // cell, 1), max(w // cell, 1)
    small = cv2.resize(dense[::4, ::4].astype(np.float32), (gw, gh),
                       interpolation=cv2.INTER_AREA)
    k = max(n // cell, 1)
    small = cv2.blur(small, (k, k))
    iy, ix = np.unravel_index(int(np.argmax(small)), small.shape)
    y0 = int(min(max((iy + 0.5) * h / gh - n / 2.0, 0), h - n))
    x0 = int(min(max((ix + 0.5) * w / gw - n / 2.0, 0), w - n))
    return slice(y0, y0 + n), slice(x0, x0 + n)


def _jpeg_kept(u8: np.ndarray, d: np.ndarray, q: int) -> float:
    """Share of the strokes' B - R that survives a JPEG at quality ``q``
    (4:2:0), tried on the densest 512 px window of writing (``d`` is the
    0..1 ink weight)."""
    win = _dense_window(d > 0.8)
    crop = np.ascontiguousarray(u8[win])
    dc = d[win]
    u = np.float32([-0.621, 0.784])  # B - R in (Cr, Cb), normalized
    before = _stroke_chroma(cv2.cvtColor(crop, cv2.COLOR_RGB2YCrCb), dc, u)
    if before <= 1.0:
        return 1.0
    after = np.asarray(_jpeg(PIL.Image.fromarray(crop), q))
    after = _stroke_chroma(cv2.cvtColor(after, cv2.COLOR_RGB2YCrCb), dc, u)
    return after / before


def _app_bw(ctx: _Ctx, page: np.ndarray, coarse: int) -> np.ndarray:
    """FX4 B/W: colour is dropped before the threshold (light coloured
    rules break into dashes or vanish), a little noise and a leftover
    illumination field decide the pixels near the threshold, and the
    unblurred mask is cleaned with a 0.5 px blur cut at 0.5."""
    doc = ctx.doc(_K_APP + 60)
    rng = ctx.pager(_K_APP + 60)
    f = page.astype(np.float32)
    luma = f @ np.float32([0.299, 0.587, 0.114])
    chroma = f.max(axis=2) - f.min(axis=2)
    v = luma + doc.uniform(0.4, 0.8) * chroma
    h, w = v.shape
    bg = np.maximum(_background(v, coarse), 1.0)
    lw, lh = max(w // 16, 4), max(h // 16, 4)
    field = cv2.resize(_field(rng, lh, lw, 6.0), (w, h),
                       interpolation=cv2.INTER_LINEAR)
    level = doc.uniform(0.70, 0.76) * (1.0 + 0.015 * field)
    v += rng.standard_normal(v.shape, dtype=np.float32) * 2.5
    mask = (v < level * bg).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), 0.5)
    return np.where(mask > 0.5, 0, 255).astype(np.uint8)


# -- Augraphy (optional, imported only when asked for) -------------------------
# Augraphy's own grouping of its augmentations (the phases of its default
# pipeline); every other class belongs to the post phase
_AUG_PHASES = ("ink", "paper", "post")
_AUG_INK = ("InkColorSwap", "LinesDegradation", "Dithering", "InkBleed",
            "InkShifter", "BleedThrough", "Hollow", "Letterpress",
            "LowInkRandomLines", "LowInkPeriodicLines")
_AUG_PAPER = ("PaperFactory", "ColorPaper", "DelaunayTessellation",
              "PatternGenerator", "VoronoiTessellation", "WaterMark",
              "NoiseTexturize", "BrightnessTexturize")
_AUG_CLASSES = None
_AUG_NB_SEED = None


def _augraphy_installed() -> bool:
    """Whether Augraphy can be imported (without importing it)."""
    import importlib.util
    try:
        return importlib.util.find_spec("augraphy") is not None
    except (ImportError, ValueError):
        return False


def _augraphy_module():
    try:
        import augraphy
    except Exception as e:  # not installed, or a broken dependency
        raise ImportError(
            "the augraphy effect parameter and preset need the augraphy "
            "package ({}: {}); pip install augraphy".format(
                type(e).__name__, e)) from None
    return augraphy


def _augraphy_classes() -> Dict[str, type]:
    """Augraphy's augmentation classes by name (imports Augraphy)."""
    global _AUG_CLASSES
    if _AUG_CLASSES is None:
        aug = _augraphy_module()
        from augraphy.base.augmentation import Augmentation
        skip = {"Augmentation", "OneOf", "AugmentationSequence",
                "AugmentationPipeline"}
        _AUG_CLASSES = {
            k: v for k, v in vars(aug).items()
            if isinstance(v, type) and issubclass(v, Augmentation)
            and k not in skip and not k.startswith("_")}
    return _AUG_CLASSES


def _aug_value(where: str, value):
    """A step argument in its JSON-friendly normal form (lists, not
    tuples), or TypeError."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float, np.number)) and not isinstance(
            value, bool):
        value = value.item() if isinstance(value, np.number) else value
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("{} must be finite".format(where))
        return value
    if isinstance(value, (list, tuple)):
        return [_aug_value(where, v) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _aug_value(where, v) for k, v in value.items()}
    raise TypeError("{} must be plain data (numbers, strings, lists), got "
                    "{!r}".format(where, value))


def _check_augraphy(value):
    """Validate the ``augraphy`` parameter: ``"default"``, or a list of
    steps normalized to ``{"name", "phase", **kwargs}`` dicts (imports
    Augraphy to check the names and arguments)."""
    if isinstance(value, str):
        if value.strip().lower() == "default":
            return "default"
        value = [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise TypeError("augraphy must be a list of Augraphy steps (class "
                        "names or {{'name': ..., 'phase': ..., ...}} dicts) "
                        "or 'default', got {!r}".format(value))
    if not value:
        return None
    import difflib
    import inspect
    classes = _augraphy_classes()
    lower = {k.lower(): k for k in classes}
    out = []
    for step in value:
        if isinstance(step, str):
            step = {"name": step}
        if not isinstance(step, dict) or not isinstance(step.get("name"),
                                                        str):
            raise TypeError("each augraphy step is a class name or a dict "
                            "with a 'name', got {!r}".format(step))
        name = step["name"].strip()
        name = lower.get(name.lower(), name)
        cls = classes.get(name)
        if cls is None:
            close = difflib.get_close_matches(name, list(classes), 3, 0.5)
            raise ValueError("unknown Augraphy augmentation {!r}{}; valid: "
                             "{}".format(name, "; did you mean {}?".format(
                                 ", ".join(close)) if close else "",
                                 ", ".join(sorted(classes))))
        phase = step.get("phase")
        if phase is None:
            phase = ("ink" if name in _AUG_INK else
                     "paper" if name in _AUG_PAPER else "post")
        if phase not in _AUG_PHASES:
            raise ValueError("augraphy step {}: phase must be ink, paper or "
                             "post, got {!r}".format(name, phase))
        kwargs = {k: _aug_value("augraphy {}.{}".format(name, k), v)
                  for k, v in step.items() if k not in ("name", "phase")}
        if name == "Scribbles" and kwargs.get("scribbles_type",
                                              "lines") != "lines":
            raise ValueError(
                "Augraphy's Scribbles runs with scribbles_type='lines' "
                "only: its text mode downloads fonts and writes into ./fonts")
        if name == "BindingsAndFasteners" and kwargs.get(
                "use_figshare_library"):
            raise ValueError("BindingsAndFasteners: use_figshare_library "
                             "downloads images; Handright never does")
        try:
            inspect.signature(cls).bind(**kwargs)
        except TypeError as e:
            raise ValueError("bad arguments for Augraphy's {}: {}".format(
                name, e)) from None
        entry = {"name": name, "phase": phase}
        entry.update(kwargs)
        out.append(entry)
    return out


def _aug_seed(seed: int) -> None:
    """Seed everything Augraphy draws from: ``random``, ``numpy.random``,
    OpenCV's RNG and numba's (its jitted helpers have their own)."""
    global _AUG_NB_SEED
    seed = int(seed) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)
    if _AUG_NB_SEED is None:
        try:
            import numba

            @numba.njit(cache=False)
            def nb_seed(s):  # pragma: no cover - compiled
                np.random.seed(s)
            _AUG_NB_SEED = nb_seed
        except Exception:
            _AUG_NB_SEED = False
    if _AUG_NB_SEED:
        _AUG_NB_SEED(seed)


def _aug_sandbox(obj) -> None:
    """Keep an Augraphy augmentation (and what it nests) off the network
    and the working directory: Scribbles draws lines only, PaperFactory
    generates its textures instead of reading ./paper_textures, no
    figshare downloads."""
    name = type(obj).__name__
    if name == "Scribbles":
        obj.scribbles_type = "lines"
    elif name == "PaperFactory":
        obj.paper_textures, obj.blend_paper_textures = [], []
    elif name == "BindingsAndFasteners":
        obj.use_figshare_library = 0
    for sub in getattr(obj, "augmentations", None) or ():
        _aug_sandbox(sub)


def _aug_call(obj, image: np.ndarray, layer: str) -> np.ndarray:
    """Run one Augraphy augmentation (forced) on a BGR uint8 image; the
    result keeps the input's size and channels."""
    out = obj(image, layer=layer, force=True)
    while isinstance(out, (tuple, list)):  # OneOf, AugmentationSequence
        out = out[0]
    return image if out is None else _aug_fit(out, image)


def _aug_fit(out, like: np.ndarray) -> np.ndarray:
    """An Augraphy result as BGR uint8 of ``like``'s size."""
    out = np.asarray(out)
    if out.dtype != np.uint8:
        scale = 255.0 if out.dtype.kind == "f" and float(
            np.nanmax(out)) <= 1.0 else 1.0
        out = np.clip(np.nan_to_num(out) * scale + 0.5, 0,
                      255).astype(np.uint8)
    if out.ndim == 3 and out.shape[2] == 4:
        out = out[..., :3]
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = like.shape[:2]
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(out)


def _aug_steps(ctx: _Ctx, steps, image: np.ndarray, layer: str,
               key: int) -> np.ndarray:
    """Apply the user's Augraphy ``steps`` (normalized dicts) to a BGR
    image, each seeded on its own from the document seed and page."""
    classes = _augraphy_classes()
    base = int(ctx.pager(_K_AUG + key).integers(0, 2 ** 30))
    for i, st in enumerate(steps):
        kwargs = {k: _aug_tuples(v) for k, v in st.items()
                  if k not in ("name", "phase")}
        kwargs.setdefault("p", 1.0)
        _aug_seed(base + 7919 * i)
        obj = classes[st["name"]](**kwargs)
        _aug_sandbox(obj)
        if not obj.should_run():
            continue
        try:
            image = _aug_call(obj, image, layer)
        except Exception as e:
            raise RuntimeError(
                "Augraphy's {} failed on this page ({}: {}); leave it out or "
                "change its arguments".format(st["name"], type(e).__name__,
                                              e)) from None
    return image


def _aug_tuples(value):
    """Lists back to the tuples Augraphy's ranges expect."""
    if isinstance(value, list):
        return tuple(_aug_tuples(v) for v in value)
    if isinstance(value, dict):
        return {k: _aug_tuples(v) for k, v in value.items()}
    return value


def _augraphy_page(ctx: _Ctx, u8: np.ndarray) -> np.ndarray:
    """Augraphy's ink and paper phases on the written page (RGB uint8).

    Ink steps act on the page as it is; paper steps on a blank sheet of
    the page's paper colour, which then multiplies the page in linear
    light (the ink printed onto the changed paper, as Augraphy does)."""
    steps = ctx.p["augraphy"]
    ink = [st for st in steps if st["phase"] == "ink"]
    paper = [st for st in steps if st["phase"] == "paper"]
    if not ink and not paper:
        return u8
    bgr = np.ascontiguousarray(u8[..., ::-1])
    if ink:
        bgr = _aug_steps(ctx, ink, bgr, "ink", 0)
    if paper:
        tone = np.clip(_srgb(_paper_rgb(_to_linear(bgr))) * 255.0 + 0.5, 0,
                       255).astype(np.uint8)
        blank = np.empty_like(bgr)
        blank[:] = tone
        sheet = _aug_steps(ctx, paper, blank.copy(), "paper", 1)
        lut = _lin_lut()
        ratio = cv2.LUT(sheet, lut) / np.maximum(cv2.LUT(blank, lut), 1e-4)
        lin = cv2.LUT(bgr, lut) * np.clip(ratio, 0.0, 1.5)
        bgr = np.clip(_srgb(lin) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(bgr[..., ::-1])


def _augraphy_post(ctx: _Ctx, img: PIL.Image.Image) -> PIL.Image.Image:
    """Augraphy's post phase on the captured image (re-encoded at the
    capture's JPEG quality when it had one)."""
    post = [st for st in ctx.p["augraphy"] if st["phase"] == "post"]
    if not post:
        return img
    info = dict(img.info)
    bgr = np.ascontiguousarray(np.asarray(img.convert("RGB"))[..., ::-1])
    bgr = _aug_steps(ctx, post, bgr, "post", 2)
    out = PIL.Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]), "RGB")
    return _aug_finish(ctx, out, info, img.mode)


def _aug_finish(ctx: _Ctx, out: PIL.Image.Image, info, mode: str
                ) -> PIL.Image.Image:
    if mode != "RGB":
        out = out.convert("L")
        if ctx.p["mode"] == "bw":
            out = out.point(lambda v: 255 if v >= 128 else 0)
    q = info.get("jpeg_quality")
    if q:
        out = _jpeg(out, int(q))
    if info.get("dpi"):
        out.info["dpi"] = info["dpi"]
    return out


def _augraphy_only(ctx: _Ctx, image: PIL.Image.Image) -> PIL.Image.Image:
    """Augraphy without a Handright capture: the ``augraphy`` preset
    (its default pipeline) or steps on the ``clean`` preset; lossless
    (an Augraphy ``Jpeg`` step compresses it)."""
    info = dict(image.info)
    mode = "RGB" if ctx.p["mode"] == "color" else "L"
    u8 = _as_rgb(image)
    if ctx.p["augraphy"] == "default":
        out = PIL.Image.fromarray(_aug_default(ctx, u8), "RGB")
    else:
        out = PIL.Image.fromarray(_augraphy_page(ctx, u8), "RGB")
        out = _augraphy_post(ctx, out)
    info.pop("jpeg_quality", None)
    return _aug_finish(ctx, out.convert("RGB"), info, mode)


def _aug_default(ctx: _Ctx, u8: np.ndarray) -> np.ndarray:
    """Augraphy's default pipeline on an RGB page, as its
    ``augment()`` runs it (ink phase on the page, paper phase on a blank
    sheet, ink printed onto the paper, post phase) but deterministic,
    without its image cache in the working directory or downloads, and
    skipping an augmentation that fails."""
    aug = _augraphy_module()
    _aug_seed(ctx.doc(_K_AUG).integers(0, 2 ** 30))
    pipe = aug.default_augraphy_pipeline()
    seed = int(ctx.pager(_K_AUG).integers(0, 2 ** 30))

    def phase(seq, image, layer, key):
        for i, obj in enumerate(getattr(seq, "augmentations", seq)):
            _aug_sandbox(obj)
            _aug_seed(seed + 100003 * key + 7919 * i)
            if not obj.should_run():
                continue
            try:
                image = _aug_call(obj, image, layer)
            except Exception:  # an Augraphy bug on this image: skip it
                continue
        return image

    ink = phase(pipe.ink_phase, np.ascontiguousarray(u8[..., ::-1]), "ink",
                0)
    _aug_seed(seed + 1)
    lo, hi = pipe.paper_color_range
    level = random.randint(lo, hi) if (lo, hi) != (0, 0) else 255
    paper = phase(pipe.paper_phase, np.full(ink.shape, level, np.uint8),
                  "paper", 1)
    _aug_seed(seed + 2)
    page = _aug_fit(pipe.print_ink_to_paper({"log": {}}, ink.copy(),
                                            paper.copy()), ink)
    out = phase(pipe.post_phase, page, "post", 2)
    return np.ascontiguousarray(out[..., ::-1])
