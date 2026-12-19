# coding: utf-8
"""Save rendered pages as image files, PDFs or in-memory encodings."""
import base64
import io
import itertools
import os
import secrets
import string
from typing import (BinaryIO, Callable, Dict, Iterable, List, Optional,
                    Tuple, Union)

import PIL.Image

__all__ = ("save_images", "save_pdf", "to_png_bytes", "to_data_url")

PathLike = Union[str, "os.PathLike[str]"]
Images = Union[PIL.Image.Image, Iterable[PIL.Image.Image]]

QUALITY = 95
_EXTENSIONS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp",
               "TIFF": ".tif", "BMP": ".bmp", "GIF": ".gif", "PDF": ".pdf"}
_OPAQUE_FORMATS = ("JPEG", "PDF", "BMP")
_COLOR_MODES = ("CMYK", "YCbCr", "LAB", "HSV")
_ALPHA_MODES = {"La": "LA", "RGBa": "RGBA", "PA": "RGBA"}


def _format(name: str) -> str:
    """Pillow format name for an extension or format name ("jpg", ".png")."""
    key = name.strip().lower()
    if not key.startswith("."):
        key = "." + key
    # Pillow 9.1 can have a nonempty but incomplete registry after PNG.
    PIL.Image.init()
    fmt = PIL.Image.registered_extensions().get(key)
    if fmt is None:
        raise ValueError("unknown image format {!r}".format(name))
    return fmt


def _suffix(fmt: str) -> str:
    return _EXTENSIONS.get(_format(fmt),
                           "." + fmt.strip().lower().lstrip("."))


def _mkstemp(directory: str, prefix: str, suffix: str) -> Tuple[int, str]:
    """Like :func:`tempfile.mkstemp`, but honouring the umask (not 0600)."""
    flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL
             | getattr(os, "O_BINARY", 0))
    for _ in range(100):
        path = os.path.join(directory, "{}{}{}".format(
            prefix, secrets.token_hex(6), suffix))
        try:
            return os.open(path, flags, 0o666), path
        except FileExistsError:
            continue
    raise FileExistsError("no free temporary file name in " + directory)


def _flatten(image: PIL.Image.Image) -> PIL.Image.Image:
    """``RGB`` (or ``L`` for grey images) with transparency put on white."""
    mode = image.mode
    if mode == "P":
        mode = "RGBA" if "transparency" in image.info else "RGB"
        image = image.convert(mode)
    grey = mode in ("1", "L", "LA", "I", "I;16", "F")
    if mode in ("RGBA", "LA"):
        page = PIL.Image.new("RGBA", image.size, (255, 255, 255, 255))
        page.alpha_composite(image.convert("RGBA"))
        image = page
    return image.convert("L" if grey else "RGB")


def _prepare(image: PIL.Image.Image, fmt: str) -> PIL.Image.Image:
    """Convert ``image`` to a mode ``fmt`` can store."""
    mode = image.mode
    if mode in _ALPHA_MODES:  # premultiplied or palette alpha
        image = image.convert(_ALPHA_MODES[mode])
        mode = image.mode
    if fmt in _OPAQUE_FORMATS:
        if mode in ("RGB", "L") or (mode == "CMYK" and fmt != "BMP"):
            return image
        return _flatten(image)
    if mode in _COLOR_MODES:
        return image.convert("RGB")
    if mode in ("I", "F") and fmt != "TIFF":
        return image.convert("L")
    return image


def _save_params(fmt: str, dpi: Optional[float], quality: int) -> dict:
    params = {}
    if dpi:
        params["dpi"] = (dpi, dpi)
    if fmt in ("JPEG", "WEBP"):
        params["quality"] = quality
    if fmt == "JPEG":
        params["subsampling"] = 0  # keep coloured ink edges crisp
    return params


def _fields(pattern: str) -> set:
    try:
        return {f for _, f, _, _ in string.Formatter().parse(pattern)
                if f is not None}
    except ValueError:
        return set()


def _pattern_namer(pattern: str, fmt: str) -> Callable[[int, int], str]:
    if not os.path.splitext(pattern)[1]:
        pattern += _suffix(fmt)

    def name(n: int, i: int) -> str:
        try:
            return pattern.format(n, n=n, i=i)
        except (KeyError, IndexError) as e:
            raise ValueError("unknown placeholder {} in {!r}; use {{n}} "
                             "(page number) or {{i}} (0-based index)"
                             .format(e, pattern)) from None
    return name


def save_images(images: Images, out: PathLike, fmt: str = "png",
                prefix: str = "page", start: int = 1,
                dpi: Optional[float] = 300, *, quality: int = QUALITY
                ) -> List[str]:
    """Save pages as image files and return their paths.

    ``out`` is one of

    - a directory (created; an existing one, or a path ending in a path
      separator): files are named ``{prefix}{n:03d}.{fmt}``;
    - a pattern with ``{n}`` (page number from ``start``) or ``{i}``
      (0-based index), e.g. ``"out/p{n:02d}.jpg"``;
    - a file name such as ``"page.png"``: used as is for a single page,
      numbered ``page-001.png``... for several, or a multi-page PDF for
      ``.pdf``. An unknown extension raises :class:`ValueError`.

    The format follows the file extension, else ``fmt``. JPEG, WebP and PDF
    use ``quality``; formats without transparency get it flattened on white.
    ``dpi`` is stored in the files' metadata (None: leave it out; PDF pages
    then use :func:`save_pdf`'s default).
    """
    if isinstance(images, PIL.Image.Image):
        images = [images]
    out = os.fspath(out)
    ext = os.path.splitext(out)[1]
    if _fields(out) & {"n", "i", "", "0"}:
        name = _pattern_namer(out, fmt)
    elif ext and not os.path.isdir(out):
        try:
            file_fmt = _format(ext)
        except ValueError:
            raise ValueError(
                "unknown image format {!r} in {!r}; end the path with {!r} "
                "to save into a new directory".format(ext, out, os.sep)
            ) from None
        it = iter(images)
        head = list(itertools.islice(it, 2))
        images = itertools.chain(head, it)
        if file_fmt == "PDF":
            return ([save_pdf(images, out, dpi, quality=quality)]
                    if head else [])
        if len(head) == 1:
            def name(n: int, i: int) -> str:
                return out
        else:
            stem = os.path.splitext(out)[0]

            def name(n: int, i: int) -> str:
                return "{}-{:03d}{}".format(stem, n, ext)
    else:
        suffix = _suffix(fmt)  # an unknown fmt raises before mkdir
        os.makedirs(out, exist_ok=True)
        width = 3
        if hasattr(images, "__len__"):
            width = max(width, len(str(start + len(images) - 1)))

        def name(n: int, i: int) -> str:
            return os.path.join(out, "{}{:0{}d}{}".format(
                prefix, n, width, suffix))
    paths = []
    for i, image in enumerate(images):
        path = name(start + i, i)
        page_fmt = _format(os.path.splitext(path)[1] or fmt)
        if page_fmt == "PDF":
            paths.append(save_pdf([image], path, dpi, quality=quality))
            continue
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        _prepare(image, page_fmt).save(
            path, page_fmt, **_save_params(page_fmt, dpi, quality))
        paths.append(path)
    return paths


# -- PDF ----------------------------------------------------------------------
def _pdf_number(value: float) -> bytes:
    return ("{:.4f}".format(value).rstrip("0").rstrip(".") or "0").encode()


def _pdf_text(text: str) -> bytes:
    """A PDF text string (UTF-16BE with a byte order mark, hex encoded)."""
    return b"<feff" + text.encode("utf-16-be").hex().encode("ascii") + b">"


_PDF_COLOR = {"L": (b"/DeviceGray", b"/ImageB"),
              "RGB": (b"/DeviceRGB", b"/ImageC"),
              "CMYK": (b"/DeviceCMYK", b"/ImageC")}


class _PdfWriter(object):
    """Write a PDF in one pass with every page a full-bleed JPEG image."""
    CATALOG, PAGES, INFO = 1, 2, 3

    def __init__(self, f: BinaryIO) -> None:
        self.f = f
        self.offsets: Dict[int, int] = {}
        self.pages: List[int] = []
        self.next_id = 4
        f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

    def _new_id(self) -> int:
        self.next_id += 1
        return self.next_id - 1

    def _object(self, num: int, body: bytes,
                stream: Optional[bytes] = None) -> None:
        self.offsets[num] = self.f.tell()
        self.f.write(b"%d 0 obj\n" % num + body)
        if stream is not None:
            self.f.write(b"\nstream\n" + stream + b"\nendstream")
        self.f.write(b"\nendobj\n")

    def add_page(self, image: PIL.Image.Image, dpi: Tuple[float, float],
                 quality: int) -> None:
        colorspace, procset = _PDF_COLOR[image.mode]
        data = io.BytesIO()
        image.save(data, "JPEG", quality=quality, subsampling=0)
        width = _pdf_number(image.width * 72.0 / dpi[0])
        height = _pdf_number(image.height * 72.0 / dpi[1])
        image_id, contents_id, page_id = (self._new_id(), self._new_id(),
                                          self._new_id())
        decode = b"/Decode [1 0 1 0 1 0 1 0] " if image.mode == "CMYK" else b""
        jpeg = data.getvalue()
        self._object(image_id, (
            b"<< /Type /XObject /Subtype /Image /Width %d /Height %d "
            b"/ColorSpace %s /BitsPerComponent 8 /Filter /DCTDecode %s"
            b"/Length %d >>" % (image.width, image.height, colorspace,
                                decode, len(jpeg))), jpeg)
        draw = b"q %s 0 0 %s 0 0 cm /image Do Q" % (width, height)
        self._object(contents_id, b"<< /Length %d >>" % len(draw), draw)
        self._object(page_id, (
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %s %s] "
            b"/Resources << /ProcSet [/PDF %s] /XObject << /image %d 0 R >> "
            b">> /Contents %d 0 R >>"
            % (self.PAGES, width, height, procset, image_id, contents_id)))
        self.pages.append(page_id)

    def close(self, info: Dict[str, str]) -> None:
        kids = b" ".join(b"%d 0 R" % p for p in self.pages)
        self._object(self.PAGES, b"<< /Type /Pages /Count %d /Kids [%s] >>"
                     % (len(self.pages), kids))
        self._object(self.CATALOG, b"<< /Type /Catalog /Pages %d 0 R >>"
                     % self.PAGES)
        self._object(self.INFO, b"<< " + b" ".join(
            b"/" + key.encode("ascii") + b" " + _pdf_text(value)
            for key, value in info.items()) + b" >>")
        xref = self.f.tell()
        size = self.next_id
        self.f.write(b"xref\n0 %d\n0000000000 65535 f \n" % size)
        for num in range(1, size):
            self.f.write(b"%010d 00000 n \n" % self.offsets[num])
        self.f.write(b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\n"
                     b"startxref\n%d\n%%%%EOF\n"
                     % (size, self.CATALOG, self.INFO, xref))


def _page_dpi(image: PIL.Image.Image, dpi: Optional[float]
              ) -> Tuple[float, float]:
    if dpi:
        if dpi < 0:
            raise ValueError("dpi must be positive, got {!r}".format(dpi))
        return float(dpi), float(dpi)
    meta = image.info.get("dpi") or (300, 300)
    try:
        x, y = float(meta[0]), float(meta[1])
    except (TypeError, ValueError, IndexError):
        return 300.0, 300.0
    return (x if x > 0 else 300.0), (y if y > 0 else 300.0)


def _write_pdf(images: Images, stream: BinaryIO, dpi: Optional[float],
               quality: int = QUALITY, title: str = "",
               author: Optional[str] = None) -> None:
    from handright import __version__

    pdf = _PdfWriter(stream)
    if isinstance(images, PIL.Image.Image):
        images = [images]
    for image in images:
        pdf.add_page(_prepare(image, "PDF"), _page_dpi(image, dpi), quality)
    if not pdf.pages:
        raise ValueError("no pages to save")
    info = {"Title": title, "Creator": "Handright {}".format(__version__)}
    if author is not None:
        info["Author"] = author
    pdf.close(info)


def save_pdf(images: Images, path: PathLike, dpi: Optional[float] = 300,
             title: Optional[str] = None, author: Optional[str] = None,
             *, quality: int = QUALITY) -> str:
    """Save pages as one multi-page PDF and return its path.

    Pages become JPEG images (``quality``, alpha flattened on white) sized
    ``pixels * 72 / dpi`` points, so A4 at 300 dpi gives A4 pages; ``dpi``
    None uses each page's own dpi metadata (default 300). ``images`` may be
    any iterable: the PDF is written in one pass, holding one page in memory
    at a time. The file is written atomically.
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    if title is None:
        title = os.path.splitext(os.path.basename(path))[0]
    fd, tmp = _mkstemp(directory, ".handright-", ".pdf.part")
    try:
        with os.fdopen(fd, "wb") as f:
            _write_pdf(images, f, dpi, quality, title, author)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def to_png_bytes(image: PIL.Image.Image) -> bytes:
    """Encode ``image`` as PNG."""
    buf = io.BytesIO()
    _prepare(image, "PNG").save(buf, "PNG")
    return buf.getvalue()


def to_data_url(image: PIL.Image.Image, max_side: Optional[int] = None,
                fmt: str = "PNG", quality: int = 90) -> str:
    """Encode ``image`` as a ``data:`` URL (``fmt``: PNG, JPEG or WEBP).

    ``max_side`` shrinks the image (never enlarges it) so that neither side
    exceeds it, keeping the aspect ratio.
    """
    pil_fmt = _format(fmt)
    if pil_fmt not in ("PNG", "JPEG", "WEBP"):
        raise ValueError("fmt must be PNG, JPEG or WEBP, got {!r}".format(fmt))
    if max_side is not None:
        if max_side < 1:
            raise ValueError("max_side must be positive")
        if max(image.size) > max_side:
            image = image.copy()
            image.thumbnail((max_side, max_side),
                            PIL.Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    params = {"quality": quality} if pil_fmt in ("JPEG", "WEBP") else {}
    _prepare(image, pil_fmt).save(buf, pil_fmt, **params)
    mime = PIL.Image.MIME.get(pil_fmt, "image/" + pil_fmt.lower())
    return "data:{};base64,{}".format(
        mime, base64.b64encode(buf.getvalue()).decode("ascii"))
