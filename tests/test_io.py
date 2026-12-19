# coding: utf-8
import base64
import io
import os

import PIL.Image
import PIL.ImageDraw
import PIL.PdfParser
import pytest

from handright import Template, handwrite
from handright.io import save_images, save_pdf, to_data_url, to_png_bytes
from tests.util import get_default_font, get_short_text

A4_PX = (2480, 3508)  # A4 at 300 dpi
A4_PT = (595.28, 841.89)


def page(size=(120, 90), mode="RGB", color="white", n=0):
    image = PIL.Image.new(mode, size, color)
    PIL.ImageDraw.Draw(image).rectangle((10, 10, 30 + n, 30), fill="black")
    return image


def transparent(size=(64, 48)):
    """Transparent page with an opaque black square in the middle."""
    image = PIL.Image.new("RGBA", size, (255, 0, 0, 0))
    PIL.ImageDraw.Draw(image).rectangle((24, 16, 40, 32),
                                        fill=(0, 0, 0, 255))
    return image


def pdf_pages(path):
    pdf = PIL.PdfParser.PdfParser(path)
    try:
        pages = [pdf.read_indirect(ref) for ref in pdf.pages]
        info = {bytes(k.name).decode(): v for k, v in pdf.info.items()}
        images = []
        for p in pages:
            ref = p[b"Resources"][b"XObject"][b"image"]
            images.append(pdf.read_indirect(ref).dictionary)
        return pages, info, images
    finally:
        pdf.close()


def pdf_text(value) -> str:
    if isinstance(value, (bytes, bytearray)):
        return PIL.PdfParser.decode_text(bytes(value))
    return str(value)


def test_legacy_pdf_stream_and_atomic_file(tmp_path):
    tpl = Template(background=PIL.Image.new("RGBA", (192, 96), "white"),
                   font=get_default_font(28), line_spacing=42)
    text = "明月 A1。\f江水 B2！"
    stream = handwrite(text, tpl, 42, map, True)
    assert stream.tell() == 0 and stream.read(5) == b"%PDF-"
    assert stream.getvalue().count(b"/Type /Page ") == 2
    path = tmp_path / "中文 路径" / "手写.pdf"
    assert handwrite(text, tpl, seed=42, export_pdf=True, save_to_file=True,
                     file_path=path) is None
    pages, _, _ = pdf_pages(str(path))
    assert len(pages) == 2
    original = path.read_bytes()
    with pytest.raises(ValueError, match="no pages"):
        handwrite("", tpl, 42, map, True, True, path)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


def test_save_images_directory(tmp_path):
    out = tmp_path / "pages"
    paths = save_images([page(n=i) for i in range(3)], out)
    assert paths == [str(out / "page{:03d}.png".format(n)) for n in (1, 2, 3)]
    for path in paths:
        with PIL.Image.open(path) as im:
            assert im.format == "PNG" and im.size == (120, 90)
            assert im.info["dpi"] == pytest.approx((300, 300), abs=0.01)


def test_save_images_generator_and_options(tmp_path):
    images = (page(n=i) for i in range(2))
    paths = save_images(images, tmp_path, fmt="jpg", prefix="p-", start=7,
                        dpi=150)
    assert [os.path.basename(p) for p in paths] == ["p-007.jpg", "p-008.jpg"]
    with PIL.Image.open(paths[0]) as im:
        assert im.format == "JPEG"
        assert im.info["dpi"] == (150, 150)


def test_save_images_padding_follows_page_count(tmp_path):
    paths = save_images([page()] * 2, tmp_path, start=999)
    assert [os.path.basename(p) for p in paths] == ["page0999.png",
                                                    "page1000.png"]


def test_save_images_pattern(tmp_path):
    pattern = str(tmp_path / "out" / "p{n:02d}.jpg")
    paths = save_images([page(), page(mode="L"), transparent()], pattern)
    assert [os.path.basename(p) for p in paths] == ["p01.jpg", "p02.jpg",
                                                    "p03.jpg"]
    for path in paths:
        with PIL.Image.open(path) as im:
            assert im.format == "JPEG"
    zero_based = save_images([page()] * 2, str(tmp_path / "z_{i}"), fmt="webp")
    assert [os.path.basename(p) for p in zero_based] == ["z_0.webp",
                                                         "z_1.webp"]
    positional = save_images([page()], str(tmp_path / "pos-{:03d}.png"))
    assert os.path.basename(positional[0]) == "pos-001.png"
    with pytest.raises(ValueError):
        save_images([page()], str(tmp_path / "{n}-{name}.png"))


def test_save_images_single_file(tmp_path):
    out = str(tmp_path / "one.png")
    assert save_images(page(), out) == [out]
    assert os.path.isfile(out)
    many = save_images([page(), page()], str(tmp_path / "many.tif"))
    assert many == [str(tmp_path / "many-001.tif"),
                    str(tmp_path / "many-002.tif")]
    with PIL.Image.open(many[1]) as im:
        assert im.format == "TIFF"
    assert save_images([], str(tmp_path / "none.png")) == []
    assert not os.path.exists(str(tmp_path / "none.png"))


def test_save_images_flattens_alpha_for_jpeg(tmp_path):
    (path,) = save_images([transparent()], str(tmp_path / "a.jpg"))
    with PIL.Image.open(path) as im:
        assert im.mode == "RGB"
        assert min(im.getpixel((2, 2))) >= 250  # transparent -> white
        assert max(im.getpixel((32, 24))) <= 10  # opaque ink kept
    (png,) = save_images([transparent()], str(tmp_path / "a.png"))
    with PIL.Image.open(png) as im:
        assert im.mode == "RGBA"  # PNG keeps the alpha channel


def test_save_images_modes(tmp_path):
    rgba = transparent()
    images = [page(mode="1"), page(mode="P"), page(mode="CMYK"),
              page(mode="LA"), page(mode="I"), page(mode="F"),
              rgba.convert("PA"), rgba.convert("RGBa")]
    try:
        images.append(rgba.convert("La"))
    except ValueError:  # Pillow < 10 cannot make La
        pass
    for fmt in ("png", "jpg", "bmp", "webp", "tif", "gif", "pdf"):
        paths = save_images(images, tmp_path / fmt, fmt=fmt)
        assert len(paths) == len(images)
        for path in paths:
            if fmt == "pdf":
                assert len(pdf_pages(path)[0]) == 1
                continue
            with PIL.Image.open(path) as im:
                im.load()
    with PIL.Image.open(str(tmp_path / "png" / "page007.png")) as im:
        assert im.mode == "RGBA"  # PA keeps its transparency in PNG


def test_save_images_pdf_file(tmp_path):
    out = str(tmp_path / "doc.pdf")
    assert save_images([page(), page(), page()], out) == [out]
    pages, _, _ = pdf_pages(out)
    assert len(pages) == 3


def test_save_images_unknown_extension(tmp_path):
    for name in ("out.jpgx", "photo.nosuchformat"):
        with pytest.raises(ValueError, match="unknown image format"):
            save_images([page()], tmp_path / name)
    with pytest.raises(ValueError, match="unknown image format"):
        save_images([page()], tmp_path / "dir", fmt="foo")
    with pytest.raises(ValueError, match="unknown image format"):
        save_images([page()], str(tmp_path / "p{n}"), fmt="foo")
    assert os.listdir(str(tmp_path)) == []  # nothing created
    # a trailing separator or an existing directory means a directory
    dotted = str(tmp_path / "run.v2") + os.sep
    assert save_images([page()], dotted) == [
        os.path.join(dotted, "page001.png")]
    os.mkdir(str(tmp_path / "old.pages"))
    (path,) = save_images([page()], tmp_path / "old.pages", fmt="jpg")
    assert path == str(tmp_path / "old.pages" / "page001.jpg")


def test_quality_reaches_every_output(tmp_path):
    noise = PIL.Image.effect_noise((200, 200), 80).convert("RGB")

    def size(path):
        return os.path.getsize(str(path))
    for name in ("one.pdf", "p{n}.pdf", "p{n}.jpg", "p{n}.webp"):
        (high,) = save_images([noise], tmp_path / ("hi-" + name))
        (low,) = save_images([noise], tmp_path / ("lo-" + name), quality=20)
        assert size(low) < size(high) * 0.7, name
    high = save_pdf(noise, tmp_path / "hi.pdf")
    low = save_pdf(noise, tmp_path / "lo.pdf", quality=20)
    assert size(low) < size(high) * 0.7


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_files_follow_umask(tmp_path):
    old = os.umask(0o022)
    try:
        outputs = [save_pdf(page(), tmp_path / "a.pdf"),
                   save_images([page()] * 2, tmp_path / "b.pdf")[0],
                   save_images([page()], tmp_path / "c.png")[0]]
        assert [oct(os.stat(p).st_mode & 0o777) for p in outputs] == [
            "0o644"] * 3
        os.umask(0o077)
        path = save_pdf(page(), tmp_path / "a.pdf")
        assert os.stat(path).st_mode & 0o777 == 0o600
    finally:
        os.umask(old)


def test_save_pdf_a4(tmp_path):
    images = [page(A4_PX, n=i) for i in range(3)]
    path = save_pdf(images, str(tmp_path / "a4.pdf"))
    pages, info, _ = pdf_pages(path)
    assert len(pages) == 3
    for p in pages:
        box = p[b"MediaBox"]
        assert (box[2], box[3]) == pytest.approx(A4_PT, abs=0.5)
    assert pdf_text(info["Title"]) == "a4"
    assert pdf_text(info["Creator"]).startswith("Handright")


def test_save_pdf_generator_metadata_and_modes(tmp_path):
    def pages():
        yield page(mode="RGB")
        yield page(mode="L")
        yield transparent()
        yield page(mode="P")
        yield page(mode="1")
        yield page(mode="LA")
        yield page(mode="P").convert("PA")

    path = save_pdf(pages(), tmp_path / "sub" / "doc.pdf", dpi=72,
                    title="荷塘月色 (1) \\", author="朱自清")
    assert path == str(tmp_path / "sub" / "doc.pdf")
    pdf, info, images = pdf_pages(path)
    assert len(pdf) == 7
    assert pdf_text(info["Title"]) == "荷塘月色 (1) \\"
    assert pdf_text(info["Author"]) == "朱自清"
    box = pdf[0][b"MediaBox"]
    assert (box[2], box[3]) == pytest.approx((120, 90))  # 72 dpi: 1 px = 1 pt
    for image in images:
        assert image[b"Filter"] == PIL.PdfParser.PdfName(b"DCTDecode")
        assert b"SMaskInData" not in image  # alpha flattened, not kept
    assert images[2][b"ColorSpace"] == PIL.PdfParser.PdfName(b"DeviceRGB")
    assert images[1][b"ColorSpace"] == PIL.PdfParser.PdfName(b"DeviceGray")
    assert sorted(os.listdir(str(tmp_path / "sub"))) == ["doc.pdf"]


def test_save_pdf_is_single_pass(tmp_path):
    count = 120
    consumed = []

    def pages():
        for i in range(count):
            consumed.append(i)
            yield page((60, 80), n=i % 20)
    path = save_pdf(pages(), tmp_path / "long.pdf")
    assert consumed == list(range(count))
    with open(path, "rb") as f:
        data = f.read()
    # one object per page and one xref table, not a rewrite per page
    assert data.count(b"/Type /Page ") == count
    assert data.count(b"startxref") == 1
    pages_, _, _ = pdf_pages(path)
    assert len(pages_) == count


def test_save_pdf_cmyk(tmp_path):
    _, _, images = pdf_pages(save_pdf(page(mode="CMYK"), tmp_path / "c.pdf"))
    assert images[0][b"ColorSpace"] == PIL.PdfParser.PdfName(b"DeviceCMYK")
    assert list(images[0][b"Decode"]) == [1, 0] * 4  # Adobe inverted CMYK


def test_save_pdf_failure_keeps_old_file(tmp_path):
    path = save_pdf([page()] * 2, tmp_path / "keep.pdf")
    with open(path, "rb") as f:
        before = f.read()

    def pages():
        yield page()
        raise RuntimeError("renderer crashed")
    with pytest.raises(RuntimeError):
        save_pdf(pages(), path)
    with pytest.raises(ValueError):
        save_pdf([page()], path, dpi=-1)
    assert os.listdir(str(tmp_path)) == ["keep.pdf"]  # no temp files
    with open(path, "rb") as f:
        assert f.read() == before


def test_save_pdf_uses_page_dpi(tmp_path):
    image = page((600, 300))
    image.info["dpi"] = (150, 150)
    pages, _, _ = pdf_pages(save_pdf(image, str(tmp_path / "d.pdf"),
                                     dpi=None))
    box = pages[0][b"MediaBox"]
    assert (box[2], box[3]) == pytest.approx((288, 144))


def test_save_pdf_empty_and_overwrite(tmp_path):
    path = str(tmp_path / "e.pdf")
    with pytest.raises(ValueError):
        save_pdf([], path)
    assert os.listdir(str(tmp_path)) == []  # no temp file left behind
    save_pdf([page()] * 3, path)
    save_pdf([page()], path)
    pages, _, _ = pdf_pages(path)
    assert len(pages) == 1


def test_handwrite_round_trip(tmp_path):
    template = Template(background=PIL.Image.new("RGB", (300, 200), "white"),
                        font=get_default_font(40), left_margin=20,
                        top_margin=20, right_margin=20, bottom_margin=20)
    images = list(handwrite(get_short_text() * 6, template, seed=1))
    assert len(images) > 1
    paths = save_images(images, tmp_path / "png")
    assert len(paths) == len(images)
    pdf = save_pdf(handwrite(get_short_text() * 6, template, seed=1),
                   tmp_path / "out.pdf")
    pages, _, _ = pdf_pages(pdf)
    assert len(pages) == len(images)


def test_to_png_bytes():
    data = to_png_bytes(transparent())
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    with PIL.Image.open(io.BytesIO(data)) as im:
        assert im.size == (64, 48) and im.mode == "RGBA"
    with PIL.Image.open(io.BytesIO(to_png_bytes(page(mode="CMYK")))) as im:
        assert im.mode == "RGB"


def decode_data_url(url, mime):
    prefix = "data:{};base64,".format(mime)
    assert url.startswith(prefix)
    return PIL.Image.open(io.BytesIO(base64.b64decode(url[len(prefix):])))


def test_to_data_url():
    image = page((400, 200))
    with decode_data_url(to_data_url(image), "image/png") as im:
        assert im.size == (400, 200)
    with decode_data_url(to_data_url(image, max_side=100), "image/png") as im:
        assert im.size == (100, 50)
    assert image.size == (400, 200)  # the original is untouched
    with decode_data_url(to_data_url(image, max_side=1000),
                         "image/png") as im:
        assert im.size == (400, 200)  # never enlarged
    url = to_data_url(transparent(), fmt="jpeg")
    with decode_data_url(url, "image/jpeg") as im:
        assert im.format == "JPEG" and im.mode == "RGB"
        assert min(im.getpixel((2, 2))) >= 250
    with pytest.raises(ValueError):
        to_data_url(image, fmt="tiff")
    with pytest.raises(ValueError):
        to_data_url(image, max_side=0)
