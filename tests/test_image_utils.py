from io import BytesIO

import pytest
from PIL import Image

from utils.image_utils import ImageValidationError, load_image, prepare_for_ocr, crop_image


def test_load_image_accepts_png_and_converts_to_rgb():
    buffer = BytesIO()
    Image.new("RGBA", (20, 10), (255, 0, 0, 128)).save(buffer, format="PNG")

    image = load_image(buffer.getvalue())

    assert image.mode == "RGB"
    assert image.size == (20, 10)


def test_load_image_rejects_non_image_bytes():
    with pytest.raises(ImageValidationError, match="supported or readable"):
        load_image(b"not an image")


def test_prepare_for_ocr_limits_only_large_images():
    image = Image.new("RGB", (3000, 1500), "white")
    prepared = prepare_for_ocr(image, max_edge=1000)

    assert prepared.size == (1000, 500)


def test_transparency_is_composited_on_white():
    buffer = BytesIO()
    Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(buffer, format="PNG")
    assert load_image(buffer.getvalue()).getpixel((0, 0)) == (255, 255, 255)


def test_crop_percentages_and_invalid_selection():
    image = Image.new("RGB", (1000, 500), "white")
    assert crop_image(image, (50, 100), (20, 80)).size == (500, 300)
    with pytest.raises(ImageValidationError):
        crop_image(image, (50, 50), (0, 100))
    with pytest.raises(ImageValidationError):
        crop_image(image, (0, 1), (0, 100))


def test_exif_orientation_is_applied_before_cropping():
    image = Image.new("RGB", (80, 40), "white")
    exif = Image.Exif()
    exif[274] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    assert load_image(buffer.getvalue()).size == (40, 80)
