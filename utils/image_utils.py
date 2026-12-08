"""Safe, deliberately light image preparation for OCR."""

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_PIXELS = 25_000_000
MAX_OCR_EDGE = 2_400
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class ImageValidationError(ValueError):
    """Raised when an uploaded image cannot safely be processed."""


def load_image(image_bytes: bytes) -> Image.Image:
    """Decode an uploaded image and return an orientation-correct RGB image."""
    if not image_bytes:
        raise ImageValidationError("The uploaded image is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ImageValidationError("Please choose a photo smaller than 15 MB.")

    try:
        image = Image.open(BytesIO(image_bytes))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ImageValidationError("Please use a photo under 25 megapixels.")
        image.verify()
        image = Image.open(BytesIO(image_bytes))
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Please use a photo under 25 megapixels.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "This file is not a supported or readable image. Use JPEG, PNG, or WebP."
        ) from exc

    if image.format not in SUPPORTED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format: {image.format or 'unknown'}. Use JPEG, PNG, or WebP."
        )
    try:
        oriented = ImageOps.exif_transpose(image)
        # Transparent uploads must have a white background, not black letters on black.
        if oriented.mode in ("RGBA", "LA") or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            oriented = Image.alpha_composite(background, rgba)
        return oriented.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ImageValidationError("The image is incomplete or damaged. Please choose another photo.") from exc


def prepare_for_ocr(image: Image.Image, max_edge: int = MAX_OCR_EDGE) -> Image.Image:
    """Resize only very large images; avoid destructive thresholding or sharpening."""
    prepared = image.copy()
    if max(prepared.size) > max_edge:
        prepared.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return prepared


def prepare_tesseract(image: Image.Image) -> tuple[Image.Image, float, int]:
    """Enlarge small printed text and add a margin; return the coordinate transform."""
    scale = 2 if max(image.size) <= 1200 else 1
    prepared = image.resize((image.width * scale, image.height * scale), Image.Resampling.LANCZOS) if scale != 1 else image.copy()
    padding = 16
    return ImageOps.expand(prepared, border=padding, fill="white"), scale, padding


def crop_image(image: Image.Image, horizontal: tuple[int, int], vertical: tuple[int, int]) -> Image.Image:
    """Crop percentages after rotation; reject empty and unreadably small regions."""
    if not (0 <= horizontal[0] < horizontal[1] <= 100 and 0 <= vertical[0] < vertical[1] <= 100):
        raise ImageValidationError("Move the crop handles apart to select an area.")
    left, right = (round(image.width * value / 100) for value in horizontal)
    top, bottom = (round(image.height * value / 100) for value in vertical)
    if right - left < 40 or bottom - top < 25:
        raise ImageValidationError("Select a larger area containing at least one complete text line.")
    return image.crop((left, top, right, bottom))


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
