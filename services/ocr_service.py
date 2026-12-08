"""Local text localization and Vietnamese recognition with Tesseract or VietOCR (Hybrid)."""
from collections.abc import Sequence
import csv
from dataclasses import dataclass
from io import StringIO
import math
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol, runtime_checkable

from PIL import Image, ImageDraw, ImageFont

from services.model_files import ModelSetupError, ensure_models, ensure_vietocr_models
from utils.image_utils import prepare_for_ocr, prepare_tesseract

REVIEW_SCORE = 0.85  # A review hint, not a calibrated probability of correctness.

ENGINE_TESSERACT = "tesseract"
ENGINE_VIETOCR = "vietocr"
ENGINE_LABELS = {
    ENGINE_TESSERACT: "Tesseract (LSTM)",
    ENGINE_VIETOCR: "VietOCR (Hybrid)",
}

# Offline vgg_seq2seq config matching pbcquoc/vietocr base.yml + vgg-seq2seq.yml.
# Embedded locally so VietOCR never contacts vocr.vn at runtime.
_VIETOCR_VOCAB = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐ"
    "eEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnN"
    "oOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStT"
    "uUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ"
    "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)


class OCRServiceError(RuntimeError):
    """An actionable OCR failure suitable for display in the UI."""


@dataclass(frozen=True)
class TextRegion:
    text: str
    score: float
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class TextLine:
    text: str
    score: float
    regions: tuple[TextRegion, ...]


@dataclass(frozen=True)
class OCRResult:
    lines: tuple[TextLine, ...]
    seconds: float
    image_size: tuple[int, int]

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def review_count(self) -> int:
        return sum(line.score < REVIEW_SCORE for line in self.lines)


@runtime_checkable
class OCREngine(Protocol):
    def extract_text(self, image: Image.Image) -> OCRResult:
        ...


def parse_tsv(tsv: str, size: tuple[int, int], scale: float = 1, padding: int = 0) -> tuple[TextLine, ...]:
    """Keep Tesseract's line grouping and map word boxes to the displayed crop.

    Preserve the recognized spelling and prices. No inferred dish/price pairing.
    """
    rows: dict[tuple[str, ...], list[TextRegion]] = {}
    fields = ("level", "page_num", "block_num", "par_num", "line_num", "word_num", "left", "top", "width", "height", "conf", "text")
    # The native API returns TSV rows without the CLI's header.
    for item in csv.DictReader(StringIO(tsv), fieldnames=fields, delimiter="\t", quoting=csv.QUOTE_NONE):
        text = item.get("text", "").strip()
        if item["level"] != "5" or not text:
            continue
        left = (int(item["left"]) - padding) / scale
        top = (int(item["top"]) - padding) / scale
        right = left + int(item["width"]) / scale
        bottom = top + int(item["height"]) / scale
        left, right = max(0, left), min(size[0], right)
        top, bottom = max(0, top), min(size[1], bottom)
        if left >= right or top >= bottom:
            continue
        score = max(0, min(1, float(item["conf"]) / 100))
        region = TextRegion(text, score, ((left, top), (right, top), (right, bottom), (left, bottom)))
        key = tuple(item[field] for field in ("page_num", "block_num", "par_num", "line_num"))
        rows.setdefault(key, []).append(region)
    return tuple(TextLine(" ".join(word.text for word in words), min(word.score for word in words), tuple(words)) for words in rows.values())


def regions_bounds(regions: Sequence[TextRegion]) -> tuple[float, float, float, float]:
    """Return (left, top, right, bottom) enclosing all polygon coordinates in ``regions``."""
    xs = [point[0] for region in regions for point in region.polygon]
    ys = [point[1] for region in regions for point in region.polygon]
    if not xs or not ys:
        raise ValueError("Regions have no coordinates")
    return min(xs), min(ys), max(xs), max(ys)


def line_bounds(line: TextLine) -> tuple[float, float, float, float]:
    """Return (left, top, right, bottom) enclosing all word regions in a line."""
    if not line.regions:
        raise ValueError("TextLine has no region coordinates")
    return regions_bounds(line.regions)


def split_line_segments(
    line: TextLine,
    *,
    gap_ratio: float = 2.0,
) -> tuple[tuple[TextRegion, ...], ...]:
    """Split a line's regions into contiguous horizontal sub-segments.

    Menus often place dish names on the left and prices on the right of the same
    line. Splitting whenever the horizontal gap between consecutive word boxes
    exceeds ``gap_ratio * line_height`` prevents sequence-to-sequence decoders
    from hallucinating text across wide empty gaps while leaving normal prose
    unsplit.
    """
    if not line.regions:
        return ()
    ordered = sorted(line.regions, key=lambda region: min(point[0] for point in region.polygon))
    if len(ordered) == 1:
        return (tuple(ordered),)

    _, top, _, bottom = regions_bounds(ordered)
    line_height = bottom - top
    if line_height <= 0:
        return (tuple(ordered),)

    threshold = gap_ratio * line_height
    segments: list[list[TextRegion]] = [[ordered[0]]]
    prev_right = max(point[0] for point in ordered[0].polygon)
    for region in ordered[1:]:
        curr_left = min(point[0] for point in region.polygon)
        curr_right = max(point[0] for point in region.polygon)
        if curr_left - prev_right > threshold:
            segments.append([region])
        else:
            segments[-1].append(region)
        prev_right = max(prev_right, curr_right)
    return tuple(tuple(segment) for segment in segments)


def crop_line_image(
    image: Image.Image,
    bounds: tuple[float, float, float, float],
    *,
    pad_x: int = 4,
    pad_y: int = 3,
) -> tuple[Image.Image, tuple[tuple[float, float], ...]] | None:
    """Crop a detected line with safe padding clamped to image bounds.

    Returns ``(crop_image, line_polygon)`` or ``None`` if the box is degenerate.
    """
    width, height = image.size
    left, top, right, bottom = bounds
    x0 = max(0.0, min(float(width), left))
    y0 = max(0.0, min(float(height), top))
    x1 = max(0.0, min(float(width), right))
    y1 = max(0.0, min(float(height), bottom))
    if x0 >= x1 or y0 >= y1:
        return None

    crop_left = max(0, int(math.floor(x0)) - pad_x)
    crop_top = max(0, int(math.floor(y0)) - pad_y)
    crop_right = min(width, int(math.ceil(x1)) + pad_x)
    crop_bottom = min(height, int(math.ceil(y1)) + pad_y)
    if crop_left >= crop_right or crop_top >= crop_bottom:
        return None

    polygon = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return image.crop((crop_left, crop_top, crop_right, crop_bottom)), polygon


def build_vietocr_config(weights_path: Path) -> dict:
    """Build an offline-safe VietOCR vgg_seq2seq CPU configuration."""
    return {
        "vocab": _VIETOCR_VOCAB,
        "device": "cpu",
        "seq_modeling": "seq2seq",
        "backbone": "vgg19_bn",
        "cnn": {
            "pretrained": False,
            "ss": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "ks": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "hidden": 256,
        },
        "transformer": {
            "encoder_hidden": 256,
            "decoder_hidden": 256,
            "img_channel": 256,
            "decoder_embedded": 256,
            "dropout": 0.1,
        },
        "dataset": {
            "image_height": 32,
            "image_min_width": 32,
            "image_max_width": 512,
        },
        "predictor": {
            "beamsearch": False,
        },
        "quiet": True,
        "weights": str(weights_path),
    }


class TesseractOCRService:
    def __init__(self) -> None:
        try:
            paths = ensure_models()
            import tesserocr

            self._api = tesserocr.PyTessBaseAPI(
                path=str(paths["vie"].parent),
                lang="vie",
                oem=tesserocr.OEM.LSTM_ONLY,
                psm=tesserocr.PSM.SINGLE_BLOCK,
            )
            # Keep results independent of images previously seen in the shared engine.
            self._api.SetVariable("classify_enable_learning", "0")
        except ModelSetupError as exc:
            raise OCRServiceError(str(exc)) from exc
        except ValueError as exc:
            raise OCRServiceError("Please start the app with Start-MensaSnap.bat or python run_app.py so the Windows OCR library can initialize correctly.") from exc
        except (ImportError, OSError, RuntimeError) as exc:
            raise OCRServiceError("OCR could not start. Run setup.ps1 to install the required packages and model.") from exc
        self._lock = Lock()

    def extract_text(self, image: Image.Image) -> OCRResult:
        image = prepare_for_ocr(image)
        started = perf_counter()
        prepared, scale, padding = prepare_tesseract(image)
        try:
            with self._lock:
                try:
                    self._api.SetImage(prepared)
                    self._api.SetSourceResolution(300)
                    if not self._api.Recognize(timeout=15000):
                        raise OCRServiceError("Reading took too long. Select a smaller section and try again.")
                    tsv = self._api.GetTSVText(0)
                finally:
                    self._api.Clear()
            lines = parse_tsv(tsv, image.size, scale, padding)
            return OCRResult(lines, perf_counter() - started, image.size)
        except OCRServiceError:
            raise
        except Exception as exc:
            raise OCRServiceError("The photo could not be read. Try a smaller, upright section with clear text.") from exc


class VietOCRHybridService:
    """Hybrid OCR: Tesseract line detection + local VietOCR (vgg_seq2seq CPU) recognition."""

    def __init__(
        self,
        *,
        detector: OCREngine | None = None,
        predictor=None,
        timeout_seconds: float = 45.0,
        pad_x: int = 4,
        pad_y: int = 3,
        gap_ratio: float = 2.0,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._pad_x = pad_x
        self._pad_y = pad_y
        self._gap_ratio = gap_ratio
        self._lock = Lock()
        self._detector = detector if detector is not None else TesseractOCRService()
        if predictor is not None:
            self._predictor = predictor
            return
        try:
            weights_path = ensure_vietocr_models()["vgg_seq2seq"]
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor

            config = Cfg(build_vietocr_config(weights_path))
            self._predictor = Predictor(config)
        except ModelSetupError as exc:
            raise OCRServiceError(str(exc)) from exc
        except (ImportError, OSError, RuntimeError) as exc:
            raise OCRServiceError("VietOCR could not start. Run setup.ps1 to install the required packages and models.") from exc

    def extract_text(self, image: Image.Image) -> OCRResult:
        image = prepare_for_ocr(image)
        started = perf_counter()
        try:
            detected = self._detector.extract_text(image)
            recognized_lines: list[TextLine] = []
            with self._lock:
                for line in detected.lines:
                    if not line.regions:
                        continue
                    line_regions: list[TextRegion] = []
                    for segment in split_line_segments(line, gap_ratio=self._gap_ratio):
                        if perf_counter() - started > self._timeout_seconds:
                            raise OCRServiceError("Reading took too long. Select a smaller section and try again.")
                        cropped = crop_line_image(
                            image,
                            regions_bounds(segment),
                            pad_x=self._pad_x,
                            pad_y=self._pad_y,
                        )
                        if cropped is None:
                            continue
                        segment_image, polygon = cropped
                        text, prob = self._predictor.predict(segment_image, return_prob=True)
                        cleaned = (text or "").strip()
                        if not cleaned:
                            continue
                        score = 0.0 if prob is None or math.isnan(float(prob)) else max(0.0, min(1.0, float(prob)))
                        line_regions.append(TextRegion(cleaned, score, polygon))
                    if line_regions:
                        recognized_lines.append(
                            TextLine(
                                " ".join(region.text for region in line_regions),
                                min(region.score for region in line_regions),
                                tuple(line_regions),
                            )
                        )
            return OCRResult(tuple(recognized_lines), perf_counter() - started, image.size)
        except OCRServiceError:
            raise
        except Exception as exc:
            raise OCRServiceError("The photo could not be read with VietOCR. Try a smaller, upright section with clear text.") from exc


# Backwards-compatible alias for callers expecting OCRService.
OCRService = TesseractOCRService


def create_ocr_service(engine: str = ENGINE_TESSERACT) -> OCREngine:
    if engine == ENGINE_TESSERACT:
        return TesseractOCRService()
    if engine == ENGINE_VIETOCR:
        return VietOCRHybridService()
    raise ValueError(f"Unknown OCR engine: {engine!r}")


def draw_detections(image: Image.Image, result: OCRResult) -> Image.Image:
    """Show actual word or line detections and matching row numbers on the selected image."""
    annotated = image.resize(result.image_size).convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width = max(2, annotated.width // 400)
    font = ImageFont.load_default(size=max(13, annotated.width // 50))
    for number, line in enumerate(result.lines, 1):
        for region in line.regions:
            color = "#b45309" if region.score < REVIEW_SCORE else "#087f8c"
            draw.line([*region.polygon, region.polygon[0]], fill=color, width=width)
        left, top = line.regions[0].polygon[0]
        label = str(number)
        x, y = max(0, int(left) - 20), max(0, int(top) - 16)
        bounds = draw.textbbox((x, y), label, font=font)
        draw.rectangle(bounds, fill="#ffffff")
        draw.text((x, y), label, font=font, fill="#12404a")
    return annotated
