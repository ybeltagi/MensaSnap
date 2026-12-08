from io import BytesIO
from hashlib import sha256

import pytest
from PIL import Image

from services import model_files
from services.ocr_service import (
    OCREngine,
    OCRResult,
    OCRService,
    OCRServiceError,
    TextLine,
    TextRegion,
    VietOCRHybridService,
    build_vietocr_config,
    crop_line_image,
    draw_detections,
    line_bounds,
    parse_tsv,
    split_line_segments,
)


def test_native_tsv_keeps_vietnamese_and_groups_name_with_price_by_real_line():
    tsv = (
        "4\t1\t1\t1\t1\t0\t16\t16\t200\t40\t-1\t\n"
        "5\t1\t1\t1\t1\t1\t36\t56\t80\t40\t94.2\tPhở\n"
        "5\t1\t1\t1\t1\t2\t120\t56\t40\t40\t79\tgà\n"
        "5\t1\t1\t1\t1\t3\t200\t56\t80\t40\t98\t30k\n"
        "5\t1\t1\t1\t2\t1\t36\t110\t120\t40\t96\tCơm\n"
    )
    lines = parse_tsv(tsv, (200, 100), scale=2, padding=16)
    assert [line.text for line in lines] == ["Phở gà 30k", "Cơm"]
    assert lines[0].score == 0.79
    assert lines[0].regions[0].polygon == ((10, 20), (50, 20), (50, 40), (10, 40))


def test_empty_tsv_and_header_only_are_empty():
    assert parse_tsv("", (100, 100)) == ()
    assert parse_tsv("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n", (100, 100)) == ()


def test_verified_model_is_used_without_network(tmp_path, monkeypatch):
    contents = b"verified test weights"
    monkeypatch.setattr(model_files, "MODELS", {"vie": ("vie.traineddata", sha256(contents).hexdigest())})
    (tmp_path / "vie.traineddata").write_bytes(contents)
    def forbidden(*args, **kwargs):
        pytest.fail("An offline run must not contact a server")
    monkeypatch.setattr(model_files, "urlopen", forbidden)
    assert model_files.ensure_models(model_dir=tmp_path, download=True)["vie"].read_bytes() == contents


def test_model_download_rejects_corruption_and_preserves_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(model_files, "MODELS", {"vie": ("vie.traineddata", sha256(b"expected").hexdigest())})
    destination = tmp_path / "vie.traineddata"
    destination.write_bytes(b"existing")
    monkeypatch.setattr(model_files, "urlopen", lambda *args, **kwargs: BytesIO(b"corrupt download"))
    with pytest.raises(model_files.ModelSetupError, match="download failed"):
        model_files.ensure_models(download=True, model_dir=tmp_path)
    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.glob("*.part")) == []


def test_missing_model_has_an_actionable_error(tmp_path):
    with pytest.raises(model_files.ModelSetupError, match="setup.ps1"):
        model_files.ensure_models(model_dir=tmp_path)


def test_real_ocr_vietnamese_accents_blank_photo_and_coordinate_alignment():
    # A real inference check; no fixtures substitute for image recognition.
    from pathlib import Path
    from utils.image_utils import load_image
    from services.model_files import MODEL_DIR
    if not (MODEL_DIR / "vie.traineddata").is_file():
        pytest.skip("Run python -m services.model_files --download for the real OCR check")
    pytest.importorskip("tesserocr")
    source = Path(__file__).resolve().parents[1] / "sample_images/menu-3rd.jpg"
    crop = load_image(source.read_bytes()).crop((115, 890, 575, 1070))
    service = OCRService()
    result = service.extract_text(crop)
    assert result.text == "Đen 15k\nSữa 20k\nBạc xỉu 20k"
    assert result.image_size == crop.size
    for line in result.lines:
        for word in line.regions:
            assert all(0 <= x <= crop.width and 0 <= y <= crop.height for x, y in word.polygon)
    marked = draw_detections(crop, result)
    assert marked.size == crop.size
    assert marked.tobytes() != crop.tobytes()
    assert service.extract_text(Image.new("RGB", (400, 200), "white")).text == ""
    assert service.extract_text(crop).text == result.text


def test_vietocr_verified_model_is_used_without_network(tmp_path, monkeypatch):
    contents = b"verified vietocr weights"
    monkeypatch.setattr(
        model_files,
        "VIETOCR_MODELS",
        {"vgg_seq2seq": ("vgg_seq2seq.pth", sha256(contents).hexdigest(), "https://example.invalid/vgg.pth")},
    )
    (tmp_path / "vgg_seq2seq.pth").write_bytes(contents)

    def forbidden(*args, **kwargs):
        pytest.fail("An offline run must not contact a server")

    monkeypatch.setattr(model_files, "urlopen", forbidden)
    assert model_files.ensure_vietocr_models(model_dir=tmp_path, download=True)["vgg_seq2seq"].read_bytes() == contents


def test_vietocr_model_download_rejects_corruption_and_preserves_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        model_files,
        "VIETOCR_MODELS",
        {"vgg_seq2seq": ("vgg_seq2seq.pth", sha256(b"expected").hexdigest(), "https://example.invalid/vgg.pth")},
    )
    destination = tmp_path / "vgg_seq2seq.pth"
    destination.write_bytes(b"existing")
    monkeypatch.setattr(model_files, "urlopen", lambda *args, **kwargs: BytesIO(b"corrupt"))
    with pytest.raises(model_files.ModelSetupError, match="download failed"):
        model_files.ensure_vietocr_models(download=True, model_dir=tmp_path)
    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.glob("*.part")) == []


def test_vietocr_config_enforces_offline_cpu_settings(tmp_path):
    weights = tmp_path / "vgg_seq2seq.pth"
    config = build_vietocr_config(weights)
    assert config["cnn"]["pretrained"] is False
    assert config["device"] == "cpu"
    assert config["weights"] == str(weights)
    assert config["predictor"]["beamsearch"] is False


def test_crop_line_image_padding_and_boundary_clamping():
    image = Image.new("RGB", (100, 50), "white")
    line = TextLine(
        "Phở gà",
        0.9,
        (
            TextRegion("Phở", 0.9, ((1.2, 0.5), (30.4, 0.5), (30.4, 18.2), (1.2, 18.2))),
            TextRegion("gà", 0.95, ((35.0, 2.0), (99.6, 2.0), (99.6, 49.4), (35.0, 49.4))),
        ),
    )
    bounds = line_bounds(line)
    assert bounds == (1.2, 0.5, 99.6, 49.4)

    cropped, polygon = crop_line_image(image, bounds, pad_x=6, pad_y=5)
    # Clamped safely to image dimensions (0, 0, 100, 50)
    assert cropped.size == (100, 50)
    assert polygon == ((1.2, 0.5), (99.6, 0.5), (99.6, 49.4), (1.2, 49.4))

    # Interior box gets exact padding
    interior_crop, interior_poly = crop_line_image(image, (20.0, 10.0, 60.0, 30.0), pad_x=4, pad_y=3)
    assert interior_crop.size == (48, 26)
    assert interior_poly == ((20.0, 10.0), (60.0, 10.0), (60.0, 30.0), (20.0, 30.0))

    # Degenerate or out-of-bounds boxes return None
    assert crop_line_image(image, (50.0, 10.0, 50.0, 30.0)) is None
    assert crop_line_image(image, (120.0, 10.0, 150.0, 30.0)) is None


def test_split_line_segments_splits_wide_gap_and_keeps_contiguous_line_unsplit():
    # Line height = 20 px; gap threshold = 2.0 * 20 = 40 px.
    # Dish name ("Bạc" [10..50], "xỉu" [60..100]) has 10 px gap; price ("20k" [260..300]) has 160 px gap.
    r_price = TextRegion("20k", 0.95, ((260, 10), (300, 10), (300, 30), (260, 30)))
    r_bac = TextRegion("Bạc", 0.92, ((10, 10), (50, 10), (50, 30), (10, 30)))
    r_xiu = TextRegion("xỉu", 0.88, ((60, 10), (100, 10), (100, 30), (60, 30)))
    # Pass out-of-order regions to verify left-to-right sorting.
    wide_line = TextLine("Bạc xỉu 20k", 0.88, (r_price, r_xiu, r_bac))

    segments = split_line_segments(wide_line, gap_ratio=2.0)
    assert len(segments) == 2
    assert [r.text for r in segments[0]] == ["Bạc", "xỉu"]
    assert [r.text for r in segments[1]] == ["20k"]

    # Contiguous line with normal ~10 px spacing stays a single segment.
    contiguous_line = TextLine(
        "Bún thịt nướng - 30k",
        0.95,
        (
            TextRegion("Bún", 0.95, ((10, 10), (45, 10), (45, 30), (10, 30))),
            TextRegion("thịt", 0.96, ((55, 10), (90, 10), (90, 30), (55, 30))),
            TextRegion("nướng", 0.97, ((100, 10), (150, 10), (150, 30), (100, 30))),
            TextRegion("-", 0.98, ((158, 10), (166, 10), (166, 30), (158, 30))),
            TextRegion("30k", 0.99, ((174, 10), (205, 10), (205, 30), (174, 30))),
        ),
    )
    contiguous_segments = split_line_segments(contiguous_line, gap_ratio=2.0)
    assert len(contiguous_segments) == 1
    assert len(contiguous_segments[0]) == 5


def test_vietocr_hybrid_service_splits_wide_gap_and_reassembles_line():
    class FakeWideGapDetector:
        def extract_text(self, image: Image.Image) -> OCRResult:
            line = TextLine(
                "Bac xiu 20k",
                0.8,
                (
                    TextRegion("Bac", 0.8, ((10, 10), (50, 10), (50, 30), (10, 30))),
                    TextRegion("xiu", 0.9, ((60, 10), (100, 10), (100, 30), (60, 30))),
                    TextRegion("20k", 0.95, ((260, 10), (300, 10), (300, 30), (260, 30))),
                ),
            )
            return OCRResult((line,), 0.04, image.size)

    class FakePredictor:
        def __init__(self) -> None:
            self.crops: list[tuple[int, int]] = []
            self._responses = iter([("Bạc xỉu", 0.91), ("20k", 0.83)])

        def predict(self, img: Image.Image, return_prob: bool = False):
            assert return_prob is True
            self.crops.append(img.size)
            return next(self._responses)

    predictor = FakePredictor()
    service = VietOCRHybridService(detector=FakeWideGapDetector(), predictor=predictor, pad_x=4, pad_y=3)
    result = service.extract_text(Image.new("RGB", (340, 60), "white"))

    assert len(result.lines) == 1
    line = result.lines[0]
    assert line.text == "Bạc xỉu 20k"
    assert line.score == pytest.approx(0.83)
    assert len(line.regions) == 2
    assert line.regions[0].text == "Bạc xỉu"
    assert line.regions[0].score == pytest.approx(0.91)
    assert line.regions[0].polygon == ((10.0, 10.0), (100.0, 10.0), (100.0, 30.0), (10.0, 30.0))
    assert line.regions[1].text == "20k"
    assert line.regions[1].score == pytest.approx(0.83)
    assert line.regions[1].polygon == ((260.0, 10.0), (300.0, 10.0), (300.0, 30.0), (260.0, 30.0))
    # Two independent padded sub-crops: [10..100] -> width 98, [260..300] -> width 48.
    assert predictor.crops == [(98, 26), (48, 26)]


def test_vietocr_hybrid_service_result_structure_and_overlay_with_mocks():
    class FakeDetector:
        def extract_text(self, image: Image.Image) -> OCRResult:
            line1 = TextLine(
                "Pho ga",
                0.7,
                (
                    TextRegion("Pho", 0.7, ((10, 10), (50, 10), (50, 30), (10, 30))),
                    TextRegion("ga", 0.9, ((55, 10), (90, 10), (90, 30), (55, 30))),
                ),
            )
            line2 = TextLine(
                "Bun bo",
                0.95,
                (TextRegion("Bun", 0.95, ((10, 40), (80, 40), (80, 60), (10, 60))),),
            )
            return OCRResult((line1, line2), 0.05, image.size)

    class FakePredictor:
        def __init__(self) -> None:
            self.crops: list[tuple[int, int]] = []
            self._responses = iter([("Phở gà 30k", 0.92), ("Bún bò 35k", 0.74)])

        def predict(self, img: Image.Image, return_prob: bool = False):
            assert return_prob is True
            self.crops.append(img.size)
            return next(self._responses)

    predictor = FakePredictor()
    service = VietOCRHybridService(detector=FakeDetector(), predictor=predictor, pad_x=4, pad_y=3)
    assert isinstance(service, OCREngine)

    source = Image.new("RGB", (120, 80), "white")
    result = service.extract_text(source)
    assert result.text == "Phở gà 30k\nBún bò 35k"
    assert result.image_size == (120, 80)
    assert result.review_count == 1
    assert len(result.lines) == 2
    assert len(result.lines[0].regions) == 1
    assert result.lines[0].regions[0].polygon == ((10.0, 10.0), (90.0, 10.0), (90.0, 30.0), (10.0, 30.0))
    assert result.lines[0].score == pytest.approx(0.92)
    assert result.lines[1].score == pytest.approx(0.74)
    assert predictor.crops == [(88, 26), (78, 26)]

    marked = draw_detections(source, result)
    assert marked.size == source.size
    assert marked.tobytes() != source.tobytes()


def test_vietocr_hybrid_service_timeout_raises_actionable_error():
    class FakeDetector:
        def extract_text(self, image: Image.Image) -> OCRResult:
            region = TextRegion("Test", 0.9, ((10, 10), (50, 10), (50, 30), (10, 30)))
            return OCRResult((TextLine("Test", 0.9, (region,)),), 0.01, image.size)

    class FakePredictor:
        def predict(self, img: Image.Image, return_prob: bool = False):
            return "Test", 0.9

    service = VietOCRHybridService(detector=FakeDetector(), predictor=FakePredictor(), timeout_seconds=-1.0)
    with pytest.raises(OCRServiceError, match="too long"):
        service.extract_text(Image.new("RGB", (100, 50), "white"))


def test_real_vietocr_hybrid_runs_offline_and_returns_valid_structure(monkeypatch):
    from pathlib import Path
    import urllib.request
    import requests
    from utils.image_utils import load_image
    from services.model_files import MODEL_DIR, VIETOCR_MODEL_DIR

    if not (MODEL_DIR / "vie.traineddata").is_file() or not (VIETOCR_MODEL_DIR / "vgg_seq2seq.pth").is_file():
        pytest.skip("Run python -m services.model_files --download for the real VietOCR check")
    pytest.importorskip("tesserocr")
    pytest.importorskip("vietocr")

    def forbidden(*args, **kwargs):
        pytest.fail("Offline VietOCR inference must never make external network calls")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(requests, "get", forbidden)
    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)

    source = Path(__file__).resolve().parents[1] / "sample_images/menu-3rd.jpg"
    crop = load_image(source.read_bytes()).crop((115, 890, 575, 1070))
    service = VietOCRHybridService()
    result = service.extract_text(crop)
    assert len(result.lines) == 3
    assert result.image_size == crop.size
    for line in result.lines:
        assert len(line.regions) == 2
        assert line.score == pytest.approx(min(region.score for region in line.regions))
        for region in line.regions:
            assert 0.0 <= region.score <= 1.0
            assert all(0 <= x <= crop.width and 0 <= y <= crop.height for x, y in region.polygon)
    marked = draw_detections(crop, result)
    assert marked.size == crop.size
    assert marked.tobytes() != crop.tobytes()
