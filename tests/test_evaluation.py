import csv
import json
from pathlib import Path

import pytest
from PIL import Image

import evaluate
from evaluate import text_metrics
from services.ocr_service import ENGINE_TESSERACT, ENGINE_VIETOCR, OCRResult, TextLine, TextRegion


def test_metrics_keep_accents_and_prices_and_normalize_unicode():
    assert text_metrics("Phở gà 30k", "Pho ga 30k")["character_errors"] == 2
    assert text_metrics("Phở gà 30k", "Phở gà 35k")["word_errors"] == 1
    assert text_metrics("Sữa 20k", "Su\u031b\u0303a   20k")["cer"] == 0
    assert text_metrics("Phở gà", "")["cer"] == 1
    with pytest.raises(ValueError):
        text_metrics("", "extra")


def test_comparative_evaluation_all_engines_outputs_side_by_side_artifacts(tmp_path):
    sample_image = Path(__file__).resolve().parents[1] / "sample_images/menu-3rd.jpg"
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps([
            {
                "id": "coffee_test",
                "image": str(sample_image),
                "crop": [115, 890, 575, 1070],
                "reference": "Đen 15k\nSữa 20k",
            }
        ]),
        encoding="utf-8",
    )

    class StubEngine:
        def __init__(self, lines_text: list[str], seconds: float) -> None:
            self._lines_text = lines_text
            self._seconds = seconds

        def extract_text(self, image: Image.Image) -> OCRResult:
            lines = tuple(
                TextLine(text, 0.9, (TextRegion(text, 0.9, ((10, 10 + i * 20), (100, 10 + i * 20), (100, 25 + i * 20), (10, 25 + i * 20))),))
                for i, text in enumerate(self._lines_text)
            )
            return OCRResult(lines, self._seconds, image.size)

    def factory(engine: str):
        if engine == ENGINE_TESSERACT:
            return StubEngine(["Đen 15k", "Sữa 20k"], 0.12)
        if engine == ENGINE_VIETOCR:
            return StubEngine(["Đen 15k", "Sua 20k"], 0.45)
        raise AssertionError(f"Unexpected engine: {engine}")

    out_dir = tmp_path / "out"
    report = evaluate.run(cases_path, out_dir, engine="all", service_factory=factory)

    assert report["engines_evaluated"] == [ENGINE_TESSERACT, ENGINE_VIETOCR]
    assert report["engines"][ENGINE_TESSERACT]["weighted_cer"] == 0.0
    assert report["engines"][ENGINE_VIETOCR]["weighted_cer"] > 0.0
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "coffee_test_tesseract.png").is_file()
    assert (out_dir / "coffee_test_vietocr.png").is_file()

    with (out_dir / "summary.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["id"] == "coffee_test"
    assert float(rows[0]["tesseract_cer"]) == 0.0
    assert float(rows[0]["vietocr_cer"]) > 0.0
    assert float(rows[0]["tesseract_seconds"]) == pytest.approx(0.12)
    assert float(rows[0]["vietocr_seconds"]) == pytest.approx(0.45)
