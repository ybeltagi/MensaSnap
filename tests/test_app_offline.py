"""Exercise actual Streamlit state transitions, edit persistence and failures."""
from urllib.parse import parse_qs, urlparse

import pytest
from streamlit.testing.v1 import AppTest

import app
from services.ocr_service import (
    ENGINE_TESSERACT,
    ENGINE_VIETOCR,
    OCRResult,
    OCRServiceError,
    TextLine,
    TextRegion,
)


class FakeOCR:
    def __init__(self, text: str = "Phở gà 30k", score: float = 0.8) -> None:
        self.text = text
        self.score = score
        self.calls = 0
        self.fail = False
        self.blank = False

    def extract_text(self, image):
        self.calls += 1
        if self.fail:
            raise OCRServiceError("Test OCR unavailable")
        region = TextRegion(self.text, self.score, ((10, 10), (180, 10), (180, 40), (10, 40)))
        lines = () if self.blank else (TextLine(region.text, region.score, (region,)),)
        return OCRResult(lines, 0.1, image.size)


@pytest.fixture
def ui(monkeypatch):
    service = FakeOCR()
    monkeypatch.setattr(app, "get_ocr_service", lambda engine_name=ENGINE_TESSERACT: service)
    at = AppTest.from_string("import app\napp.main()").run()
    at.radio[0].set_value("Try example").run()
    assert not at.exception
    return at, service


def button(at, label):
    return next(item for item in at.button if item.label == label)


def test_read_edit_translate_without_repeating_ocr(ui):
    at, service = ui
    button(at, "Read menu text").click().run()
    assert not at.exception
    assert at.text_area[0].value == "Phở gà 30k"
    at.text_area[0].set_value("Phở gà 35k").run()
    next(item for item in at.radio if item.label == "Translate into").set_value("German").run()
    assert not at.exception
    assert at.session_state["edited_text"] == "Phở gà 35k"
    assert at.session_state["ocr_result"].text == "Phở gà 30k"
    assert service.calls == 1
    button(at, "Restore original OCR text").click().run()
    assert not at.exception
    assert at.text_area[0].value == "Phở gà 30k"
    assert service.calls == 1


def test_changed_crop_clears_previous_result(ui):
    at, _ = ui
    button(at, "Read menu text").click().run()
    at.slider[1].set_value((0, 90)).run()
    assert not at.exception
    assert "ocr_result" not in at.session_state
    assert len(at.text_area) == 0


def test_changed_source_clears_previous_result(ui):
    at, _ = ui
    button(at, "Read menu text").click().run()
    at.radio[0].set_value("Upload photo").run()
    assert not at.exception
    assert "ocr_result" not in at.session_state


def test_failure_does_not_leave_old_text_visible(ui):
    at, service = ui
    button(at, "Read menu text").click().run()
    service.fail = True
    button(at, "Read menu text").click().run()
    assert not at.exception
    assert "ocr_result" not in at.session_state
    assert at.error[0].value == "Test OCR unavailable"


def test_blank_image_has_recovery_advice(ui):
    at, service = ui
    service.blank = True
    button(at, "Read menu text").click().run()
    assert not at.exception
    assert "No readable text" in at.warning[0].value
    assert not at.text_area


def test_zero_width_crop_has_validation_not_a_traceback(ui):
    at, service = ui
    at.slider[0].set_value((50, 50)).run()
    assert not at.exception
    assert "crop handles" in at.warning[0].value
    assert service.calls == 0


def test_translation_link_preserves_unicode_and_cannot_inject_query_parameters():
    text = "Phở gà & tl=fr\nBánh mì + 20k #"
    query = parse_qs(urlparse(app.translation_url(text, "de")).query)
    assert query == {"sl": ["vi"], "tl": ["de"], "text": [text], "op": ["translate"]}


def test_switching_engine_invalidates_fingerprint_and_clears_stale_result(monkeypatch):
    engines = {
        ENGINE_TESSERACT: FakeOCR("Tesseract Phở 30k", 0.91),
        ENGINE_VIETOCR: FakeOCR("VietOCR Phở 30k", 0.78),
    }
    requested: list[str] = []

    def fake_get_service(engine_name: str = ENGINE_TESSERACT):
        requested.append(engine_name)
        return engines[engine_name]

    monkeypatch.setattr(app, "get_ocr_service", fake_get_service)
    at = AppTest.from_string("import app\napp.main()").run()
    at.radio[0].set_value("Try example").run()

    button(at, "Read menu text").click().run()
    assert not at.exception
    assert at.text_area[0].value == "Tesseract Phở 30k"
    first_fingerprint = at.session_state["input_fingerprint"]
    assert requested == [ENGINE_TESSERACT]

    engine_radio = next(item for item in at.radio if item.label == "OCR engine")
    engine_radio.set_value(ENGINE_VIETOCR).run()
    assert not at.exception
    assert at.session_state["input_fingerprint"] != first_fingerprint
    assert "ocr_result" not in at.session_state
    assert "edited_text" not in at.session_state
    assert len(at.text_area) == 0

    button(at, "Read menu text").click().run()
    assert not at.exception
    assert at.text_area[0].value == "VietOCR Phở 30k"
    assert requested == [ENGINE_TESSERACT, ENGINE_VIETOCR]
