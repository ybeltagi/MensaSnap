"""MensaSnap: a small, local Vietnamese menu text reader."""
from dataclasses import asdict
from hashlib import sha256
import json
import logging
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import streamlit as st

from services.model_files import ModelSetupError, ensure_models, ensure_vietocr_models
from services.ocr_service import (
    ENGINE_LABELS,
    ENGINE_TESSERACT,
    ENGINE_VIETOCR,
    OCREngine,
    OCRServiceError,
    create_ocr_service,
    draw_detections,
)
from utils.image_utils import ImageValidationError, crop_image, load_image, png_bytes, prepare_for_ocr

ROOT = Path(__file__).resolve().parent
EXAMPLE_PATH = ROOT / "sample_images" / "menu-3rd.jpg"
EXAMPLE_CROP = (740, 1550, 1320, 1805)
ENGINE_OPTIONS = (ENGINE_TESSERACT, ENGINE_VIETOCR)


@st.cache_resource(show_spinner=False)
def get_ocr_service(engine_name: str = ENGINE_TESSERACT) -> OCREngine:
    ensure_models(download=True)
    if engine_name == ENGINE_VIETOCR:
        ensure_vietocr_models(download=True)
    return create_ocr_service(engine_name)


def clear_result() -> None:
    for key in ("ocr_result", "edited_text", "scan_seconds", "scan_error"):
        st.session_state.pop(key, None)


def sync_input(fingerprint: str | None) -> None:
    """A different image, crop, or OCR engine must never display a preceding result."""
    if st.session_state.get("input_fingerprint") != fingerprint:
        clear_result()
        st.session_state.input_fingerprint = fingerprint


def process_image(image, engine_name: str = ENGINE_TESSERACT) -> None:
    clear_result()
    started = perf_counter()
    try:
        result = get_ocr_service(engine_name).extract_text(image)
        st.session_state.ocr_result = result
        st.session_state.edited_text = result.text
        st.session_state.scan_seconds = perf_counter() - started
    except (OCRServiceError, ModelSetupError) as exc:
        st.session_state.scan_error = str(exc)
    except Exception:
        logging.exception("OCR processing failed")
        st.session_state.scan_error = "OCR could not start. Run setup.ps1, then restart the app."


def translation_url(text: str, language: str = "en") -> str:
    return "https://translate.google.com/?" + urlencode({
        "sl": "vi", "tl": language, "text": text, "op": "translate",
    })


def render_result(image, engine_name: str = ENGINE_TESSERACT) -> None:
    result = st.session_state.get("ocr_result")
    if result is None:
        return
    if not result.lines:
        st.warning("No readable text found. Select a closer section, rotate the photo if needed, or use a sharper image.")
        return

    st.divider()
    st.subheader("2 · Check the text")
    st.caption(f"{len(result.lines)} lines · {st.session_state.scan_seconds:.2f} s · {ENGINE_LABELS[engine_name]}")
    left, right = st.columns(2)
    with left:
        annotated = draw_detections(image, result)
        st.image(annotated, caption="Detected text regions. Numbers match the original lines below.", width="stretch")
        if result.review_count:
            st.caption(f"Orange: {result.review_count} lines need particular attention.")
    with right:
        st.text_area("Recognized text — you can correct it", key="edited_text", height=320)
        st.caption("Check accents and prices against the photo. Even high OCR scores can contain mistakes.")
        if st.button("Restore original OCR text"):
            st.session_state.pending_reset = result.text
            st.rerun()

    corrected = st.session_state.edited_text.strip()
    if not corrected:
        st.info("Enter or restore some text to translate or save it.")
        return
    st.subheader("3 · Use the text")
    lines = [line.strip() for line in corrected.splitlines() if line.strip()]
    selection = st.selectbox(
        "Text to translate", range(len(lines) + 1),
        format_func=lambda index: "Whole section" if index == 0 else f"{index}. {lines[index - 1]}",
    )
    selected = corrected if selection == 0 else lines[selection - 1]
    target = st.radio("Translate into", ["English", "German"], horizontal=True)
    url = translation_url(selected, "en" if target == "English" else "de")
    if len(url) <= 7500:
        st.link_button(f"Open {target} translation ↗", url, type="primary", width="stretch")
    else:
        st.info("Choose a single line above to open its translation.")
    st.caption("Opens Google Translate. The selected text is sent to Google only when you open the link. Internet is required.")

    st.download_button("Save text (.txt)", corrected.encode("utf-8"), "menu-text.txt", "text/plain", width="stretch")
    with st.expander("Copy text"):
        st.code(corrected, language=None, wrap_lines=True)
    with st.expander("Original recognition & project data"):
        st.caption("OCR scores are review hints, not measured accuracy. Text corrections do not change the original recognition.")
        st.dataframe(
            [{"Line": i, "Original OCR": line.text, "OCR score": round(line.score, 3)}
             for i, line in enumerate(result.lines, 1)],
            hide_index=True, width="stretch",
        )
        payload = {
            "engine": f"{ENGINE_LABELS[engine_name]} · Vietnamese",
            "engine_id": engine_name,
            "original_text": result.text,
            "corrected_text": corrected,
            "scan_seconds": st.session_state.scan_seconds,
            "recognition": asdict(result),
        }
        st.download_button("Save recognition data (.json)", json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), "menu-recognition.json", "application/json")
        st.download_button("Save marked image (.png)", png_bytes(annotated), "menu-regions.png", "image/png")


def main() -> None:
    st.set_page_config(page_title="MensaSnap · Menu text reader", page_icon="🍜", layout="centered")
    st.markdown("""
    <style>
      .block-container {max-width: 1000px; padding-top: 2rem;}
      @media (max-width: 640px) {.block-container {padding: 1rem;}}
    </style>
    """, unsafe_allow_html=True)
    st.title("MensaSnap")
    st.write("Read Vietnamese menu text. One section at a time.")
    st.caption("Photo → select one column → check the text → translate or save.")
    if "pending_reset" in st.session_state:
        st.session_state.edited_text = st.session_state.pop("pending_reset")

    source = st.radio("Image source", ["Upload photo", "Camera", "Try example"], horizontal=True)
    data = None
    try:
        if source == "Try example":
            original = load_image(EXAMPLE_PATH.read_bytes()).crop(EXAMPLE_CROP)
            data = png_bytes(original)
            st.caption("A real crop from the included menu photo — processed by the same OCR as your uploads.")
        elif source == "Camera":
            st.caption("Keep the phone level and photograph one menu section. Camera access requires localhost or HTTPS; otherwise use Upload photo.")
            upload = st.camera_input("Photograph a menu section")
            if upload:
                data = upload.getvalue()
        else:
            upload = st.file_uploader("Choose a menu photo", type=["jpg", "jpeg", "png", "webp"], max_upload_size=15)
            if upload:
                data = upload.getvalue()
        if data is None:
            sync_input(None)
            st.info("Upload a photo, or choose Try example to test a real menu.")
            return
        original = load_image(data)
    except (ImageValidationError, OSError) as exc:
        sync_input(None)
        st.error(str(exc))
        return

    image_key = sha256(data).hexdigest()[:16]
    st.subheader("1 · Select one menu section")
    st.caption("Use upright, printed text. For menus with several columns, select just one column or a few rows.")
    with st.expander("Rotate or crop the photo", expanded=source != "Try example"):
        angle = st.selectbox("Rotate clockwise", [0, 90, 180, 270], format_func=lambda value: f"{value}°", key=f"rotation_{image_key}")
        rotated = original.rotate(-angle, expand=True)
        preset = st.radio("Start with", ["Whole photo", "Left half", "Right half"], horizontal=True, key=f"preset_{image_key}_{angle}")
        horizontal_default = {"Whole photo": (0, 100), "Left half": (0, 50), "Right half": (50, 100)}[preset]
        horizontal = st.slider("Left / right boundary (%)", 0, 100, horizontal_default, key=f"horizontal_{image_key}_{angle}_{preset}")
        vertical = st.slider("Top / bottom boundary (%)", 0, 100, (0, 100), key=f"vertical_{image_key}_{angle}")
    try:
        selected_image = prepare_for_ocr(crop_image(rotated, horizontal, vertical))
    except ImageValidationError as exc:
        sync_input(None)
        st.warning(str(exc))
        return

    engine_name = st.radio(
        "OCR engine",
        ENGINE_OPTIONS,
        format_func=lambda key: ENGINE_LABELS[key],
        horizontal=True,
        key="ocr_engine",
    )
    fingerprint = sha256(f"{engine_name}:".encode("utf-8") + png_bytes(selected_image)).hexdigest()
    sync_input(fingerprint)
    if st.session_state.get("ocr_result") is None:
        st.image(selected_image, caption="Only this selected section will be read.", width="stretch")
    if st.button("Read menu text", type="primary", width="stretch"):
        with st.spinner("Reading text… The first use may download the local Vietnamese OCR model."):
            process_image(selected_image, engine_name)
        st.rerun()
    if error := st.session_state.get("scan_error"):
        st.error(error)
    render_result(selected_image, engine_name)
    st.caption("Text recognition runs on this computer. Uploaded photos are not saved to disk.")


if __name__ == "__main__":
    main()
