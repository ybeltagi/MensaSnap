# MensaSnap — Read Vietnamese Menu Text

A lightweight local application for **Text Extraction and Detection from images**:
select a photo, **crop a single text block**, review the recognized text, and copy or save it.
When needed, a button opens an English or German translation in Google Translate.

## Getting Started on Windows

**Double-click `Start-MensaSnap.bat`.** Setup and startup run automatically.
The app opens at **http://127.0.0.1:8502**. Keep the launcher window open while using the app.
Press `Ctrl+C` in the launcher window to exit.

- Prerequisite: Python 3.11, 3.12, or 3.13 (64-bit).
- The dedicated virtual environment is named **.venv-lite**.
- On the first start, Python packages and the Vietnamese language model are downloaded.
- Afterwards, text recognition, editing, and exports work completely offline.
- No API key, no account, and no paid service are needed for OCR.

Alternatively, run from PowerShell in this folder:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -Start

Once everything is set up:

    .\.venv-lite\Scripts\python.exe run_app.py

Always start the app via **run_app.py**: the Windows OCR binding must be initialized on the main thread before Streamlit starts its worker thread, which this launcher handles. Running **python cantine.py** also delegates to this launcher. Calling **streamlit run app.py** directly is not a supported startup path on Windows.

Any legacy `.venv` environment and existing `.paddlex` or translation models are not used by this app. Existing `.env` files are not loaded.

## How to Use

1. Choose **Upload photo**, **Camera**, or **Try example**.
2. For multi-column menus, open **Rotate or crop the photo**. Pick the left or right half and use the two range sliders to narrow the selection down to a few complete lines. Check the crop in the preview.
3. Click **Read menu text**.
4. Compare the photo with the recognized text and fix typos directly in the text area. Orange highlights point out lower-confidence detections for review, though other words may still contain mistakes.
5. Select either the whole section or a single line for translation. Alternatively, download the corrected text as a UTF-8 file or copy it via **Copy text**.

The built-in example is a crop from an actual menu photo included in the repository. It runs through the exact same OCR pipeline as an uploaded photo and does not use a pre-recorded answer.

**Translation:** Clicking the translation button opens Google Translate and passes the selected text only when you open the link. An internet connection is required for this step. The photo itself is never transmitted. Translation quality is outside the scope of the local OCR evaluation.

**Camera:** On the same computer, browser camera access works via `localhost`. When accessing from a phone, browsers require an HTTPS connection for live camera capture; you can still take a photo first and select it via **Upload photo**. By default, the server binds only to the local machine (`127.0.0.1`).

## Deliberately Scoped Design

The app targets upright, printed Vietnamese menu text arranged in a single block—typically a few lines with dish names and prices. Photos up to 15 MB and 25 megapixels are accepted.

The app displays the actually recognized text alongside its detected word positions on the image. Prices remain part of the recognized text; there is no automatic dish-to-price pairing, no inferred recipe or ingredient claims, and no automatic layout reconstruction of multi-column menus. Handwriting, strong perspective distortion, heavy blur, and decorative borders are outside the reliable target scope.

Switching images, adjusting the crop, or rotating the photo clears previous results immediately so stale text is never shown. Editing text or downloading exports does not re-run OCR. In the JSON export, the original OCR recognition and user-corrected text are preserved separately.

## Lightweight Technical Stack

The app uses Streamlit, Pillow, and Tesserocr with **Tesseract 5.5.2 / LSTM** on Windows. The official Vietnamese model from `tessdata_best` requires **12.4 MB**. The Windows library installs as an approximately 4.2 MB wheel and requires no separate system installer. (These numbers reflect model and wheel download sizes rather than the total disk footprint of the Python environment.)

PaddlePaddle, PyTorch, Transformers, the OpenAI SDK, dish catalogs, and local translation models are not dependencies of this app. The model revision is pinned and verified via SHA256 upon download. Uploaded photos and recognition results are held only in session memory unless explicitly downloaded by the user.

## Project Evaluation

Four manually transcribed crops from two existing menu photos are defined in [evaluation/cases.json](evaluation/cases.json).

    .\.venv-lite\Scripts\python.exe evaluate.py

This generates a JSON report, a CSV summary table, and annotated detection images under `output/evaluation`. The evaluation runs real OCR without any response cache or network access. Accents, capitalization, punctuation, and prices all count toward error metrics.

Measured in the reference Windows environment (Python 3.11.7):

| Crop | Character Error Rate (CER) | Word Error Rate (WER) | OCR Time |
| --- | ---: | ---: | ---: |
| Bánh mì lines (`sandwiches`) | 2.7% | 11.5% | 0.42 s |
| Coffee (`coffee`) | 0.0% | 0.0% | 0.12 s |
| Soft drinks (`soft_drinks`) | 8.0% | 18.2% | 0.20 s |
| Bilingual small print (`bilingual_small_print`) | 0.0% | 0.0% | 0.75 s |

Overall: **7 character errors across 351 reference characters** (**2.0% CER**) and **5 word errors across 80 words** (**6.25% WER**). All 17 reference lines appear in the output. Note that this does not measure bounding-box localization accuracy (e.g., IoU). Engine initialization took an additional ~0.09 s. Reported times exclude browser rendering and initial setup downloads.

Because these crops were inspected during development, they are **not an independent test sample**. Present them transparently as a development pilot benchmark; capture and evaluate new phone photos separately without tuning on them, and do not extrapolate a general "98% accuracy" claim from this pilot. Full measurements including recognized strings are stored in [evaluation/measurement.json](evaluation/measurement.json).

## Tests

    .\.venv-lite\Scripts\python.exe -m pip install -r requirements-dev.txt
    .\.venv-lite\Scripts\python.exe -m pytest -q

20 automated tests cover real Vietnamese OCR, blank images, EXIF orientation, transparent uploads, bounding-box coordinate back-projection, model SHA256 verification, state resets on input changes, and manual text edits. The real-model integration test skips explicitly if the model has not been downloaded yet.

In addition, the running server was verified end-to-end in headless Chrome: real file upload, OCR execution, text editing, translation URL generation, UTF-8 file download, and responsive layout at 390 px mobile width with all external network requests blocked. This optional smoke test is located at `scripts/browser_smoke.py`; it requires Playwright and Chrome and expects the app to be running on port 8502.

## Project Files & Documentation

- `app.py`: Photo selection, rotation/cropping, review & editing UI, translation link, and exports.
- `run_app.py` / `cantine.py` / `setup.ps1` / `Start-MensaSnap.bat`: Environment setup and Windows-safe startup.
- `services/ocr_service.py`: Tesseract LSTM text detection & recognition, line grouping, and coordinate mapping.
- `services/model_files.py`: Pinned model download and SHA256 integrity verification.
- `utils/image_utils.py`: Safe image loading, EXIF normalization, cropping, resizing, and OCR preparation.
- `evaluate.py` / `evaluation/`: Ground-truth cases and reproducible CER/WER benchmark runner.
- [ARCHITECTURE.md](ARCHITECTURE.md): System architecture, layered component design, and data models.
- [SEQUENCES.md](SEQUENCES.md): Runtime sequence descriptions and interaction diagrams across all workflows.

## References

- [Tesseract Documentation](https://tesseract-ocr.github.io/tessdoc/) and [Improving the Quality of the Output](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html).
- [Official Vietnamese `tessdata_best` Model](https://github.com/tesseract-ocr/tessdata_best/blob/e12c65a915945e4c28e237a9b52bc4a8f39a0cec/vie.traineddata).
- [Tesserocr](https://github.com/sirfz/tesserocr) and the upstream-linked [Windows Builds](https://github.com/simonflueckiger/tesserocr-windows_build/releases/tag/tesserocr-v2.10.0-tesseract-5.5.2).

On Linux or macOS, installing system Tesseract and Leptonica libraries may be required. The Windows configuration described above is the primary tested setup.
