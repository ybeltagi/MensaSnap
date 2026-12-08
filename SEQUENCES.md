# Sequence Descriptions — MensaSnap

This document describes the runtime interaction sequences and state transitions across MensaSnap (`CantineMenuExplainer`), covering setup and bootstrap, image loading and cropping, local OCR inference, human-in-the-loop editing/export, session state transitions, and batch benchmark evaluation.

---

## 1. Environment Setup & Windows-Safe Startup Sequence

When a user double-clicks `Start-MensaSnap.bat` (or runs `setup.ps1 -Start`), the bootstrap pipeline prepares an isolated `.venv-lite` environment, verifies dependencies and model weights, and initializes native `tesserocr` signal handlers on the main thread before starting the Streamlit server.

```mermaid
sequenceDiagram
    actor User
    participant BAT as Start-MensaSnap.bat
    participant PS1 as setup.ps1
    participant PIP as .venv-lite (Python / pip)
    participant MDL as services.model_files
    participant GH as GitHub (tessdata_best)
    participant RUN as run_app.py
    participant TESS as tesserocr (Native C++)
    participant ST as Streamlit Server (8502)

    User->>BAT: Double-click Start-MensaSnap.bat
    BAT->>PS1: powershell -ExecutionPolicy Bypass -File setup.ps1 -Start
    
    alt .venv-lite does not exist
        PS1->>PIP: Create venv with 64-bit Python 3.11 / 3.12 / 3.13
    end
    PS1->>PIP: Verify Python version (3.11..3.13) & 64-bit runtime

    PS1->>PS1: Compare SHA-256(requirements.txt) vs .requirements.sha256
    alt Hash mismatch or first install
        PS1->>PIP: pip install -r requirements.txt
        PS1->>PS1: Save new hash to .venv-lite/.requirements.sha256
    end

    PS1->>MDL: python -m services.model_files --download
    MDL->>MDL: Check .models/tessdata/vie.traineddata & SHA-256
    alt Model missing or hash mismatch
        MDL->>GH: HTTPS GET vie.traineddata (pinned commit, 180s deadline)
        GH-->>MDL: Stream chunks to temporary .part file
        MDL->>MDL: Verify SHA-256 == b6b49293... & atomic replace
    end
    MDL-->>PS1: Model verified (offline ready)

    PS1->>RUN: python run_app.py
    Note over RUN,TESS: Critical on Windows: cysignals must initialize on main thread
    RUN->>TESS: import tesserocr (main thread initialization)
    RUN->>ST: streamlit run app.py --server.address=127.0.0.1 --server.port=8502
    ST-->>User: Serve Web UI at http://127.0.0.1:8502
```

### Key Sequence Details
- **Idempotent Fast Restarts**: On subsequent starts, `setup.ps1` sees matching `.requirements.sha256` and `services.model_files` sees a valid SHA-256 digest on `.models/tessdata/vie.traineddata`, skipping all network calls and starting completely offline.
- **Main-Thread Requirement**: Calling `streamlit run app.py` directly on Windows would import `tesserocr` lazily inside Streamlit's script execution thread, raising a `ValueError` in `cysignals`. `run_app.py` (and its alias `cantine.py`) prevents this by importing `tesserocr` first on the main thread.

---

## 2. Image Selection, Cropping & Input Fingerprinting Sequence

Every interaction in Streamlit re-executes `app.main()` top-to-bottom. This sequence shows how an image is loaded, validated, rotated, cropped, and fingerprinted so stale OCR results from a previous image or crop are never displayed.

```mermaid
sequenceDiagram
    actor User
    participant Browser as Web Browser
    participant App as app.py (main)
    participant Img as utils/image_utils.py
    participant State as st.session_state

    User->>Browser: Choose source (Upload photo / Camera / Try example) & adjust crop/rotation
    Browser->>App: Trigger Streamlit script rerun

    alt Source == "Try example"
        App->>Img: load_image(menu-3rd.jpg bytes) + crop(740, 1550, 1320, 1805)
        App->>Img: png_bytes(cropped_example)
    else Source == "Camera" or "Upload photo"
        Browser-->>App: Raw uploaded bytes (or None)
    end

    alt No image provided yet
        App->>State: sync_input(None) -> clear_result()
        App-->>Browser: Render info prompt ("Upload a photo, or choose Try example...")
    else Image bytes available
        App->>Img: load_image(data)
        Img->>Img: Check <= 15 MB, <= 25 MP, image.verify(), format in {JPEG, PNG, WEBP}
        Img->>Img: ImageOps.exif_transpose() + composite RGBA onto white RGB
        Img-->>App: Oriented RGB Image

        App->>App: Compute image_key = sha256(data)[:16]
        App->>App: Rotate clockwise (0°/90°/180°/270°) & read horizontal/vertical % sliders
        App->>Img: crop_image(rotated, horizontal, vertical)
        Img->>Img: Validate bounds & minimum crop >= 40x25 px
        Img-->>App: Cropped RGB Image
        App->>Img: prepare_for_ocr(cropped, max_edge=2400)
        Img-->>App: selected_image

        App->>App: fingerprint = sha256(png_bytes(selected_image))
        App->>State: sync_input(fingerprint)
        alt fingerprint != State.input_fingerprint
            State->>State: Clear ocr_result, edited_text, scan_seconds, scan_error
            State->>State: Store new input_fingerprint
        end
        App-->>Browser: Show preview of selected_image & "Read menu text" button
    end
```

---

## 3. Local OCR Execution & Coordinate Mapping Sequence

When the user clicks **Read menu text**, `app.py` invokes the cached singleton `OCRService`, runs thread-safe Tesseract LSTM recognition on the padded/upscaled crop, projects word polygons back onto crop coordinates, and triggers a clean UI rerun to render the annotated image and editable text area.

```mermaid
sequenceDiagram
    actor User
    participant Browser as Web Browser
    participant App as app.py
    participant Cache as @st.cache_resource
    participant Mdl as services/model_files.py
    participant Svc as OCRService (ocr_service.py)
    participant Img as utils/image_utils.py
    participant Tess as PyTessBaseAPI (Tesseract C++)
    participant State as st.session_state

    User->>Browser: Click "Read menu text"
    Browser->>App: Rerun with button == True
    App->>State: clear_result()

    App->>Cache: get_ocr_service()
    alt First OCR call in server lifetime
        Cache->>Mdl: ensure_models(download=True)
        Cache->>Svc: OCRService.__init__()
        Svc->>Tess: Init PyTessBaseAPI(lang="vie", OEM.LSTM_ONLY, PSM.SINGLE_BLOCK)
        Svc->>Tess: SetVariable("classify_enable_learning", "0")
    end
    Cache-->>App: Singleton OCRService

    App->>Svc: extract_text(selected_image)
    Svc->>Img: prepare_for_ocr(selected_image)
    Svc->>Img: prepare_tesseract(image)
    Img-->>Svc: (prepared_img, scale=1|2, padding=16)

    Svc->>Svc: Acquire self._lock
    Svc->>Tess: SetImage(prepared_img)
    Svc->>Tess: SetSourceResolution(300)
    Svc->>Tess: Recognize(timeout=15000)
    Tess-->>Svc: True (or timeout -> OCRServiceError)
    Svc->>Tess: GetTSVText(0)
    Tess-->>Svc: Raw word/line TSV rows
    Svc->>Tess: Clear() (in finally block)
    Svc->>Svc: Release self._lock

    Svc->>Svc: parse_tsv(tsv, image.size, scale, padding)
    Note over Svc: Filter level==5 words, back-project boxes (x-16)/scale,<br/>group by (page, block, par, line), compute min word score
    Svc-->>App: Immutable OCRResult

    App->>State: Store ocr_result, edited_text = result.text, scan_seconds
    App->>App: st.rerun()

    App->>Svc: draw_detections(selected_image, ocr_result)
    Svc-->>App: Annotated RGB image (teal >=0.85, orange <0.85, line numbers)
    App-->>Browser: Render side-by-side annotated image + editable text_area + actions
```

---

## 4. Human-in-the-Loop Editing, Translation & Export Sequence

Once `ocr_result` is stored in `st.session_state`, subsequent user actions (fixing accents/prices, restoring original OCR text, choosing a line to translate, or downloading files) execute purely against session memory **without calling `OCRService` again**.

```mermaid
sequenceDiagram
    actor User
    participant Browser as Web Browser
    participant App as app.py (render_result)
    participant State as st.session_state
    participant GT as translate.google.com

    rect rgb(238, 244, 241)
        Note over User,State: A. Manual Text Correction (No Re-OCR)
        User->>Browser: Edit text in "Recognized text — you can correct it"
        Browser->>App: Rerun with updated widget state
        App->>State: Update st.session_state.edited_text (ocr_result remains untouched)
        App->>App: Recompute line selector, translation URL, and export payloads
        App-->>Browser: Updated UI
    end

    rect rgb(245, 242, 235)
        Note over User,State: B. Restore Original OCR Text
        User->>Browser: Click "Restore original OCR text"
        Browser->>App: Rerun
        App->>State: Set pending_reset = ocr_result.text & call st.rerun()
        App->>State: Pop pending_reset -> overwrite edited_text before widget mounts
        App-->>Browser: Text area restored to original OCR output
    end

    rect rgb(235, 242, 250)
        Note over User,GT: C. Optional External Translation Handoff
        User->>Browser: Pick "Whole section" or single line + target ("English" / "German")
        App->>App: Build URL via urlencode(sl="vi", tl="en"|"de", text=selected)
        App-->>Browser: Render st.link_button (if URL <= 7500 chars)
        User->>Browser: Click "Open English/German translation ↗"
        Browser->>GT: Open new tab with selected text (image is never sent)
    end

    rect rgb(242, 242, 242)
        Note over User,State: D. Local Offline Exports
        User->>Browser: Click Save text (.txt) / Save recognition data (.json) / Save marked image (.png)
        Browser-->>User: Download UTF-8 .txt, JSON (original_text + corrected_text + boxes), or annotated .png
    end
```

---

## 5. Session State Lifecycle

The state diagram below summarizes how a user session transitions across UI states and how input changes deterministically reset stale outputs:

```mermaid
stateDiagram-v2
    [*] --> AwaitingImage : App Launch

    AwaitingImage --> CropPreview : Upload / Camera / Try Example (Valid Image)
    AwaitingImage --> ValidationError : Corrupt / >15 MB / >25 MP / Unsupported Format
    ValidationError --> AwaitingImage : Clear Upload
    ValidationError --> CropPreview : Select Valid Image

    CropPreview --> CropWarning : Zero-Width or <40x25 px Crop
    CropWarning --> CropPreview : Adjust Sliders

    CropPreview --> RunningOCR : Click "Read menu text"
    RunningOCR --> ReviewingResult : Lines Detected (>= 1 line)
    RunningOCR --> EmptyRecognition : 0 Lines Detected (Blank / Unreadable)
    RunningOCR --> ScanError : Timeout (>15s) / Missing Model / Engine Failure

    ReviewingResult --> ReviewingResult : Edit Text / Restore Text / Change Translation Target / Download
    ReviewingResult --> CropPreview : Change Image Source, Rotation, or Crop Sliders (Fingerprint Mismatch)
    EmptyRecognition --> CropPreview : Change Image Source, Rotation, or Crop Sliders
    ScanError --> CropPreview : Change Image Source, Rotation, or Crop Sliders
    CropPreview --> AwaitingImage : Switch to Upload/Camera Without File
```

---

## 6. Reproducible Batch Evaluation Sequence (`evaluate.py`)

For quantitative analysis independent of the web UI, `evaluate.py` runs an offline batch sequence over annotated ground-truth menu crops defined in `evaluation/cases.json`:

```mermaid
sequenceDiagram
    actor Dev as Developer / Researcher
    participant CLI as evaluate.py
    participant Cases as evaluation/cases.json
    participant Svc as OCRService
    participant Img as utils/image_utils.py
    participant Out as output/evaluation/

    Dev->>CLI: python evaluate.py
    CLI->>Cases: Read JSON test cases (id, image, crop, reference)
    CLI->>Svc: Initialize OCRService() & record engine_startup_seconds

    loop For each case in cases.json
        CLI->>Img: load_image(image_bytes).crop(case.crop)
        CLI->>Svc: extract_text(cropped_image)
        Svc-->>CLI: OCRResult (hypothesis text, lines, seconds)
        CLI->>CLI: Normalize reference & hypothesis (Unicode NFC + collapse whitespace)
        CLI->>CLI: Compute Levenshtein CER & WER (preserving accents, case, punctuation, prices)
        CLI->>Svc: draw_detections(cropped_image, result)
        CLI->>Out: Save annotated <case_id>.png
        CLI-->>Dev: Print per-case CER, WER, and runtime
    end

    CLI->>CLI: Aggregate weighted_cer, weighted_wer, and mean_ocr_seconds
    CLI->>Out: Write report.json & summary.csv
    CLI-->>Dev: Print overall weighted CER & WER summary
```
