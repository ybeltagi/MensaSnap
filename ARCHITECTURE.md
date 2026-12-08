# Architecture Description — MensaSnap

MensaSnap (`CantineMenuExplainer`) is a local, single-user web application for **Vietnamese canteen menu OCR** (*Text Extraction and Detection from Images*). It enables users to load or capture a menu photo, isolate a single text column or block, choose between **Tesseract 5.5.2 (LSTM)** and **VietOCR (Hybrid: Tesseract line detection + VietOCR `vgg_seq2seq` CPU recognition)**, inspect word- or line-level bounding boxes, manually correct errors, and export or translate the resulting text.

---

## 1. Architectural Principles

1. **Offline-First & Zero Cloud Lock-In**  
   All image validation, preprocessing, text detection, text recognition, manual editing, and file exports run locally on `127.0.0.1`. No API keys, cloud OCR endpoints, or accounts are required. Network access is needed only once during setup to install wheels (including CPU-only PyTorch) and fetch the pinned `vie.traineddata` (12.4 MB) and VietOCR `vgg_seq2seq.pth` (89.6 MB) weights, and optionally in the user's browser if they click the external Google Translate link. VietOCR's `vgg_seq2seq` config is embedded locally (`cnn.pretrained = False`, `device = "cpu"`, `weights = <local_path>`) so no config or backbone downloads occur at runtime.
2. **Deterministic Native Engine Initialization**  
   On Windows, `tesserocr` initializes `cysignals` signal handlers, which Python permits only on the main interpreter thread. The custom bootstrap (`run_app.py`) imports `tesserocr` on the main thread before delegating to Streamlit's server CLI, preventing worker-thread crashes. Additionally, Tesseract's adaptive classifier learning (`classify_enable_learning=0`) is disabled so recognition results never drift across consecutive scans.
3. **Strict Input–Result Consistency**  
   Every prepared image crop is hashed with SHA-256 alongside the selected `engine_name` (`input_fingerprint`). Whenever the user switches image sources, rotates the image, moves crop sliders, or switches OCR engines, stale OCR results are immediately purged from session state. Conversely, editing recognized text or downloading exports never re-triggers OCR.
4. **Human-in-the-Loop Transparency**  
   Instead of silently hallucinating dish names or guessing dish-to-price pairings, the architecture preserves raw OCR output alongside user-edited text, projects true word-level (Tesseract) or line-level (VietOCR) bounding boxes back onto the crop, and highlights regions with confidence `< 0.85` in orange as visual review hints.

---

## 2. Layered System Overview

```mermaid
flowchart TD
    subgraph Bootstrap["Bootstrap & Environment Layer"]
        BAT["Start-MensaSnap.bat"]
        PS1["setup.ps1 (.venv-lite + SHA256 cache)"]
        RUN["run_app.py / cantine.py (Main-thread tesserocr init)"]
    end

    subgraph Presentation["Presentation & Session Layer (Streamlit)"]
        UI["app.py (Web UI on 127.0.0.1:8502, Engine Selector)"]
        STATE["st.session_state (Engine + Crop Fingerprint, OCRResult, Edits)"]
        CACHE["@st.cache_resource (Lazy get_ocr_service by engine_name)"]
    end

    subgraph Domain["Service & Utility Layer"]
        IMG["utils/image_utils.py (Validation, EXIF, Crop, Upscale)"]
        OCR["services/ocr_service.py (OCREngine, TesseractOCRService, VietOCRHybridService)"]
        MDL["services/model_files.py (Pinned Download & SHA256 Verify)"]
    end

    subgraph Native["Native OCR, PyTorch CPU & Local Assets"]
        TESS["tesserocr.PyTessBaseAPI (Tesseract 5.5.2 · OEM.LSTM_ONLY · PSM.SINGLE_BLOCK)"]
        VIET["VietOCR Predictor (vgg_seq2seq · CPU · Offline Config)"]
        WEIGHTS[".models/tessdata/vie.traineddata (12.4 MB)"]
        VWEIGHTS[".models/vietocr/vgg_seq2seq.pth (89.6 MB)"]
        SAMPLES["sample_images/ (Bundled Menu Photos)"]
    end

    subgraph QA["Evaluation & Verification Subsystem"]
        EVAL["evaluate.py --engine all|tesseract|vietocr + evaluation/cases.json"]
        PYTEST["tests/ (31 Unit & Integration Tests)"]
        SMOKE["scripts/browser_smoke.py (Playwright Offline E2E)"]
    end

    subgraph External["Optional External Browser Handoff"]
        GTRANS["Google Translate URL (Opened client-side only)"]
    end

    BAT --> PS1
    PS1 --> MDL
    PS1 --> RUN
    RUN --> UI

    UI <--> STATE
    UI --> CACHE
    UI --> IMG
    UI --> SAMPLES
    UI -. "Link click in browser" .-> GTRANS

    CACHE --> OCR
    OCR --> MDL
    OCR --> IMG
    OCR --> TESS
    OCR --> VIET
    MDL --> WEIGHTS
    MDL --> VWEIGHTS
    TESS --> WEIGHTS
    VIET --> VWEIGHTS

    EVAL --> OCR
    EVAL --> IMG
    EVAL --> SAMPLES
    PYTEST --> UI
    PYTEST --> OCR
    PYTEST --> EVAL
    SMOKE --> UI
```

---

## 3. Module & Component Breakdown

| Layer | File / Module | Responsibilities |
| --- | --- | --- |
| **Bootstrap** | `Start-MensaSnap.bat` | One-click Windows entry point; switches working directory and invokes `setup.ps1 -Start`. |
| **Bootstrap** | `setup.ps1` | Creates `.venv-lite` using 64-bit Python 3.11–3.13, caches `requirements.txt` hash in `.venv-lite/.requirements.sha256` to skip redundant `pip install` runs (using CPU-only PyTorch wheels), pre-verifies/downloads `vie.traineddata` and `vgg_seq2seq.pth`, and launches `run_app.py`. |
| **Bootstrap** | `run_app.py` & `cantine.py` | Imports `tesserocr` on the main thread before invoking `streamlit.web.cli.main()` bound to `127.0.0.1:8502`. `cantine.py` is a thin compatibility alias. |
| **Presentation** | `app.py` | Implements the 3-step user workflow (*1 · Select one menu section*, *2 · Check the text*, *3 · Use the text*) with an OCR engine selector (`Tesseract (LSTM)` vs. `VietOCR (Hybrid)`), lazy per-engine `@st.cache_resource` loading, engine-scoped input fingerprinting, Google Translate URLs, and `.txt`/`.json`/`.png` downloads. |
| **Presentation** | `.streamlit/config.toml` | Configures UI color theme, enforces `maxUploadSize = 15` MB at the server level, and disables Streamlit telemetry (`gatherUsageStats = false`). |
| **Image Utilities** | `utils/image_utils.py` | Validates raw bytes (size, pixel count, format, corruption), applies EXIF orientation, composites transparency onto white backgrounds, crops by percentage, caps large edges (`2400 px`), and upscales/pads crops for Tesseract. |
| **Model Management** | `services/model_files.py` | Ensures `.models/tessdata/vie.traineddata` and `.models/vietocr/vgg_seq2seq.pth` exist and match their pinned SHA-256 digests. Performs thread-safe, timeout-bounded atomic downloads via `.part` temporary files when `download=True`. |
| **OCR Service** | `services/ocr_service.py` | Defines the `OCREngine` protocol with two implementations: `TesseractOCRService` (wrapping `PyTessBaseAPI` with a `Lock`, `15 s` timeout, and `Clear()` in `finally`) and `VietOCRHybridService` (reusing Tesseract line detection, splitting wide horizontal column gaps `> 2.0 × line_height` via `split_line_segments()`, clamping padded sub-segment crops via `crop_line_image()`, and running offline CPU VietOCR `vgg_seq2seq` with `return_prob=True`). Renders word- or segment-level overlays via `draw_detections()`. |
| **Evaluation** | `evaluate.py` & `evaluation/` | Runs headless, uncached OCR across annotated crops in `evaluation/cases.json` for `--engine tesseract`, `vietocr`, or `all` (default), computes NFC-normalized Levenshtein CER and WER, and writes side-by-side `summary.csv`, `report.json`, and engine-tagged PNGs to `output/evaluation/`. |
| **Quality Assurance** | `tests/` & `scripts/browser_smoke.py` | `pytest` suite (31 tests) covering `AppTest` UI state transitions and engine switching, TSV coordinate math, horizontal gap splitting, line-crop clamping, offline VietOCR hybrid inference, image edge cases, comparative evaluation, and real OCR; plus an optional headless Chrome Playwright test blocking all non-localhost traffic. |

---

## 4. Domain Data Model & Session State

### 4.1 Domain Classes (`services/ocr_service.py` & Custom Exceptions)

All OCR recognition outputs are modeled as deeply immutable (`frozen=True`) Python dataclasses using `tuple` collections so cached or session-stored results cannot be mutated accidentally during UI reruns.

```mermaid
classDiagram
    class OCREngine {
        <<Protocol>>
        +extract_text(image: Image) OCRResult
    }

    class TesseractOCRService {
        -_api : PyTessBaseAPI
        -_lock : threading.Lock
        +__init__() None
        +extract_text(image: Image) OCRResult
    }

    class VietOCRHybridService {
        -_detector : OCREngine
        -_predictor : Predictor
        -_lock : threading.Lock
        -_timeout_seconds : float
        +__init__(detector, predictor, timeout_seconds) None
        +extract_text(image: Image) OCRResult
    }

    class OCRResult {
        <<frozen dataclass>>
        +lines : tuple~TextLine~
        +seconds : float
        +image_size : tuple~int, int~
        +text() str
        +review_count() int
    }

    class TextLine {
        <<frozen dataclass>>
        +text : str
        +score : float
        +regions : tuple~TextRegion~
    }

    class TextRegion {
        <<frozen dataclass>>
        +text : str
        +score : float
        +polygon : tuple~tuple~float, float~~
    }

    class OCRServiceError {
        <<RuntimeError>>
    }

    class ModelSetupError {
        <<RuntimeError>>
    }

    class ImageValidationError {
        <<ValueError>>
    }

    OCREngine <|.. TesseractOCRService
    OCREngine <|.. VietOCRHybridService
    VietOCRHybridService o-- OCREngine : line detector
    OCREngine ..> OCRResult : produces
    OCREngine ..> OCRServiceError : raises
    OCRResult *-- "0..*" TextLine : contains
    TextLine *-- "1..*" TextRegion : contains
```

- **`TextRegion`**: For Tesseract, represents a single recognized word (`level == "5"` in TSV); for VietOCR Hybrid, represents each contiguous horizontal sub-segment within a line (`1` region for normal prose lines, or `2+` regions when split across wide dish-to-price gaps `> 2.0 × line_height`), storing its bounding box polygon and VietOCR confidence score.
- **`TextLine`**: Groups words belonging to the same `(page_num, block_num, par_num, line_num)` tuple in Tesseract's layout hierarchy, or reassembles recognized VietOCR horizontal sub-segments joined by `" "`; in both engines `score = min(region.score)`.
- **`OCRResult`**: Aggregates all `TextLine` instances, elapsed inference `seconds`, and `image_size`. Exposes `.text` (newline-joined lines) and `.review_count` (count of lines with `score < 0.85`).

### 4.2 Streamlit Session State Schema (`app.py`)

| Session Key | Type | Lifecycle & Purpose |
| --- | --- | --- |
| `ocr_engine` | `str` | Selected engine key (`"tesseract"` or `"vietocr"`) bound to the Step 1 engine radio widget. |
| `input_fingerprint` | `str \| None` | SHA-256 hex digest of `f"{engine_name}:" + png_bytes(selected_image)`. Compared on every rerun by `sync_input()`; switching crop, image, or engine immediately clears all result keys below. |
| `ocr_result` | `OCRResult` | Immutable original recognition output from the last *Read menu text* click. Never modified by user text edits. |
| `edited_text` | `str` | Bound directly to the editable `st.text_area`. Initialized to `ocr_result.text` after scanning; updated in-place as the user types. |
| `pending_reset` | `str` | Temporary staging key set when clicking *Restore original OCR text*, applied at the top of the next rerun before `st.text_area` mounts. |
| `scan_seconds` | `float` | End-to-end wall-clock duration of `process_image()`. |
| `scan_error` | `str` | User-actionable error message when `OCRServiceError`, `ModelSetupError`, or unexpected exceptions occur. |
| `rotation_<image_key>`, `preset_...`, `horizontal_...`, `vertical_...` | Widget state | Scoped by the 16-char SHA-256 prefix of raw image bytes (`image_key`) so uploading a new photo resets rotation and crop sliders cleanly. |

---

## 5. Image Processing & Coordinate Back-Projection Pipeline

A core architectural challenge in OCR UIs is preparing small or oversized crops for optimal LSTM recognition while still drawing word bounding boxes accurately on the user's selected crop. MensaSnap solves this with a two-stage reversible geometry pipeline:

```mermaid
flowchart LR
    RAW["Raw Bytes (JPEG/PNG/WebP)"] --> LOAD["load_image(): Verify, EXIF Transpose, RGBA→White RGB"]
    LOAD --> ROT["Manual Rotation (0°/90°/180°/270°) & Percentage Crop"]
    ROT --> PREP1["prepare_for_ocr(): Downscale if max_edge > 2400 px (Display Space W×H)"]
    PREP1 --> PREP2["prepare_tesseract(): Upscale 2× if max_edge ≤ 1200 px + 16 px White Border"]
    PREP2 --> TESS["PyTessBaseAPI (300 DPI, LSTM_ONLY, SINGLE_BLOCK)"]
    TESS --> TSV["parse_tsv(): Inverse Transform (x - 16)/scale, Clamped to W×H"]
    TSV --> DRAW["draw_detections(): Teal (≥0.85) / Orange (<0.85) Boxes + Line Numbers"]
```

Specifically:
1. **Display Crop Space (`W × H`)**: `prepare_for_ocr()` caps images larger than `2400 px` along their longest edge using Lanczos resampling without applying destructive binarization or sharpening.
2. **Tesseract Input Space**: `prepare_tesseract()` sets `scale = 2` when `max(W, H) <= 1200` (otherwise `scale = 1`) to give small menu typography sufficient pixel height for Tesseract's LSTM recognizer, then adds a `padding = 16` pixel white border (`ImageOps.expand`) because Tesseract degrades when glyphs touch image edges.
3. **Inverse Coordinate Mapping**: For each word box `(left_t, top_t, width_t, height_t)` returned by `GetTSVText(0)`, `parse_tsv()` maps coordinates back to Display Crop Space:
   $$x_0 = \max\!\left(0,\, \frac{\text{left}_t - \text{padding}}{\text{scale}}\right), \quad x_1 = \min\!\left(W,\, x_0 + \frac{\text{width}_t}{\text{scale}}\right)$$
   $$y_0 = \max\!\left(0,\, \frac{\text{top}_t - \text{padding}}{\text{scale}}\right), \quad y_1 = \min\!\left(H,\, y_0 + \frac{\text{height}_t}{\text{scale}}\right)$$
   Degenerate boxes ($x_0 \ge x_1$ or $y_0 \ge y_1$) are discarded.

---

## 6. Cross-Cutting Concerns: Security, Privacy & Reliability

- **Upload Safety & Decompression-Bomb Protection**: `load_image()` enforces a strict `15 MB` byte limit, a `25,000,000` pixel ceiling (`MAX_IMAGE_PIXELS` + catching `Image.DecompressionBombError`), a two-pass `image.verify()` check, and an explicit format allowlist (`JPEG`, `PNG`, `WEBP`).
- **Supply-Chain & Model Integrity**: `services/model_files.py` pins both `tessdata_best` (`vie.traineddata`, commit `e12c65a915945e4c28e237a9b52bc4a8f39a0cec`, SHA-256 `b6b49293...`) and `pbcquoc/vietocr` `v0.3.2` (`vgg_seq2seq.pth`, SHA-256 `0921503a...`), verifying exact SHA-256 digests both before offline reuse and during download before atomically replacing target files (`temporary.replace(destination)`).
- **Concurrency & Hang Protection**: Because `@st.cache_resource` shares each engine instance across Streamlit reruns (keyed lazily by `engine_name`), `TesseractOCRService.extract_text()` serializes C++ `PyTessBaseAPI` access via `threading.Lock()`, enforces a `15,000 ms` recognition timeout, and always calls `self._api.Clear()` inside a `finally` block; `VietOCRHybridService.extract_text()` likewise serializes CPU inference behind a `threading.Lock()` with a configurable wall-clock timeout (`45 s` default).
- **Privacy & URL Safety**: Uploaded photos live exclusively in Python process memory (`BytesIO` / `PIL.Image`) and are never written to disk. Translation URLs are constructed with `urllib.parse.urlencode` (preventing query-parameter injection from `&`, `+`, or `#` in menu text) and guarded by a `7500`-character URL limit.
