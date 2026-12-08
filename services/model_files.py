"""Pinned Vietnamese OCR models; downloaded once, verified, then used offline."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from urllib.request import urlopen

MODELS_ROOT = Path(__file__).resolve().parents[1] / ".models"
MODEL_DIR = MODELS_ROOT / "tessdata"
VIETOCR_MODEL_DIR = MODELS_ROOT / "vietocr"

BASE_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/e12c65a915945e4c28e237a9b52bc4a8f39a0cec"
# Official tessdata_best model, fixed revision and verified SHA256.
MODELS = {
    "vie": ("vie.traineddata", "b6b49293d95d0b6dbd8780174627e82c75be957b6f4ed9862155540d6b00bb45"),
}

# Official pbcquoc/vietocr v0.3.2 release weights, pinned URL and verified SHA256.
VIETOCR_MODELS = {
    "vgg_seq2seq": (
        "vgg_seq2seq.pth",
        "0921503a41375a0584268e23ef3d414ea478a8fe8777865c7745d38f2d0bc5db",
        "https://github.com/pbcquoc/vietocr/releases/download/v0.3.2/vgg-seq2seq.pth",
    ),
}

_download_lock = Lock()


class ModelSetupError(RuntimeError):
    pass


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_file(destination: Path, expected: str, url: str, *, download: bool, timeout_seconds: int = 180) -> Path:
    if destination.is_file() and _file_sha256(destination) == expected:
        return destination
    if not download:
        raise ModelSetupError("OCR models are missing or damaged. Run setup.ps1 once while connected to the internet.")
    temporary = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256()
        deadline = monotonic() + timeout_seconds
        with urlopen(url, timeout=30) as response:
            with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                while chunk := response.read(1024 * 1024):
                    if monotonic() > deadline:
                        raise TimeoutError("Model download timed out")
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("The downloaded model failed its SHA256 check")
        temporary.replace(destination)
        return destination
    except (OSError, ValueError, TimeoutError) as exc:
        raise ModelSetupError("The OCR model download failed. Check your internet connection and run setup.ps1 again.") from exc
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def ensure_models(*, download: bool = False, model_dir: Path = MODEL_DIR) -> dict[str, Path]:
    """Never contact a server when verified local Tesseract models are available."""
    paths = {}
    with _download_lock:
        for task, (name, expected) in MODELS.items():
            destination = model_dir / name
            paths[task] = _ensure_file(destination, expected, f"{BASE_URL}/{name}", download=download)
    return paths


def ensure_vietocr_models(*, download: bool = False, model_dir: Path = VIETOCR_MODEL_DIR) -> dict[str, Path]:
    """Never contact a server when verified local VietOCR weights are available."""
    paths = {}
    with _download_lock:
        for task, (name, expected, url) in VIETOCR_MODELS.items():
            destination = model_dir / name
            paths[task] = _ensure_file(destination, expected, url, download=download, timeout_seconds=300)
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--engine", choices=("all", "tesseract", "vietocr"), default="all")
    args = parser.parse_args()
    try:
        verified: dict[str, Path] = {}
        if args.engine in ("all", "tesseract"):
            verified.update(ensure_models(download=args.download))
        if args.engine in ("all", "vietocr"):
            verified.update(ensure_vietocr_models(download=args.download))
        for task, path in verified.items():
            print(f"{task}: {path.name} ({path.stat().st_size / 1_000_000:.1f} MB), SHA256 verified")
    except ModelSetupError as exc:
        parser.exit(1, f"{exc}\n")
