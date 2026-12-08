"""Reproducible OCR evaluation on annotated menu crops. No result cache or network."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter
import unicodedata

from services.model_files import MODEL_DIR, VIETOCR_MODEL_DIR
from services.ocr_service import (
    ENGINE_LABELS,
    ENGINE_TESSERACT,
    ENGINE_VIETOCR,
    create_ocr_service,
    draw_detections,
)
from utils.image_utils import load_image

ROOT = Path(__file__).resolve().parent
ENGINE_DESCRIPTIONS = {
    ENGINE_TESSERACT: "Tesseract LSTM, vie tessdata_best, single text block",
    ENGINE_VIETOCR: "VietOCR Hybrid (Tesseract line detection + VietOCR vgg_seq2seq CPU)",
}


def normalized(text: str) -> str:
    # Keep case, accents, punctuation and prices; normalize only Unicode/spacing.
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(reference, hypothesis) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def text_metrics(reference: str, hypothesis: str) -> dict:
    expected, actual = normalized(reference), normalized(hypothesis)
    if not expected:
        raise ValueError("An evaluation reference must not be empty")
    characters = edit_distance(expected, actual)
    words = edit_distance(expected.split(), actual.split())
    return {
        "character_errors": characters, "reference_characters": len(expected),
        "cer": characters / len(expected),
        "word_errors": words, "reference_words": len(expected.split()),
        "wer": words / len(expected.split()),
    }


def _model_bytes(engine: str) -> int:
    total = 0
    tess_model = MODEL_DIR / "vie.traineddata"
    if tess_model.is_file():
        total += tess_model.stat().st_size
    if engine == ENGINE_VIETOCR:
        viet_model = VIETOCR_MODEL_DIR / "vgg_seq2seq.pth"
        if viet_model.is_file():
            total += viet_model.stat().st_size
    return total


def _evaluate_engine(engine: str, cases: list[dict], output_dir: Path, service_factory=create_ocr_service) -> dict:
    started = perf_counter()
    service = service_factory(engine)
    startup = perf_counter() - started
    records = []
    for case in cases:
        image = load_image((ROOT / case["image"]).read_bytes()).crop(case["crop"])
        result = service.extract_text(image)
        metrics = text_metrics(case["reference"], result.text)
        records.append({
            **case,
            "engine": engine,
            "hypothesis": result.text,
            **metrics,
            "seconds": result.seconds,
            "detected_lines": len(result.lines),
            "reference_lines": len(case["reference"].splitlines()),
        })
        draw_detections(image, result).save(output_dir / f"{case['id']}_{engine}.png")
        print(f"[{engine}] {case['id']}: CER {metrics['cer']:.1%}, WER {metrics['wer']:.1%}, {result.seconds:.3f}s", flush=True)
    return {
        "engine_id": engine,
        "engine_label": ENGINE_LABELS[engine],
        "engine": ENGINE_DESCRIPTIONS[engine],
        "model_bytes": _model_bytes(engine),
        "engine_startup_seconds": startup,
        "weighted_cer": sum(item["character_errors"] for item in records) / sum(item["reference_characters"] for item in records),
        "weighted_wer": sum(item["word_errors"] for item in records) / sum(item["reference_words"] for item in records),
        "mean_ocr_seconds": sum(item["seconds"] for item in records) / len(records),
        "cases": records,
    }


def run(cases_path: Path, output_dir: Path, *, engine: str = "all", service_factory=create_ocr_service) -> dict:
    if engine == "all":
        selected_engines = [ENGINE_TESSERACT, ENGINE_VIETOCR]
    elif engine in (ENGINE_TESSERACT, ENGINE_VIETOCR):
        selected_engines = [engine]
    else:
        raise ValueError(f"Unsupported engine option: {engine!r}")

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    engine_reports = {
        eng: _evaluate_engine(eng, cases, output_dir, service_factory=service_factory)
        for eng in selected_engines
    }

    comparison = []
    for index, case in enumerate(cases):
        row = {
            "id": case["id"],
            "reference_lines": len(case["reference"].splitlines()),
        }
        for eng in selected_engines:
            rec = engine_reports[eng]["cases"][index]
            row[f"{eng}_cer"] = rec["cer"]
            row[f"{eng}_wer"] = rec["wer"]
            row[f"{eng}_seconds"] = rec["seconds"]
            row[f"{eng}_detected_lines"] = rec["detected_lines"]
        comparison.append(row)

    report = {
        "scope": "Development pilot: four crops from two existing images; not an independent accuracy benchmark.",
        "engines_evaluated": selected_engines,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "engines": engine_reports,
        "comparison": comparison,
    }
    if len(selected_engines) == 1:
        sole = engine_reports[selected_engines[0]]
        report.update({
            "engine": sole["engine"],
            "model_bytes": sole["model_bytes"],
            "engine_startup_seconds": sole["engine_startup_seconds"],
            "weighted_cer": sole["weighted_cer"],
            "weighted_wer": sole["weighted_wer"],
            "mean_ocr_seconds": sole["mean_ocr_seconds"],
            "cases": sole["cases"],
        })

    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if len(selected_engines) > 1:
        fields = ["id", "reference_lines"]
        for eng in selected_engines:
            fields.extend([f"{eng}_cer", f"{eng}_wer", f"{eng}_seconds", f"{eng}_detected_lines"])
        rows_to_write = comparison
    else:
        fields = ["id", "engine", "cer", "wer", "seconds", "reference_lines", "detected_lines"]
        rows_to_write = engine_reports[selected_engines[0]]["cases"]

    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_to_write)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "evaluation/cases.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output/evaluation")
    parser.add_argument(
        "--engine",
        choices=("all", ENGINE_TESSERACT, ENGINE_VIETOCR),
        default="all",
        help="OCR engine(s) to evaluate: 'tesseract', 'vietocr', or 'all' for side-by-side comparison (default: all).",
    )
    args = parser.parse_args()
    report = run(args.cases, args.output, engine=args.engine)
    for eng in report["engines_evaluated"]:
        summary = report["engines"][eng]
        print(
            f"[{eng}] Weighted CER: {summary['weighted_cer']:.1%}; "
            f"weighted WER: {summary['weighted_wer']:.1%}; "
            f"mean OCR: {summary['mean_ocr_seconds']:.3f}s "
            f"(startup {summary['engine_startup_seconds']:.2f}s)"
        )
    print(f"Report and marked images: {args.output}")
