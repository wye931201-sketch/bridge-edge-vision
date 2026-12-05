"""Verify the selected CPU ONNX pipeline at its actual deployment threshold."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.evaluation import read_yolo_boxes, summarize_detection_records
from bridge_edge.paths import location
from bridge_edge.runtime.engine import Detector, decode_image
from bridge_edge.runtime.inspection import BridgeInspector
from bridge_edge.utils import read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        raise ValueError("Use a simple evaluation tag")
    export = read_json(args.weights.with_suffix(".export.json"))
    if args.weights.suffix != ".onnx" or export.get("passed") is not True:
        raise ValueError("Evaluate a verified ONNX export")
    manifest = location("prepared") / "pilot/manifest.json"
    records = sorted((row for row in read_json(manifest)["records"] if row["split"] == "val"),
                     key=lambda row: row["image"])
    inspector = BridgeInspector(Detector(args.weights, device="cpu"))
    if inspector.calibrated_confidence is None:
        raise ValueError("Install the model-specific validation calibration first")
    measurements = []
    for count, row in enumerate(records, start=1):
        source = location("raw") / row["source_path"]
        labels = manifest.parent / row["label"]
        if sha256(source) != row["sha256"] or sha256(labels) != row["label_sha256"]:
            raise ValueError("Validation image or label differs from the frozen manifest")
        image = decode_image(source.read_bytes())
        if count == 1:
            inspector.predict(image)
        result = inspector.predict(image)
        measurements.append({"image": source.name, "detections": result["detections"],
                             "ground_truth": read_yolo_boxes(labels, image.shape[1], image.shape[0]),
                             "latency_ms": result["total_latency_ms"], "views": result["tile_count"]})
        if count % 20 == 0:
            print(f"Deployment replay {count}/{len(records)}", flush=True)
    elapsed = [row["latency_ms"] for row in measurements]
    report = {"created_utc": utc_now(), "passed": True, "weights": inspector.path.name,
              "weights_sha256": inspector.weights_sha256, "graph_bytes": inspector.path.stat().st_size,
              "image_size": inspector.engine.image_size, "dataset_manifest_sha256": sha256(manifest),
              "inspection_profile": inspector.profile, "confidence": inspector.calibrated_confidence,
              "crack_auxiliary": {"enabled": inspector.segmenter is not None, "settings": inspector.crack_settings,
                                  "mode": inspector.crack_fusion if inspector.segmenter else None},
              "metrics": summarize_detection_records(measurements),
              "runtime": f"ONNX Runtime CPUExecutionProvider, {inspector.engine.onnx_threads} inference threads",
              "latency_ms": {"mean": float(np.mean(elapsed)), "p50": float(np.percentile(elapsed, 50)),
                             "p95": float(np.percentile(elapsed, 95))},
              "mean_views": float(np.mean([row["views"] for row in measurements])),
              "latency_scope": "pipeline on 160 validation images after one warm-up; excludes decode, file IO, model load and result-card saving",
              "independent_test_evaluated": False}
    filename = "deployed-evaluation-" + args.tag + ".json"
    write_json(location("reports") / filename, {**report, "records": measurements})
    write_json(ROOT / "artifacts/experiments" / filename, report)
    print(report["metrics"]["micro"], report["latency_ms"], flush=True)


if __name__ == "__main__":
    main()
