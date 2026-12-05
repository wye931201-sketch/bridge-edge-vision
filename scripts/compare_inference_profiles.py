"""Evaluate every validation image before choosing a multiscale inference plan."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.evaluation import detections_at_threshold, read_yolo_boxes, summarize_detection_records
from bridge_edge.paths import location
from bridge_edge.runtime.engine import Detector, decode_image, latest_weights
from bridge_edge.runtime.inspection import BridgeInspector, PROFILE_EVIDENCE, PROFILES
from bridge_edge.utils import read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--confidence", type=float, default=.15)
    parser.add_argument("--sweep", type=float, nargs="+", help="evaluate additional score thresholds from one cached pass per profile")
    parser.add_argument("--install", action="store_true", help="make the completed calibration available to this model")
    parser.add_argument("--weights", help="explicit ONNX graph; defaults to the selected model")
    parser.add_argument("--tag", help="archive this evaluation without replacing historical evidence")
    args = parser.parse_args()
    if args.tag and not args.tag.replace("-", "").isalnum():
        raise ValueError("Use a simple evaluation tag")
    suffix = "-" + args.tag if args.tag else ""
    thresholds = sorted(set([args.confidence] + (args.sweep or [])))
    if any(not 0 < value < 1 for value in thresholds):
        raise ValueError("Use confidence thresholds between zero and one")
    capture_confidence = thresholds[0]
    manifest = location("prepared") / "pilot/manifest.json"
    entries = sorted((r for r in read_json(manifest)["records"] if r["split"] == "val"), key=lambda r: r["image"])
    engine = Detector(args.weights or latest_weights().with_suffix(".onnx"), device="cpu")
    results = []
    for profile in args.profiles:
        inspector = BridgeInspector(engine, profile, crack_mode="off")
        records = []
        for index, entry in enumerate(entries, 1):
            source = location("raw") / entry["source_path"]
            if sha256(source) != entry["sha256"]:
                raise ValueError("Validation source bytes changed")
            image = decode_image(source.read_bytes())
            result = inspector.predict(image, confidence=capture_confidence)
            labels = location("prepared") / "pilot" / entry["label"]
            if sha256(labels) != entry["label_sha256"]:
                raise ValueError("Validation label bytes changed")
            records.append({"image": source.name, "detections": result["detections"],
                            "ground_truth": read_yolo_boxes(labels, image.shape[1], image.shape[0]),
                            "latency_ms": result["total_latency_ms"], "passes": result["tile_count"]})
            if index % 10 == 0 or index == len(entries):
                write_json(location("reports") / ("inference_profile_progress" + suffix + ".json"),
                           {"profile": profile, "completed": index, "total": len(entries)})
                print(f"{profile}: {index}/{len(entries)}", flush=True)
        timings = [r["latency_ms"] for r in records]
        summaries = []
        for threshold in thresholds:
            summary = summarize_detection_records(detections_at_threshold(records, threshold))
            summaries.append({**summary, "profile": profile, "confidence": threshold,
                              "latency_ms_p50": float(np.median(timings)),
                              "mean_inference_passes": float(np.mean([r["passes"] for r in records]))})
        results.extend(summaries)
        write_json(location("reports") / ("inference-profile-" + profile + suffix + ".json"),
                   {"created_utc": utc_now(), "weights_sha256": engine.weights_sha256,
                    "dataset_manifest_sha256": sha256(manifest), "confidence": capture_confidence,
                    "summary": summaries[0], "records": records})
    best = max(results, key=lambda r: (r["micro"]["f1"], -r["latency_ms_p50"]))
    report = {"created_utc": utc_now(), "passed": True, "weights_sha256": engine.weights_sha256,
              "weights": engine.path.name, "image_size": engine.image_size,
              "dataset_manifest_sha256": sha256(manifest), "confidence": best["confidence"], "profiles": results,
              "confidence_sweep": thresholds if args.sweep else None,
              "latency_scope": "measured at the capture threshold during the sweep; excludes decode and saving",
              "selected_profile": best["profile"], "selection_metric": "micro F1 on the fixed validation subset",
              "independent_test_evaluated": False}
    write_json(location("reports") / ("inference_profile_comparison" + suffix + ".json"), report)
    write_json(ROOT / ("artifacts/experiments/inference_profiles" + suffix + ".json"), report)
    if args.install:
        write_json(location("reports") / f"{PROFILE_EVIDENCE}-{engine.weights_sha256}.json", report)
    print("SELECTED_PROFILE", best["profile"], best["confidence"], best["micro"])


if __name__ == "__main__":
    main()
