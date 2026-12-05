"""Validate a crack auxiliary on all images, including images without cracks."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.crack_segmentation import CrackSegmenter, component_detections, replace_crack_candidates, select_auxiliary
from bridge_edge.evaluation import detections_at_threshold, summarize_detection_records
from bridge_edge.paths import location
from bridge_edge.runtime.engine import decode_image, latest_weights
from bridge_edge.runtime.inspection import AUXILIARY_EVIDENCE
from bridge_edge.utils import read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", help="match an archived inference-profile evaluation")
    parser.add_argument("--weights", help="explicit graph corresponding to the cached predictions")
    parser.add_argument("--install", action="store_true", help="make the completed selection available to this model")
    args = parser.parse_args()
    if args.tag and not args.tag.replace("-", "").isalnum():
        raise ValueError("Use a simple evaluation tag")
    suffix = "-" + args.tag if args.tag else ""
    comparison = read_json(location("reports") / ("inference_profile_comparison" + suffix + ".json"))
    baseline = read_json(location("reports") / ("inference-profile-legacy" + suffix + ".json"))
    chosen = comparison["selected_profile"]
    detector = read_json(location("reports") / ("inference-profile-" + chosen + suffix + ".json"))
    manifest = location("prepared") / "pilot/manifest.json"
    if detector["dataset_manifest_sha256"] != sha256(manifest):
        raise ValueError("Cached detector evaluation belongs to another dataset")
    current_weights = sha256(Path(args.weights) if args.weights else latest_weights().with_suffix(".onnx"))
    if baseline["weights_sha256"] != detector["weights_sha256"] or current_weights != detector["weights_sha256"]:
        raise ValueError("Cached evaluations belong to different model bytes")
    confidence = comparison["confidence"]
    if confidence < max(baseline["confidence"], detector["confidence"]):
        raise ValueError("Cached predictions did not retain the selected score range")
    baseline_records = detections_at_threshold(baseline["records"], confidence)
    detector_records = detections_at_threshold(detector["records"], confidence)
    entries = {Path(item["image"]).name: item for item in read_json(manifest)["records"] if item["split"] == "val"}
    segmenter = CrackSegmenter()
    settings = [(threshold, area, fill, mode) for threshold in (.4, .55, .7, .85)
                for area in (64, 128, 256, 512, 1024) for fill in (.25, .6, 1.) for mode in ("replace", "union")]
    records = {str(setting): [] for setting in settings}
    cache = location("cache") / ("crack-probability-rgb-resize-v1-" + segmenter.weights_sha256)
    cache.mkdir(exist_ok=True)
    for index, record in enumerate(detector_records, 1):
        entry = entries[record["image"]]
        source = location("raw") / entry["source_path"]
        if sha256(source) != entry["sha256"]:
            raise ValueError("Source image changed")
        image = decode_image(source.read_bytes())
        cached = cache / (entry["sha256"] + ".npy")
        probability = np.load(cached, allow_pickle=False) if cached.is_file() else segmenter.probability(image)
        if not cached.exists():
            np.save(cached, probability, allow_pickle=False)
        threshold_boxes = {threshold: component_detections(probability, image.shape, threshold, 1,
                                                         min_score=comparison["confidence"])
                           for threshold in (.4, .55, .7, .85)}
        for threshold, area, fill, mode in settings:
            detections = [d for d in threshold_boxes[threshold] if d["native_mask_area"] >= area and d["native_fill_ratio"] <= fill]
            auxiliary = {"detections": detections, "finding_count": len(detections), "total_latency_ms": 0}
            result = replace_crack_candidates(record, auxiliary, mode=mode)
            records[str((threshold, area, fill, mode))].append({"image": record["image"], "detections": result["detections"],
                                                    "ground_truth": record["ground_truth"]})
        if index % 10 == 0 or index == len(detector_records):
            print(f"crack auxiliary: {index}/{len(detector_records)}", flush=True)
    candidates = []
    for threshold, area, fill, mode in settings:
        summary = summarize_detection_records(records[str((threshold, area, fill, mode))])
        summary.update({"probability_threshold": threshold, "min_native_area": area, "max_fill_ratio": fill, "fusion_mode": mode})
        candidates.append(summary)
    legacy = summarize_detection_records(baseline_records)
    detector_summary = summarize_detection_records(detector_records)
    best = select_auxiliary(candidates, legacy, detector_summary)
    report = {"created_utc": utc_now(), "passed": True, "enabled": best is not None,
              "dataset_manifest_sha256": sha256(manifest), "bridge_weights_sha256": detector["weights_sha256"],
              "auxiliary_weights_sha256": segmenter.weights_sha256, "base_profile": chosen,
              "legacy_summary": legacy, "detector_only_summary": detector_summary, "candidates": candidates,
              "selected": best, "confidence": comparison["confidence"],
              "selection_metric": "highest validation crack F1; micro F1 and crack precision must preserve both legacy and the selected detector-only plan; crack F1 must improve both",
              "evaluation_scope": "fixed pilot validation boxes at IoU 0.5; tuning, not independent test or segmentation mIoU",
              "model_origin": "single upstream ResNet34 U-Net seed42; not trained here and not the six-model ensemble"}
    write_json(location("reports") / ("crack_auxiliary_evaluation" + suffix + ".json"), report)
    compact = [{key: val for key, val in item.items() if key not in {"scope", "per_class"}} |
               {"crack": item["per_class"]["crack"]} for item in candidates]
    write_json(ROOT / ("artifacts/experiments/crack_auxiliary" + suffix + ".json"), {**report, "candidates": compact})
    if args.install:
        write_json(location("reports") / f"{AUXILIARY_EVIDENCE}-{current_weights}.json", report)
    print("AUXILIARY_ENABLED", report["enabled"], best and best["micro"])


if __name__ == "__main__":
    main()
