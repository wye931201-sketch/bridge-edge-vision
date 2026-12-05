"""Replay the frozen recheck policy on validation and a disjoint same-source holdout."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.evaluation import match_detections, read_yolo_boxes, summarize_detection_records
from bridge_edge.paths import location
from bridge_edge.presentation import EXPECTED_LABELS
from bridge_edge.runtime.engine import Detector, decode_image
from bridge_edge.runtime.inspection import inspect_image
from bridge_edge.runtime.recheck import BASE_CONFIDENCE, Recheck, recheck_policy
from bridge_edge.utils import read_json, sha256, utc_now, write_json


def samples(manifest, pilot):
    root = manifest.parent
    rows = read_json(manifest)["records"]
    for row in sorted(rows, key=lambda item: item["image"]):
        if pilot and row["split"] != "val":
            continue
        photo = location("raw") / row["source_path"] if pilot else root / row["image"]
        expected_photo = row["sha256"] if pilot else row["prepared_sha256"]
        label = root / row["label"]
        if sha256(photo) != expected_photo or sha256(label) != row["label_sha256"]:
            raise ValueError("Image or label differs from the frozen manifest")
        image = decode_image(photo.read_bytes())
        yield photo.name, image, read_yolo_boxes(label, image.shape[1], image.shape[0])


def record(name, truth, result):
    return {"image": name, "ground_truth": truth, "detections": result["detections"],
            "latency_ms": result["total_latency_ms"], "views": result["tile_count"],
            "recheck": result.get("recheck")}


def summarize(rows):
    elapsed = [row["latency_ms"] for row in rows]
    p50, p95 = np.percentile(elapsed, [50, 95])
    return {"detection": summarize_detection_records(rows),
            "latency_ms": {"mean": float(np.mean(elapsed)), "p50": float(p50), "p95": float(p95)},
            "mean_views": float(np.mean([row["views"] for row in rows]))}


def empty_image_results(baseline, rechecked):
    output = {"first_pass_empty": 0, "positive_images": 0, "negative_images": 0,
              "new_candidate_images": 0, "images_with_match": 0, "negative_images_with_candidates": 0,
              "added_true_positives": 0, "added_false_positives": 0, "secondary_calls": 0}
    for first, second in zip(baseline, rechecked, strict=True):
        if first["detections"]:
            continue
        matched = match_detections(second["detections"], second["ground_truth"])
        output["first_pass_empty"] += 1
        output["positive_images"] += bool(second["ground_truth"])
        output["negative_images"] += not second["ground_truth"]
        output["new_candidate_images"] += bool(second["detections"])
        output["images_with_match"] += bool(matched["matches"])
        output["negative_images_with_candidates"] += not second["ground_truth"] and bool(second["detections"])
        output["added_true_positives"] += len(matched["matches"])
        output["added_false_positives"] += len(matched["false_positive_indices"])
        output["secondary_calls"] += any(stage["view"] == "repvit-amsf" for stage in second["recheck"]["stages"])
    return output


def replay(manifest, pilot, old, new, review_items):
    baseline, tuned_first_pass, rechecked, reviewed = [], [], [], []

    def first(engine, image):
        return inspect_image(engine, image, "global", BASE_CONFIDENCE)

    for index, (name, image, truth) in enumerate(samples(manifest, pilot), 1):
        if index == 1:
            first(old, image)
            initial = first(new.primary, image)
            # Warm both graphs even when the first image yields a candidate.
            new.predict(image, initial, review=True)
        if index % 2:
            before, initial = first(old, image), first(new.primary, image)
        else:
            initial, before = first(new.primary, image), first(old, image)
        if before["detections"] != initial["detections"]:
            raise ValueError(f"Thread change affects first-pass predictions on {name}")
        after = new.predict(image, initial)
        baseline.append(record(name, truth, before))
        tuned_first_pass.append(record(name, truth, initial))
        rechecked.append(record(name, truth, after))
        if name in review_items:
            item = review_items[name]
            review = new.predict(image, initial, review=True)
            expected = EXPECTED_LABELS[item["category"]]
            if initial["detections"] != item["detections"]:
                raise ValueError(f"The earlier gallery does not match the replayed first-pass predictions on {name}")
            category_candidates = [d for d in review["detections"] if d["label"] == expected]
            matched = match_detections(category_candidates, truth)
            reviewed.append({**record(name, truth, review), "number": item["number"],
                             "target_class_candidate": bool(category_candidates),
                             "target_class_matched": bool(matched["matches"])})
        if index % 32 == 0:
            print(f"{manifest.parent.name}: {index}", flush=True)
    if len(reviewed) != len(review_items):
        raise ValueError("The review list contains photos outside the validation manifest")
    summary = {"manifest_sha256": sha256(manifest), "baseline": summarize(baseline),
               "optimized_first_pass": summarize(tuned_first_pass), "conditional_recheck": summarize(rechecked),
               "empty_image_results": empty_image_results(baseline, rechecked)}
    if reviewed:
        before = {row["image"]: row for row in baseline}
        summary["targeted_review"] = {"images": len(reviewed),
                                     "target_class_candidates": sorted(row["number"] for row in reviewed if row["target_class_candidate"]),
                                     "target_class_matches": sorted(row["number"] for row in reviewed if row["target_class_matched"]),
                                     "baseline": summarize([before[row["image"]] for row in reviewed]),
                                     "review": summarize(reviewed)}
    return summary, {"baseline": baseline, "conditional_recheck": rechecked, "targeted_review": reviewed}


def eligible(summary):
    old = summary["baseline"]["detection"]["micro"]
    new = summary["conditional_recheck"]["detection"]["micro"]
    return new["recall"] > old["recall"] and new["f1"] > old["f1"] and new["precision"] >= old["precision"] - .02


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--secondary", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--review-from", type=Path)
    args = parser.parse_args()
    for weights in (args.weights, args.secondary):
        if weights.suffix != ".onnx" or read_json(weights.with_suffix(".export.json")).get("passed") is not True:
            raise ValueError("Use verified ONNX exports for both detectors")
    pilot = location("prepared") / "pilot/manifest.json"
    holdout = location("prepared") / "holdout-v1/manifest.json"
    holdout_manifest = read_json(holdout)
    if holdout_manifest["pilot_manifest_sha256"] != sha256(pilot):
        raise ValueError("Holdout was not generated for this pilot manifest")
    pilot_records = read_json(pilot)["records"]
    for key in ("source_path", "sha256", "prepared_sha256"):
        if {row[key] for row in pilot_records} & {row[key] for row in holdout_manifest["records"]}:
            raise ValueError(f"Holdout overlaps training or validation by {key}")
    old = Detector(args.weights, device="cpu", onnx_threads=4)
    new = Recheck(Detector(args.weights, device="cpu", onnx_threads=args.threads),
                  Detector(args.secondary, device="cpu", onnx_threads=args.threads))
    previous = read_json(args.review_from) if args.review_from else {}
    if previous and (previous["bridge_weights_sha256"] != old.weights_sha256
                     or previous["dataset_manifest_sha256"] != sha256(pilot)):
        raise ValueError("Review the previous gallery for this model and data version")
    review_items = {row["source_filename"]: row for row in previous.get("items", [])
                    if row["rendering"]["status"] in {"empty", "target_missed"}}
    locked_policy = recheck_policy()
    print(f"Frozen policy: {locked_policy}", flush=True)
    validation, val_records = replay(pilot, True, old, new, review_items)
    print(f"Validation empty-image results: {validation['empty_image_results']}", flush=True)
    confirmation, held_records = replay(holdout, False, old, new, {})
    approved = eligible(validation) and eligible(confirmation)
    report = {"created_utc": utc_now(), "passed": True, "weights": old.path.name,
              "weights_sha256": old.weights_sha256, "dataset_manifest_sha256": sha256(pilot),
              "secondary": {"filename": new.secondary.path.name, "sha256": new.secondary.weights_sha256,
                            "role": "RepViT with AMSF, verified ONNX export"},
              "policy": locked_policy, "automatic_enabled": approved,
              "automatic_gate": "Higher recall and F1, with precision loss at most 2 percentage points on both splits",
              "threads": {"baseline": 4, "tested": args.threads}, "runtime": "ONNX Runtime CPUExecutionProvider",
              "timing": "Alternating order, warmed sessions, same CPU and decoded images; excludes decoding, result cards, disk, HTTP",
              "holdout_scope": "128 same-source photos disjoint by paths and checked image hashes; bridge/site identity not known",
              "validation": validation, "same_source_holdout": confirmation}
    write_json(location("reports") / "recheck-replay.json",
               {**report, "records": {"validation": val_records, "same_source_holdout": held_records}})
    write_json(ROOT / "artifacts/experiments/recheck_replay.json", report)
    print(f"Holdout empty-image results: {confirmation['empty_image_results']}; automatic enabled: {approved}",
          flush=True)


if __name__ == "__main__":
    main()
