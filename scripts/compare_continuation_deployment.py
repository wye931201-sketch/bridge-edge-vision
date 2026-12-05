"""Compare the selected continuation with the current ONNX operating point."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.evaluation import match_detections
from bridge_edge.paths import location
from bridge_edge.utils import read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--baseline-tag", default="single-session-cpu8")
    args = parser.parse_args()
    if any(not tag.replace("-", "").isalnum() for tag in (args.tag, args.baseline_tag)):
        raise ValueError("Use simple evaluation tags")

    reports = location("reports")
    artifacts = ROOT / "artifacts/experiments"
    selection = read_json(artifacts / f"{args.tag}-selection.json")
    old, new = [read_json(reports / f"deployed-evaluation-{tag}.json")
                for tag in (args.baseline_tag, selection["run_name"])]
    previous_selection = read_json(artifacts / "refinement_selection.json")
    holdout = read_json(artifacts / f"holdout-{args.tag}.json")
    if (holdout["passed"] is not True or holdout["images"] != 128
            or [row["weights"]["sha256"] for row in holdout["evaluations"]]
            != [x["weights"]["sha256"] for x in (previous_selection, selection)]):
        raise ValueError("Held-out replay does not use the locked selections")
    if old["dataset_manifest_sha256"] != new["dataset_manifest_sha256"] or old["runtime"] != new["runtime"]:
        raise ValueError("ONNX evaluations should use the same validation data and CPU settings")
    for row, lock in ((old, previous_selection), (new, selection)):
        graph = location("models") / row["weights"]
        if (Path(lock["weights"]["filename"]).with_suffix(".onnx").name != graph.name
                or sha256(graph.with_suffix(".pt")) != lock["weights"]["sha256"]
                or sha256(graph) != row["weights_sha256"]):
            raise ValueError("ONNX replay did not use a verified counterpart of the locked weights")

    recovered = {"first_pass_empty": 0, "positive_images": 0, "images_with_match": 0,
                 "matched_boxes": 0, "unmatched_boxes": 0, "negative_images_with_candidates": 0}
    for baseline, candidate in zip(old["records"], new["records"], strict=True):
        truth = baseline["ground_truth"]
        if (baseline["image"], truth) != (candidate["image"], candidate["ground_truth"]):
            raise ValueError("Image records are not aligned")
        if baseline["detections"]:
            continue
        recovered["first_pass_empty"] += 1
        recovered["positive_images"] += bool(truth)
        matched = match_detections(candidate["detections"], truth)
        recovered["images_with_match"] += bool(matched["matches"])
        recovered["matched_boxes"] += len(matched["matches"])
        recovered["unmatched_boxes"] += len(matched["false_positive_indices"])
        recovered["negative_images_with_candidates"] += not truth and bool(candidate["detections"])

    held_old, held_new = [row["metrics"]["aggregate"] for row in holdout["evaluations"]]
    map_key = "metrics/mAP50-95(B)"
    val_old, val_new = [row["metrics"]["aggregate"][map_key] for row in (previous_selection, selection)]
    old_f1, new_f1 = [row["metrics"]["micro"]["f1"] for row in (old, new)]
    decision = {"validation_map50_95_improved": val_new > val_old,
                "holdout_map50_95_improved": held_new[map_key] > held_old[map_key],
                "validation_deployment_f1_improved": new_f1 > old_f1}
    summary = {"created_utc": utc_now(), "passed": True, "tag": args.tag,
               "old": {key: value for key, value in old.items() if key != "records"},
               "candidate": {key: value for key, value in new.items() if key != "records"},
               "previously_empty_validation_images": recovered, "criteria": decision,
               "promotion_supported": all(decision.values())}
    filename = f"{args.tag}-deployment-comparison.json"
    write_json(reports / filename, summary)
    write_json(artifacts / filename, summary)
    print("DEPLOYMENT_COMPARISON", decision, recovered, flush=True)


if __name__ == "__main__":
    main()
