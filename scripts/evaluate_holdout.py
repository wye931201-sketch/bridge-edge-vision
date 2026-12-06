"""Evaluate a locked selection and a recorded baseline on the held-out photos."""
import argparse
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.paths import location
from bridge_edge.taxonomy import NAMES
from bridge_edge.utils import read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True)
    parser.add_argument("--profile", default="holdout-v1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--baseline-selection", type=Path, help="compare with an earlier recorded selection")
    parser.add_argument("--tag", help="archive a repeated evaluation under a new report name")
    args = parser.parse_args()
    if args.tag and not args.tag.replace("-", "").isalnum():
        raise ValueError("Use a simple evaluation tag")
    if args.baseline_selection and not args.tag:
        raise ValueError("Name the repeated evaluation to preserve earlier holdout evidence")
    selection = read_json(args.selection)
    pilot_hash = selection.get("pilot_manifest_sha256", selection["dataset_manifest_sha256"])
    manifest_path = location("prepared") / args.profile / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest["pilot_manifest_sha256"] != pilot_hash or selection["holdout_used_for_selection"]:
        raise ValueError("Holdout and predeclared model selection are inconsistent")
    if manifest["created_utc"] > selection["created_utc"]:
        raise ValueError("The holdout must be frozen before selecting the final detector")
    pilot = location("prepared") / "pilot/manifest.json"
    if sha256(pilot) != pilot_hash:
        raise ValueError("The pilot manifest changed")
    from bridge_edge.refinement import training_manifest
    fit_manifest = training_manifest(selection.get("dataset_profile", "pilot"), pilot)
    if sha256(fit_manifest) != selection["dataset_manifest_sha256"]:
        raise ValueError("The selected model's training manifest changed")
    records = read_json(fit_manifest)["records"]
    for key in ("source_path", "sha256", "prepared_sha256"):
        if {row[key] for row in records} & {row[key] for row in manifest["records"]}:
            raise ValueError(f"Holdout overlaps the pilot data by {key}")
    data_path = manifest_path.parent / "dataset.yaml"
    data = yaml.safe_load(data_path.read_text("utf-8"))
    val = (Path(data["path"]) / data["val"]).resolve()
    if val != manifest_path.parent / "images/val" or data["names"] != NAMES:
        raise ValueError("Holdout dataset settings changed")
    files = {path.resolve() for path in val.glob("*.jpg")}
    if files != {(manifest_path.parent / item["image"]).resolve() for item in manifest["records"]}:
        raise ValueError("Holdout directory contains a different set of images")
    for item in manifest["records"]:
        if sha256(manifest_path.parent / item["image"]) != item["prepared_sha256"] or sha256(manifest_path.parent / item["label"]) != item["label_sha256"]:
            raise ValueError("Frozen holdout bytes changed")
    from bridge_edge.models.registry import configure_runtime, load_detector
    configure_runtime()
    from bridge_edge.training import _metrics
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    baseline = read_json(ROOT / "artifacts/experiments/pilot_results.json")["experiments"][0]
    old_label, old_size = "original_yolov8n", baseline["image_size"]
    if args.baseline_selection:
        baseline = read_json(args.baseline_selection)
        if baseline.get("pilot_manifest_sha256", baseline["dataset_manifest_sha256"]) != pilot_hash:
            raise ValueError("The previous and current selections must use the same data version")
        old_label, old_size = "previous_refinement_selection", baseline["configuration"]["imgsz"]
    filename = f"holdout-{args.tag}.json" if args.tag else "refinement_holdout.json"
    scope = "repeated same-source holdout, kept out of training; prior evaluations exist" if args.tag else "image-level same-source holdout"
    report = {"created_utc": utc_now(), "passed": False, "holdout_manifest_sha256": sha256(manifest_path),
              "images": len(manifest["records"]), "selection_weights_sha256": selection["weights"]["sha256"],
              "selection_created_utc": selection["created_utc"], "evaluations": [],
              "selection_changed_after_holdout": False, "scope": scope,
              "evaluation_runtime": {"torch": torch.__version__, "device": args.device, "tf32": False}}
    for label, weights, size in ((old_label, baseline["weights"], old_size),
                                 ("locked_refined_selection", selection["weights"], selection["configuration"]["imgsz"])):
        path = location("models") / weights["filename"]
        if sha256(path) != weights["sha256"]:
            raise ValueError("Locked model bytes changed")
        detector = load_detector(path)
        metrics = detector.val(data=str(data_path), imgsz=size,
                               device=args.device, workers=0, batch=4, plots=False,
                               project=str(location("runs") / (args.tag or "holdout-evaluation")),
                               name=label, exist_ok=False)
        report["evaluations"].append({"label": label, "weights": weights, "image_size": size, "metrics": _metrics(metrics)})
        write_json(location("reports") / filename, report)
        del detector
    report["passed"] = True
    write_json(location("reports") / filename, report)
    write_json(ROOT / "artifacts/experiments" / filename, report)
    print(report)


if __name__ == "__main__":
    main()
