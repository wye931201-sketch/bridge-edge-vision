"""Verify completed fine-tuning runs and select a checkpoint before holdout review."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.paths import location
from bridge_edge.refinement import training_manifest, verified_parent
from bridge_edge.utils import read_json, sha256, utc_now, write_json


MAP50 = "metrics/mAP50(B)"
MAP = "metrics/mAP50-95(B)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        raise ValueError("Use a simple continuation tag")
    progress = read_json(location("reports") / f"{args.tag}-comparison.json")
    rows = progress["experiments"]
    if progress["status"] != "passed" or [row["architecture"] for row in rows] != progress["variants"]:
        raise ValueError("All declared runs must complete before selecting a detector")

    points = []
    for row in rows:
        architecture = row["architecture"]
        recipe = {**progress["recipe"], "variant": architecture}
        parent, parent_report, pilot = verified_parent(architecture, recipe["parent_stage"])
        manifest = training_manifest(recipe.get("dataset_profile", "pilot"), pilot)
        model = location("models") / row["weights"]["filename"]
        run = location("runs") / row["run_name"]
        if (row["status"] != "passed" or row["configuration"] != recipe or row["parent"]["filename"] != parent.name
                or row["parent"]["sha256"] != parent_report["weights"]["sha256"] or sha256(model) != row["weights"]["sha256"]
                or row["dataset_manifest_sha256"] != sha256(manifest)
                or row["execution"]["completed_epochs"] != recipe["epochs"]
                or not row["execution"]["all_initial_tensors_verified"]):
            raise ValueError("Continuation does not match the declared recipe and verified model bytes")
        with (run / "results.csv").open(encoding="utf-8-sig", newline="") as handle:
            history = [{key.strip(): float(value) for key, value in raw.items() if value.strip()}
                       for raw in csv.DictReader(handle)]
        if [row["epoch"] for row in history] != list(range(1, recipe["epochs"] + 1)):
            raise ValueError("Incomplete training history")
        points.append({"run": run.name, "epochs": [{"epoch": int(epoch["epoch"]), "map50": epoch[MAP50],
                                                    "map50_95": epoch[MAP]} for epoch in history]})

    selected = max(rows, key=lambda row: (row["metrics"]["aggregate"][MAP], row["metrics"]["aggregate"][MAP50]))
    lock = {key: selected[key] for key in ("run_name", "architecture", "weights", "configuration",
                                          "dataset_manifest_sha256", "metrics")}
    if "dataset_profile" in selected:
        lock.update({key: selected[key] for key in ("dataset_profile", "pilot_manifest_sha256")})
    lock.update({"criterion": "fixed validation mAP50-95, then mAP50",
                 "holdout_used_for_selection": False})
    filename = f"{args.tag}-selection.json"
    directory = ROOT / "artifacts/experiments"
    candidates = (directory / filename, location("reports") / filename)
    existing = [read_json(path) for path in candidates if path.is_file()]
    for previous in existing:
        if {key: value for key, value in previous.items() if key != "created_utc"} != lock or previous != existing[0]:
            raise ValueError("A different locked selection already exists for this tag")
    lock["created_utc"] = existing[0]["created_utc"] if existing else utc_now()
    for path in candidates:
        if not path.exists():
            write_json(path, lock)
    write_json(directory / f"{args.tag}-results.json", {**progress, "selection": lock, "learning_curves": points})
    print("LOCKED_SELECTION", filename, selected["run_name"], selected["metrics"]["aggregate"], flush=True)


if __name__ == "__main__":
    main()
