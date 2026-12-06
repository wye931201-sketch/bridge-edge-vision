"""Replay two already calibrated ONNX models at their actual operating points."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.paths import location
from bridge_edge.runtime.engine import Detector
from bridge_edge.runtime.inspection import BridgeInspector
from bridge_edge.utils import read_json, sha256, utc_now, write_json
from evaluate_recheck import record, samples, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--baseline-tag", required=True)
    args = parser.parse_args()
    if any(not tag.replace("-", "").isalnum() for tag in (args.tag, args.baseline_tag)):
        raise ValueError("Use simple evaluation tags")
    artifacts = ROOT / "artifacts/experiments"
    reports = location("reports")
    selection = read_json(artifacts / f"{args.tag}-selection.json")
    confirmation = read_json(artifacts / f"holdout-{args.tag}.json")
    manifest = location("prepared") / "holdout-v1/manifest.json"
    if (confirmation.get("passed") is not True or confirmation["holdout_manifest_sha256"] != sha256(manifest)
            or confirmation["selection_weights_sha256"] != selection["weights"]["sha256"]):
        raise ValueError("The holdout replay must match the locked model and its split")
    evaluations = {}
    for label, tag in (("baseline", args.baseline_tag), ("candidate", selection["run_name"])):
        calibration = read_json(reports / f"deployed-evaluation-{tag}.json")
        graph = location("models") / calibration["weights"]
        weights = confirmation["evaluations"][len(evaluations)]["weights"]
        if (graph.with_suffix(".pt").name != weights["filename"]
                or sha256(graph.with_suffix(".pt")) != weights["sha256"]
                or sha256(graph) != calibration["weights_sha256"]):
            raise ValueError("Use the verified graph of the same checkpoint")
        model = BridgeInspector(Detector(graph, device="cpu"))
        if model.profile != calibration["inspection_profile"] or model.calibrated_confidence != calibration["confidence"]:
            raise ValueError("The deployment calibration changed")
        evaluations[label] = {"model": model, "records": []}
    for index, (name, image, truth) in enumerate(samples(manifest, False), 1):
        for entry in evaluations.values():
            if index == 1:
                entry["model"].predict(image)
            result = entry["model"].predict(image)
            entry["records"].append(record(name, truth, result))
    result = {"created_utc": utc_now(), "passed": True, "holdout_manifest_sha256": sha256(manifest),
              "scope": "fixed deployment thresholds chosen on validation; repeated same-source holdout",
              "evaluations": {label: {"weights_sha256": entry["model"].weights_sha256,
                                      "confidence": entry["model"].calibrated_confidence, **summarize(entry["records"])}
                              for label, entry in evaluations.items()}}
    filename = f"holdout-deployment-{args.tag}.json"
    write_json(artifacts / filename, result)
    write_json(reports / filename, {**result, "records": {label: row["records"] for label, row in evaluations.items()}})
    print({label: row["detection"]["micro"] for label, row in result["evaluations"].items()}, flush=True)


if __name__ == "__main__":
    main()
