"""Run all three frozen-parent continuations with the same declared recipe."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.paths import location
from bridge_edge.refinement import VARIANTS, continue_training
from bridge_edge.utils import read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="configs/refinement.json")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["repvit-amsf", "repvit", "yolov8n"])
    parser.add_argument("--resume", action="store_true", help="resume the unfinished run for this tag")
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum() or len(set(args.variants)) != len(args.variants):
        raise ValueError("Use a simple tag and list each model once")
    recipe = read_json(args.recipe)
    progress = {"created_utc": utc_now(), "status": "running", "recipe": recipe,
                "variants": args.variants, "experiments": [], "independent_test_evaluated": False}
    progress_path = location("reports") / (args.tag + "-comparison.json")
    if args.resume:
        progress = read_json(progress_path)
        if progress["recipe"] != recipe or progress["variants"] != args.variants:
            raise ValueError("Resume with the original comparison recipe and variants")
    elif progress_path.exists():
        raise FileExistsError("Choose a new comparison tag to preserve existing records")
    completed = {record["architecture"]: record for record in progress["experiments"]}
    progress["status"] = "running"
    for key in ("error", "error_type", "finished_utc"):
        progress.pop(key, None)
    write_json(progress_path, progress)
    for variant in args.variants:
        current = deepcopy(recipe)
        current["variant"] = variant
        name = args.tag + "-" + variant
        if variant in completed:
            record = completed[variant]
            weights = location("models") / record["weights"]["filename"]
            if record["status"] != "passed" or record["configuration"] != current or sha256(weights) != record["weights"]["sha256"]:
                raise ValueError("Completed comparison result changed: " + name)
            continue
        progress["active_run"] = name
        write_json(progress_path, progress)
        try:
            result = continue_training(current, name, args.device,
                                       resume=args.resume and (location("runs") / name).is_dir())
        except (Exception, KeyboardInterrupt) as error:
            progress.update({"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                             "error_type": type(error).__name__, "error": str(error)})
            write_json(progress_path, progress)
            raise
        progress["experiments"].append(result)
        write_json(progress_path, progress)
        print("COMPLETED_VARIANT", variant, result["metrics"]["aggregate"], flush=True)
    progress.update({"status": "passed", "active_run": None, "finished_utc": utc_now()})
    write_json(progress_path, progress)
    print("COMPARISON_COMPLETE", progress_path, flush=True)


if __name__ == "__main__":
    main()
