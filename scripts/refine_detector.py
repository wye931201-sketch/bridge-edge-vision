"""Run a tracked continuation without replacing historical pilot results."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.refinement import continue_training
from bridge_edge.utils import read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = continue_training(read_json(args.recipe), args.name, args.device, resume=args.resume)
    print("REFINEMENT_COMPLETE", result["run_name"], result["metrics"]["aggregate"], flush=True)


if __name__ == "__main__":
    main()
