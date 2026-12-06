"""Create a larger training set for the exact same validation experiment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bridge_edge.data.coverage import prepare_coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="coverage-v1")
    parser.add_argument("--train-count", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare_coverage(args.profile, args.train_count, args.seed, args.workers)
