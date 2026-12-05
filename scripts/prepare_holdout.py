"""Lock an additional image-disjoint set before selecting the refined detector."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.holdout import prepare_holdout
from bridge_edge.utils import sha256, write_json
from bridge_edge.paths import location


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--profile", default="holdout-v1")
    args = parser.parse_args()
    record = prepare_holdout(args.count, args.seed, args.profile)
    path = location("prepared") / args.profile / "manifest.json"
    summary = {key: value for key, value in record.items() if key not in {"records", "skipped"}}
    summary.update({"images": len(record["records"]), "negative_images": sum(not x["target_boxes"] for x in record["records"]),
                    "skipped_images": len(record["skipped"]), "manifest_sha256": sha256(path)})
    write_json(ROOT / "artifacts/data/holdout_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
