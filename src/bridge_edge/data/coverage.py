"""Extend the training split while carrying forward the original evaluation photographs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
from urllib.request import getproxies

import httpx
from PIL import Image
import yaml

from .audit import audit_dataset, difference_hash
from .download import _fetch, _file_index, _safe_relative, _url, _verify_image, metadata, source_spec
from .prepare import convert_box, prepare_dataset
from ..paths import location
from ..taxonomy import SOURCE_TO_ID
from ..utils import read_json, sha256, stable_order, utc_now, write_json


# Allocate candidates by the availability of the rarer source labels before filling
# the remaining image budget with a deterministic sample of the original train split.
QUOTAS = {"Rockpocket": 140, "ExposedRebars": 190, "Crack": 310, "Spalling": 275, "Rust": 275, "background": 75}


def ranked_candidates(samples, excluded, budget, seed):
    train = {row["filepath"]: row for row in samples if "train" in row.get("tags", ()) and
             not set(row["tags"]) & {"validation", "testdev", "testchallenge"} and row["filepath"] not in excluded}
    ordered = stable_order(train, seed)
    labels = {}
    for path in ordered:
        item = train[path]
        dimensions = item["metadata"]
        labels[path] = {row["label"] for row in (item.get("od_ground_truth") or {}).get("detections", ())
                        if row["label"] in SOURCE_TO_ID
                        and convert_box(row["bounding_box"], dimensions["width"], dimensions["height"])[0] is not None}
        if not labels[path]:
            labels[path].add("background")
    selected = {}
    counts = Counter()
    for label, quota in QUOTAS.items():
        for path in ordered:
            if counts[label] >= round(quota * budget / 1034) or len(selected) >= budget:
                break
            if path not in selected and label in labels[path]:
                selected[path] = train[path]
                counts.update(labels[path])
    return list(selected.values()) + [train[path] for path in ordered if path not in selected]


def verify_frozen_splits(pilot, coverage):
    """The expanded profile may add training rows, while the original rows must match."""
    def fingerprint(record):
        return tuple(record[key] for key in ("split", "source_path", "sha256", "prepared_sha256", "label_sha256"))

    old = {fingerprint(row) for row in pilot["records"]}
    new = {fingerprint(row) for row in coverage["records"]}
    if not old <= new or {row for row in old if row[0] == "val"} != {row for row in new if row[0] == "val"}:
        raise ValueError("Expanded data changed a frozen training or validation record")
    if any(row["split"] != "train" or row.get("source_split") != "train"
           for row in coverage["records"] if fingerprint(row) not in old):
        raise ValueError("Additions must come from the original training split")


def _download_additions(candidates, needed, workers, existing_hashes, evaluation_fingerprints):
    proxy = getproxies().get("https") or getproxies().get("http")
    spec = source_spec()
    raw = location("raw")
    with httpx.Client(proxy=proxy, follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as client:
        index = _file_index(client, spec, [("train", sample) for sample in candidates])

    def acquire(sample):
        path = sample["filepath"]
        entry = index[path]
        target = raw / _safe_relative(path)
        if not target.is_file():
            with httpx.Client(proxy=proxy, follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as transfer:
                _fetch(transfer, _url(spec, path), target, (entry.get("lfs") or {}).get("oid"))
        verified = _verify_image(target, sample, entry)
        with Image.open(target) as opened:
            orientation = opened.getexif().get(274, 1)
        photo = target.read_bytes()
        end = photo.rfind(b"\xff\xd9") if target.suffix.lower() in {".jpg", ".jpeg"} else -1
        prepared = hashlib.sha256(photo[:end + 2] if end >= 0 else photo).hexdigest()
        labels = {region["label"] for region in (sample.get("od_ground_truth") or {}).get("detections", [])}
        return ({"source_path": path, "split": "train", "source_split": "train", **verified,
                 "source_git_oid": entry["oid"], "source_labels": sorted(labels)}, prepared,
                orientation, difference_hash(target))

    accepted, rejected = [], Counter()
    start = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while start < len(candidates) and len(accepted) < needed:
            batch = candidates[start:start + min(workers * 3, needed - len(accepted))]
            start += len(batch)
            for row, prepared, orientation, difference in pool.map(acquire, batch):
                reason = ("exact_duplicate" if row["sha256"] in existing_hashes or prepared in existing_hashes else
                          "non_identity_exif" if orientation != 1 else
                          "similar_to_evaluation" if any((difference ^ other).bit_count() <= 2 for other in evaluation_fingerprints) else None)
                if reason:
                    rejected[reason] += 1
                else:
                    accepted.append(row)
                    existing_hashes.update((row["sha256"], prepared))
            print(f"Verified additional training photographs {len(accepted)}/{needed}", flush=True)
            if len(accepted) == needed:
                return accepted, dict(rejected)
    raise RuntimeError("The source train split did not supply enough verified additions")


def prepare_coverage(profile="coverage-v1", train_count=1800, seed=2026, workers=12):
    if not profile.replace("-", "").isalnum() or profile in {"pilot", "holdout-v1"} or not 1 <= workers <= 16:
        raise ValueError("Choose a new data profile and 1–16 download workers")
    prepared = location("prepared")
    pilot_path, holdout_path = prepared / "pilot/manifest.json", prepared / "holdout-v1/manifest.json"
    pilot, holdout = read_json(pilot_path), read_json(holdout_path)
    baseline_count = sum(row["split"] == "train" for row in pilot["records"])
    needed = train_count - baseline_count
    if needed < 1 or holdout["pilot_manifest_sha256"] != sha256(pilot_path):
        raise ValueError("Use one frozen pilot and its matching holdout, with additional training images")
    provenance = {"pilot_manifest_sha256": sha256(pilot_path), "holdout_manifest_sha256": sha256(holdout_path),
                  "requested_train": train_count, "seed": seed, "quotas": QUOTAS}
    destination = prepared / profile
    download = location("raw") / f"download-{profile}.json"
    if destination.exists() and not (destination / "manifest.json").is_file():
        raise FileExistsError("This profile directory already contains untracked data")
    if download.is_file():
        downloaded = read_json(download)
        if downloaded["coverage_provenance"] != provenance:
            raise ValueError("This profile was downloaded with a different recipe")
    else:
        records, fingerprints, hashes = [], [], set()
        for path, manifest in ((pilot_path, pilot), (holdout_path, holdout)):
            for row in manifest["records"]:
                image = path.parent / row["image"]
                label = path.parent / row["label"]
                if sha256(image) != row["prepared_sha256"] or sha256(label) != row["label_sha256"]:
                    raise ValueError("A frozen dataset file changed")
                hashes.update((row["sha256"], row["prepared_sha256"]))
                if row.get("split") != "train":
                    fingerprints.append(difference_hash(image))
                if path == pilot_path:
                    records.append(row)
        excluded = {row["source_path"] for row in records + holdout["records"] + pilot["quarantined"]}
        samples = ranked_candidates(metadata(), excluded, needed, seed)
        additions, rejected = _download_additions(samples, needed, workers, hashes, fingerprints)
        downloaded = {"created_utc": utc_now(), "scope": profile, "source": source_spec(), "seed": seed,
                      "selection": "original train only, metadata coverage quotas plus hash-ranked fill",
                      "coverage_provenance": provenance, "excluded": rejected, "records": records + additions}
        write_json(download, downloaded)

    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix=".coverage-", dir=prepared) as directory:
            stage = Path(directory) / profile
            report = prepare_dataset(profile, download_manifest=download, destination=stage)
            verify_frozen_splits(pilot, report)
            if sum(row["split"] == "train" for row in report["records"]) != train_count:
                raise ValueError("Prepared training count differs from the download receipt")
            yaml_path = stage / "dataset.yaml"
            settings = yaml.safe_load(yaml_path.read_text("utf-8"))
            yaml_path.write_text(yaml.safe_dump({**settings, "path": str(destination.resolve())}, sort_keys=False), "utf-8")
            stage.rename(destination)
    report = read_json(destination / "manifest.json")
    if report["download_manifest_sha256"] != sha256(download):
        raise ValueError("The coverage profile differs from its download receipt")
    verify_frozen_splits(pilot, report)
    audit = audit_dataset(profile)
    if not audit["passed"]:
        raise ValueError("The expanded data did not pass the annotation and file audit")
    print(f"Training audit {audit['stats']['train']}", flush=True)
    return report
