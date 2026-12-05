"""Reserve unseen source-validation images without changing the pilot split."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from urllib.request import getproxies

import httpx
from PIL import Image
import yaml

from .data.audit import difference_hash
from .data.download import _fetch, _file_index, _safe_relative, _url, _verify_image, metadata, source_spec
from .data.prepare import _copy_image, convert_box
from .paths import location
from .taxonomy import NAMES, SOURCE_TO_ID
from .utils import read_json, sha256, stable_order, utc_now, write_json


def holdout_candidates(samples, excluded_paths, seed):
    available = {sample["filepath"]: sample for sample in samples
                 if "validation" in sample.get("tags", []) and sample["filepath"] not in excluded_paths}
    return [available[name] for name in stable_order(available, seed)]


def prepare_holdout(count=128, seed=20261118, profile="holdout-v1"):
    if not 1 <= count <= 512 or not profile.replace("-", "").isalnum():
        raise ValueError("Choose a simple holdout name and 1–512 images")
    pilot = location("prepared") / "pilot/manifest.json"
    pilot_hash = sha256(pilot)
    destination = location("prepared") / profile
    manifest_path = destination / "manifest.json"
    if manifest_path.is_file():
        existing = read_json(manifest_path)
        if (existing["pilot_manifest_sha256"], existing["requested_count"], existing["seed"]) != (pilot_hash, count, seed):
            raise FileExistsError("An existing holdout uses different frozen inputs")
        for item in existing["records"]:
            if sha256(destination / item["image"]) != item["prepared_sha256"] or sha256(destination / item["label"]) != item["label_sha256"]:
                raise ValueError("Frozen holdout inputs changed")
        return existing
    frozen = read_json(pilot)
    downloaded = read_json(location("raw") / "download_manifest.json")
    excluded = {item["source_path"] for item in downloaded["records"]}
    existing_hashes = {item["sha256"] for item in downloaded["records"]}
    # A conservative near-duplicate screen is a filter, not a manual certification.
    fingerprints = []
    for item in frozen["records"]:
        image_path = pilot.parent / item["image"]
        if sha256(image_path) != item.get("prepared_sha256", item["sha256"]):
            raise ValueError("Pilot image bytes changed before holdout screening")
        fingerprints.append(difference_hash(image_path))
    spec = source_spec()
    proxy = getproxies().get("https") or getproxies().get("http")
    with httpx.Client(proxy=proxy, follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as client:
        candidates = holdout_candidates(metadata(client), excluded, seed)
        index = _file_index(client, spec, [("val", sample) for sample in candidates])
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / "selection.json", {
            "created_utc": utc_now(), "pilot_manifest_sha256": pilot_hash, "seed": seed,
            "requested_count": count, "ranked_candidates": [s["filepath"] for s in candidates],
            "selection": "hash-ranked unused source validation files; no model outputs or scores are read",
            "screen": "exclude exact duplicates, non-identity EXIF, and dHash distance <= 2 to pilot or accepted holdout",
        })
        records, skipped, class_counts = [], [], Counter()
        raw = location("raw") / profile
        def acquire(sample):
            source = raw / _safe_relative(sample["filepath"])
            if not source.is_file():
                entry = index[sample["filepath"]]
                # Separate pools prevent redirected CDN requests from starving
                # each other when the operating system uses an HTTP proxy.
                with httpx.Client(proxy=proxy, follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as transfer:
                    _fetch(transfer, _url(spec, sample["filepath"]), source, (entry.get("lfs") or {}).get("oid"))
            return source

        # Only eight requests can be ahead of deterministic selection. Completion
        # order never changes which photographs are accepted.
        pool = ThreadPoolExecutor(max_workers=4)
        pending = {i: pool.submit(acquire, sample) for i, sample in enumerate(candidates[:8])}
        try:
            for position, sample in enumerate(candidates):
                relative = _safe_relative(sample["filepath"])
                source = pending.pop(position).result()
                ahead = position + 8
                if ahead < len(candidates):
                    pending[ahead] = pool.submit(acquire, candidates[ahead])
                entry = index[sample["filepath"]]
                verified = _verify_image(source, sample, entry)
                with Image.open(source) as image:
                    orientation = image.getexif().get(274, 1)
                fingerprint = difference_hash(source)
                reason = ("exact_duplicate" if verified["sha256"] in existing_hashes else
                          "non_identity_exif" if orientation != 1 else
                          "automatic_near_duplicate_candidate" if any((fingerprint ^ value).bit_count() <= 2 for value in fingerprints) else None)
                if reason:
                    skipped.append({"image": sample["filepath"], "reason": reason})
                    continue
                labels = set()
                for item in (sample.get("od_ground_truth") or {}).get("detections", []):
                    if item["label"] not in SOURCE_TO_ID:
                        continue
                    box, _ = convert_box(item["bounding_box"], verified["width"], verified["height"])
                    if box is not None:
                        labels.add((SOURCE_TO_ID[item["label"]], *box))
                filename = relative.name
                image_path = destination / "images/val" / filename
                if image_path.exists():
                    payload = source.read_bytes()
                    if source.suffix.lower() in {".jpg", ".jpeg"} and not payload.endswith(b"\xff\xd9"):
                        end = payload.rfind(b"\xff\xd9")
                        if end < 0:
                            raise ValueError("JPEG has no end-of-image marker")
                        payload = payload[:end + 2]
                    if sha256(image_path) != hashlib.sha256(payload).hexdigest():
                        raise ValueError("Partially prepared holdout image changed")
                    integrity = {"prepared_sha256": sha256(image_path)}
                else:
                    integrity = _copy_image(source, image_path)
                label_path = destination / "labels/val" / (Path(filename).stem + ".txt")
                label_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.write_text("".join(f"{row[0]} " + " ".join(f"{v:.8f}" for v in row[1:]) + "\n" for row in sorted(labels)), "utf-8")
                for row in labels:
                    class_counts[NAMES[row[0]]] += 1
                records.append({"source_path": sample["filepath"], "sha256": verified["sha256"],
                                "source_git_oid": entry["oid"], "width": verified["width"], "height": verified["height"],
                                **integrity, "image": image_path.relative_to(destination).as_posix(),
                                "label": label_path.relative_to(destination).as_posix(), "label_sha256": sha256(label_path),
                                "target_boxes": len(labels)})
                existing_hashes.add(verified["sha256"])
                fingerprints.append(fingerprint)
                print(f"Frozen holdout: {len(records)}/{count}", flush=True)
                if len(records) == count:
                    break
        finally:
            for future in pending.values():
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
    if len(records) != count:
        raise RuntimeError("Not enough unused eligible source-validation photographs")
    yaml_path = destination / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump({"path": str(destination.resolve()),
                                       "train": str((pilot.parent / "images/train").resolve()),
                                       "val": "images/val", "names": NAMES}, allow_unicode=True, sort_keys=False), "utf-8")
    manifest = {"created_utc": utc_now(), "profile": profile, "pilot_manifest_sha256": pilot_hash,
                "requested_count": count, "seed": seed, "source": spec, "records": records,
                "class_box_counts": dict(class_counts), "skipped": skipped,
                "selection_sha256": sha256(destination / "selection.json"),
                "purpose": "post-selection evaluation only; never used for training or model selection in this round",
                "limitations": "same source validation split; bridge identity and capture-session independence are unverified; near-duplicate screening is automatic"}
    write_json(manifest_path, manifest)
    return manifest
