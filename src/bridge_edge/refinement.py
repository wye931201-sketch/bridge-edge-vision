"""Verified continuation experiments; historical pilot evidence stays immutable."""
from copy import deepcopy
import csv
import hashlib
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np

from .paths import ROOT, location
from .utils import read_json, revision, sha256, utc_now, write_json


VARIANTS = ("yolov8n", "repvit", "repvit-amsf")


def validate_recipe(recipe):
    required = {"variant", "epochs", "imgsz", "batch", "seed", "lr0", "optimizer"}
    if required - recipe.keys() or recipe["variant"] not in VARIANTS:
        raise ValueError("Incomplete or unknown continuation recipe")
    if recipe["optimizer"] not in {"SGD", "AdamW"}:
        raise ValueError("Choose an explicit, reproducible optimizer")
    for key in ("epochs", "batch", "seed", "imgsz"):
        if isinstance(recipe[key], bool) or not isinstance(recipe[key], int) or recipe[key] < 1:
            raise ValueError("Training dimensions, epochs and seed must be positive integers")
    if recipe["imgsz"] % 32 or not 0 < recipe["lr0"] <= .1:
        raise ValueError("Use a stride-aligned image size and a finite, positive learning rate")
    if recipe.get("workers", 0) not in range(5) or recipe.get("cache", False) not in (False, "ram"):
        raise ValueError("Use zero to four workers and an explicit image cache policy")
    if recipe.get("parent_stage", "pilot") not in {"pilot", "refinement"}:
        raise ValueError("Choose a recorded pilot or refinement parent")
    profile = recipe.get("dataset_profile", "pilot")
    if not isinstance(profile, str) or not profile.replace("-", "").isalnum():
        raise ValueError("Choose a named dataset profile")
    close_mosaic = recipe.get("close_mosaic", min(10, recipe["epochs"]))
    if type(close_mosaic) is not int or not 0 <= close_mosaic <= recipe["epochs"]:
        raise ValueError("close_mosaic must be a count within the training budget")
    return deepcopy(recipe)


def state_fingerprint(model):
    """Hash every persistent tensor, including the detection head and BN state."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8") + b"\0" + str(array.dtype).encode() + b"\0")
        digest.update(str(array.shape).encode() + b"\0" + array.tobytes())
    return digest.hexdigest()


def training_losses(values):
    """Support both named losses and older tensor loss vectors."""
    def scalar(value):
        return float(value.detach().cpu()) if hasattr(value, "detach") else float(value)
    if isinstance(values, dict):
        return {str(name): scalar(value) for name, value in values.items()}
    return [scalar(value) for value in values]


def verified_parent(variant, stage="pilot"):
    pilot = read_json(ROOT / "artifacts/experiments/pilot_results.json")
    manifest = location("prepared") / "pilot/manifest.json"
    dataset_hash = sha256(manifest)
    if dataset_hash != pilot["dataset"]["manifest_sha256"]:
        raise ValueError("This continuation must use the frozen pilot data split")
    evidence = pilot
    if stage == "refinement":
        evidence = read_json(ROOT / "artifacts/experiments/refinement_results.json")
        if evidence.get("passed") is not True or evidence["dataset_manifest_sha256"] != dataset_hash:
            raise ValueError("The refinement evidence must match this data split")
    parent = next(item for item in evidence["experiments"] if item["architecture"] == variant)
    if stage == "refinement" and (parent["status"] != "passed"
                                  or parent["execution"]["completed_epochs"] != parent["configuration"]["epochs"]):
        raise ValueError("Use a completed refinement checkpoint")
    filename = parent["weights"]["filename"]
    if Path(filename).name != filename or not filename.endswith(".pt"):
        raise ValueError("The recorded parent must be a local checkpoint filename")
    path = location("models") / filename
    if sha256(path) != parent["weights"]["sha256"]:
        raise ValueError("The frozen parent checkpoint changed")
    return path, parent, manifest


def training_manifest(profile, pilot):
    """Use an audited expansion with exactly the same evaluation split as the parent."""
    if profile == "pilot":
        return pilot
    import yaml
    from .taxonomy import NAMES
    from .data.coverage import verify_frozen_splits
    root = location("prepared") / profile
    manifest = root / "manifest.json"
    audit = read_json(root / "audit.json")
    if audit.get("passed") is not True or audit["manifest_sha256"] != sha256(manifest):
        raise ValueError("The expanded training profile needs a matching audit")
    data = read_json(manifest)
    verify_frozen_splits(read_json(pilot), data)
    config = yaml.safe_load((root / "dataset.yaml").read_text("utf-8"))
    if config != {"path": str(root.resolve()), "train": "images/train", "val": "images/val", "names": NAMES}:
        raise ValueError("Expanded dataset YAML does not match its prepared split")
    return manifest


def _verify_resume(checkpoint, history, recipe, root):
    if not checkpoint.get("optimizer"):
        raise ValueError("The last checkpoint does not contain optimizer state")
    epoch = checkpoint["epoch"] + 1
    if not 0 < epoch < recipe["epochs"] or history != list(range(1, epoch + 1)):
        raise ValueError("The last checkpoint and epoch history must agree")
    saved = checkpoint["train_args"]
    for key in ("epochs", "imgsz", "batch", "seed", "lr0", "optimizer", "workers", "cache", "mosaic", "lrf", "close_mosaic"):
        if key in recipe and saved.get(key) != recipe[key]:
            raise ValueError("Checkpoint recipe differs for " + key)
    if Path(saved["data"]).resolve() != (root / "dataset.yaml").resolve() or saved["amp"] or not saved["cos_lr"]:
        raise ValueError("Checkpoint dataset or training settings differ")
    return epoch


def continue_training(recipe, run_name, device="cpu", resume=False):
    """Fine-tune from a recorded checkpoint with a new optimizer schedule."""
    recipe = validate_recipe(recipe)
    if not run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_name):
        raise ValueError("Use a simple, unique run name")
    run_dir = location("runs") / run_name
    published = location("models") / (run_name + ".pt")
    path = location("reports") / (run_name + ".json")
    if published.exists() or (run_dir.exists() and not resume):
        raise FileExistsError("Preserve existing experiments by choosing a new run name")
    parent_stage = recipe.get("parent_stage", "pilot")
    parent_path, parent_record, pilot = verified_parent(recipe["variant"], parent_stage)
    profile = recipe.get("dataset_profile", "pilot")
    manifest = training_manifest(profile, pilot)
    # Validate the actual prepared bytes, not just the path of a previous audit.
    root = manifest.parent
    dataset = read_json(manifest)
    for item in dataset["records"]:
        if sha256(root / item["image"]) != item.get("prepared_sha256", item["sha256"]):
            raise ValueError("Prepared image bytes changed")
        if sha256(root / item["label"]) != item["label_sha256"]:
            raise ValueError("Prepared labels changed")
    from .models.registry import configure_runtime, load_detector
    os.environ["CUDA_LAUNCH_BLOCKING"] = str(recipe.get("cuda_launch_blocking", 0))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    configure_runtime()
    import torch
    from .models.trainer import CheckedDetectionTrainer
    from .training import _metrics
    torch.set_num_threads(recipe.get("cpu_threads", 4))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = bool(recipe.get("cudnn_enabled", True))
    random.seed(recipe["seed"])
    np.random.seed(recipe["seed"])
    torch.manual_seed(recipe["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(recipe["seed"])
    parent = {"filename": parent_path.name, "sha256": sha256(parent_path),
              "completed_epochs": parent_record["execution"]["completed_epochs"],
              "metrics": parent_record["metrics"]["aggregate"]}
    manifest_hash = sha256(manifest)
    resume_options = None
    previous_seconds = 0.
    observed = {"completed_epochs": 0, "batches": 0, "all_initial_tensors_verified": False}
    record = {
        "created_utc": utc_now(), "status": "running", "run_name": run_name,
        "architecture": recipe["variant"], "dataset_scope": dataset["scope"],
        "dataset_manifest_sha256": manifest_hash, "configuration": recipe,
        "code_revision": revision(ROOT), "refinement_source_sha256": sha256(Path(__file__)),
        "parent": parent, "execution": observed,
        "continuation": f"new optimizer and schedule from {parent_stage} best weights",
        "hardware": {"torch": torch.__version__, "cuda": torch.version.cuda, "device": device,
                     "gpu": torch.cuda.get_device_name(0) if device != "cpu" else None,
                     "cudnn_enabled": torch.backends.cudnn.enabled, "tf32": False, "amp": False,
                     "cuda_launch_blocking": os.environ["CUDA_LAUNCH_BLOCKING"]},
        "evaluation_scope": "fixed 160-image source validation subset; no independent test claim",
    }
    if profile != "pilot":
        record.update({"dataset_profile": profile, "pilot_manifest_sha256": sha256(pilot)})
    if resume:
        record = read_json(path)
        if (record["status"] not in {"running", "failed", "interrupted"}
                or record["configuration"] != recipe or record["parent"] != parent
                or record["dataset_manifest_sha256"] != manifest_hash
                or not record["execution"]["all_initial_tensors_verified"]):
            raise ValueError("The interrupted run does not match the declared continuation")
        if record["hardware"]["torch"] != torch.__version__ or record["hardware"]["device"] != device:
            raise ValueError("Resume with the recorded Torch build and device")
        last = run_dir / "weights/last.pt"
        detector = load_detector(last)
        with (run_dir / "results.csv").open(encoding="utf-8-sig", newline="") as handle:
            history = [int(row["epoch"]) for row in csv.DictReader(handle)]
        epoch = _verify_resume(detector.ckpt, history, recipe, root)
        observed = record["execution"]
        if observed["completed_epochs"] != epoch:
            raise ValueError("Run report and checkpoint disagree on the completed epochs")
        previous_seconds = record.get("elapsed_seconds", 0.)
        resumes = record.setdefault("resumes", [])
        backup = run_dir / f"before-resume-{len(resumes) + 1:02d}"
        backup.mkdir(exist_ok=False)
        for filename in ("results.csv", "args.yaml", "weights/last.pt", "weights/best.pt"):
            shutil.copyfile(run_dir / filename, backup / Path(filename).name)
        snapshot = backup / "last.pt"
        if sha256(snapshot) != sha256(last):
            raise RuntimeError("Checkpoint changed while copying it")
        resumes.append({"started_utc": utc_now(), "completed_epochs_at_checkpoint": epoch,
                        "checkpoint_sha256": sha256(snapshot), "optimizer_state_present": True,
                        "loaded_state_sha256": state_fingerprint(detector.model),
                        "refinement_source_sha256": sha256(Path(__file__))})
        resume_options = {"resume": str(snapshot), "save_dir": str(run_dir),
                          "device": device, "data": str(root / "dataset.yaml")}
    else:
        detector = load_detector(parent_path)
        record["initial_state_sha256"] = state_fingerprint(detector.model)
    started = time.perf_counter()
    expected_state = state_fingerprint(detector.model)
    record["status"] = "running"
    for key in ("error", "error_type", "finished_at"):
        record.pop(key, None)
    write_json(path, record)

    def check_initialization(trainer):
        actual = state_fingerprint(trainer.model)
        if actual != expected_state:
            raise RuntimeError("Trainer changed parent tensors before the first training step")
        if resume_options:
            if trainer.start_epoch != epoch or not trainer.optimizer.state:
                raise RuntimeError("Trainer did not restore the checkpoint epoch and optimizer")
            record["resumes"][-1]["trainer_state_verified"] = True
            write_json(path, record)
        else:
            observed["all_initial_tensors_verified"] = True

    def check_batch(trainer):
        observed["batches"] += 1
        if not torch.isfinite(trainer.loss).all():
            raise FloatingPointError("Non-finite training loss")

    def epoch_complete(trainer):
        observed["completed_epochs"] += 1
        record["elapsed_seconds"] = round(previous_seconds + time.perf_counter() - started, 2)
        record["last_training_losses"] = training_losses(trainer.tloss)
        write_json(path, record)

    def validation_complete(trainer):
        record["last_validation"] = {str(key): float(value) for key, value in trainer.metrics.items()
                                     if str(key).startswith("metrics/")}
        write_json(path, record)

    detector.add_callback("on_train_start", check_initialization)
    detector.add_callback("on_train_batch_end", check_batch)
    detector.add_callback("on_train_epoch_end", epoch_complete)
    detector.add_callback("on_fit_epoch_end", validation_complete)
    try:
        options = dict(
            data=str(root / "dataset.yaml"),
            epochs=recipe["epochs"], imgsz=recipe["imgsz"], batch=recipe["batch"],
            device=device, workers=recipe.get("workers", 0), seed=recipe["seed"], deterministic=True,
            pretrained=True, optimizer=recipe["optimizer"], lr0=recipe["lr0"],
            lrf=recipe.get("lrf", .05), momentum=.9, weight_decay=.0005,
            warmup_epochs=1., warmup_bias_lr=0., cos_lr=True, patience=0,
            amp=False, plots=False, cache=recipe.get("cache", False), val=True, save=True,
            mosaic=recipe.get("mosaic", .25), close_mosaic=recipe.get("close_mosaic", min(10, recipe["epochs"])),
            mixup=0., degrees=0., flipud=0., fliplr=.5, scale=.3,
            project=str(location("runs")), name=run_name, exist_ok=False,
        )
        result = detector.train(trainer=CheckedDetectionTrainer, **(resume_options or options))
        if observed["completed_epochs"] != recipe["epochs"] or not observed["all_initial_tensors_verified"]:
            raise RuntimeError("The requested continuation budget did not complete")
        if not all(np.isfinite(float(v)) for v in result.results_dict.values()):
            raise FloatingPointError("Non-finite validation metrics")
        best = run_dir / "weights/best.pt"
        if not best.is_file():
            raise RuntimeError("Training did not produce a best checkpoint")
        shutil.copyfile(best, published)
        record.update({"status": "passed", "finished_at": utc_now(), "metrics": _metrics(result),
                       "training_seconds": round(previous_seconds + time.perf_counter() - started, 3),
                       "parameters": sum(p.numel() for p in detector.model.parameters()),
                       "weights": {"filename": published.name, "sha256": sha256(published),
                                   "bytes": published.stat().st_size}})
        write_json(published.with_suffix(".json"), record)
        # A successful run is a candidate, not automatically the deployment default.
        write_json(path, record)
        return record
    except (Exception, KeyboardInterrupt) as error:
        record.update({"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", "finished_at": utc_now(),
                       "error_type": type(error).__name__, "error": str(error)})
        write_json(path, record)
        raise
