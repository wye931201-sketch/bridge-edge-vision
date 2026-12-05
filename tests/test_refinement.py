from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bridge_edge.refinement import _verify_resume, training_losses, validate_recipe, verified_parent
from bridge_edge.holdout import holdout_candidates, prepare_holdout
from bridge_edge.utils import sha256, write_json


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.recipe = {"variant": "repvit-amsf", "epochs": 50, "imgsz": 640, "batch": 4,
                       "seed": 2026, "optimizer": "SGD", "lr0": .003}

    def test_invalid_training_budget_and_nonfinite_rate_are_rejected(self):
        for change in ({"epochs": 0}, {"imgsz": 641}, {"lr0": float("nan")},
                       {"lr0": float("inf")}, {"optimizer": "auto"}, {"batch": True},
                       {"parent_stage": "unverified"}, {"close_mosaic": 51}):
            with self.assertRaises(ValueError):
                validate_recipe({**self.recipe, **change})

    def test_refinement_parent_must_be_completed_and_match_its_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_json(root / "prepared/pilot/manifest.json", {"records": []})
            weights = root / "models/parent.pt"
            weights.parent.mkdir()
            weights.write_bytes(b"known bytes")
            evidence = root / "artifacts/experiments"
            write_json(evidence / "pilot_results.json", {"dataset": {"manifest_sha256": sha256(manifest)}})
            item = {"architecture": "repvit-amsf", "status": "passed", "execution": {"completed_epochs": 4},
                    "configuration": {"epochs": 5}, "weights": {"filename": weights.name, "sha256": sha256(weights)}}
            report = {"passed": True, "dataset_manifest_sha256": sha256(manifest), "experiments": [item]}
            write_json(evidence / "refinement_results.json", report)
            with patch("bridge_edge.refinement.ROOT", root), patch("bridge_edge.refinement.location", side_effect=lambda key: root / key):
                with self.assertRaisesRegex(ValueError, "completed refinement"):
                    verified_parent("repvit-amsf", "refinement")
                item["execution"]["completed_epochs"] = 5
                write_json(evidence / "refinement_results.json", report)
                self.assertEqual(verified_parent("repvit-amsf", "refinement")[0], weights)
                weights.write_bytes(b"changed bytes")
                with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                    verified_parent("repvit-amsf", "refinement")

    def test_named_losses_are_serializable_for_newer_training_apis(self):
        self.assertEqual(training_losses({"box_loss": 2, "cls_loss": 3}),
                         {"box_loss": 2., "cls_loss": 3.})
        self.assertEqual(training_losses([2, 3, 1]), [2., 3., 1.])

    def test_resume_requires_optimizer_and_matching_epoch_history(self):
        root = Path.cwd() / "fixture"
        args = {**self.recipe, "data": str(root / "dataset.yaml"), "amp": False, "cos_lr": True}
        checkpoint = {"optimizer": {"state": {0: {}}}, "epoch": 2, "train_args": args}
        self.assertEqual(_verify_resume(checkpoint, [1, 2, 3], self.recipe, root), 3)
        with self.assertRaisesRegex(ValueError, "optimizer state"):
            _verify_resume({**checkpoint, "optimizer": None}, [1, 2, 3], self.recipe, root)
        with self.assertRaisesRegex(ValueError, "epoch history"):
            _verify_resume(checkpoint, [1, 2, 3, 4], self.recipe, root)

    def test_holdout_selection_excludes_seen_files_and_training_images(self):
        samples = [{"filepath": "data/train/a.jpg", "tags": ["train"]},
                   {"filepath": "data/val/b.jpg", "tags": ["validation"]},
                   {"filepath": "data/val/c.jpg", "tags": ["validation"]},
                   {"filepath": "data/val/d.jpg", "tags": ["validation"]}]
        selected = holdout_candidates(samples, {"data/val/b.jpg"}, 20261118)
        self.assertEqual({item["filepath"] for item in selected}, {"data/val/c.jpg", "data/val/d.jpg"})
        self.assertEqual(selected, holdout_candidates(list(reversed(samples)), {"data/val/b.jpg"}, 20261118))

    def test_reusing_holdout_rejects_modified_labels_before_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = write_json(root / "prepared/pilot/manifest.json", {"records": []})
            target = root / "prepared/holdout-v1"
            target.mkdir()
            image, label = target / "a.jpg", target / "a.txt"
            image.write_bytes(b"frozen image fixture")
            label.write_text("0 .5 .5 .1 .1\n", "utf-8")
            write_json(target / "manifest.json", {"pilot_manifest_sha256": sha256(pilot),
                       "requested_count": 1, "seed": 20261118,
                       "records": [{"image": image.name, "prepared_sha256": sha256(image),
                                    "label": label.name, "label_sha256": sha256(label)}]})
            label.write_text("0 .1 .1 .1 .1\n", "utf-8")
            with patch("bridge_edge.holdout.location", side_effect=lambda name: root / name):
                with self.assertRaisesRegex(ValueError, "Frozen holdout inputs changed"):
                    prepare_holdout(count=1)


if __name__ == "__main__":
    unittest.main()
