from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bridge_edge.store import get_prediction, list_predictions, record_prediction
from bridge_edge.runtime.engine import decode_image, available_models, Detector
from bridge_edge.runtime.engine import save_prediction
from bridge_edge.utils import write_json, sha256


class LocalStorageTests(unittest.TestCase):
    def test_pytorch_inference_uses_trained_size_and_allows_explicit_override(self):
        from bridge_edge.taxonomy import NAMES
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "model.pt"
            weights.write_bytes(b"fixture")
            write_json(weights.with_suffix(".json"), {"configuration": {"imgsz": 640}})
            with patch("bridge_edge.runtime.engine.load_detector", return_value=SimpleNamespace(names=NAMES)):
                self.assertEqual(Detector(weights, device="cpu").image_size, 640)
                self.assertEqual(Detector(weights, device="cpu", image_size=384).image_size, 384)
                with self.assertRaises(ValueError):
                    Detector(weights, device="cpu", image_size=641)

    def test_saved_empty_prediction_is_an_explicit_result_card(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def locate(name):
                path = root / name
                path.mkdir(exist_ok=True)
                return path
            result = {"model": "fixture.onnx", "created_utc": "2026-01-01T00:00:00+00:00", "total_latency_ms": 2.,
                      "finding_count": 0, "detections": [], "confidence_threshold": .25}
            with patch("bridge_edge.runtime.engine.location", side_effect=locate), patch("bridge_edge.store.workspace", return_value=root):
                saved = save_prediction(np.zeros((40, 60, 3), dtype=np.uint8), result)
                self.assertEqual(saved["rendering"]["status"], "empty")
                self.assertEqual(get_prediction(saved["id"])["rendering"]["status"], "empty")
                with Image.open(root / "predictions" / saved["id"] / "annotated.jpg") as rendered:
                    self.assertGreater(rendered.height, 40)

    def test_history_round_trip_with_sql_characters(self):
        with tempfile.TemporaryDirectory() as temporary, patch("bridge_edge.store.workspace", return_value=Path(temporary)):
            data = {"id": "a" * 32, "created_utc": "2026-01-01T00:00:00+00:00", "model": "pilot.pt",
                    "source_filename": "bridge'; DROP TABLE predictions;--.jpg", "finding_count": 2,
                    "total_latency_ms": 20.5, "detections": []}
            record_prediction(data)
            self.assertEqual(get_prediction(data["id"]), data)
            self.assertEqual(len(list_predictions()), 1)
            self.assertEqual(list_predictions()[0]["finding_count"], 2)
            self.assertIsNone(get_prediction("missing"))

    def test_invalid_image_content(self):
        with self.assertRaises(ValueError):
            decode_image(b"not an image")
        with self.assertRaises(ValueError):
            decode_image(b"")
        with self.assertRaises(ValueError):
            decode_image(b"\xff\xd8\xffbroken JPEG")

    def test_pagination_bounds(self):
        for limit, offset in ((0, 0), (101, 0), (10, -1)):
            with self.assertRaises(ValueError):
                list_predictions(limit, offset)

    def test_model_registry_hides_previous_dataset_and_unpaired_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def storage(name):
                path = root / name
                path.mkdir(exist_ok=True)
                return path
            manifest = write_json(storage("prepared") / "pilot" / "manifest.json", {"records": []})
            for name, digest in (("current", sha256(manifest)), ("old", "previous-dataset")):
                (storage("models") / (name + ".pt")).write_bytes(b"fixture, never loaded as weights")
                (storage("models") / (name + ".onnx")).write_bytes(b"fixture")
                write_json(storage("models") / (name + ".json"), {"status": "passed", "run_name": "pilot-" + name,
                           "dataset_scope": "pilot", "dataset_manifest_sha256": digest})
                write_json(storage("models") / (name + ".export.json"), {"passed": True})
            (storage("models") / "unpaired.onnx").write_bytes(b"fixture")
            with patch("bridge_edge.runtime.engine.location", side_effect=storage):
                self.assertEqual({item["id"] for item in available_models()}, {"current.pt", "current.onnx"})

    def test_changed_checkpoint_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "model.pt"
            weights.write_bytes(b"changed checkpoint")
            write_json(weights.with_suffix(".json"), {"weights": {"sha256": "recorded-original-hash"}})
            with patch("bridge_edge.runtime.engine.load_detector") as loader:
                with self.assertRaisesRegex(ValueError, "Checkpoint bytes differ"):
                    Detector(weights, device="cpu")
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
