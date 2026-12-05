from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bridge_edge.runtime.inspection import BridgeInspector
from bridge_edge.runtime.recheck import Recheck, recheck_policy


def finding(box, class_id=0):
    return {"xyxy": list(box), "confidence": .4, "class_id": class_id}


def initial(detections=()):
    return {"detections": list(detections), "finding_count": len(detections), "total_latency_ms": 10.,
            "tile_count": 1, "confidence_threshold": .10, "iou_threshold": .5}


class FakeEngine:
    def __init__(self, name, *outputs):
        self.path = Path(name + ".onnx")
        self.weights_sha256 = "a" * 64
        self.calls = []
        self.outputs = iter(outputs)

    def predict(self, image, confidence, **_):
        self.calls.append((image.copy(), confidence))
        detections = next(self.outputs)
        return {**initial(detections), "model": self.path.name, "confidence_threshold": confidence}


class RecheckTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(32 * 48 * 3, dtype=np.uint8).reshape((32, 48, 3))

    def test_nonempty_first_pass_does_not_run_default_retry(self):
        result = initial([finding((5, 5, 10, 10))])
        primary, secondary = FakeEngine("primary"), FakeEngine("secondary")
        self.assertIs(Recheck(primary, secondary).predict(self.image, result), result)
        self.assertEqual(primary.calls + secondary.calls, [])

    def test_flip_restores_native_coordinates_and_skips_secondary(self):
        primary = FakeEngine("primary", [finding((5, 3, 10, 12))])
        secondary = FakeEngine("secondary")
        result = Recheck(primary, secondary).predict(self.image, initial())
        self.assertTrue(np.array_equal(primary.calls[0][0], self.image[:, ::-1]))
        self.assertEqual(result["detections"][0]["xyxy"], [38, 3, 43, 12])
        self.assertEqual(result["detections"][0]["proposal_source"], "recheck_flip")
        self.assertEqual(result["tile_count"], 2)
        self.assertEqual(secondary.calls, [])

    def test_secondary_runs_only_after_flip_returns_no_candidate(self):
        primary = FakeEngine("primary", [])
        secondary = FakeEngine("secondary", [finding((5, 3, 10, 12))])
        result = Recheck(primary, secondary).predict(self.image, initial())
        self.assertEqual(secondary.calls[0][1], .18)
        self.assertEqual(result["recheck"]["stages"][1]["model"], "secondary.onnx")
        self.assertEqual(result["detections"][0]["xyxy"], [5, 3, 10, 12])
        self.assertEqual(result["tile_count"], 3)

    def test_targeted_review_merges_same_class_and_preserves_first_pass(self):
        original = finding((6, 4, 17, 15))
        primary = FakeEngine("primary", [finding((31, 4, 42, 15))],
                             [finding((0, 0, 11, 11), class_id=1)])
        secondary = FakeEngine("secondary", [finding((6, 4, 17, 15), class_id=1),
                                             finding((20, 9, 28, 16), class_id=2)])
        result = Recheck(primary, secondary).predict(self.image, initial([original]), review=True)
        self.assertEqual([item["class_id"] for item in result["detections"]], [0, 1, 2])
        self.assertEqual(result["detections"][0], original)
        self.assertEqual(result["detections"][1]["xyxy"], original["xyxy"])
        self.assertEqual(result["recheck"]["added_candidates"], 2)
        self.assertEqual(result["tile_count"], 4)

    def test_failed_holdout_and_manual_threshold_do_not_trigger_automatic_retry(self):
        profile = {"selected_profile": "global", "confidence_sweep": [.1], "confidence": .1}
        engine = FakeEngine("primary", [], [])
        evidence = {"policy": recheck_policy(), "automatic_enabled": False}
        with patch("bridge_edge.runtime.inspection.matching_evidence", side_effect=[profile, evidence]):
            model = BridgeInspector(engine, crack_mode="off")
        self.assertNotIn("recheck", model.predict(self.image))
        evidence["automatic_enabled"] = True
        self.assertNotIn("recheck", model.predict(self.image, confidence=1.))
        self.assertEqual([confidence for _, confidence in engine.calls], [.1, 1.])


if __name__ == "__main__":
    unittest.main()
