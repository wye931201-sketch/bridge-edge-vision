"""Bounded second-pass inference for the 640-pixel bridge detector."""
from dataclasses import dataclass
import time

import cv2
import numpy as np

from .geometry import iou


POLICY_ID = "flip-then-repvit-v1"
BASE_CONFIDENCE = .10
FLIP_CONFIDENCE = .10
SECONDARY_CONFIDENCE = .18
CROP_REVIEW_CONFIDENCE = .20
SECONDARY_REVIEW_CONFIDENCE = .08
MAX_ADDITIONS = 4
STAGE_NAMES = {"flip": "整图翻转", "center": "中心区域", "repvit-amsf": "RepViT 多尺度"}


def recheck_policy():
    return {"id": POLICY_ID, "base_confidence": BASE_CONFIDENCE,
            "flip_confidence": FLIP_CONFIDENCE, "secondary_confidence": SECONDARY_CONFIDENCE,
            "review_center_confidence": CROP_REVIEW_CONFIDENCE,
            "review_secondary_confidence": SECONDARY_REVIEW_CONFIDENCE, "max_additions": MAX_ADDITIONS}


@dataclass(frozen=True)
class Recheck:
    primary: object
    secondary: object

    def predict(self, image, initial, *, review=False):
        """Review one image; the routine mode retries solely when the first pass is empty."""
        original = initial["detections"]
        if original and not review:
            return initial
        if initial["confidence_threshold"] != BASE_CONFIDENCE:
            raise ValueError("Recheck uses the validated first-pass confidence")
        started = time.perf_counter()
        height, width = image.shape[:2]
        stages, added = [], []

        def collect(stage, view, engine, threshold, restore):
            output = engine.predict(view, confidence=threshold)
            count_before = len(added)
            for detection in output["detections"]:
                if len(added) == MAX_ADDITIONS:
                    break
                box = restore(detection["xyxy"])
                peers = [other["xyxy"] for other in original + added if other["class_id"] == detection["class_id"]]
                if peers and np.any(iou(np.asarray(box), np.asarray(peers)) > initial["iou_threshold"]):
                    continue
                added.append({**detection, "xyxy": box, "proposal_source": f"recheck_{stage}"})
            stages.append({"view": stage, "model": output["model"], "confidence": threshold,
                           "candidates": output["finding_count"], "added": len(added) - count_before})

        def unflip(box):
            x1, y1, x2, y2 = box
            return [round(width - x2, 2), y1, round(width - x1, 2), y2]

        collect("flip", cv2.flip(image, 1), self.primary, FLIP_CONFIDENCE, unflip)
        if review:
            x, y = width // 8, height // 8
            if x or y:
                collect("center", image[y:height - y, x:width - x], self.primary, CROP_REVIEW_CONFIDENCE,
                        lambda box: [round(value + offset, 2) for value, offset in zip(box, (x, y, x, y))])
        if review or not added:
            collect("repvit-amsf", image, self.secondary,
                    SECONDARY_REVIEW_CONFIDENCE if review else SECONDARY_CONFIDENCE, lambda box: box)
        elapsed = initial["total_latency_ms"] + (time.perf_counter() - started) * 1000
        return {**initial, "detections": original + added, "finding_count": len(original) + len(added),
                "tile_count": initial["tile_count"] + len(stages), "total_latency_ms": round(elapsed, 3),
                "latency_scope": "first pass, conditional inference and merging; excludes decoding and saving",
                "recheck": {"mode": "review" if review else "automatic", "policy": POLICY_ID,
                            "initial_candidates": len(original), "added_candidates": len(added), "stages": stages}}
