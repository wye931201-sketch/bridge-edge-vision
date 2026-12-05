"""Measured multiscale inspection without using image labels at inference time."""
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import time

import cv2
import numpy as np

from .geometry import class_aware_nms, tile_origins
from .recheck import BASE_CONFIDENCE, Recheck, recheck_policy
from ..paths import location
from ..utils import read_json, sha256


@dataclass(frozen=True)
class InspectionProfile:
    name: str
    tile_sizes: tuple[int, ...]
    include_global: bool = True
    overlap: float = .25
    max_passes: int = 128
    contrast_global: bool = False

    def __post_init__(self):
        if not self.name or not 0 <= self.overlap < .75 or self.max_passes < 1:
            raise ValueError("Invalid inspection profile")
        if not self.tile_sizes and not self.include_global:
            raise ValueError("The profile must contain an inference view")
        if any(size < 128 or size % 32 for size in self.tile_sizes):
            raise ValueError("Tile sizes must be multiples of 32 and at least 128")
        if len(set(self.tile_sizes)) != len(self.tile_sizes):
            raise ValueError("Repeated tile scales are not allowed")
        if int(self.include_global) + int(self.contrast_global) > self.max_passes:
            raise ValueError("Global views exceed the pass budget")


PROFILES = {
    "global": InspectionProfile("global", ()),
    "legacy": InspectionProfile("legacy", (768,), include_global=False, overlap=.2, max_passes=150),
    "compact": InspectionProfile("compact", (960,), max_passes=24),
    "detail": InspectionProfile("detail", (768, 384)),
    "detail-contrast": InspectionProfile("detail-contrast", (768, 384), contrast_global=True),
}


PROFILE_EVIDENCE = "inference_profile_comparison"
AUXILIARY_EVIDENCE = "crack_auxiliary_evaluation"
RECHECK_EVIDENCE = "recheck_evidence"


def evidence_paths(name, model_hash):
    reports = location("reports")
    if re.fullmatch(r"[0-9a-f]{64}", model_hash or ""):
        yield reports / f"{name}-{model_hash}.json"
    yield reports / f"{name}.json"


def matching_evidence(name, model_hash, weight_key="weights_sha256"):
    manifest = location("prepared") / "pilot/manifest.json"
    if not manifest.is_file():
        return None
    dataset_hash = sha256(manifest)
    for path in evidence_paths(name, model_hash):
        if path.is_file():
            report = read_json(path)
            if (report.get("passed") and report.get(weight_key) == model_hash
                    and report.get("dataset_manifest_sha256") == dataset_hash):
                return report
    return None


def calibrated_confidence(report):
    if not report or not report.get("confidence_sweep") or report.get("selected_profile") not in PROFILES:
        return None
    confidence = report.get("confidence")
    return confidence if isinstance(confidence, (int, float)) and 0 < confidence < 1 else None


class BridgeInspector:
    """Use only settings validated for these model bytes and this data version."""
    def __init__(self, engine, profile="auto", crack_mode="auto"):
        if profile != "auto" and profile not in PROFILES:
            raise ValueError("Unknown inspection profile")
        if crack_mode not in {"auto", "off"}:
            raise ValueError("Use auto or off for the crack auxiliary")
        self.engine = engine
        self.path, self.weights_sha256 = engine.path, engine.weights_sha256
        report = matching_evidence(PROFILE_EVIDENCE, self.weights_sha256) if profile == "auto" else None
        selected = (report or {}).get("selected_profile")
        self.profile = profile if profile != "auto" else selected if selected in PROFILES else "legacy"
        self.calibrated_confidence = calibrated_confidence(report)
        self.segmenter, self.crack_settings = None, {}
        self.crack_fusion = "replace"
        if crack_mode == "auto":
            record = matching_evidence(AUXILIARY_EVIDENCE, self.weights_sha256, "bridge_weights_sha256")
            if record and record.get("enabled") and record.get("base_profile") == self.profile:
                from ..crack_segmentation import CrackSegmenter
                segmenter = CrackSegmenter()
                if segmenter.weights_sha256 != record.get("auxiliary_weights_sha256"):
                    raise ValueError("Validated auxiliary model changed")
                selected = record["selected"]
                self.crack_fusion = selected.get("fusion_mode", "replace")
                self.segmenter = segmenter
                self.crack_settings = {"threshold": selected["probability_threshold"],
                                       "min_area": selected["min_native_area"],
                                       "max_fill_ratio": selected.get("max_fill_ratio", 1.)}
        self.display_name = self.path.name + (" + upstream crack segmenter" if self.segmenter else "")
        self._recheck = None
        self._recheck_evidence = None
        if (profile == "auto" and self.profile == "global" and self.segmenter is None
                and self.calibrated_confidence == BASE_CONFIDENCE and self.path.suffix == ".onnx"):
            candidate = matching_evidence(RECHECK_EVIDENCE, self.weights_sha256)
            if candidate and candidate.get("policy") == recheck_policy():
                self._recheck_evidence = candidate

    def predict(self, image, confidence=None, tile_size=768, *, review=False):
        if confidence is None:
            confidence = self.calibrated_confidence or .15
        result = (self.engine.predict(image, confidence=confidence, tile_size=tile_size) if self.profile == "legacy"
                  else inspect_image(self.engine, image, self.profile, confidence))
        if self.segmenter:
            from ..crack_segmentation import replace_crack_candidates
            result = replace_crack_candidates(result, self.segmenter.predict(image, min_score=confidence, **self.crack_settings),
                                               mode=self.crack_fusion)
        result["inspection_profile_name"] = self.profile + ("+crack-segmentation" if self.segmenter else "")
        result["model_display_name"] = self.display_name
        evidence = self._recheck_evidence
        compatible = evidence is not None and confidence == BASE_CONFIDENCE
        if review and not compatible:
            raise ValueError("Manual review requires matching ONNX recheck evidence and the calibrated confidence")
        if compatible and (review or (evidence.get("automatic_enabled") is True and not result["detections"])):
            if self._recheck is None:
                from .engine import Detector
                secondary = evidence["secondary"]
                filename = secondary["filename"]
                if Path(filename).name != filename or Path(filename).suffix != ".onnx":
                    raise ValueError("Invalid secondary ONNX filename in recheck evidence")
                target = location("models") / filename
                if not target.is_file() or sha256(target) != secondary["sha256"]:
                    raise ValueError("Secondary ONNX does not match the recheck evidence")
                engine = Detector(target, device="cpu", onnx_threads=self.engine.onnx_threads)
                self._recheck = Recheck(self.engine, engine)
            result = self._recheck.predict(image, result, review=review)
            result["inspection_profile_name"] += "+review" if review else "+recheck"
        return result


def inference_views(image_shape, profile):
    """Cover the complete image at every retained scale within a pass budget."""
    height, width = image_shape[:2]
    if min(height, width) < 1:
        raise ValueError("Empty image")
    views = []
    if profile.include_global:
        views.append({"x": 0, "y": 0, "width": width, "height": height, "kind": "global"})
    if profile.contrast_global:
        views.append({"x": 0, "y": 0, "width": width, "height": height, "kind": "contrast"})
    for requested in profile.tile_sizes:
        available = profile.max_passes - len(views)
        if available < 1:
            break
        size = requested
        while True:
            xs, ys = tile_origins(width, size, profile.overlap), tile_origins(height, size, profile.overlap)
            if len(xs) * len(ys) <= available:
                break
            size += 32
        for y in ys:
            for x in xs:
                view = {"x": x, "y": y, "width": min(size, width - x),
                        "height": min(size, height - y), "kind": "tile", "requested_size": requested, "effective_size": size}
                # A full-image tile duplicates the unmodified global pass.
                if profile.include_global and x == y == 0 and view["width"] == width and view["height"] == height:
                    continue
                views.append(view)
    if not views or len(views) > profile.max_passes:
        raise ValueError("No valid inference plan fits the pass budget")
    return views


def _contrast(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def inspect_image(engine, image, profile="detail", confidence=.15, iou_threshold=.5):
    if isinstance(profile, str):
        if profile not in PROFILES:
            raise ValueError("Unknown inspection profile")
        profile = PROFILES[profile]
    if not 0 <= confidence <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError("Invalid detection thresholds")
    started = time.perf_counter()
    views = inference_views(image.shape, profile)
    detections, template = [], None
    for view in views:
        x, y, width, height = (view[key] for key in ("x", "y", "width", "height"))
        crop = image[y:y + height, x:x + width]
        if view["kind"] == "contrast":
            crop = _contrast(crop)
        result = engine.predict(crop, confidence=confidence, iou_threshold=iou_threshold)
        template = result
        for finding in result["detections"]:
            translated = {**finding, "xyxy": [finding["xyxy"][0] + x, finding["xyxy"][1] + y,
                                               finding["xyxy"][2] + x, finding["xyxy"][3] + y]}
            box = np.asarray(translated["xyxy"], dtype=np.float64)
            if not np.isfinite(box).all() or not np.isfinite(finding["confidence"]):
                raise ValueError("Non-finite candidate from an inference view")
            box[[0, 2]] = box[[0, 2]].clip(0, image.shape[1])
            box[[1, 3]] = box[[1, 3]].clip(0, image.shape[0])
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            translated["xyxy"] = [round(float(value), 2) for value in box]
            detections.append(translated)
    if detections:
        keep = class_aware_nms(np.asarray([d["xyxy"] for d in detections]),
                               np.asarray([d["confidence"] for d in detections]),
                               np.asarray([d["class_id"] for d in detections]), iou_threshold)
        detections = [detections[index] for index in keep]
    return {**template, "image_size": {"width": image.shape[1], "height": image.shape[0]},
            "detections": detections, "finding_count": len(detections), "inspection_profile": asdict(profile),
            "tile_count": len(views), "inference_views": views,
            "total_latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "latency_scope": "all selected views, preprocessing, prediction and cross-view NMS; excludes decode and saving"}
