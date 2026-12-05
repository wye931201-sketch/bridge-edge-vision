"""Balanced photographs of cracks, spalling, rust and industrial scratches."""
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from .comparisons import _gallery
from .industrial import IndustrialDetector, PALETTE
from .paths import location, workspace
from .presentation import render_result_card
from .runtime.engine import Detector, decode_image, latest_weights
from .runtime.inspection import BridgeInspector
from .utils import read_json, sha256, utc_now, write_json


def select_bridge_groups(records, count):
    groups, used = [], set()
    for source_label, chinese in (("Crack", "裂缝"), ("Spalling", "剥落"), ("Rust", "锈蚀")):
        chosen = [item for item in sorted(records, key=lambda item: item["image"])
                  if item["split"] == "val" and source_label in item.get("source_labels", []) and item["source_path"] not in used][:count]
        if len(chosen) != count:
            raise ValueError("Not enough distinct validation images for " + chinese)
        used.update(item["source_path"] for item in chosen)
        groups.append((chinese, chosen))
    return groups


def export_damage_gallery(output=None, per_category=24, confidence=None, tile_size=768, profile="auto",
                          crack_mode="auto", weights=None, report_tag=None, review_from=None):
    if not 1 <= per_category <= 24 or (confidence is not None and not 0 <= confidence <= 1) or tile_size < 0:
        raise ValueError("Use 1–24 images per category and valid inference settings")
    if report_tag and not report_tag.replace("-", "").isalnum():
        raise ValueError("Use a simple gallery report tag")
    destination = Path(output).expanduser().resolve() if output else workspace() / "对比"
    if destination.exists():
        raise FileExistsError("The output already exists; choose a new folder")
    manifest = location("prepared") / "pilot/manifest.json"
    groups = select_bridge_groups(read_json(manifest)["records"], per_category)
    assets = read_json(location("reports") / "industrial_assets.json")
    if not assets["passed"]:
        raise ValueError("Run scripts/download_industrial.py first")
    bridge_weights = Path(weights) if weights else latest_weights().with_suffix(".onnx")
    bridge, industrial = BridgeInspector(Detector(bridge_weights, device="cpu"), profile, crack_mode), IndustrialDetector()
    profile = bridge.profile
    bridge_threshold = (bridge.calibrated_confidence or .15) if confidence is None else confidence
    scratch_threshold = .15 if confidence is None else confidence
    tasks = []
    for chinese, records in groups:
        tasks += [(chinese, location("raw") / item["source_path"], item["sha256"], bridge, None) for item in records]
    scratches = sorted(assets["records"], key=lambda item: item["image"])[:per_category]
    if len(scratches) != per_category:
        raise ValueError("Not enough verified scratch images")
    tasks += [("划痕", location("raw") / "industrial" / item["image"], item["sha256"], industrial, PALETTE) for item in scratches]
    dataset_hash = sha256(manifest)
    previous_items, previous_root = {}, None
    if review_from:
        previous = read_json(review_from)
        if (previous.get("passed") is not True or previous.get("pairs") != len(tasks)
                or previous.get("dataset_manifest_sha256") != dataset_hash
                or previous.get("bridge_weights_sha256") != bridge.weights_sha256
                or previous.get("industrial_weights_sha256") != industrial.weights_sha256
                or previous.get("inspection_profile") != profile
                or previous.get("confidence_threshold") != bridge_threshold
                or previous.get("industrial_confidence_threshold") != scratch_threshold
                or previous.get("crack_auxiliary_weights_sha256") !=
                (bridge.segmenter.weights_sha256 if bridge.segmenter else None)):
            raise ValueError("The previous gallery must use matching data, models and thresholds")
        previous_items = {row["number"]: row for row in previous["items"]}
        if len(previous["items"]) != len(tasks) or set(previous_items) != set(range(1, len(tasks) + 1)):
            raise ValueError("The previous gallery must contain the same numbered pairs")
        previous_root = Path(previous["output"]).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    items = []
    reused = 0
    with tempfile.TemporaryDirectory(prefix=".damage-gallery-", dir=destination.parent) as temporary:
        staging = Path(temporary).resolve()
        if staging.parent != destination.parent.resolve() or not staging.name.startswith(".damage-gallery-"):
            raise RuntimeError("Unexpected staging directory")
        for number, (category, source, expected_hash, engine, palette) in enumerate(tasks, 1):
            folder = staging / str(number)
            folder.mkdir()
            original = folder / ("原始图片" + source.suffix.lower())
            rendered = folder / "识别结果.jpg"
            previous_item = previous_items.get(number)
            review = False
            if previous_item:
                if (previous_item["category"] != category or previous_item["source_filename"] != source.name
                        or previous_item["original"] != original.name or previous_item["original_sha256"] != expected_hash):
                    raise ValueError("The earlier gallery used a different photo selection")
                prior_pair = previous_root / str(number)
                prior_original = prior_pair / original.name
                prior_render = prior_pair / rendered.name
                if sha256(prior_original) != expected_hash or sha256(prior_render) != previous_item["annotated_sha256"]:
                    raise ValueError(f"The previous gallery pair {number} changed")
                review = engine is bridge and previous_item["rendering"]["status"] in {"empty", "target_missed"}
                if not review:
                    shutil.copyfile(prior_original, original)
                    shutil.copyfile(prior_render, rendered)
                    items.append(previous_item)
                    reused += 1
                    continue
            if sha256(source) != expected_hash:
                raise ValueError("Source photograph changed: " + source.name)
            image = decode_image(source.read_bytes())
            if engine is bridge:
                threshold = bridge_threshold
                result = engine.predict(image, confidence=threshold,
                                        tile_size=768 if bridge.calibrated_confidence else tile_size, review=review)
            else:
                threshold = scratch_threshold
                result = engine.predict(image, confidence=threshold)
            shutil.copyfile(source, original)
            card, rendering = render_result_card(image, result["detections"], category=category,
                                                 model=getattr(engine, "display_name", engine.path.name), confidence=threshold,
                                                 profile=result.get("inspection_profile_name", "industrial"),
                                                 palette=palette, crack_mask=result.get("_native_crack_mask"))
            card.save(rendered, quality=95)
            assert sha256(original) == expected_hash
            with Image.open(rendered) as opened:
                assert list(opened.size) == rendering["rendered_size"]
                opened.verify()
            items.append({"number": number, "category": category, "source_filename": source.name,
                          "source_path": str(source), "original": original.name, "original_sha256": expected_hash,
                          "annotated_sha256": sha256(rendered), "model": engine.path.name,
                          "weights_sha256": engine.weights_sha256,
                          "tile_size": (768 if bridge.calibrated_confidence else tile_size) if engine is bridge and profile == "legacy" else 0,
                          "confidence_threshold": threshold,
                          "finding_count": result["finding_count"], "detections": result["detections"],
                          "inspection_profile": result.get("inspection_profile_name", "industrial"), "rendering": rendering,
                          "model_display_name": getattr(engine, "display_name", engine.path.name),
                          "inference_passes": result.get("tile_count", 1), "crack_auxiliary": result.get("crack_auxiliary"),
                          "recheck": result.get("recheck")})
            print(f"{number}/{len(tasks)} {category}: {source.name} -> {result['finding_count']} candidates", flush=True)
        description = (f"四组各 {per_category} 张，按来源标注和文件名选择，照片不重复，不按预测效果挑选。"
                       "前三组使用本项目桥梁模型；工业划痕组使用 winthegame259 的公开 NEU-DET 预训练模型。"
                       + ("裂缝辅助分支来自 Cucom/UAVCrack-R10 的一个 ResNet34 分割模型，红色像素为模型预测区域；其数值为区域平均概率。" if bridge.segmenter else "")
                       + ("补检仅重跑上一版未检出目标类别或没有候选的桥梁照片。新增框是三种视图提供的复核候选。"
                          if review_from else "")
                       + "外部模型训练数据与这些照片是否重叠尚未确认，本页用于展示，不作为独立测试成绩。")
        _gallery(staging, items, bridge_threshold, "桥梁 ONNX + 工业 ONNX", [], tile_size, description)
        staging.rename(destination)
    report = {"created_utc": utc_now(), "passed": True, "output": str(destination), "pairs": len(items),
              "per_category": per_category, "confidence_threshold": bridge_threshold, "industrial_confidence_threshold": scratch_threshold,
              "dataset_manifest_sha256": dataset_hash,
              "bridge_weights_sha256": bridge.weights_sha256, "industrial_weights_sha256": industrial.weights_sha256,
              "industrial_model_origin": "upstream pretrained release, not trained in this project",
              "inspection_profile": profile, "crack_auxiliary_settings": bridge.crack_settings,
              "crack_auxiliary_weights_sha256": bridge.segmenter.weights_sha256 if bridge.segmenter else None,
              "root_files": ["打开对比.html", "gallery.css", "gallery.js"],
              "independent_test_claimed": False, "items": items}
    if review_from:
        report["targeted_review"] = {"reprocessed_groups": len(items) - reused, "reused_groups": reused,
                                     "previous_report_sha256": sha256(review_from)}
    name = "damage-gallery-" + report_tag + ".json" if report_tag else "latest_damage_gallery.json"
    write_json(location("reports") / name, report)
    return report
