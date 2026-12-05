"""Summarize completed continuations and lock selection before holdout evaluation."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge_edge.paths import location
from bridge_edge.refinement import VARIANTS
from bridge_edge.taxonomy import CLASSES
from bridge_edge.utils import read_json, sha256, utc_now, write_json

LABELS = {"yolov8n": "YOLOv8n", "repvit": "RepViT＋YOLOv8 风格检测器",
          "repvit-amsf": "RepViT＋YOLOv8 风格检测器＋多尺度"}


def evaluation_sections(selection):
    evidence = ROOT / "artifacts/experiments"
    holdout_path = evidence / "refinement_holdout.json"
    deployment_path = evidence / "deployed-evaluation-refinement-new.json"
    lines = []
    if holdout_path.is_file():
        report = read_json(holdout_path)
        if report["passed"] and report["selection_weights_sha256"] == selection["weights"]["sha256"]:
            lines += ["## 128 张同源留出照片", "",
                      "在锁定模型后，对原 YOLOv8n 和继续训练选出的模型作留出评估。照片来自同一数据源，桥梁身份与拍摄批次的隔离仍待验证。", "",
                      "| 模型 | mAP50 | mAP50–95 |", "|---|---:|---:|"]
            for row in report["evaluations"]:
                label = "原 YOLOv8n（384）" if row["label"] == "original_yolov8n" else LABELS[selection["architecture"]] + "（640）"
                metrics = row["metrics"]["aggregate"]
                lines.append(f"| {label} | {metrics['metrics/mAP50(B)']:.2%} | {metrics['metrics/mAP50-95(B)']:.2%} |")
            lines += ["", "[留出集来源与筛选记录](../artifacts/data/holdout_summary.json) · [留出评估原始数值](../artifacts/experiments/refinement_holdout.json)", ""]
    if deployment_path.is_file():
        deployment = read_json(deployment_path)
        graph = Path(selection["weights"]["filename"]).with_suffix(".onnx").name
        if deployment["passed"] and deployment["weights"] == graph:
            old = read_json(evidence / "crack_auxiliary.json")["selected"]["micro"]
            new = deployment["metrics"]["micro"]
            lines += ["## 本机 ONNX 部署", "",
                      f"所选图使用 {deployment['image_size']} 像素输入、`{deployment['inspection_profile']}`推理方案，阈值为 {deployment['confidence']:.2f}。",
                      f"固定 160 张验证照片，按 IoU≥0.50 逐类一对一匹配。CPU 推理中位数为 {deployment['latency_ms']['p50']:.1f} ms，p95 为 {deployment['latency_ms']['p95']:.1f} ms。计时包括推理与后处理。", "",
                      "| 已测部署设置 | 精确率 | 召回率 | F1 | 误检数 |", "|---|---:|---:|---:|---:|",
                      f"| 上一版展示设置 | {old['precision']:.2%} | {old['recall']:.2%} | {old['f1']:.2%} | {old['false_positives']} |",
                      f"| 当前展示设置 | {new['precision']:.2%} | {new['recall']:.2%} | {new['f1']:.2%} | {new['false_positives']} |", "",
                      "两代展示结果使用各自的验证阈值。这组数值用于评估部署时的误检与漏检，模型排名仍以验证 mAP50–95 为准。", "",
                      "[验证集 CPU 推理记录](../artifacts/experiments/deployed-evaluation-refinement-new.json)", ""]
            verified = (
                ("refinement_backend_parity.json", "12 张固定样例的 PyTorch 与 ONNX 一致性"),
                ("refinement_gallery.json", "96 组图库核验"),
                ("refinement_offline_wheel.json", "独立环境的离线安装包验证"),
                ("refinement_http.json", "本机真实上传与结果下载"),
            )
            links = [f"[{label}](../artifacts/experiments/{name})" for name, label in verified
                     if (evidence / name).is_file() and read_json(evidence / name).get("passed")]
            if links:
                lines += [" · ".join(links), ""]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        raise ValueError("Use a simple experiment tag")
    path = location("reports") / (args.tag + "-comparison.json")
    comparison = read_json(path)
    if comparison["status"] != "passed" or {x["architecture"] for x in comparison["experiments"]} != set(VARIANTS):
        raise RuntimeError("All three planned continuations must finish before comparison")
    experiments = sorted(comparison["experiments"], key=lambda row: VARIANTS.index(row["architecture"]))
    expected_recipe, histories = None, []
    for item in experiments:
        recipe = {key: value for key, value in item["configuration"].items() if key != "variant"}
        if expected_recipe is None:
            expected_recipe = recipe
        if recipe != expected_recipe or item["execution"]["completed_epochs"] != recipe["epochs"]:
            raise RuntimeError("The continuation recipes or completed budgets differ")
        if not item["execution"]["all_initial_tensors_verified"]:
            raise RuntimeError("Full parent initialization was not verified")
        if sha256(location("models") / item["weights"]["filename"]) != item["weights"]["sha256"]:
            raise ValueError("Candidate weights changed")
        if sha256(location("models") / item["parent"]["filename"]) != item["parent"]["sha256"]:
            raise ValueError("Frozen pilot weights changed")
        history_path = location("runs") / item["run_name"] / "results.csv"
        with history_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [{key.strip(): float(value) for key, value in row.items() if value.strip()} for row in csv.DictReader(handle)]
        if [int(row["epoch"]) for row in rows] != list(range(1, recipe["epochs"] + 1)):
            raise RuntimeError("Training history does not contain the declared number of epochs")
        histories.append({"run": item["run_name"], "csv_sha256": sha256(history_path), "epochs": rows,
                          "resumed_after_epochs": [event["completed_epochs_at_checkpoint"] for event in item.get("resumes", [])],
                          "time_column": "framework wall time since process start; resets after resume"})
    dataset_hashes = {item["dataset_manifest_sha256"] for item in experiments}
    if len(dataset_hashes) != 1 or next(iter(dataset_hashes)) != sha256(location("prepared") / "pilot/manifest.json"):
        raise ValueError("The comparison does not use the same fixed dataset")
    selected = max(experiments, key=lambda x: x["metrics"]["aggregate"]["metrics/mAP50-95(B)"])
    selection = {"created_utc": utc_now(), "criterion": "highest fixed-pilot validation box mAP50-95 among the three completed continuations",
                 "run_name": selected["run_name"], "weights": selected["weights"],
                 "architecture": selected["architecture"], "configuration": selected["configuration"],
                 "dataset_manifest_sha256": selected["dataset_manifest_sha256"],
                 "metrics": selected["metrics"], "holdout_used_for_selection": False}
    selection_path = location("reports") / (args.tag + "-selection.json")
    if selection_path.is_file():
        if read_json(selection_path)["weights"] != selection["weights"]:
            raise FileExistsError("A different selection was already locked for this comparison")
        selection = read_json(selection_path)
    else:
        write_json(selection_path, selection)
    report = {"created_utc": utc_now(), "passed": True, "dataset_manifest_sha256": next(iter(dataset_hashes)),
              "recipe": expected_recipe, "experiments": experiments, "selected_by_validation": selection,
              "scope": "15-epoch pilot best checkpoints followed by equal-budget continuations; same-source validation, one seed",
              "limitations": ["resolution, optimizer and augmentation changed together from the historical pilot",
                              "YOLO and RepViT pretraining sources differ", "single seed; no causal or independent-test superiority claim"]}
    write_json(ROOT / "artifacts/experiments/refinement_results.json", report)
    write_json(ROOT / "artifacts/experiments/refinement_learning_curves.json", {"history": histories})
    write_json(ROOT / "artifacts/experiments/refinement_selection.json", selection)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["svg.hashsalt"] = "bridge-edge-refinement"
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    names, positions = ["YOLOv8n", "RepViT+YOLO", "RepViT+YOLO+AMSF"], list(range(3))
    before = [x["parent"]["metrics"]["metrics/mAP50(B)"] * 100 for x in experiments]
    after = [x["metrics"]["aggregate"]["metrics/mAP50(B)"] * 100 for x in experiments]
    axes[0].bar([x - .18 for x in positions], before, .36, label="15-epoch pilot, 384 px", color="#a9bac7")
    bars = axes[0].bar([x + .18 for x in positions], after, .36, label="continued training, 640 px", color="#087f83")
    axes[0].bar_label(bars, fmt="%.2f", padding=3)
    axes[0].set(xticks=positions, xticklabels=names, ylabel="Validation box mAP50 (%)", title="Same fixed 160 validation images")
    axes[0].legend(fontsize=8)
    for history, label in zip(histories, names):
        axes[1].plot([row["epoch"] for row in history["epochs"]],
                     [row["metrics/mAP50-95(B)"] * 100 for row in history["epochs"]], label=label)
    axes[1].set(xlabel="Continuation epoch", ylabel="Validation box mAP50-95 (%)", title="One seed; pilot parents kept")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    svg = ROOT / "artifacts/figures/refinement_comparison.svg"
    figure.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text("utf-8").splitlines()) + "\n", "utf-8")
    preview = ROOT / ".local/refinement_comparison.png"
    figure.savefig(preview, dpi=160)
    plt.close(figure)
    lines = ["# 继续训练与部署优化实测", "",
             f"三组均从各自保留的15轮预实验最佳权重继续训练{expected_recipe['epochs']}轮，输入{expected_recipe['imgsz']}，seed {expected_recipe['seed']}。",
             "固定766训练/160验证图与标签保持原样；本轮没有使用留出集选择模型。", "",
             "| 模型 | 原 mAP50 | 新 mAP50 | 原 mAP50–95 | 新 mAP50–95 |", "|---|---:|---:|---:|---:|"]
    for item in experiments:
        old, new = item["parent"]["metrics"], item["metrics"]["aggregate"]
        lines.append(f"| {LABELS[item['architecture']]} | {old['metrics/mAP50(B)']:.2%} | {new['metrics/mAP50(B)']:.2%} | {old['metrics/mAP50-95(B)']:.2%} | {new['metrics/mAP50-95(B)']:.2%} |")
    lines += ["", f"按固定验证集的 mAP50–95，**{LABELS[selected['architecture']]}** 在本轮对照中得分最高。", "",
              "![继续训练实测](../artifacts/figures/refinement_comparison.svg)", "",
              "## 继续训练后的逐类 AP50", "",
              "| 病害类别 | YOLOv8n | RepViT＋YOLO | RepViT＋YOLO＋AMSF |", "|---|---:|---:|---:|"]
    class_scores = [{row["class_id"]: row["AP50"] for row in experiment["metrics"]["per_class_with_ground_truth"]}
                    for experiment in experiments]
    for spec in CLASSES:
        scores = [f"{values[spec.id]:.2%}" if spec.id in values else "—" for values in class_scores]
        lines.append("| " + " | ".join([spec.chinese] + scores) + " |")
    lines += ["",
              "## 条件与限制", "",
              "本轮统一使用SGD、FP32、禁用TF32、梯度有限性检查、无pinned memory和同步主机到设备传输。所有初始持久张量在第一步之前逐一哈希核验。成功运行必须完成声明轮数，诊断和中断运行不计入此表。",
              "本表比较分辨率、优化器和增强策略共同变化后的结果。YOLO 和 RepViT 的初始预训练任务不同。实验使用一个随机种子，稳定性与跨桥梁泛化仍待验证。",
              "YOLOv8n 从第 18 轮保存的权重和优化器状态恢复，数据加载进程重新启动。记录保留了断点哈希和恢复前后的训练轮次。", "",
              "## 推理与辅助选择", "",
              "PyTorch默认沿用训练记录中的输入尺寸；ONNX沿用图的输入尺寸。全图推理也纳入与切片、多尺度方案的比较。新增辅助必须保住当前选中检测方案的整体F1和裂缝精确率，并提高裂缝F1，才能启用。",
              "验证集同时用于选择推理阈值和评估这个阈值下的 P/R/F1。", ""]
    lines += evaluation_sections(selection)
    lines += [
              "## 原始证据", "",
              "[完成的训练与逐类AP](../artifacts/experiments/refinement_results.json)、[逐轮曲线](../artifacts/experiments/refinement_learning_curves.json)、[留出评估前锁定的选择](../artifacts/experiments/refinement_selection.json)。", ""]
    (ROOT / "docs/REFINEMENT_RESULTS.md").write_text("\n".join(lines), "utf-8")
    print("LOCKED_SELECTION", selection["weights"]["filename"], selection["metrics"]["aggregate"], flush=True)


if __name__ == "__main__":
    main()
