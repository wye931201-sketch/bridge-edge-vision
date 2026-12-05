# 继续训练与部署优化实测

三组均从各自保留的15轮预实验最佳权重继续训练50轮，输入640，seed 2026。
固定766训练/160验证图与标签保持原样；本轮没有使用留出集选择模型。

| 模型 | 原 mAP50 | 新 mAP50 | 原 mAP50–95 | 新 mAP50–95 |
|---|---:|---:|---:|---:|
| YOLOv8n | 7.93% | 13.59% | 3.19% | 6.56% |
| RepViT＋YOLOv8 风格检测器 | 3.81% | 7.86% | 1.01% | 3.25% |
| RepViT＋YOLOv8 风格检测器＋多尺度 | 4.30% | 9.75% | 1.13% | 4.40% |

按固定验证集的 mAP50–95，**YOLOv8n** 在本轮对照中得分最高。

![继续训练实测](../artifacts/figures/refinement_comparison.svg)

## 继续训练后的逐类 AP50

| 病害类别 | YOLOv8n | RepViT＋YOLO | RepViT＋YOLO＋AMSF |
|---|---:|---:|---:|
| 裂缝 | 9.09% | 4.03% | 3.14% |
| 混凝土剥落 | 9.13% | 5.37% | 5.46% |
| 露筋 | 26.91% | 10.53% | 15.63% |
| 锈蚀 / 锈迹 | 20.03% | 15.37% | 17.19% |
| 蜂窝麻面 | 2.77% | 3.98% | 7.33% |

## 条件与限制

本轮统一使用SGD、FP32、禁用TF32、梯度有限性检查、无pinned memory和同步主机到设备传输。所有初始持久张量在第一步之前逐一哈希核验。成功运行必须完成声明轮数，诊断和中断运行不计入此表。
本表比较分辨率、优化器和增强策略共同变化后的结果。YOLO 和 RepViT 的初始预训练任务不同。实验使用一个随机种子，稳定性与跨桥梁泛化仍待验证。
YOLOv8n 从第 18 轮保存的权重和优化器状态恢复，数据加载进程重新启动。记录保留了断点哈希和恢复前后的训练轮次。

## 推理与辅助选择

PyTorch默认沿用训练记录中的输入尺寸；ONNX沿用图的输入尺寸。全图推理也纳入与切片、多尺度方案的比较。新增辅助必须保住当前选中检测方案的整体F1和裂缝精确率，并提高裂缝F1，才能启用。
验证集同时用于选择推理阈值和评估这个阈值下的 P/R/F1。

## 128 张同源留出照片

在锁定模型后，对原 YOLOv8n 和继续训练选出的模型作留出评估。照片来自同一数据源，桥梁身份与拍摄批次的隔离仍待验证。

| 模型 | mAP50 | mAP50–95 |
|---|---:|---:|
| 原 YOLOv8n（384） | 8.64% | 2.70% |
| YOLOv8n（640） | 9.62% | 3.40% |

[留出集来源与筛选记录](../artifacts/data/holdout_summary.json) · [留出评估原始数值](../artifacts/experiments/refinement_holdout.json)

## 本机 ONNX 部署

所选图使用 640 像素输入、`global`推理方案，阈值为 0.10。
固定 160 张验证照片，按 IoU≥0.50 逐类一对一匹配。CPU 推理中位数为 38.3 ms，p95 为 40.2 ms。计时包括推理与后处理。

| 已测部署设置 | 精确率 | 召回率 | F1 | 误检数 |
|---|---:|---:|---:|---:|
| 上一版展示设置 | 12.18% | 19.64% | 15.03% | 1024 |
| 当前展示设置 | 31.21% | 21.72% | 25.61% | 346 |

两代展示结果使用各自的验证阈值。这组数值用于评估部署时的误检与漏检，模型排名仍以验证 mAP50–95 为准。

[验证集 CPU 推理记录](../artifacts/experiments/deployed-evaluation-refinement-new.json)

[12 张固定样例的 PyTorch 与 ONNX 一致性](../artifacts/experiments/refinement_backend_parity.json) · [96 组图库核验](../artifacts/experiments/refinement_gallery.json) · [独立环境的离线安装包验证](../artifacts/experiments/refinement_offline_wheel.json) · [本机真实上传与结果下载](../artifacts/experiments/refinement_http.json)

## 原始证据

[完成的训练与逐类AP](../artifacts/experiments/refinement_results.json)、[逐轮曲线](../artifacts/experiments/refinement_learning_curves.json)、[留出评估前锁定的选择](../artifacts/experiments/refinement_selection.json)。
