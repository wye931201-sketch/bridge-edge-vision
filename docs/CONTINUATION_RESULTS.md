# 16 轮继续训练与复验

两组从各自在上一阶段保存的最佳权重出发，使用新的 SGD 优化器和学习率计划。保留固定的 766 张训练图、160 张验证图及 640 像素输入。RTX 4060 Laptop GPU 上完成 16 轮 FP32 训练，batch 为 4，seed 为 2026，初始学习率为 0.0015，最后 5 轮关闭 Mosaic。

| 模型 | 上一版 mAP50 | 续训 mAP50 | 上一版 mAP50–95 | 续训 mAP50–95 |
|---|---:|---:|---:|---:|
| YOLOv8n | 13.59% | 13.34% | 6.56% | 6.16% |
| RepViT＋YOLOv8 风格检测器＋AMSF | 9.75% | 9.44% | 4.40% | 4.22% |

RepViT 多尺度模型的裂缝 AP50 从 3.14% 升至 3.92%，剥落从 5.46% 升至 5.61%，锈蚀从 17.19% 降至 14.79%。YOLOv8n 的锈蚀 AP50 从 20.03% 升至 21.31%，裂缝从 9.09% 降至 7.51%。这组实验同时改变了学习率、训练预算和增强安排，只有一个随机种子。[逐类成绩与逐轮记录](../artifacts/experiments/continue16-s2026-20261205-results.json)

## 同源留出复验

先由固定验证集 mAP50–95 在两份新权重中锁定 YOLOv8n，再对比上一版 YOLOv8n。使用原来冻结的 128 张同源留出照片，两份模型均按 640 像素评估。

| 模型 | 留出 mAP50 | 留出 mAP50–95 |
|---|---:|---:|
| 上一版 YOLOv8n | 9.62% | 3.40% |
| 续训 YOLOv8n | 8.88% | 3.50% |

这批照片始终留在训练之外，此前已用于本项目评估。它与训练数据及验证集按文件路径和图像哈希隔离，桥梁身份未知。[模型锁定记录](../artifacts/experiments/continue16-s2026-20261205-selection.json) · [留出指标](../artifacts/experiments/holdout-continue16-s2026-20261205.json)

## 本机 ONNX 工作点

图中框按类别和 IoU≥0.50 与验证标注一对一匹配。每个续训模型在同一批验证图上扫描阈值，选择微平均 F1 较高的工作点。

| 模型 | 阈值 | 精确率 | 召回率 | F1 | 误报数 |
|---|---:|---:|---:|---:|---:|
| 上一版 YOLOv8n | 0.10 | 31.21% | 21.72% | 25.61% | 346 |
| 续训 YOLOv8n | 0.15 | 37.28% | 17.84% | 24.13% | 217 |
| 续训 RepViT＋AMSF | 0.08 | 33.33% | 16.74% | 22.28% | 242 |

在上一版完全空白的 34 张验证图中，续训 YOLOv8n 按 0.15 工作点找回 1 张匹配图，产生 3 个未匹配框。同为 0.10 阈值时，续训 YOLOv8n 召回率为 19.92%，上一版为 21.72%。本机默认使用上一版 YOLOv8n，续训 ONNX 可选择查看。自动补检与定向图库的结果另见[补检记录](RECHECK_RESULTS.md)。[部署比较](../artifacts/experiments/continue16-s2026-20261205-deployment-comparison.json)

## 复现命令

从项目根目录运行。数据目录、原始训练划分和上轮训练得到的本地权重应与已有实验记录一致。

```powershell
python scripts/refine_comparison.py --recipe configs/continuation.json --tag my-continuation --device 0 --variants yolov8n repvit-amsf
python scripts/lock_continuation.py --tag my-continuation
python scripts/evaluate_holdout.py --selection artifacts/experiments/my-continuation-selection.json --baseline-selection artifacts/experiments/refinement_selection.json --tag my-continuation --device 0
```

两类更新均支持输出 ONNX，部署步骤复用原来的[导出与验证流程](OPTIMIZATION_PROTOCOL.md#部署选择)。本轮结果根据已完成的训练记录和导出回放生成。
