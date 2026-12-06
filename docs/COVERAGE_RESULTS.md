# 桥梁病害漏检诊断与扩充训练

## 为什么原模型分数偏低

上一版 YOLOv8n 在 160 张固定验证图上有 723 个标注目标。置信度固定为 0.10，同类别且框的交并比达到 0.50 时算作匹配。实测正确匹配 157 个、漏检 566 个、误报 346 个。566 个漏检里有 509 个没有交并比达到 0.30 的同类候选，且没有交并比达到 0.50 的异类候选。

把置信度降到 0.05 后，正确匹配增加 32 个，误报增加 334 个。诊断时把匹配门槛放宽到 IoU 0.30，正确匹配也只增加 28 个。多数漏检需要模型产生更可靠的候选框。[漏检诊断原始数值](../artifacts/experiments/coverage_diagnosis.json)

## 扩充训练数据

从原始训练划分补进 1,034 张，训练图由 766 张增至 1,800 张。优先覆盖样本较少的类别，再按固定哈希顺序补齐。检查图像、标注、方向和重复风险，所增加的训练图与验证和留出文件均进行低距离感知哈希筛查。160 张验证图和 128 张同源留出图沿用原始文件及标签哈希。

| 类别 | 原训练框 | 扩充后训练框 | 原验证 AP50 | 扩充后验证 AP50 |
|---|---:|---:|---:|---:|
| 裂缝 | 357 | 930 | 9.09% | 9.07% |
| 混凝土剥落 | 963 | 2,334 | 9.13% | 10.54% |
| 露筋 | 208 | 668 | 26.91% | 33.36% |
| 锈蚀 | 1,219 | 3,329 | 20.03% | 25.28% |
| 蜂窝麻面 | 76 | 308 | 2.77% | 10.19% |

从上一版最佳权重开始续训 20 轮，输入保持 640 像素。使用 RTX 4060 Laptop GPU、batch 8 和 SGD，初始学习率为 0.0025。训练量及学习率安排同时调整，本表记录组合结果。蜂窝麻面和露筋改善较大，裂缝 AP50 基本持平。[数据审计](../artifacts/data/coverage-v1_summary.json) · [训练结果](../artifacts/experiments/coverage20-s2026-20261206-results.json)

## 固定验证集结果

| 指标 | 上一版 YOLOv8n | 扩充训练后 |
|---|---:|---:|
| mAP50 | 13.59% | 17.69% |
| mAP50–95 | 6.56% | 9.11% |
| 本机 ONNX 召回率，置信度 0.10 | 21.72% | 23.79% |
| 本机 ONNX 精确率，置信度 0.10 | 31.21% | 34.13% |
| 正确匹配框 | 157 | 172 |
| 漏检 | 566 | 551 |
| 误报 | 346 | 332 |

按固定验证集的 mAP50–95 锁定训练权重。ONNX 使用 640 像素整图推理，分数阈值由验证集选定。两次实际推理均取 0.10。[模型锁定与权重哈希](../artifacts/experiments/coverage20-s2026-20261206-selection.json) · [本机对比](../artifacts/experiments/coverage20-s2026-20261206-deployment-comparison.json)

## 128 张同源留出图复验

| 指标 | 上一版 YOLOv8n | 扩充训练后 |
|---|---:|---:|
| mAP50 | 9.62% | 13.68% |
| mAP50–95 | 3.40% | 5.82% |
| 本机 ONNX 召回率，置信度 0.10 | 18.00% | 24.00% |
| 本机 ONNX 精确率，置信度 0.10 | 25.52% | 34.02% |
| 正确匹配框 | 99 | 132 |
| 误报 | 289 | 256 |

这批照片曾用于上轮评估，按文件路径和图像哈希与本轮训练隔离。桥梁身份和采集批次未知。[留出 mAP 原始数值](../artifacts/experiments/holdout-coverage20-s2026-20261206.json) · [留出 ONNX 回放](../artifacts/experiments/holdout-deployment-coverage20-s2026-20261206.json)

## 本机模型和图像对比

新版 YOLOv8n 已作为本机默认，ONNX 在同一台 Windows 电脑以 8 线程回放 160 张验证图，中位数为 30.3 ms。上一版为 30.9 ms，计时均包括图像预处理、推理和后处理。

在上一版单次推理完全没框的 34 张里，新版找回 3 张有正确匹配的照片。96 组图库已更新。同一批 72 组桥梁照片里，单次推理匹配到目标类别的组数从 28 增为 29。单独保存的上轮定向补检版匹配了 34 组，可用于查看本次单次推理漏掉的局部例子。[图像与对比页核验](../artifacts/experiments/coverage20-s2026-20261206-gallery.json)

## 复现

从项目根目录运行，数据目录里包含前一轮最佳权重、原 766/160 数据集和冻结的同源留出集。

```powershell
python scripts/prepare_coverage.py --profile coverage-v1 --train-count 1800
python scripts/refine_comparison.py --recipe configs/coverage.json --tag my-coverage --device 0 --variants yolov8n
python scripts/lock_continuation.py --tag my-coverage
python scripts/evaluate_holdout.py --selection artifacts/experiments/my-coverage-selection.json --baseline-selection artifacts/experiments/refinement_selection.json --tag my-coverage --device 0
```

复用已有的[导出与部署检查](OPTIMIZATION_PROTOCOL.md#部署选择)。验证集与留出集的 ONNX 回放分别由 `scripts/evaluate_deployed.py` 和 `scripts/evaluate_holdout_deployed.py` 生成。
