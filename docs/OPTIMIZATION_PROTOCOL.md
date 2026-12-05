# 本轮优化与对照协议

目标是改善真实识别效果，模型排名由验证结果决定。RepViT方案已经保留YOLOv8风格的特征融合和检测头，AMSF是在这个检测器中加入的额外模块。更换骨干、增加模块均不自动证明精度或边缘端效率更好。

## 固定条件与训练

保留原始766训练/160验证图、标签、15轮预实验权重与报告。三组从各自记录的最佳权重继续训练50轮，640输入、batch 4、seed 2026、SGD lr0=0.003，其余设置见`configs/refinement.json`。继续训练使用新的优化器与学习率计划，不能称为恢复旧优化器状态。

开始前验证数据和父权重哈希。框架重建模型后核验全部持久张量，覆盖骨干、特征融合、检测头和BN状态。每批检查损失，优化步骤检查梯度有限性。未完成预算的诊断和中断运行不进入最终三组表格。

与原预实验相比，输入尺寸、优化器和增强策略一起改变；旧/新表用于评估整体训练方案，不单独证明某个因素的因果效果。YOLO的COCO检测初始化与RepViT的ImageNet骨干初始化仍有差异。这一轮只有一个种子。

## 验证、选择与留出复核

三组完成后按固定160张验证图上的box mAP50–95选择候选，不预设AMSF版本第一。`summarize_refinement.py`保存选择的模型哈希及时间，之后才能运行`evaluate_holdout.py`。

额外留出图从同一数据源原始validation划分中，按文件名哈希确定顺序，排除原928张下载图片、精确重复、方向不明确图片，以及dHash距离<=2的自动相似候选。模型输出与成绩不参与选图。图片仍可能属于相同桥梁或拍摄批次；自动相似过滤不等于人工认证，因此称为图像层面的同源留出集，不称独立跨桥梁测试集。

留出集冻结在最终模型选择之前，只评估原YOLO基线与已锁定的最终候选；本轮不根据留出成绩改选模型、改阈值或继续调参。五类框仍由原分割来源转成，不能与原分割任务的mIoU混比。

## 部署选择

先导出 ONNX 并检查数值与检测框一致性，再比较全图、基础切片、少量大切片、多尺度和对比度视图。验证集上的置信度搜索按整体 F1 选择工作点。安装前用最终阈值复跑，记录 IoU、误检、漏检和 CPU 延迟。

裂缝辅助来自有来源与许可记录的上游单图，只在同时保住旧方案及当前选中检测方案的整体F1、裂缝精确率，并提高裂缝F1时启用。候选框及显示掩码都应用实际组件分数阈值。校准结果必须匹配当前权重及数据哈希。

PyTorch默认使用训练记录的尺寸，ONNX使用图输入尺寸。本地网页、导出图库采用相同的已验证推理选择。部署最终还需完成离线安装包、真实HTTP和原图/结果图核验。CPU时延、模型大小及Jetson实测状态分别记录。

## 复现入口

先按README完成预实验，使本地父权重与`artifacts/experiments/pilot_results.json`一致；脚本从该记录读取父权重文件名。

```powershell
python scripts/prepare_holdout.py --count 128
python scripts/refine_comparison.py --tag my-refinement --device 0
python scripts/summarize_refinement.py --tag my-refinement
python scripts/evaluate_holdout.py --selection path/to/my-refinement-selection.json --device cpu
```

CUDA 版本依赖见 `requirements-cuda.txt`，也支持 `--device cpu`。新运行使用不同的标签。如果训练中断，同一个标签可加 `--resume` 恢复。脚本会检查已完成记录、优化器状态和逐轮日志。

要在本机采用对照中选出的 ONNX 模型，可执行以下部署检查。把 `path/to/selected.onnx` 改为已验证导出的模型路径。

```powershell
python scripts/compare_inference_profiles.py --weights path/to/selected.onnx --tag my-refinement --sweep .05 .10 .20 .25 .30 .35 .40 .50 --install
python scripts/evaluate_crack_auxiliary.py --weights path/to/selected.onnx --tag my-refinement --install
python scripts/evaluate_deployed.py --weights path/to/selected.onnx --tag my-refinement
python main.py gallery --weights path/to/selected.onnx --output path/to/对比
```
