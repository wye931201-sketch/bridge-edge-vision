# 未检出照片补检与 CPU 推理

对原对比图库中无候选或未检出目标类别的 25 组桥梁照片，依次使用整图水平翻转、中心区域裁剪和 RepViT＋AMSF 整图复核。新增框映射回原图，按类别去重，每张最多新增 4 个候选。原图库报告用于选中待复核的照片。其余 71 组沿用已校验的图片输出。

| 25 组定向复核 | 首轮 | 补检后 |
|---|---:|---:|
| 与标注匹配的目标数，类别相同且 IoU≥0.50 | 17 | 27 |
| 未匹配的预测框数 | 35 | 82 |
| 匹配的目标类别覆盖组数 | 0 | 6 |

第 11、13、22、24 组找回裂缝，第 44 组找回剥落，第 61 组找回锈蚀。共有 13 组出现目标类别候选，其中 6 组达到类别和位置匹配。图库中的“本轮补检”可筛出 25 组复核照片，新增框标为“补检”。[图库核验记录](../artifacts/experiments/recheck_gallery.json)

## 自动补检的验证

自动方案只在首轮空白时运行翻转，翻转仍空白才运行 RepViT＋AMSF。用固定阈值、同类别、IoU≥0.50 做一对一匹配。

| 图集与方案 | 精确率 | 召回率 | F1 | 真阳性 | 误报 |
|---|---:|---:|---:|---:|---:|
| 固定验证 160 张，首轮 | 31.21% | 21.72% | 25.61% | 157 | 346 |
| 固定验证 160 张，自动补检 | 30.92% | 22.41% | 25.98% | 162 | 362 |
| 同源留出 128 张，首轮 | 25.52% | 18.00% | 21.11% | 99 | 289 |
| 同源留出 128 张，自动补检 | 24.94% | 18.00% | 20.91% | 99 | 298 |

在验证集中，34 张首轮空白的照片触发翻转，其中 22 张继续运行 RepViT＋AMSF。5 张找回匹配，另有 2 张无本项目病害标注的照片出现候选。留出图中新增 9 个误报，召回率持平，因此部署使用首轮单模型推理。这里记录的是固定阈值下的指标。留出图来自同一数据源，已核对文件和图像哈希隔离。桥梁身份和拍摄地点的隔离未验证。[双图集复验记录](../artifacts/experiments/recheck_replay.json)

## 本机 CPU 单会话

YOLOv8n ONNX 输入 640、固定阈值 0.10，在同一台 Windows 电脑分别启动独立进程回放 160 张。逐张核对类别、坐标与分数一致。耗时包括预处理、推理和后处理。

| ONNX 推理线程 | 平均 | 中位数 | p95 |
|---|---:|---:|---:|
| 4 | 38.17 ms | 38.01 ms | 39.80 ms |
| 8 | 31.39 ms | 29.90 ms | 39.10 ms |

推理线程数可以通过项目 `.local/settings.json` 的整数 `onnx_threads` 设置，或用 `BRIDGE_EDGE_ONNX_THREADS` 临时覆盖。其他设备的速度应在该设备上复测。补检使用多次推理，单会话耗时表对应部署首轮。
[4 线程记录](../artifacts/experiments/deployed-evaluation-single-session-cpu4.json) · [8 线程记录](../artifacts/experiments/deployed-evaluation-single-session-cpu8.json)

## 复现

准备带既有验证阈值报告的主模型、RepViT＋AMSF ONNX、固定验证集和同源留出集。将 `$primary`、`$secondary`、`$previousGalleryReport`、`$newGallery` 分别设为两份权重、之前图库 JSON 和待生成目录的绝对路径。

```powershell
python scripts/evaluate_recheck.py --weights $primary --secondary $secondary --threads 8 --review-from $previousGalleryReport
$receipt = Get-Content artifacts/experiments/recheck_replay.json -Raw -Encoding utf8 | ConvertFrom-Json
Copy-Item artifacts/experiments/recheck_replay.json (Join-Path $env:BRIDGE_EDGE_WORKSPACE "reports/recheck_evidence-$($receipt.weights_sha256).json")
python main.py gallery --output $newGallery --review-from $previousGalleryReport --report-tag recheck
```

`BRIDGE_EDGE_WORKSPACE` 指向项目数据根目录。补检会校验旧图和结果图、两个 ONNX 权重及当前验证报告。输出目录用于存放完整的原图与结果图配对。现有的编号、原图及来源标注可用于比对两次输出。
