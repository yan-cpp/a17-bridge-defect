# A17 Bridge Defect Detection

基于低空无人机视觉的桥梁表观病害精细化智能检测与分割项目，对应第十七届中国大学生服务外包创新创业大赛 A17 赛题。

第一阶段完成检测、实例分割、物理量化和本地 Demo 的完整闭环，目标类别为：

- `crack`：混凝土裂缝
- `spalling`：剥落或掉块
- `exposed_rebar`：钢筋裸露

第二阶段待补充类别：

- `rust`：钢结构锈蚀
- `efflorescence`：泛碱或渗水
- `honeycomb`：蜂窝面

## 当前进展

已完成：

- GYU-DET 完整检测模型（YOLO11n-detect，60 epochs）。
- dacl10k + CrackSeg9k + Concrete Crack Segmentation + SDNET2018 合并数据集的分割模型（YOLO11n-seg）。
- 高分辨率长训练和边界损失微调。
- mAP、Mask mAP、FPS 评估脚本和基线指标表。
- 实例 Mask 的物理量化（最长中心线实际长度、P95/最大宽度、面积）。
- 本地 Demo：支持上传图片、示例图片点击、大图自动切块推理、标注图展示和 JSON 输出。
- 视频推理：支持上传或命令行输入巡检视频，逐帧检测/分割、跨帧 IoU 跟踪，输出标注视频和 JSONL。
- 识别结果数据化：图片、拼接图和视频统一保存 `recognition_data.json` 与 `recognition_data.csv`。
- 4K 滑动窗口推理与耗时基准、TensorRT/ONNX 导出脚本。

## 目录结构

```text
configs/       类别映射、标注规范、训练配置和指标模板
docs/          需求、环境、数据卡、指标和量化说明
src/a17/       Python 包（数据、训练、评估、量化、Demo）
tests/         单元测试
scripts/       数据转换、训练和评估的 PowerShell 脚本
data/          原始数据、中间数据和处理数据，不提交到 Git
outputs/       模型输出、评估结果和 Demo 产物，不提交到 Git
weights/       模型权重，不提交到 Git
runs/          训练运行产物，不提交到 Git
run_demo.bat   双击启动本地 Demo
```

## 环境与快速开始

```powershell
cd D:\zm\newA\a17-bridge-defect
$env:PYTHONPATH = "$PWD\src"
python -m a17 doctor
python -m a17 validate-config
python -m a17 smoke
python -m unittest discover -s tests -v
```

如需创建虚拟环境：

```powershell
.\scripts\bootstrap.ps1
```

## 数据

数据文件位于 `data/`，已通过 `.gitignore` 排除。主要数据集：

| 数据集 | 用途 | 处理结果 |
|---|---|---|
| GYU-DET | 检测主数据 | `data/processed/gyu_det` |
| dacl10k | 分割主数据 | `data/processed/dacl10k` |
| CrackSeg9k | 裂缝分割补充 | `data/processed/crackseg9k` |
| Concrete Crack Segmentation | 高分辨率裂缝补充 | `data/processed/concrete_crack_seg` |
| SDNET2018 | 背景负样本 | `data/processed/sdnet2018_background` |
| 合并数据集 | 分割训练 | `data/processed/a17_combined`（train 7114 / val 979） |
| Kansas Bridge Defect | 无人机桥梁标注图像 + 原始巡检视频 | 见 `docs/video_data.md` |

数据说明见：

- `docs/video_data.md`
- `docs/dataset_manifest.md`
- `docs/dacl10k_data_card.md`
- `docs/supplement_data_cards.md`
- `docs/gyu_det_data_card.md`
- `docs/annotation_spec.md`
- `configs/data_mapping.json`
- `configs/class_map.json`

## 训练

检测模型：

```powershell
python -m a17.train.train_yolo --task detect --model yolo11n.pt --data data/processed/gyu_det/dataset.yaml --epochs 60 --imgsz 640 --batch 8
```

分割模型：

```powershell
python -m a17.train.train_yolo --task segment --model yolo11n-seg.pt --data data/processed/a17_combined/dataset.yaml --epochs 40 --imgsz 1024 --batch 2
```

边界损失微调：

```powershell
python -m a17.train.train_boundary --model runs/segment/outputs/train/dacl_seg_highres_long/weights/best.pt --data data/processed/a17_combined/dataset.yaml --epochs 10 --imgsz 640 --batch 6 --boundary-weight 0.3
```

## 评估

检测评估：

```powershell
python -m a17.eval.evaluate --model runs/detect/outputs/train/gyu_det_full_v2/weights/best.pt --data data/processed/gyu_det/dataset.yaml --task detect --imgsz 640 --split val --name gyu_det_full_v2
```

分割评估：

```powershell
python -m a17.eval.evaluate --model weights/a17_seg_v3_frozen.pt --data data/processed/a17_combined/dataset.yaml --task segment --imgsz 1024 --split val --name a17_seg_v3_frozen
```

4K 切块性能基准：

```powershell
python -m a17.eval.parallel_tile --model weights/a17_seg_v3_frozen.engine --image path/to/4k.jpg --tile 1024 --overlap 128 --imgsz 1024 --batch-size 4 --repeat 10 --scale 0.42 --with-outputs
```

TensorRT/ONNX 导出：

```powershell
python -m a17.deploy --model weights/a17_seg_v3_frozen.pt --format engine --imgsz 1024 --half
```

## 量化

从实例 Mask 计算裂缝主中心线长度、P95 宽度、最大宽度和面积：

```powershell
python -m a17 quantify-mask `
  --mask path/to/mask.png `
  --calibration configs/calibration_v2.json
```

分割预测并导出 Mask、兼容 JSON、结构化识别数据和量化结果：

```powershell
python -m a17 predict-seg `
  --model weights/a17_seg_v3_frozen.pt `
  --source path/to/image.jpg `
  --calibration configs/calibration_v2.json `
  --imgsz 1024 --tile 1024 --overlap 128 --half
```

`length_mm` 现在取每个连通裂缝的最长 8 邻接中心线路径，短支路不会直接累加到主裂缝长度。JSON 同时输出 `total_centerline_px` 和 `branch_length_px` 供复核。

每次识别还会生成 `recognition_data.json` 和 `recognition_data.csv`。前者包含任务元信息、类别、bbox、Mask、量化指标和人工复核状态，后者为便于表格分析的扁平实例表。字段定义见 `docs/recognition_data.md`。

`configs/calibration_v2.json` 当前标记为 `provisional=true`，只能用于联调展示。正式测量前必须用现场标尺或已知尺寸参考物生成新的标定文件；Demo 和 JSON 都会保留标定来源及 `measurement_status`。

例如，参考物在图片中占 `640 px`、实际长度为 `300 mm`：

```powershell
python -m a17.calibrate `
  --pixels 640 `
  --known-mm 300 `
  --calibration-id bridge_site_20261022 `
  --source-image path/to/calibration_image.jpg `
  --notes "同一拍摄距离和俯角下使用" `
  --output configs/calibration_field.json
```

然后将命令中的 `--calibration configs/calibration_v2.json` 换成新文件。

详见 `docs/quantification.md`。

## 视频识别

当前模型采用逐帧实例分割加轻量 IoU 跟踪，因此现有图像模型不需要重新训练
即可识别巡检视频。推荐使用 CC BY 4.0 的 Kansas 无人机桥梁巡检视频，下载
方式和数据边界见 `docs/video_data.md`。

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m a17 predict-video `
  --model weights/a17_seg_v3_frozen.pt `
  --source path/to/bridge_inspection.mp4 `
  --output outputs/predict_video/bridge_demo `
  --imgsz 1024 --conf 0.10 --tile 1024 --overlap 128 --half
```

快速检查一小段视频：

```powershell
python -m a17 predict-video `
  --model weights/a17_seg_v3_frozen.pt `
  --source path/to/bridge_inspection.mp4 `
  --output outputs/predict_video/quick_check `
  --frame-stride 5 --max-frames 120 --half
```

输出包括 `annotated.mp4`、逐帧 `detections.jsonl`、含轨迹汇总的
`video_report.json`，以及结构化 `recognition_data.json` / `recognition_data.csv`。
`--max-frames` 统计的是实际推理帧数；`0` 表示处理
完整视频。

## 多图拼接识别

同一地点、相邻重叠的多张照片可以先拼接成全景图，再执行大图切块识别：

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m a17 stitch-predict `
  --model weights/a17_seg_v3_frozen.pt `
  --source photos/part_1.jpg photos/part_2.jpg photos/part_3.jpg `
  --output outputs/stitch_predict/bridge_01 `
  --tile 1024 --overlap 128 --conf 0.10
```

`--source` 也可以传文件夹或通配符。输出包括拼接原图 `panorama.jpg`、
识别标注图 `annotated.jpg`、实例结果 `predictions.json`、完整配准与统计
信息 `result.json`、结构化 `recognition_data.json` / `recognition_data.csv`
以及实例 Mask。实现采用 SIFT 特征、RANSAC 单应变换和
羽化融合，详见 `docs/multi_image_stitching.md`。

## 本地 Demo

双击 `run_demo.bat`，或手动运行：

```powershell
cd D:\zm\newA\a17-bridge-defect
$env:PYTHONPATH = "$PWD\src"
python -m a17.demo_server --model weights/a17_seg_v3_frozen.pt --port 8765
```

完成 TensorRT engine 构建后，可把 `--model` 改为 `weights/a17_seg_v3_frozen.engine`；`run_demo_v2.bat` 会自动优先使用该 engine。

浏览器打开 `http://127.0.0.1:8765/`，可上传单张图片、一次选择多张同地点重叠照片、上传视频或点击示例图片。单图自动进行检测、分割、量化和可视化；多图先拼接全景图，再显示识别标注、实例统计和配准内点信息；视频逐帧识别并生成可在页面播放的标注 MP4。大图自动滑动窗口切块并续接相邻裂缝片段。页面可调整置信度阈值，默认 `0.10`；低于 `0.20` 的结果会提示人工复核。命令行窗口需要保持打开。Demo 默认最多推理 180 个采样帧（每 3 帧采样 1 帧），可通过 `--video-max-frames` 和 `--video-frame-stride` 调整。

所有新上传和识别结果统一保存在 `outputs/recognition/`；每张图片或每个视频
使用独立子目录，其中包含原始上传文件、Mask、`predictions.json`、
`recognition_data.json` 和 `recognition_data.csv`。

## 基线指标

检测（GYU-DET 验证集，YOLO11n-detect）：

- box mAP50：0.448
- box mAP50-95：0.257

分割（合并数据集验证集，YOLO11n-seg v6 长尾微调）：

- mask mAP50：0.184
- mask mAP50-95：0.0707
- crack mask mAP50：0.0724
- spalling mask mAP50：0.188
- exposed_rebar mask mAP50：0.290

完整指标见 `docs/baseline_metrics.md` 和 `outputs/eval/`。

v6 微调的训练参数、模型选择和权重哈希见 `docs/training_v6.md`，部署清单见
`configs/model_v3_freeze.json`。

## 注意事项

- 数据、权重和输出文件不进入 Git，Clone 后需重新下载数据并训练。
- dacl10k 使用 CC BY-NC 4.0 许可证，仅限非商业用途；正式参赛或商用前需确认合规。
- 当前 RTX 5060 Laptop GPU 上，TensorRT 4K 推理与拼接 P50 为 111.26 ms，含量化和 ROI 掩膜写盘的完整路径 P50 为 176.53 ms、P95 为 182.64 ms；结果基于单张 4K 延迟测试图，完整验证集仍需复测。
