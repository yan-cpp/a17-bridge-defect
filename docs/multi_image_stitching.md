# 多张同地点图片拼接与识别

## 功能

`stitch-predict` 接收两张或多张来自同一地点、具有重叠区域的巡检照片，依次完成：

1. 读取并规范化图片，保留命令行或文件夹中的拍摄顺序。
2. 在缩小图上提取 SIFT 特征，使用 Lowe ratio test 和 RANSAC 估计单应矩阵。
3. 将全部图片变换到第一张图片的坐标中，计算全景边界。
4. 使用距离变换羽化重叠区域，生成无黑边占位的全景图。
5. 对全景图复用大图切块、Mask 去重和跨块裂缝续接。
6. 输出全景原图、识别标注图、实例 Mask、`predictions.json` 和 `result.json`。
7. 保存统一结构的 `recognition_data.json` 和 `recognition_data.csv`。

## 输入要求

- 至少两张图片。
- 图片属于同一地点，相邻图片建议有 `20%-40%` 的重叠区域。
- 尽量保持原始拍摄顺序；文件夹和通配符输入会按文件名自然排序。
- 标定系数必须在拼接和识别前确定。单应变换会改变像素几何，因此不能直接套用单张原图的
  `mm_per_pixel` 进行跨视角物理测量。

## 命令

显式传入多张图片：

```powershell
cd D:\zm\newA\a17-bridge-defect
$env:PYTHONPATH = "$PWD\src"

python -m a17 stitch-predict `
  --model weights/a17_seg_v2_frozen.pt `
  --source photos\part_1.jpg photos\part_2.jpg photos\part_3.jpg `
  --output outputs\stitch_predict\bridge_01 `
  --tile 1024 --overlap 128 --conf 0.10 --half
```

传入一个文件夹：

```powershell
python -m a17 stitch-predict `
  --model weights/a17_seg_v2_frozen.pt `
  --source photos\bridge_01 `
  --output outputs\stitch_predict\bridge_01
```

传入通配符：

```powershell
python -m a17 stitch-predict `
  --model weights/a17_seg_v2_frozen.pt `
  --source "photos\bridge_01\*.jpg" `
  --output outputs\stitch_predict\bridge_01
```

## 输出

```text
outputs/stitch_predict/bridge_01/
├── panorama.jpg       拼接后的全景图
├── annotated.jpg      全景图上的识别框和 Mask
├── predictions.json   拼接后识别出的实例列表
├── result.json        输入图片、配准参数、识别统计和完整结果
├── recognition_data.json 统一版本的结构化识别数据
├── recognition_data.csv  可表格分析的单实例数据
└── masks/             每个实例的局部二值 Mask
```

`result.json` 中的关键字段：

- `stitch.registrations`：每张图片匹配到哪一张、特征匹配数、RANSAC 内点数。
- `stitch.transforms`：每张原图到全景图的 `3x3` 单应矩阵。
- `stitch.panorama_width/height`：拼接结果尺寸。
- `inference.detection_count`：拼接后检出的实例数。
- `inference.class_counts`：按病害类别统计的实例数。
- `predictions`：每个实例的类别、置信度、全景坐标框、Mask 路径和量化结果。

## Demo

启动 `run_demo.bat` 后，在主页面一次选择多张图片即可进入多图拼接模式。
结果页直接展示拼接后的标注图、识别数量和病害类别统计，并列出每张输入图的
RANSAC 配准内点、实例 bbox、切块来源数和缝隙续接次数。

为避免跨视角单应变换造成虚假的物理量，Demo 的多图模式不输出毫米长度；
需要测量时应先建立拼接后坐标系的现场标定。

## 增强配准失败的排查

默认参数已经适用于普通桥梁巡检照片。若配准失败：

1. 确认图片来自同一地点，而不是只有相似纹理的不同构件。
2. 确认图片确实有重叠区域，单纯首尾相接无法自动恢复中间内容。
3. 降低 `--min-inliers` 可以放宽条件，但会增加错配风险。
4. 调整 `--ratio-test` 时通常应保持在 `0.70-0.80`。
5. 图片过大时可降低 `--max-dimension` 加快特征匹配；该参数只影响配准，不降低最终全景分辨率。
6. 拼接完成后必须人工检查 `panorama.jpg`。若结构错位，不要使用对应识别和测量结果。
