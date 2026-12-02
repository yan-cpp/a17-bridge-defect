# 识别数据结构与保存格式

## 目的

每次图片、拼接图或视频推理都会在输出目录额外保存：

- `recognition_data.json`：完整、嵌套、带版本号的结构化识别数据。
- `recognition_data.csv`：展开后的实例表，可直接用 Excel 或 pandas 读取。

原有 `predictions.json`、`detections.jsonl` 和 `result.json` 继续保留，避免影响已有脚本。

## JSON 顶层字段

| 字段 | 说明 |
|---|---|
| `schema_version` | 数据结构版本，当前为 `1.0.0` |
| `recognition_id` | 本次识别任务唯一 ID |
| `created_at` | UTC 创建时间 |
| `source_type` | `image`、`stitched_image` 或 `video` |
| `sources` | 原始图片或视频路径 |
| `canvas` | 推理画布宽、高以及是否切块 |
| `model` | 模型路径和可选版本 |
| `parameters` | 置信度、IoU 和人工复核阈值 |
| `measurement` | 标定来源、比例尺和测量可信状态 |
| `summary` | 实例数、类别统计、有效量化数和待复核数 |
| `defects` | 每个病害实例的详细数据 |
| `metadata` | 视频帧数、拼接图或输出文件等任务补充信息 |

## 单个病害实例

```json
{
  "instance_id": 1,
  "class": {
    "key": "crack",
    "name_zh": "混凝土裂缝"
  },
  "confidence": 0.93,
  "bbox_xyxy": [120.0, 340.0, 580.0, 410.0],
  "mask": {
    "path": "masks/sample_001.png",
    "storage": "local_roi",
    "origin_xy": [114, 27],
    "size_wh": [460, 70],
    "area_px": 52420,
    "skeleton_path": "masks/sample_001_skeleton.png"
  },
  "measurement": {
    "valid": true,
    "status": "verified",
    "length_mm": 182.4,
    "width_mm_p95": 1.7,
    "width_mm_max": 2.3,
    "area_mm2": 304.1,
    "scale_mm_per_pixel": 0.42
  },
  "requires_manual_review": false,
  "review_reasons": [],
  "attributes": {
    "source_count": 3,
    "bridge_count": 1
  }
}
```

`requires_manual_review` 在置信度低于 `0.20`，或物理测量使用临时/未验证标定时为 `true`。原始后处理字段放在 `attributes`，不会因为结构统一而丢失。

## CSV 字段

CSV 每个病害实例一行，包含：

- 任务：`recognition_id`、`created_at`、`source_type`、`source_path`。
- 识别：`instance_id`、`track_id`、`class_key`、`class_name_zh`、`confidence`。
- 几何：`bbox_x1/y1/x2/y2`、Mask 路径、局部 Mask 原点与尺寸。
- 量化：像素长度、中心线长度、毫米长度、P95/最大宽度、面积和比例尺。
- 审核：测量状态、量化有效标志、复核标志和复核原因。

## 代码入口

```python
from a17.recognition_data import load_recognition_data, save_recognition_data

paths = save_recognition_data(
    "outputs/example",
    detections,
    source_type="image",
    sources=["path/to/image.jpg"],
    confidence_threshold=0.10,
)

data = load_recognition_data(paths["json"])
```

也可以直接读取已保存文件：

```python
data = load_recognition_data("outputs/example/recognition_data.json")
print(data["summary"]["class_counts"])
```
