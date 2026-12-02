"""Local HTTP demo for A17 segmentation and quantification.

Convenience features:
- upload an image directly from the browser (no need to type a path)
- upload several overlapping photos and detect defects on a stitched panorama
- clickable sample images from the processed datasets
- automatic tiling for large images so thin cracks are not lost
Localhost only.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import re
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, quote

import cv2
import numpy as np

from .calibrate import attach_measurement_metadata, resolve_measurement_scale
from .recognition_data import (
    RECOGNITION_CSV_NAME,
    RECOGNITION_JSON_NAME,
    save_recognition_data,
)

SAMPLE_DIRS = [
    "data/processed/dacl10k_subset/images/val",
    "data/processed/concrete_crack_seg/images/train",
    "data/processed/crackseg9k/images/val",
    "data/processed/sdnet2018_background/images/val",
]

COLORS = {
    "crack": (0, 0, 255),
    "spalling": (255, 0, 0),
    "exposed_rebar": (0, 255, 0),
}
DEFAULT_COLOR = (255, 255, 0)
RECOGNITION_OUTPUT_ROOT = Path("outputs/recognition")


def sample_links(scale_default: float) -> str:
    items = []
    for directory in SAMPLE_DIRS:
        base = Path(directory)
        if not base.exists():
            continue
        files = [p for p in base.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")][:4]
        for file_path in files:
            href = (
                "/predict?image="
                + quote(str(file_path.resolve()).replace("\\", "/"), safe="/:")
                + f"&scale={scale_default}"
            )
            items.append(f'<a href="{href}">{base.parent.name}/{base.name}/{file_path.name}</a>')
    if not items:
        return "<p>暂无示例图片</p>"
    return "<div class='links'>" + "<br>".join(items) + "</div>"


HTML = """<!doctype html>
<meta charset="utf-8">
<title>A17 Bridge Defect Demo</title>
<style>
  body{font-family:Arial,sans-serif;max-width:980px;margin:28px auto;color:#1f2937}
  h2{margin-bottom:6px}
  .card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:18px;margin-top:16px}
  input[type=file]{padding:6px}
  button{background:#1d4ed8;color:#fff;border:0;border-radius:6px;padding:8px 16px;cursor:pointer}
  a{color:#1d4ed8;text-decoration:none}
  .links a{display:inline-block;margin:4px 8px 4px 0;padding:4px 8px;border:1px solid #dbeafe;background:#eff6ff;border-radius:6px;font-size:13px}
  img{max-width:100%;border:1px solid #e2e8f0;border-radius:8px;margin-top:12px}
  ul{margin-top:10px}
</style>
<h2>A17 桥梁病害分割 Demo</h2>
<p>上传单张图片、巡检视频，或一次选择多张同地点重叠照片；多图会先拼接再识别。</p>

<div class="card">
  <form action="/upload" method="post" enctype="multipart/form-data">
    <div>选择图片或视频（可多选）：<input type="file" name="file" accept="image/*,video/*" multiple></div>
    <div style="margin-top:4px;color:#64748b;font-size:13px">
      多选时请选择同一地点、相邻照片有 20%-40% 重叠区域的图片；视频每次只能上传一个。
    </div>
    <div style="margin-top:8px">毫米每像素（可覆盖标定值）：<input name="scale" type="number" step="0.01" value="{scale_default}"></div>
    <div style="margin-top:4px;color:#64748b;font-size:13px">{calibration_note}</div>
    <div style="margin-top:4px;color:#b45309;font-size:13px">多图拼接模式只输出识别与像素坐标，不使用毫米系数。</div>
    <div style="margin-top:8px">置信度阈值：<input name="conf" type="number" min="0.01" max="0.95" step="0.01" value="{conf_default}"></div>
    <div style="margin-top:4px;color:#64748b;font-size:13px">阈值越低越容易检出弱裂缝，但误检也会增加。建议先用 0.10 检查，再按验证结果调整。</div>
    <div style="margin-top:10px"><button type="submit">上传并运行</button></div>
  </form>
</div>

<div class="card">
  <div>示例图片：</div>
  {samples}
</div>
"""


def draw_boxes(image: np.ndarray, records: list[dict]) -> np.ndarray:
    canvas = image.copy()
    for item in records:
        color = COLORS.get(item.get("class_key"), DEFAULT_COLOR)
        bbox = item.get("bbox_xyxy")
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{item.get('class_key')} {item.get('confidence', 0):.2f}"
        cv2.putText(canvas, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return canvas


def paint_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    origin: list[int] | tuple[int, int] | None = None,
) -> None:
    """Paint a full-image or localized ROI mask in place."""
    x, y = [int(value) for value in (origin or (0, 0))]
    height, width = canvas.shape[:2]
    mask_height, mask_width = mask.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(width, x + mask_width)
    y2 = min(height, y + mask_height)
    if x1 >= x2 or y1 >= y2:
        return
    selection = np.asarray(mask)[y1 - y : y2 - y, x1 - x : x2 - x] > 0
    canvas[y1:y2, x1:x2][selection] = color


def prediction_label(item: dict) -> str:
    label = f"{item.get('class_key')} {float(item.get('confidence', 0.0)):.2f}"
    if item.get("length_mm") is not None:
        prefix = (
            "L≈"
            if item.get("measurement_status") in {"provisional", "manual_override"}
            else "L="
        )
        label += f" {prefix}{float(item['length_mm']):.1f}mm"
    if item.get("width_mm_p95") is not None:
        label += f" W95={float(item['width_mm_p95']):.2f}mm"
    return label


def draw_predictions(image: np.ndarray, records: list[dict]) -> np.ndarray:
    """Draw stitched masks and boxes on the original image."""
    overlay = image.copy()
    for item in records:
        color = COLORS.get(item.get("class_key"), DEFAULT_COLOR)
        mask = item.get("mask")
        if mask is None and item.get("mask_path"):
            mask_path = Path(item["mask_path"])
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            paint_mask(overlay, np.asarray(mask), color, item.get("mask_origin"))
        bbox = item.get("bbox_xyxy")
        if bbox:
            x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = prediction_label(item)
            cv2.putText(
                overlay,
                label,
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
    return cv2.addWeighted(image, 0.45, overlay, 0.55, 0)


def draw_annotations(image_path: Path, predictions: list[dict]) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image for overlay: {image_path}")
    overlay = image.copy()
    for item in predictions:
        color = COLORS.get(item.get("class_key"), DEFAULT_COLOR)
        mask_path = item.get("mask_path")
        if mask_path and Path(mask_path).exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                paint_mask(overlay, mask, color, item.get("mask_origin"))
        bbox = item.get("bbox_xyxy")
        if bbox:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = prediction_label(item)
            cv2.putText(overlay, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return cv2.addWeighted(image, 0.45, overlay, 0.55, 0)


def encode_jpeg_data_uri(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise ValueError("Failed to encode annotated image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def media_url(path: str | Path) -> str:
    if not path:
        return "#"
    return "/media?path=" + quote(str(Path(path).resolve()).replace("\\", "/"), safe="/:")


def stitch_result_html(result: dict) -> str:
    stitch = result.get("stitch") or {}
    inference = result.get("inference") or {}
    inputs = result.get("inputs") or []
    registrations = stitch.get("registrations") or []
    predictions = result.get("predictions") or []
    class_counts = inference.get("class_counts") or {}
    class_text = "、".join(f"{key}: {value}" for key, value in class_counts.items()) or "未检出"

    input_rows = []
    for index, item in enumerate(inputs, start=1):
        input_rows.append(
            "<tr>"
            f"<td>{index}</td>"
            f"<td>{html.escape(Path(item.get('path', '')).name)}</td>"
            f"<td>{item.get('width', '-')} × {item.get('height', '-')}</td>"
            "</tr>"
        )

    registration_rows = []
    for item in registrations:
        matched = item.get("matched_image_index")
        method = str(item.get("method", "-"))
        matches = item.get("matches")
        inliers = item.get("inliers")
        ratio = item.get("inlier_ratio")
        registration_rows.append(
            "<tr>"
            f"<td>{int(item.get('image_index', 0)) + 1}</td>"
            f"<td>{int(matched) + 1 if matched is not None else '基准'}</td>"
            f"<td>{method}</td>"
            f"<td>{matches if matches is not None else '-'}</td>"
            f"<td>{inliers if inliers is not None else '-'}</td>"
            f"<td>{f'{float(ratio):.1%}' if ratio is not None else '-'}</td>"
            "</tr>"
        )

    prediction_rows = []
    for item in predictions:
        bbox = item.get("bbox_xyxy") or []
        bbox_text = ", ".join(f"{float(value):.0f}" for value in bbox) or "-"
        source_count = int(item.get("source_count", 1) or 1)
        bridge_count = int(item.get("bridge_count", 0) or 0)
        prediction_rows.append(
            "<tr>"
            f"<td>{item.get('instance_id', '-')}</td>"
            f"<td>{html.escape(str(item.get('class_key', '-')))}</td>"
            f"<td>{float(item.get('confidence', 0.0)):.2f}</td>"
            f"<td>{bbox_text}</td>"
            f"<td>{source_count}</td>"
            f"<td>{bridge_count}</td>"
            "</tr>"
        )
    if not prediction_rows:
        prediction_rows.append("<tr><td colspan='6'>未检出目标，可降低置信度阈值后人工复核。</td></tr>")

    annotated_url = media_url(inference.get("annotated_path", ""))
    panorama_url = media_url(stitch.get("panorama_path", ""))
    predictions_url = media_url(inference.get("predictions_path", ""))
    result_name = "result.json"
    result_url = media_url(Path(inference.get("predictions_path", "")).parent / result_name)
    recognition = result.get("recognition_data") or {}
    recognition_json_url = media_url(recognition.get("json", ""))
    recognition_csv_url = media_url(recognition.get("csv", ""))
    width = int(stitch.get("panorama_width", 0))
    height = int(stitch.get("panorama_height", 0))
    confidence = float(inference.get("confidence", 0.0))
    return f"""<!doctype html>
<meta charset="utf-8">
<title>A17 Multi-image Result</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1180px;margin:28px auto;color:#1f2937}}
img{{max-width:100%;border:1px solid #e2e8f0;border-radius:8px;background:#f8fafc}}
table{{width:100%;border-collapse:collapse;margin-top:10px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:7px 8px;text-align:left;font-size:14px}}
th{{background:#f8fafc}}
.card{{border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin-top:16px}}
.facts{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px 20px}}
a{{color:#1d4ed8;text-decoration:none}}
.muted{{color:#64748b;font-size:13px}}
</style>
<h2>多图拼接识别结果</h2>
<div class="card">
  <div class="facts">
    <div>输入图片：{len(inputs)} 张</div>
    <div>拼接尺寸：{width} × {height}</div>
    <div>识别实例：{int(inference.get("detection_count", 0))}</div>
    <div>类别统计：{html.escape(class_text)}</div>
    <div>置信度阈值：{confidence:.2f}</div>
    <div>配准：SIFT + RANSAC</div>
  </div>
</div>
<div class="card">
  <h3>拼接后识别图</h3>
  <img src="{annotated_url}" alt="stitched defect prediction">
  <p>
    <a href="{panorama_url}">拼接原图</a> ·
    <a href="{annotated_url}">识别标注图</a> ·
    <a href="{predictions_url}">识别 JSON</a> ·
    <a href="{recognition_json_url}">结构化 JSON</a> ·
    <a href="{recognition_csv_url}">实例 CSV</a> ·
    <a href="{result_url}">完整配准结果 JSON</a>
  </p>
</div>
<div class="card">
  <h3>识别实例</h3>
  <table>
    <tr><th>ID</th><th>类别</th><th>置信度</th><th>bbox x1,y1,x2,y2</th><th>切块来源数</th><th>续接次数</th></tr>
    {''.join(prediction_rows)}
  </table>
  <p class="muted">bbox 坐标以拼接后的全景图为坐标系。多图配准会改变局部像素比例，因此本 Demo 多图模式不输出毫米长度。</p>
</div>
<div class="card">
  <h3>输入图片与配准</h3>
  <table>
    <tr><th>顺序</th><th>文件</th><th>原始尺寸</th></tr>
    {''.join(input_rows)}
  </table>
  <table>
    <tr><th>图片</th><th>匹配到</th><th>方法</th><th>特征匹配</th><th>RANSAC 内点</th><th>内点率</th></tr>
    {''.join(registration_rows)}
  </table>
  <p class="muted">请先检查拼接原图中是否有结构错位。若拼接错误，不要使用对应的识别结果。</p>
</div>
<a href="/">返回</a>
"""


def result_html(
    data_uri: str,
    records: list[dict],
    tiled: bool,
    confidence: float,
    calibration_metadata: dict | None = None,
    output_dir: str | Path | None = None,
) -> str:
    metadata = calibration_metadata or {}
    status = metadata.get("measurement_status")
    length_label = "预估长度" if status in {"provisional", "manual_override"} else "实际长度"
    calibrated = any("length_mm" in item for item in records)
    rows = []
    for item in records:
        text = f"{item.get('class_key')} conf={item.get('confidence')} "
        if "length_mm" in item:
            text += (
                f"{length_label}={item.get('length_mm')}mm "
                f"P95宽度={item.get('width_mm_p95')}mm"
            )
        if int(item.get("bridge_count", 0) or 0) > 0:
            text += f"（拼接 {item['bridge_count']} 处间隙）"
        rows.append(f"<li>{text}</li>")
    if not rows:
        rows.append("<li>未检出目标。可尝试把置信度阈值暂时降到 0.08 或更低，并人工复核。</li>")
    low_confidence_count = sum(float(item.get("confidence", 0)) < 0.2 for item in records)
    warning = ""
    if low_confidence_count:
        warning = (
            f"<p style='color:#b45309'><strong>提示：</strong>"
            f"有 {low_confidence_count} 个低置信度结果（低于 0.20），必须人工复核。</p>"
        )
    mode = "大图滑动窗口切块推理 + Mask 拼接" if tiled else "整图推理（框 + Mask + 量化）"
    note = f"<p>模式：{mode}；置信度阈值：{confidence:.2f}</p>"
    calibration_warning = ""
    if calibrated and status == "provisional":
        calibration_warning = (
            "<p style='color:#b45309'><strong>标定提示：</strong>"
            f"当前使用标定 {metadata.get('calibration_id', '-')}，"
            f"{metadata.get('scale_mm_per_pixel')} mm/px。该标定标记为临时值，"
            "长度可用于联调展示，验收前必须换成现场参考物复测的标定文件。</p>"
        )
    elif calibrated and status == "unverified_manual_scale":
        calibration_warning = (
            "<p style='color:#b45309'><strong>标定提示：</strong>"
            "当前使用手工输入的毫米/像素系数，未关联可追溯的标定文件。</p>"
        )
    elif calibrated and status == "verified":
        calibration_warning = (
            "<p style='color:#047857'><strong>标定：</strong>"
            f"{metadata.get('calibration_id', '-')}，"
            f"{metadata.get('scale_mm_per_pixel')} mm/px。</p>"
        )
    artifact_links = ""
    if output_dir is not None:
        artifact_links = (
            "<p>保存结果："
            f"<a href='{media_url(Path(output_dir) / 'predictions.json')}'>兼容 JSON</a> · "
            f"<a href='{media_url(Path(output_dir) / 'recognition_data.json')}'>结构化 JSON</a> · "
            f"<a href='{media_url(Path(output_dir) / 'recognition_data.csv')}'>实例 CSV</a>"
            "</p>"
        )
    return f"""<!doctype html>
<meta charset="utf-8">
<title>A17 Result</title>
<style>body{{font-family:Arial,sans-serif;max-width:980px;margin:28px auto}}img{{max-width:100%;border:1px solid #e2e8f0;border-radius:8px}}</style>
<h2>检测结果</h2>
{note}
{warning}
{calibration_warning}
<img src="{data_uri}" alt="annotated">
<ul>{''.join(rows)}</ul>
{artifact_links}
<a href="/">返回</a>
"""


def _decode_multipart_filename(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", "ignore")


def parse_multipart(body: bytes, boundary: str) -> dict:
    marker = b"--" + boundary.encode("latin-1")
    fields: dict = {"files": []}
    for part in body.split(marker):
        if part.startswith(b"\r\n"):
            part = part[2:]
        if b"\r\n\r\n" not in part:
            continue
        header, _, data = part.partition(b"\r\n\r\n")
        if data.endswith(b"\r\n"):
            data = data[:-2]
        header_text = header.decode("latin-1", "ignore")
        name_match = re.search(r'name="([^"]+)"', header_text)
        filename_match = re.search(r'filename="([^"]+)"', header_text)
        if filename_match:
            filename = _decode_multipart_filename(
                filename_match.group(1).encode("latin-1")
            )
            fields["files"].append({"filename": filename, "data": data})
            if "file" not in fields:
                fields["file"] = data
                fields["filename"] = filename.encode("utf-8")
        elif name_match:
            fields[name_match.group(1)] = data.split(b"\r\n")[0]
    return fields


def video_result_html(summary: dict, confidence: float) -> str:
    video_media = "/media?path=" + quote(
        summary["annotated_video"].replace("\\", "/"),
        safe="/:",
    )
    detections_media = "/media?path=" + quote(
        summary["detections_jsonl"].replace("\\", "/"),
        safe="/:",
    )
    counts = summary.get("unique_tracks_by_class") or {}
    count_text = "、".join(f"{key}: {value}" for key, value in counts.items()) or "未检出"
    processed_frames = int(summary.get("processed_frames", 0))
    detection_frames = int(summary.get("frames_with_detections", 0))
    unique_tracks = int(summary.get("unique_tracks", 0))
    latency = summary.get("latency_ms") or {}
    latency_p95 = float(latency.get("p95", 0.0))
    return f"""<!doctype html>
<meta charset="utf-8">
<title>A17 Video Result</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1100px;margin:28px auto;color:#1f2937}}
video{{width:100%;border:1px solid #e2e8f0;border-radius:8px;background:#000}}
.facts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 24px}}
a{{color:#1d4ed8;text-decoration:none}}
</style>
<h2>视频检测结果</h2>
<video controls preload="metadata" src="{video_media}"></video>
<div class="facts" style="margin-top:16px">
  <div>已处理帧数：{processed_frames}</div>
  <div>检出帧数：{detection_frames}</div>
  <div>跨帧目标数：{unique_tracks}</div>
  <div>置信度阈值：{confidence:.2f}</div>
  <div>类别统计：{count_text}</div>
  <div>P95 单帧耗时：{latency_p95:.2f} ms</div>
</div>
<p>逐帧结果：<a href="{detections_media}">detections.jsonl</a>；
<a href="{video_media}">打开视频</a></p>
<p style="color:#64748b">跨帧目标数是基于相邻处理帧的 IoU 跟踪估计，仍需结合桥梁位置人工复核。</p>
<a href="/">返回</a>
"""


def build_handler(
    model_path: Path,
    scale_default: float,
    conf_default: float = 0.10,
    video_max_frames: int = 180,
    video_frame_stride: int = 3,
    calibration_metadata: dict | None = None,
):
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    from a17.eval.predict_seg import run
    from a17.eval.parallel_tile import predict_tiled_parallel
    from a17.eval.tile_inference import public_records
    from a17.eval.predict_video import is_video_path, process_video
    from a17.eval.multi_image_stitch import StitchError, process_images

    engine_model = model_path.suffix.lower() in {".engine", ".trt"}

    class Handler(BaseHTTPRequestHandler):
        def _measurement_for_scale(self, scale: float) -> dict | None:
            if calibration_metadata is None:
                return None
            metadata = dict(calibration_metadata)
            calibrated_scale = float(metadata.get("scale_mm_per_pixel", scale))
            metadata["scale_mm_per_pixel"] = float(scale)
            if abs(float(scale) - calibrated_scale) > 1e-12:
                metadata["measurement_status"] = "manual_override"
            return metadata

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                metadata = calibration_metadata or {}
                status = metadata.get("measurement_status")
                if status == "provisional":
                    calibration_note = (
                        f"当前标定 {metadata.get('calibration_id', '-')} 为临时值；"
                        "结果显示预估长度，验收前需重新标定。"
                    )
                elif status == "verified":
                    calibration_note = (
                        f"当前标定 {metadata.get('calibration_id', '-')}，"
                        f"{scale_default} mm/px。"
                    )
                elif status == "unverified_manual_scale":
                    calibration_note = "当前为手工系数，缺少可追溯标定文件。"
                else:
                    calibration_note = "尚未提供物理标定，只应使用像素长度。"
                page = HTML.replace("{samples}", sample_links(scale_default))
                page = page.replace("{scale_default}", f"{scale_default:.6g}")
                page = page.replace("{calibration_note}", calibration_note)
                page = page.replace("{conf_default}", f"{conf_default:.2f}")
                self._send_html(page)
            elif parsed.path == "/predict":
                self._handle_predict(parsed)
            elif parsed.path == "/media":
                self._serve_media(parsed)
            else:
                self._send_html("not found", status=404)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/upload":
                self._send_html("not found", status=404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            content_type = self.headers.get("Content-Type", "")
            boundary_match = re.search(r"boundary=([^;]+)", content_type)
            if not boundary_match:
                self._send_json({"ok": False, "error": "缺少 multipart boundary。"}, status=400)
                return
            fields = parse_multipart(body, boundary_match.group(1).strip('"'))
            uploaded_files = fields.get("files") or []
            if not uploaded_files:
                self._send_json(
                    {"ok": False, "error": "未收到文件，请选择一张图片或多张同地点图片。"},
                    status=400,
                )
                return
            try:
                scale = float(
                    (fields.get("scale") or str(scale_default).encode()).decode(
                        "utf-8",
                        "ignore",
                    )
                    or scale_default
                )
                confidence = float(
                    (fields.get("conf") or str(conf_default).encode()).decode(
                        "utf-8",
                        "ignore",
                    )
                    or conf_default
                )
            except ValueError:
                self._send_json({"ok": False, "error": "毫米每像素或置信度阈值格式不正确。"}, status=400)
                return
            if scale <= 0:
                self._send_json({"ok": False, "error": "毫米每像素必须大于 0。"}, status=400)
                return
            if not 0.01 <= confidence <= 0.95:
                self._send_json({"ok": False, "error": "置信度阈值必须在 0.01 到 0.95 之间。"}, status=400)
                return

            batch_id = uuid.uuid4().hex[:10]
            upload_root = RECOGNITION_OUTPUT_ROOT / "_uploads"
            upload_dir = (
                upload_root / f"stitch_{batch_id}"
                if len(uploaded_files) > 1
                else upload_root
            )
            upload_dir.mkdir(parents=True, exist_ok=True)
            image_paths: list[Path] = []
            for index, uploaded in enumerate(uploaded_files):
                filename = Path(str(uploaded.get("filename", ""))).name
                if not filename:
                    filename = f"upload_{index + 1}.jpg"
                image_path = upload_dir / filename
                if image_path.exists():
                    image_path = upload_dir / (
                        f"{image_path.stem}_{index + 1}{image_path.suffix}"
                    )
                image_path.write_bytes(uploaded["data"])
                image_paths.append(image_path)

            video_count = sum(is_video_path(path) for path in image_paths)
            if len(image_paths) > 1 and video_count:
                self._send_json(
                    {"ok": False, "error": "视频每次只能上传一个，多图拼接仅支持图片。"},
                    status=400,
                )
                return
            if video_count:
                self._serve_video_prediction(image_paths[0], scale, confidence)
                return
            if len(image_paths) > 1:
                self._serve_stitched_prediction(image_paths, confidence)
                return
            self._serve_prediction(image_paths[0], scale, confidence, False)

        def _serve_stitched_prediction(
            self,
            image_paths: list[Path],
            confidence: float,
        ):
            output_dir = RECOGNITION_OUTPUT_ROOT / (
                f"stitch_{uuid.uuid4().hex[:10]}"
            )
            try:
                result = process_images(
                    model,
                    image_paths,
                    output_dir,
                    tile=1024,
                    overlap=128,
                    imgsz=1024,
                    confidence=confidence,
                    iou=0.5,
                    batch_size=4,
                    workers=1,
                    scale=None,
                    device="0",
                    half=not engine_model,
                )
            except StitchError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
                return
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, status=500)
                return
            self._send_html(stitch_result_html(result))

        def _serve_video_prediction(
            self,
            video_path: Path,
            scale: float,
            confidence: float,
        ):
            output_dir = RECOGNITION_OUTPUT_ROOT / f"{video_path.stem}_video"
            measurement = self._measurement_for_scale(scale)
            try:
                summary = process_video(
                    model,
                    video_path,
                    output_dir,
                    frame_stride=video_frame_stride,
                    max_frames=video_max_frames,
                    imgsz=1024,
                    confidence=confidence,
                    iou=0.5,
                    tile=1024,
                    overlap=128,
                    batch_size=4,
                    workers=1,
                    scale=scale,
                    calibration_metadata=measurement,
                    device="0",
                    half=not engine_model,
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, status=500)
                return
            self._send_html(video_result_html(summary, confidence))

        def _serve_media(self, parsed):
            query = parse_qs(parsed.query)
            requested = (query.get("path", [""])[0] or "").strip().strip('"')
            if not requested:
                self._send_json({"ok": False, "error": "path 参数为空。"}, status=400)
                return
            file_path = Path(requested).resolve()
            allowed_root = RECOGNITION_OUTPUT_ROOT.resolve()
            if allowed_root not in file_path.parents or not file_path.is_file():
                self._send_json({"ok": False, "error": "文件不存在或不允许访问。"}, status=404)
                return

            size = file_path.stat().st_size
            content_type = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp",
                ".json": "application/json; charset=utf-8",
                ".jsonl": "application/x-ndjson; charset=utf-8",
                ".mp4": "video/mp4",
                ".avi": "video/x-msvideo",
                ".mov": "video/quicktime",
            }.get(file_path.suffix.lower(), "application/octet-stream")
            start = 0
            end = size - 1
            range_header = self.headers.get("Range", "")
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                if match.group(1):
                    start = int(match.group(1))
                if match.group(2):
                    end = min(int(match.group(2)), size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with file_path.open("rb") as file:
                file.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = file.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def _handle_predict(self, parsed):
            query = parse_qs(parsed.query)
            image = (query.get("image", [""])[0] or "").strip().strip('"')
            want_json = query.get("format", [""])[0] == "json"
            try:
                scale = float(
                    query.get("scale", [str(scale_default)])[0] or scale_default
                )
                confidence = float(query.get("conf", [str(conf_default)])[0] or conf_default)
            except ValueError:
                self._send_json(
                    {"ok": False, "error": "毫米每像素或置信度阈值格式不正确。"},
                    status=400,
                )
                return
            if scale <= 0:
                self._send_json({"ok": False, "error": "毫米每像素必须大于 0。"}, status=400)
                return
            if not 0.01 <= confidence <= 0.95:
                self._send_json({"ok": False, "error": "置信度阈值必须在 0.01 到 0.95 之间。"}, status=400)
                return
            if not image:
                self._send_json({"ok": False, "error": "image 参数为空，请上传图片或点击示例图片。"}, status=400)
                return
            image_path = Path(image)
            if not image_path.is_file():
                self._send_json({"ok": False, "error": f"找不到图片文件：{image}"}, status=404)
                return
            self._serve_prediction(image_path, scale, confidence, want_json)

        def _serve_prediction(
            self,
            image_path: Path,
            scale: float,
            confidence: float,
            want_json: bool,
        ):
            image = cv2.imread(str(image_path))
            if image is None:
                self._send_json({"ok": False, "error": f"无法读取图片：{image_path}"}, status=400)
                return

            height, width = image.shape[:2]
            use_tile = max(height, width) > 1024
            measurement = self._measurement_for_scale(scale)

            if use_tile:
                out_dir = RECOGNITION_OUTPUT_ROOT / image_path.stem
                try:
                    records = predict_tiled_parallel(
                        model,
                        image,
                        tile=1024,
                        overlap=128,
                        imgsz=1024,
                        conf=confidence,
                        batch_size=4,
                        workers=1,
                        masks_dir=out_dir / "masks",
                        image_name=image_path.name,
                        scale=scale,
                        device="0",
                        half=not engine_model,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                    return
                attach_measurement_metadata(records, measurement)
                payload = public_records(records)
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "predictions.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                recognition_paths = save_recognition_data(
                    out_dir,
                    payload,
                    source_type="image",
                    sources=[image_path],
                    model_path=model_path,
                    confidence_threshold=confidence,
                    iou_threshold=0.5,
                    canvas_width=width,
                    canvas_height=height,
                    tiled=True,
                    calibration_metadata=measurement,
                )
                if want_json:
                    self._send_json(
                        {
                            "ok": True,
                            "image": str(image_path),
                            "scale": scale,
                            "confidence_threshold": confidence,
                            "measurement": measurement,
                            "tiled": True,
                            "predictions": payload,
                            "recognition_data": recognition_paths,
                        }
                    )
                    return
                try:
                    annotated = draw_predictions(image, records)
                    data_uri = encode_jpeg_data_uri(annotated)
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"ok": False, "error": f"渲染标注图失败: {exc}"}, status=500)
                    return
                self._send_html(
                    result_html(
                        data_uri,
                        records,
                        tiled=True,
                        confidence=confidence,
                        calibration_metadata=measurement,
                        output_dir=out_dir,
                    )
                )
                return

            out_dir = RECOGNITION_OUTPUT_ROOT / image_path.stem
            try:
                run(
                    model_path,
                    image_path,
                    out_dir,
                    imgsz=1024,
                    conf=confidence,
                    iou=0.5,
                    device="0",
                    scale=scale,
                    half=True,
                    calibration_metadata=measurement,
                )
                payload = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
                recognition_paths = {
                    "json": str((out_dir / RECOGNITION_JSON_NAME).resolve()),
                    "csv": str((out_dir / RECOGNITION_CSV_NAME).resolve()),
                }
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(exc)}, status=500)
                return

            if want_json:
                self._send_json(
                    {
                        "ok": True,
                        "image": str(image_path),
                        "scale": scale,
                        "confidence_threshold": confidence,
                        "measurement": measurement,
                        "tiled": False,
                        "predictions": payload,
                        "recognition_data": recognition_paths,
                    }
                )
                return

            try:
                annotated = draw_annotations(image_path, payload)
                data_uri = encode_jpeg_data_uri(annotated)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"ok": False, "error": f"渲染标注图失败: {exc}"}, status=500)
                return
            self._send_html(
                result_html(
                    data_uri,
                    payload,
                    tiled=False,
                    confidence=confidence,
                    calibration_metadata=measurement,
                    output_dir=out_dir,
                )
            )

        def _send_html(self, body, status=200):
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj, status=200):
            data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return Handler


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the local A17 demo server.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument(
        "--calibration",
        default="configs/calibration_v2.json",
        help="Calibration V2 JSON; defaults to the project calibration file.",
    )
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--video-max-frames", type=int, default=180)
    parser.add_argument("--video-frame-stride", type=int, default=3)
    args = parser.parse_args(argv)
    calibration_file = Path(args.calibration) if args.calibration else None
    scale, metadata = resolve_measurement_scale(args.scale, calibration_file)
    if scale is None:
        parser.error("provide --scale or --calibration")

    handler = build_handler(
        Path(args.model),
        scale,
        args.conf,
        args.video_max_frames,
        args.video_frame_stride,
        metadata,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"Demo server at http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
