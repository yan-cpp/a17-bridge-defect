"""Frame-based defect segmentation for inspection videos."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..calibrate import attach_measurement_metadata, resolve_measurement_scale
from ..recognition_data import save_recognition_data
from .parallel_tile import predict_tiled_parallel
from .tile_inference import public_records

VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}

COLORS = {
    "crack": (0, 0, 255),
    "spalling": (255, 0, 0),
    "exposed_rebar": (0, 255, 0),
}
DEFAULT_COLOR = (255, 255, 0)


def is_video_path(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def _box_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    class_key: str
    first_frame: int
    last_frame: int
    observed_frames: int
    max_confidence: float
    best_frame: int
    bbox_xyxy: list[float]


class TemporalTracker:
    """Greedy same-class IoU tracker for stable IDs in consecutive frames."""

    def __init__(self, iou_threshold: float = 0.2, max_age_frames: int = 2):
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def update(self, detections: list[dict], frame_index: int) -> None:
        available = [
            track
            for track in self._tracks.values()
            if frame_index - track.last_frame <= self.max_age_frames
        ]
        used_track_ids: set[int] = set()
        ordered = sorted(
            detections,
            key=lambda item: float(item.get("confidence", 0.0)),
            reverse=True,
        )
        for detection in ordered:
            candidates = [
                track
                for track in available
                if track.track_id not in used_track_ids
                and track.class_key == detection["class_key"]
            ]
            best_track = None
            best_iou = 0.0
            for track in candidates:
                overlap = _box_iou(
                    track.bbox_xyxy,
                    detection["bbox_xyxy"],
                )
                if overlap > best_iou:
                    best_iou = overlap
                    best_track = track

            confidence = float(detection.get("confidence", 0.0))
            if best_track is None or best_iou < self.iou_threshold:
                best_track = _Track(
                    track_id=self._next_id,
                    class_key=str(detection["class_key"]),
                    first_frame=frame_index,
                    last_frame=frame_index,
                    observed_frames=1,
                    max_confidence=confidence,
                    best_frame=frame_index,
                    bbox_xyxy=list(detection["bbox_xyxy"]),
                )
                self._tracks[best_track.track_id] = best_track
                self._next_id += 1
            else:
                best_track.last_frame = frame_index
                best_track.observed_frames += 1
                best_track.bbox_xyxy = list(detection["bbox_xyxy"])
                if confidence > best_track.max_confidence:
                    best_track.max_confidence = confidence
                    best_track.best_frame = frame_index
            used_track_ids.add(best_track.track_id)
            detection["track_id"] = best_track.track_id

    def summary(self) -> list[dict]:
        return [
            {
                "track_id": track.track_id,
                "class_key": track.class_key,
                "first_frame": track.first_frame,
                "last_frame": track.last_frame,
                "observed_frames": track.observed_frames,
                "max_confidence": round(track.max_confidence, 4),
                "best_frame": track.best_frame,
                "last_bbox_xyxy": [round(value, 2) for value in track.bbox_xyxy],
            }
            for track in sorted(
                self._tracks.values(),
                key=lambda item: item.track_id,
            )
        ]


def _paint_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    origin: list[int] | tuple[int, int] | None,
) -> None:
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


def draw_frame(frame: np.ndarray, records: list[dict]) -> np.ndarray:
    """Draw masks, boxes, confidence, and temporal track IDs on one frame."""
    overlay = frame.copy()
    for record in records:
        color = COLORS.get(str(record.get("class_key")), DEFAULT_COLOR)
        mask = record.get("mask")
        if mask is not None:
            _paint_mask(overlay, np.asarray(mask), color, record.get("mask_origin"))
        bbox = record.get("bbox_xyxy")
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = (
            f"{record.get('class_key')} {float(record.get('confidence', 0.0)):.2f}"
            f" #{record.get('track_id', '-')}"
        )
        if record.get("length_mm") is not None:
            label += f" L={float(record['length_mm']):.1f}mm"
        cv2.putText(
            overlay,
            label,
            (x1, max(22, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    return cv2.addWeighted(frame, 0.45, overlay, 0.55, 0)


def _predict_frame(
    model,
    frame: np.ndarray,
    frame_index: int,
    tile: int,
    overlap: int,
    imgsz: int,
    confidence: float,
    iou: float,
    batch_size: int,
    workers: int,
    scale: float | None,
    calibration_metadata: dict | None,
    device: str | None,
    half: bool,
) -> tuple[list[dict], bool]:
    height, width = frame.shape[:2]
    tiled = max(height, width) > tile
    effective_tile = tile if tiled else max(height, width)
    records = predict_tiled_parallel(
        model,
        frame,
        tile=effective_tile,
        overlap=overlap,
        imgsz=imgsz,
        conf=confidence,
        iou=iou,
        batch_size=batch_size,
        workers=workers,
        scale=scale,
        masks_dir=None,
        image_name=f"frame_{frame_index:06d}",
        device=device,
        half=half,
        include_masks=True,
    )
    attach_measurement_metadata(records, calibration_metadata)
    return records, tiled


def _open_writer(
    output_video: Path,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    if output_video.suffix.lower() == ".avi":
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise ValueError(f"Cannot create output video: {output_video}")
    return writer


def process_video(
    model,
    source: Path,
    output_dir: Path,
    *,
    output_video: Path | None = None,
    frame_stride: int = 1,
    max_frames: int = 0,
    imgsz: int = 1024,
    confidence: float = 0.10,
    iou: float = 0.5,
    tile: int = 1024,
    overlap: int = 128,
    batch_size: int = 4,
    workers: int = 1,
    scale: float | None = None,
    calibration_metadata: dict | None = None,
    device: str | None = "0",
    half: bool = False,
) -> dict:
    """Segment sampled video frames and write an annotated video plus JSONL."""
    if not source.is_file() or not is_video_path(source):
        raise ValueError(f"Unsupported or missing video: {source}")
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    if max_frames < 0:
        raise ValueError("max_frames must be non-negative")
    if not 0.0 < confidence <= 1.0:
        raise ValueError("confidence must be in (0, 1]")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {source}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = fps if fps > 0 else 25.0
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Invalid video dimensions: {width}x{height}")

    output_dir.mkdir(parents=True, exist_ok=True)
    if output_video is None:
        output_video = output_dir / "annotated.mp4"
    elif not output_video.is_absolute():
        output_video = output_dir / output_video
    detections_path = output_dir / "detections.jsonl"
    report_path = output_dir / "video_report.json"
    writer = _open_writer(output_video, fps, width, height)
    # Allow a track to survive several source frames when inference is sampled.
    tracker = TemporalTracker(max_age_frames=max(2, frame_stride * 2))

    frame_index = -1
    processed_frames = 0
    detection_frames = 0
    latencies: list[float] = []
    any_tiled = False
    last_annotated: np.ndarray | None = None

    try:
        with detections_path.open("w", encoding="utf-8") as detections_file:
            while True:
                if max_frames and processed_frames >= max_frames:
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                should_process = frame_index % frame_stride == 0

                if should_process:
                    started = time.perf_counter()
                    records, tiled = _predict_frame(
                        model,
                        frame,
                        frame_index,
                        tile,
                        overlap,
                        imgsz,
                        confidence,
                        iou,
                        batch_size,
                        workers,
                        scale,
                        calibration_metadata,
                        device,
                        half,
                    )
                    any_tiled = any_tiled or tiled
                    tracker.update(records, frame_index)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    latencies.append(latency_ms)
                    processed_frames += 1
                    if records:
                        detection_frames += 1

                    compact = public_records(records)
                    frame_payload = {
                        "frame_index": frame_index,
                        "timestamp_sec": round(frame_index / fps, 3),
                        "latency_ms": round(latency_ms, 3),
                        "tiled": tiled,
                        "detections": compact,
                    }
                    detections_file.write(
                        json.dumps(frame_payload, ensure_ascii=False) + "\n"
                    )
                    last_annotated = draw_frame(frame, records)

                if should_process and last_annotated is not None:
                    writer.write(last_annotated)
                elif last_annotated is not None:
                    writer.write(last_annotated)
                else:
                    writer.write(frame)
    finally:
        capture.release()
        writer.release()

    if processed_frames == 0:
        raise ValueError("No frames were processed.")

    tracks = tracker.summary()
    class_counts: dict[str, int] = {}
    for track in tracks:
        class_key = str(track["class_key"])
        class_counts[class_key] = class_counts.get(class_key, 0) + 1

    report = {
        "source": str(source.resolve()),
        "annotated_video": str(output_video.resolve()),
        "detections_jsonl": str(detections_path.resolve()),
        "fps": round(fps, 3),
        "source_frames": source_frames,
        "source_duration_sec": round(source_frames / fps, 3) if source_frames else None,
        "processed_frames": processed_frames,
        "frames_with_detections": detection_frames,
        "frame_stride": frame_stride,
        "tiled_inference": any_tiled,
        "unique_tracks": len(tracks),
        "unique_tracks_by_class": class_counts,
        "latency_ms": {
            "mean": round(float(np.mean(latencies)), 3),
            "p50": round(float(np.percentile(latencies, 50)), 3),
            "p95": round(float(np.percentile(latencies, 95)), 3),
        },
        "tracks": tracks,
        "measurement": calibration_metadata,
    }
    track_records = [
        {
            **track,
            "instance_id": track["track_id"],
            "bbox_xyxy": track["last_bbox_xyxy"],
            "confidence": track["max_confidence"],
        }
        for track in tracks
    ]
    report["recognition_data"] = save_recognition_data(
        output_dir,
        track_records,
        source_type="video",
        sources=[source],
        model_path=getattr(model, "model_path", None),
        confidence_threshold=confidence,
        iou_threshold=iou,
        canvas_width=width,
        canvas_height=height,
        tiled=any_tiled,
        calibration_metadata=calibration_metadata,
        metadata={
            "annotated_video": str(output_video.resolve()),
            "detections_jsonl": str(detections_path.resolve()),
            "fps": round(fps, 3),
            "source_frames": source_frames,
            "processed_frames": processed_frames,
            "frames_with_detections": detection_frames,
            "frame_stride": frame_stride,
        },
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def run(
    model_path: Path,
    source: Path,
    output_dir: Path,
    **kwargs,
) -> dict:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("ultralytics is not installed.") from exc
    model = YOLO(str(model_path))
    report = process_video(model, source, output_dir, **kwargs)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "source",
                    "annotated_video",
                    "detections_jsonl",
                    "processed_frames",
                    "frames_with_detections",
                    "unique_tracks",
                    "unique_tracks_by_class",
                    "latency_ms",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run bridge defect segmentation on a video."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="outputs/predict_video")
    parser.add_argument("--output-video", default=None)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument(
        "--calibration",
        default=None,
        help="Calibration V2 JSON; used when --scale is omitted.",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args(argv)
    calibration_file = Path(args.calibration) if args.calibration else None
    scale, metadata = resolve_measurement_scale(args.scale, calibration_file)

    run(
        Path(args.model),
        Path(args.source),
        Path(args.output),
        output_video=Path(args.output_video) if args.output_video else None,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
        imgsz=args.imgsz,
        confidence=args.conf,
        iou=args.iou,
        tile=args.tile,
        overlap=args.overlap,
        batch_size=args.batch_size,
        workers=args.workers,
        scale=scale,
        calibration_metadata=metadata,
        device=args.device,
        half=args.half,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
