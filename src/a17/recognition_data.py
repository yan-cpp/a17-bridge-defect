"""Normalize and persist bridge-defect recognition results.

The model-facing records remain close to the inference pipeline. This module
turns them into one stable, traceable schema for downstream APIs, reports, and
tabular analysis without changing the existing ``predictions.json`` format.
"""
from __future__ import annotations

import csv
import json
import os
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

RECOGNITION_SCHEMA_VERSION = "1.0.0"
RECOGNITION_JSON_NAME = "recognition_data.json"
RECOGNITION_CSV_NAME = "recognition_data.csv"
DEFAULT_REVIEW_CONFIDENCE = 0.20

CANONICAL_CLASS_NAMES_ZH = {
    "crack": "混凝土裂缝",
    "spalling": "剥落或掉块",
    "exposed_rebar": "钢筋裸露",
    "rust": "钢结构锈蚀或混凝土腐蚀",
    "efflorescence": "泛碱或渗水",
    "honeycomb": "蜂窝面或孔洞",
}

CLASS_KEY_ALIASES = {
    "ACrack": "crack",
    "Crack": "crack",
    "cracks": "crack",
    "Breakage": "spalling",
    "breakage": "spalling",
    "Spalling": "spalling",
    "ExposedRebars": "exposed_rebar",
    "Reinforcement": "exposed_rebar",
    "reinforcement": "exposed_rebar",
    "Rust": "rust",
    "WConccor": "rust",
    "Efflorescence": "efflorescence",
    "Wetspot": "efflorescence",
    "Seepage": "efflorescence",
    "seepage": "efflorescence",
    "Rockpocket": "honeycomb",
    "Cavity": "honeycomb",
    "Hollowareas": "honeycomb",
    "Comb": "honeycomb",
    "Hole": "honeycomb",
    "comb": "honeycomb",
    "hole": "honeycomb",
}

CONSUMED_RECORD_FIELDS = {
    "instance_id",
    "class_key",
    "class_name_zh",
    "confidence",
    "bbox_xyxy",
    "mask",
    "mask_path",
    "mask_storage",
    "mask_origin",
    "mask_size",
    "mask_area_px",
    "skeleton_path",
    "length_mm",
    "length_px",
    "total_centerline_px",
    "branch_length_px",
    "width_mm_p95",
    "width_mm_max",
    "area_mm2",
    "width_statistic",
    "scale_mm_per_pixel",
    "quantification_version",
    "length_method",
    "measurement_status",
    "calibration_id",
    "calibration_file",
    "calibration_method",
    "calibration_provisional",
}


class RecognitionDataError(ValueError):
    """Raised when recognition records cannot be normalized or loaded."""


def canonical_class_key(value: object) -> str:
    key = str(value or "unknown").strip()
    return CLASS_KEY_ALIASES.get(key, key)


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise RecognitionDataError(f"Expected a numeric value, received {value!r}") from exc


def _optional_int(value: object) -> int | None:
    number = _optional_float(value)
    return None if number is None else int(number)


def _optional_pair(value: object) -> tuple[float, float] | None:
    if value is None:
        return None
    try:
        first, second = value  # type: ignore[misc]
    except (TypeError, ValueError) as exc:
        raise RecognitionDataError(f"Expected a two-value sequence, received {value!r}") from exc
    return float(first), float(second)


def _json_value(value: object) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass(frozen=True)
class MaskData:
    path: str | None
    storage: str
    origin_xy: tuple[int, int] | None
    size_wh: tuple[int, int] | None
    area_px: int | None
    skeleton_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))


@dataclass(frozen=True)
class MeasurementData:
    valid: bool
    status: str
    length_mm: float | None
    width_mm_p95: float | None
    width_mm_max: float | None
    area_mm2: float | None
    length_px: float | None
    total_centerline_px: float | None
    branch_length_px: float | None
    scale_mm_per_pixel: float | None
    width_statistic: str
    method: str | None
    quantification_version: str | None

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))


@dataclass(frozen=True)
class RecognitionDefect:
    instance_id: int
    class_key: str
    class_name_zh: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: MaskData
    measurement: MeasurementData
    requires_manual_review: bool
    review_reasons: tuple[str, ...]
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "class": {
                "key": self.class_key,
                "name_zh": self.class_name_zh,
            },
            "confidence": self.confidence,
            "bbox_xyxy": list(self.bbox_xyxy),
            "mask": self.mask.to_dict(),
            "measurement": self.measurement.to_dict(),
            "requires_manual_review": self.requires_manual_review,
            "review_reasons": list(self.review_reasons),
            "attributes": _json_value(self.attributes),
        }


@dataclass(frozen=True)
class RecognitionDocument:
    schema_version: str
    recognition_id: str
    created_at: str
    source_type: str
    sources: tuple[str, ...]
    canvas: dict[str, Any]
    model: dict[str, Any]
    parameters: dict[str, Any]
    measurement: dict[str, Any]
    summary: dict[str, Any]
    defects: tuple[RecognitionDefect, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "recognition_id": self.recognition_id,
            "created_at": self.created_at,
            "source_type": self.source_type,
            "sources": list(self.sources),
            "canvas": _json_value(self.canvas),
            "model": _json_value(self.model),
            "parameters": _json_value(self.parameters),
            "measurement": _json_value(self.measurement),
            "summary": _json_value(self.summary),
            "defects": [defect.to_dict() for defect in self.defects],
            "metadata": _json_value(self.metadata),
        }


def _normalize_defect(
    raw: Mapping[str, Any],
    instance_id: int,
    *,
    review_confidence: float,
    default_measurement_status: str,
) -> RecognitionDefect:
    class_key = canonical_class_key(raw.get("class_key"))
    class_name_zh = str(
        raw.get("class_name_zh")
        or CANONICAL_CLASS_NAMES_ZH.get(class_key)
        or class_key
    )
    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError) as exc:
        raise RecognitionDataError(
            f"Invalid confidence for instance {instance_id}: {raw.get('confidence')!r}"
        ) from exc
    if not 0.0 <= confidence <= 1.0:
        raise RecognitionDataError(
            f"Confidence for instance {instance_id} must be in [0, 1]"
        )

    raw_bbox = raw.get("bbox_xyxy")
    if raw_bbox is None or len(raw_bbox) != 4:  # type: ignore[arg-type]
        raise RecognitionDataError(
            f"bbox_xyxy for instance {instance_id} must contain four values"
        )
    bbox = tuple(float(value) for value in raw_bbox)
    x1, y1, x2, y2 = bbox
    if x2 < x1 or y2 < y1:
        raise RecognitionDataError(
            f"bbox_xyxy for instance {instance_id} must be ordered x1, y1, x2, y2"
        )

    scale = _optional_float(raw.get("scale_mm_per_pixel"))
    length_mm = _optional_float(raw.get("length_mm"))
    width_mm_p95 = _optional_float(raw.get("width_mm_p95"))
    measurement_valid = (
        length_mm is not None
        and width_mm_p95 is not None
        and scale is not None
        and scale > 0
    )
    measurement = MeasurementData(
        valid=measurement_valid,
        status=str(raw.get("measurement_status") or default_measurement_status),
        length_mm=length_mm,
        width_mm_p95=width_mm_p95,
        width_mm_max=_optional_float(raw.get("width_mm_max")),
        area_mm2=_optional_float(raw.get("area_mm2")),
        length_px=_optional_float(raw.get("length_px")),
        total_centerline_px=_optional_float(raw.get("total_centerline_px")),
        branch_length_px=_optional_float(raw.get("branch_length_px")),
        scale_mm_per_pixel=scale,
        width_statistic=str(raw.get("width_statistic") or "p95"),
        method=(
            str(raw["length_method"])
            if raw.get("length_method") is not None
            else None
        ),
        quantification_version=(
            str(raw["quantification_version"])
            if raw.get("quantification_version") is not None
            else None
        ),
    )

    mask_origin = _optional_pair(raw.get("mask_origin"))
    mask_size = _optional_pair(raw.get("mask_size"))
    mask = MaskData(
        path=str(raw["mask_path"]) if raw.get("mask_path") is not None else None,
        storage=str(
            raw.get("mask_storage")
            or ("local_roi" if mask_origin is not None or mask_size is not None else "none")
        ),
        origin_xy=(
            (int(mask_origin[0]), int(mask_origin[1]))
            if mask_origin is not None
            else None
        ),
        size_wh=(
            (int(mask_size[0]), int(mask_size[1]))
            if mask_size is not None
            else None
        ),
        area_px=_optional_int(raw.get("mask_area_px")),
        skeleton_path=(
            str(raw["skeleton_path"])
            if raw.get("skeleton_path") is not None
            else None
        ),
    )

    reasons: list[str] = []
    if confidence < review_confidence:
        reasons.append("low_confidence")
    if (
        measurement.status in {"provisional", "manual_override", "unverified_manual_scale"}
        and (measurement.length_mm is not None or measurement.area_mm2 is not None)
    ):
        reasons.append("unverified_measurement_scale")

    attributes = {
        str(key): _json_value(value)
        for key, value in raw.items()
        if key not in CONSUMED_RECORD_FIELDS and value is not None
    }
    return RecognitionDefect(
        instance_id=instance_id,
        class_key=class_key,
        class_name_zh=class_name_zh,
        confidence=round(confidence, 6),
        bbox_xyxy=bbox,
        mask=mask,
        measurement=measurement,
        requires_manual_review=bool(reasons),
        review_reasons=tuple(reasons),
        attributes=attributes,
    )


def build_recognition_document(
    records: Iterable[Mapping[str, Any]],
    *,
    source_type: str,
    sources: Sequence[str | Path],
    model_path: str | Path | None = None,
    model_version: str | None = None,
    confidence_threshold: float | None = None,
    iou_threshold: float | None = None,
    canvas_width: int | None = None,
    canvas_height: int | None = None,
    tiled: bool | None = None,
    calibration_metadata: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    review_confidence: float = DEFAULT_REVIEW_CONFIDENCE,
    recognition_id: str | None = None,
    created_at: str | None = None,
) -> RecognitionDocument:
    """Convert inference records into the versioned recognition contract."""
    if not 0.0 <= review_confidence <= 1.0:
        raise RecognitionDataError("review_confidence must be in [0, 1]")
    record_list = list(records)
    measurement_metadata = dict(calibration_metadata or {})
    if not measurement_metadata:
        inferred_scale = next(
            (
                _optional_float(record.get("scale_mm_per_pixel"))
                for record in record_list
                if record.get("scale_mm_per_pixel") is not None
            ),
            None,
        )
        if inferred_scale is not None:
            measurement_metadata = {
                "scale_mm_per_pixel": inferred_scale,
                "measurement_status": "unverified_manual_scale",
            }
    default_status = str(
        measurement_metadata.get("measurement_status") or "not_quantified"
    )
    defects = tuple(
        _normalize_defect(
            record,
            index,
            review_confidence=review_confidence,
            default_measurement_status=default_status,
        )
        for index, record in enumerate(record_list, start=1)
    )
    class_counts = Counter(defect.class_key for defect in defects)
    review_count = sum(defect.requires_manual_review for defect in defects)
    quantified_count = sum(defect.measurement.valid for defect in defects)
    source_values = tuple(str(source) for source in sources)
    timestamp = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")

    return RecognitionDocument(
        schema_version=RECOGNITION_SCHEMA_VERSION,
        recognition_id=recognition_id or uuid.uuid4().hex,
        created_at=timestamp,
        source_type=source_type,
        sources=source_values,
        canvas={
            "width": int(canvas_width) if canvas_width is not None else None,
            "height": int(canvas_height) if canvas_height is not None else None,
            "tiled": tiled,
        },
        model={
            "path": str(model_path) if model_path is not None else None,
            "version": model_version,
        },
        parameters={
            "confidence_threshold": confidence_threshold,
            "iou_threshold": iou_threshold,
            "review_confidence": review_confidence,
        },
        measurement=measurement_metadata,
        summary={
            "defect_count": len(defects),
            "class_counts": dict(sorted(class_counts.items())),
            "quantified_count": quantified_count,
            "review_required_count": review_count,
        },
        defects=defects,
        metadata=dict(metadata or {}),
    )


def _atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _csv_row(
    document: RecognitionDocument,
    defect: RecognitionDefect,
) -> dict[str, Any]:
    measurement = defect.measurement
    mask = defect.mask
    attributes = defect.attributes
    return {
        "recognition_id": document.recognition_id,
        "created_at": document.created_at,
        "source_type": document.source_type,
        "source_path": ";".join(document.sources),
        "instance_id": defect.instance_id,
        "track_id": attributes.get("track_id"),
        "frame_index": attributes.get("frame_index"),
        "timestamp_sec": attributes.get("timestamp_sec"),
        "class_key": defect.class_key,
        "class_name_zh": defect.class_name_zh,
        "confidence": defect.confidence,
        "bbox_x1": defect.bbox_xyxy[0],
        "bbox_y1": defect.bbox_xyxy[1],
        "bbox_x2": defect.bbox_xyxy[2],
        "bbox_y2": defect.bbox_xyxy[3],
        "mask_path": mask.path,
        "mask_storage": mask.storage,
        "mask_origin_x": mask.origin_xy[0] if mask.origin_xy else None,
        "mask_origin_y": mask.origin_xy[1] if mask.origin_xy else None,
        "mask_width": mask.size_wh[0] if mask.size_wh else None,
        "mask_height": mask.size_wh[1] if mask.size_wh else None,
        "mask_area_px": mask.area_px,
        "skeleton_path": mask.skeleton_path,
        "length_px": measurement.length_px,
        "total_centerline_px": measurement.total_centerline_px,
        "branch_length_px": measurement.branch_length_px,
        "length_mm": measurement.length_mm,
        "width_mm_p95": measurement.width_mm_p95,
        "width_mm_max": measurement.width_mm_max,
        "area_mm2": measurement.area_mm2,
        "scale_mm_per_pixel": measurement.scale_mm_per_pixel,
        "measurement_status": measurement.status,
        "quantification_valid": measurement.valid,
        "quantification_version": measurement.quantification_version,
        "requires_manual_review": defect.requires_manual_review,
        "review_reasons": ";".join(defect.review_reasons),
    }


def save_recognition_data(
    output_dir: str | Path,
    records: Iterable[Mapping[str, Any]],
    *,
    source_type: str,
    sources: Sequence[str | Path],
    model_path: str | Path | None = None,
    model_version: str | None = None,
    confidence_threshold: float | None = None,
    iou_threshold: float | None = None,
    canvas_width: int | None = None,
    canvas_height: int | None = None,
    tiled: bool | None = None,
    calibration_metadata: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    review_confidence: float = DEFAULT_REVIEW_CONFIDENCE,
) -> dict[str, str]:
    """Write normalized JSON and CSV files and return their absolute paths."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    document = build_recognition_document(
        records,
        source_type=source_type,
        sources=sources,
        model_path=model_path,
        model_version=model_version,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        tiled=tiled,
        calibration_metadata=calibration_metadata,
        metadata=metadata,
        review_confidence=review_confidence,
    )
    json_path = directory / RECOGNITION_JSON_NAME
    csv_path = directory / RECOGNITION_CSV_NAME
    _atomic_write_text(
        json_path,
        json.dumps(document.to_dict(), ensure_ascii=False, indent=2) + "\n",
    )

    rows = [_csv_row(document, defect) for defect in document.defects]
    fieldnames = (
        list(rows[0])
        if rows
        else [
            "recognition_id",
            "created_at",
            "source_type",
            "source_path",
            "instance_id",
            "track_id",
            "frame_index",
            "timestamp_sec",
            "class_key",
            "class_name_zh",
            "confidence",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "mask_path",
            "mask_storage",
            "mask_origin_x",
            "mask_origin_y",
            "mask_width",
            "mask_height",
            "mask_area_px",
            "skeleton_path",
            "length_px",
            "total_centerline_px",
            "branch_length_px",
            "length_mm",
            "width_mm_p95",
            "width_mm_max",
            "area_mm2",
            "scale_mm_per_pixel",
            "measurement_status",
            "quantification_valid",
            "quantification_version",
            "requires_manual_review",
            "review_reasons",
        ]
    )
    temporary = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, csv_path)
    return {
        "json": str(json_path.resolve()),
        "csv": str(csv_path.resolve()),
    }


def load_recognition_data(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a saved recognition document."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecognitionDataError(f"Cannot read recognition data {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RecognitionDataError("Recognition data root must be an object")
    if payload.get("schema_version") != RECOGNITION_SCHEMA_VERSION:
        raise RecognitionDataError(
            f"Unsupported recognition schema version: {payload.get('schema_version')!r}"
        )
    if not isinstance(payload.get("defects"), list):
        raise RecognitionDataError("Recognition data must contain a defects list")
    return payload
