"""Pixel-to-physical scale calibration utilities.

The calibration is intentionally explicit: a user provides either a measured
reference distance in pixels and millimeters, or an image width in pixels and
the physical width in millimeters.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isclose
from pathlib import Path


@dataclass
class CalibrationV2:
    version: str
    calibration_id: str
    mm_per_pixel: float
    pixels: float
    known_mm: float
    method: str
    source_image: str | None
    created_utc: str
    provisional: bool = False
    notes: str = ""


class CalibrationError(ValueError):
    """Raised when a calibration file cannot provide a physical scale."""


def mm_per_pixel_from_distance(pixels: float, known_mm: float) -> float:
    if pixels <= 0 or known_mm <= 0:
        raise ValueError("pixels and known_mm must be greater than zero.")
    return known_mm / pixels


def load_calibration(path: Path) -> CalibrationV2:
    """Load and validate a V2 calibration file."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CalibrationError(f"Calibration file not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"Cannot read calibration file {path}: {exc}") from exc

    try:
        calibration = CalibrationV2(
            version=str(payload["version"]),
            calibration_id=str(payload["calibration_id"]),
            mm_per_pixel=float(payload["mm_per_pixel"]),
            pixels=float(payload["pixels"]),
            known_mm=float(payload["known_mm"]),
            method=str(payload["method"]),
            source_image=(
                str(payload["source_image"])
                if payload.get("source_image") is not None
                else None
            ),
            created_utc=str(payload["created_utc"]),
            provisional=bool(payload.get("provisional", False)),
            notes=str(payload.get("notes", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"Invalid calibration fields in {path}: {exc}") from exc

    if calibration.version != "V2":
        raise CalibrationError(
            f"Unsupported calibration version {calibration.version!r}; expected 'V2'."
        )
    if calibration.mm_per_pixel <= 0:
        raise CalibrationError("Calibration mm_per_pixel must be greater than zero.")
    if calibration.pixels <= 0 or calibration.known_mm <= 0:
        raise CalibrationError("Calibration pixels and known_mm must be greater than zero.")
    expected = mm_per_pixel_from_distance(calibration.pixels, calibration.known_mm)
    if not isclose(calibration.mm_per_pixel, expected, rel_tol=1e-6, abs_tol=1e-9):
        raise CalibrationError(
            "Calibration is inconsistent: mm_per_pixel must equal known_mm / pixels."
        )
    return calibration


def measurement_metadata(
    calibration: CalibrationV2,
    calibration_file: Path | None = None,
    scale_override: float | None = None,
) -> dict:
    """Describe where a physical scale came from and whether it is verified."""
    if scale_override is not None:
        if scale_override <= 0:
            raise CalibrationError("Measurement scale must be greater than zero.")
        status = (
            "manual_override"
            if not isclose(
                scale_override,
                calibration.mm_per_pixel,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            else ("provisional" if calibration.provisional else "verified")
        )
    else:
        status = "provisional" if calibration.provisional else "verified"
    return {
        "scale_mm_per_pixel": float(
            scale_override
            if scale_override is not None
            else calibration.mm_per_pixel
        ),
        "calibration_id": calibration.calibration_id,
        "calibration_file": str(calibration_file) if calibration_file else None,
        "calibration_method": calibration.method,
        "calibration_provisional": bool(calibration.provisional),
        "measurement_status": status,
    }


def resolve_measurement_scale(
    scale: float | None,
    calibration_file: Path | None,
) -> tuple[float | None, dict | None]:
    """Resolve an explicit scale or a calibration file into measurement metadata."""
    calibration = None
    if calibration_file is not None:
        calibration = load_calibration(calibration_file)
    if scale is None and calibration is None:
        return None, None
    if scale is not None and scale <= 0:
        raise CalibrationError("Measurement scale must be greater than zero.")

    resolved = scale if scale is not None else calibration.mm_per_pixel
    if calibration is not None:
        metadata = measurement_metadata(calibration, calibration_file, scale)
    else:
        metadata = {
            "scale_mm_per_pixel": float(resolved),
            "calibration_id": None,
            "calibration_file": None,
            "calibration_method": "manual_scale",
            "calibration_provisional": False,
            "measurement_status": "unverified_manual_scale",
        }
    return float(resolved), metadata


def attach_measurement_metadata(
    records: list[dict],
    metadata: dict | None,
) -> list[dict]:
    """Attach shared calibration provenance to quantified records."""
    if metadata:
        for record in records:
            record.update(metadata)
    return records


def build_calibration(
    pixels: float,
    known_mm: float,
    method: str,
    calibration_id: str,
    source_image: str | None = None,
    provisional: bool = False,
    notes: str = "",
) -> CalibrationV2:
    return CalibrationV2(
        version="V2",
        calibration_id=calibration_id,
        mm_per_pixel=mm_per_pixel_from_distance(pixels, known_mm),
        pixels=pixels,
        known_mm=known_mm,
        method=method,
        source_image=source_image,
        created_utc=datetime.now(timezone.utc).isoformat(),
        provisional=provisional,
        notes=notes,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Create an A17 calibration V2 JSON file.")
    parser.add_argument("--pixels", type=float, help="Measured reference length in pixels.")
    parser.add_argument("--known-mm", type=float, help="Measured reference length in millimeters.")
    parser.add_argument("--image-width-px", type=float)
    parser.add_argument("--image-width-mm", type=float)
    parser.add_argument("--calibration-id", default="a17_calibration_v2")
    parser.add_argument("--source-image", default=None)
    parser.add_argument("--provisional", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("--output", default="configs/calibration_v2.json")
    args = parser.parse_args(argv)

    if args.pixels is not None and args.known_mm is not None:
        calibration = build_calibration(
            args.pixels,
            args.known_mm,
            "reference_distance",
            args.calibration_id,
            args.source_image,
            args.provisional,
            args.notes,
        )
    elif args.image_width_px is not None and args.image_width_mm is not None:
        calibration = build_calibration(
            args.image_width_px,
            args.image_width_mm,
            "image_width",
            args.calibration_id,
            args.source_image,
            args.provisional,
            args.notes,
        )
    else:
        parser.error("provide --pixels/--known-mm or --image-width-px/--image-width-mm")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(calibration)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
