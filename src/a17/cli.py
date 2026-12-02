from __future__ import annotations

import argparse
import json
from pathlib import Path

from .calibrate import CalibrationError, resolve_measurement_scale
from .config import ConfigError, load_config, project_paths, validate_config
from .environment import environment_report, missing_required_ml_packages, report_as_json
from .eval.multi_image_stitch import StitchError
from .schemas import DefectInstance, ImageResult, SchemaError, Timing
from .quantify import quantify_mask_file


def command_validate_config(args: argparse.Namespace) -> int:
    bundle = load_config(Path(args.root) if args.root else None)
    warnings = validate_config(bundle)
    payload = {
        "ok": True,
        "root": str(bundle.root),
        "phase1_classes": bundle.class_map["phase1_classes"],
        "warnings": warnings,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def command_doctor(args: argparse.Namespace) -> int:
    bundle = load_config(Path(args.root) if args.root else None)
    warnings = validate_config(bundle)
    report = environment_report({"ok": True, "warnings": warnings})
    print(report_as_json(report))
    missing = missing_required_ml_packages()
    if missing:
        print(f"\nMissing ML packages: {', '.join(missing)}")
    if args.strict and missing:
        return 2
    return 0


def command_smoke(args: argparse.Namespace) -> int:
    bundle = load_config(Path(args.root) if args.root else None)
    validate_config(bundle)
    paths = project_paths(bundle.root)
    paths.outputs.mkdir(parents=True, exist_ok=True)

    result = ImageResult(
        image_id="smoke-test.jpg",
        image_width=3840,
        image_height=2160,
        model_version="baseline-v0",
        config_version=str(bundle.runtime["version"]),
        timing_ms=Timing(
            preprocess_ms=12.0,
            inference_ms=145.0,
            postprocess_ms=18.0,
            quantification_ms=9.0,
            total_ms=184.0,
        ),
        defects=[
            DefectInstance(
                instance_id=1,
                class_key="crack",
                class_name_zh="混凝土裂缝",
                confidence=0.93,
                bbox_xyxy=(120.0, 340.0, 580.0, 410.0),
                mask_path="masks/smoke-test_001.png",
                length_mm=182.4,
                width_mm=1.7,
                width_statistic="p95",
                scale_mm_per_pixel=0.42,
                quantification_valid=True,
            )
        ],
    )
    result.validate(set(bundle.class_map["phase1_classes"]))
    output = paths.outputs / "smoke_result.json"
    output.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Smoke test passed: {output}")
    return 0


def command_quantify_mask(args: argparse.Namespace) -> int:
    from .quantify import quantify_mask_file

    calibration_file = Path(args.calibration) if args.calibration else None
    scale, metadata = resolve_measurement_scale(args.scale, calibration_file)
    if scale is None:
        raise CalibrationError("Provide --scale or --calibration.")
    result = quantify_mask_file(Path(args.mask), scale)
    payload = result.__dict__
    if metadata:
        payload.update(metadata)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def command_predict_seg(args: argparse.Namespace) -> int:
    from .eval.predict_seg import run
    calibration_file = Path(args.calibration) if args.calibration else None
    scale, metadata = resolve_measurement_scale(args.scale, calibration_file)
    return run(
        Path(args.model),
        Path(args.source),
        Path(args.output),
        args.imgsz,
        args.conf,
        args.iou,
        args.device,
        scale,
        args.tile,
        args.overlap,
        not args.no_stitch,
        args.half,
        calibration_metadata=metadata,
    )


def command_predict_video(args: argparse.Namespace) -> int:
    from .eval.predict_video import run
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


def command_stitch_predict(args: argparse.Namespace) -> int:
    from .eval.multi_image_stitch import run

    calibration_file = Path(args.calibration) if args.calibration else None
    scale, metadata = resolve_measurement_scale(args.scale, calibration_file)
    result = run(
        Path(args.model),
        args.source,
        Path(args.output),
        tile=args.tile,
        overlap=args.overlap,
        imgsz=args.imgsz,
        confidence=args.conf,
        iou=args.iou,
        batch_size=args.batch_size,
        workers=args.workers,
        scale=scale,
        device=args.device,
        half=args.half,
        calibration_metadata=metadata,
        max_dimension=args.max_dimension,
        ratio_test=args.ratio_test,
        ransac_px=args.ransac_px,
        min_inliers=args.min_inliers,
        feather_px=args.feather_px,
        max_canvas_megapixels=args.max_canvas_megapixels,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "panorama": result["stitch"]["panorama_path"],
                "annotated": result["inference"]["annotated_path"],
                "detections": result["inference"]["detection_count"],
                "class_counts": result["inference"]["class_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="a17", description="A17 bridge defect project CLI")
    parser.add_argument("--root", help="Project root. Defaults to auto-discovery.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate-config", help="Validate project JSON configuration")
    validate_parser.set_defaults(func=command_validate_config)

    doctor_parser = subparsers.add_parser("doctor", help="Report Python, dependency, GPU and config status")
    doctor_parser.add_argument("--strict", action="store_true", help="Fail when model dependencies are missing")
    doctor_parser.set_defaults(func=command_doctor)

    smoke_parser = subparsers.add_parser("smoke", help="Create a schema-valid smoke result")
    smoke_parser.set_defaults(func=command_smoke)

    quantify_parser = subparsers.add_parser("quantify-mask", help="Quantify crack length/width from a binary mask")
    quantify_parser.add_argument("--mask", required=True)
    quantify_parser.add_argument("--scale", type=float, default=None)
    quantify_parser.add_argument(
        "--calibration",
        default=None,
        help="Calibration V2 JSON; used when --scale is omitted.",
    )
    quantify_parser.set_defaults(func=command_quantify_mask)

    predict_seg_parser = subparsers.add_parser("predict-seg", help="Segment images and export masks and JSON")
    predict_seg_parser.add_argument("--model", required=True)
    predict_seg_parser.add_argument("--source", required=True)
    predict_seg_parser.add_argument("--output", default="outputs/predict_seg")
    predict_seg_parser.add_argument("--imgsz", type=int, default=1024)
    predict_seg_parser.add_argument("--conf", type=float, default=0.25)
    predict_seg_parser.add_argument("--iou", type=float, default=0.5)
    predict_seg_parser.add_argument("--device", default="0")
    predict_seg_parser.add_argument("--scale", type=float, default=None)
    predict_seg_parser.add_argument(
        "--calibration",
        default=None,
        help="Calibration V2 JSON; used when --scale is omitted.",
    )
    predict_seg_parser.add_argument("--tile", type=int, default=1024)
    predict_seg_parser.add_argument("--overlap", type=int, default=128)
    predict_seg_parser.add_argument("--no-stitch", action="store_true")
    predict_seg_parser.add_argument("--half", action="store_true")
    predict_seg_parser.set_defaults(func=command_predict_seg)

    predict_video_parser = subparsers.add_parser(
        "predict-video",
        help="Segment video frames and export an annotated video and JSONL",
    )
    predict_video_parser.add_argument("--model", required=True)
    predict_video_parser.add_argument("--source", required=True)
    predict_video_parser.add_argument("--output", default="outputs/predict_video")
    predict_video_parser.add_argument("--output-video", default=None)
    predict_video_parser.add_argument("--frame-stride", type=int, default=1)
    predict_video_parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum number of sampled frames; 0 processes the full video.",
    )
    predict_video_parser.add_argument("--imgsz", type=int, default=1024)
    predict_video_parser.add_argument("--conf", type=float, default=0.10)
    predict_video_parser.add_argument("--iou", type=float, default=0.5)
    predict_video_parser.add_argument("--tile", type=int, default=1024)
    predict_video_parser.add_argument("--overlap", type=int, default=128)
    predict_video_parser.add_argument("--batch-size", type=int, default=4)
    predict_video_parser.add_argument("--workers", type=int, default=1)
    predict_video_parser.add_argument("--scale", type=float, default=None)
    predict_video_parser.add_argument(
        "--calibration",
        default=None,
        help="Calibration V2 JSON; used when --scale is omitted.",
    )
    predict_video_parser.add_argument("--device", default="0")
    predict_video_parser.add_argument("--half", action="store_true")
    predict_video_parser.set_defaults(func=command_predict_video)

    stitch_parser = subparsers.add_parser(
        "stitch-predict",
        help="Stitch overlapping photos and detect defects on the panorama",
    )
    stitch_parser.add_argument("--model", required=True)
    stitch_parser.add_argument(
        "--source",
        nargs="+",
        required=True,
        help="Two or more overlapping images, a folder, or a glob expression.",
    )
    stitch_parser.add_argument("--output", default="outputs/stitch_predict")
    stitch_parser.add_argument("--tile", type=int, default=1024)
    stitch_parser.add_argument("--overlap", type=int, default=128)
    stitch_parser.add_argument("--imgsz", type=int, default=1024)
    stitch_parser.add_argument("--conf", type=float, default=0.10)
    stitch_parser.add_argument("--iou", type=float, default=0.5)
    stitch_parser.add_argument("--batch-size", type=int, default=4)
    stitch_parser.add_argument("--workers", type=int, default=1)
    stitch_parser.add_argument("--scale", type=float, default=None)
    stitch_parser.add_argument(
        "--calibration",
        default=None,
        help="Calibration V2 JSON; used when --scale is omitted.",
    )
    stitch_parser.add_argument("--device", default="0")
    stitch_parser.add_argument("--half", action="store_true")
    stitch_parser.add_argument("--max-dimension", type=int, default=1600)
    stitch_parser.add_argument("--ratio-test", type=float, default=0.75)
    stitch_parser.add_argument("--ransac-px", type=float, default=3.0)
    stitch_parser.add_argument("--min-inliers", type=int, default=12)
    stitch_parser.add_argument("--feather-px", type=int, default=32)
    stitch_parser.add_argument("--max-canvas-megapixels", type=float, default=120.0)
    stitch_parser.set_defaults(func=command_stitch_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (CalibrationError, ConfigError, SchemaError, StitchError) as exc:
        parser.exit(status=2, message=f"error: {exc}\n")
    return 0
