"""Run a YOLO-seg model on images and export masks + per-instance JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..calibrate import attach_measurement_metadata, resolve_measurement_scale
from ..quantify import quantify_mask
from ..recognition_data import save_recognition_data
from .tile_inference import refine_rebar_edge_cracks


def run(
    model_path: Path,
    source: Path,
    output: Path,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    scale: float | None,
    tile: int = 1024,
    overlap: int = 128,
    stitch: bool = True,
    half: bool = False,
    calibration_metadata: dict | None = None,
) -> int:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("ultralytics is not installed.") from exc

    model = YOLO(str(model_path))
    output.mkdir(parents=True, exist_ok=True)
    masks_dir = output / "masks"
    masks_dir.mkdir(exist_ok=True)

    if source.is_file():
        image = cv2.imread(str(source))
        if image is not None and max(image.shape[:2]) > tile:
            if stitch:
                from .parallel_tile import predict_tiled_parallel

                records = predict_tiled_parallel(
                    model,
                    image,
                    tile=tile,
                    overlap=overlap,
                    imgsz=imgsz,
                    conf=conf,
                    iou=iou,
                    batch_size=4,
                    workers=1,
                    device=device,
                    scale=scale,
                    masks_dir=masks_dir,
                    image_name=source.name,
                    half=half,
                )
            else:
                from .tile_inference import predict_tiled

                records = predict_tiled(
                    model,
                    image,
                    tile=tile,
                    overlap=overlap,
                    imgsz=imgsz,
                    conf=conf,
                    iou=iou,
                    device=device,
                    scale=scale,
                    stitch=False,
                    masks_dir=masks_dir,
                    image_name=source.name,
                    half=half,
                )
            from .tile_inference import public_records

            payload = public_records(records)
            attach_measurement_metadata(payload, calibration_metadata)
            (output / "predictions.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            recognition_paths = save_recognition_data(
                output,
                payload,
                source_type="image",
                sources=[source],
                model_path=model_path,
                confidence_threshold=conf,
                iou_threshold=iou,
                canvas_width=int(image.shape[1]),
                canvas_height=int(image.shape[0]),
                tiled=True,
                calibration_metadata=calibration_metadata,
                metadata={
                    "tile_size": tile,
                    "tile_overlap": overlap,
                    "mask_stitching": stitch,
                },
            )
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            print(f"Saved to {output}")
            print(f"Structured data: {recognition_paths['json']}")
            return 0

    results = model.predict(
        source=str(source),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        retina_masks=True,
        half=half,
        save=False,
    )

    records: list[dict] = []
    canvas_width: int | None = None
    canvas_height: int | None = None
    for result in results:
        image_name = Path(result.path).name
        if result.masks is None:
            continue
        boxes = result.boxes
        if boxes is None:
            continue
        mask_data = result.masks.data.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        boxes_xyxy = boxes.xyxy.cpu().numpy()
        original = result.orig_shape[:2]
        if canvas_width is None or canvas_height is None:
            canvas_height, canvas_width = int(original[0]), int(original[1])
        image = getattr(result, "orig_img", None)
        if image is None:
            image = cv2.imread(str(result.path))
        image_records: list[dict] = []

        for index, mask in enumerate(mask_data):
            class_id = int(class_ids[index])
            name = model.names.get(class_id, str(class_id))
            binary = (mask > 0.5).astype(np.uint8)
            x1, y1, x2, y2 = boxes_xyxy[index]
            image_records.append({
                "image": image_name,
                "class_key": name,
                "confidence": round(float(confs[index]), 4),
                "bbox_xyxy": [round(float(v), 2) for v in (x1, y1, x2, y2)],
                "mask": binary,
                "mask_origin": [0, 0],
                "orig_height": int(original[0]),
                "orig_width": int(original[1]),
            })

        image_records = refine_rebar_edge_cracks(image_records, image)
        for index, item in enumerate(image_records):
            binary = np.asarray(item.pop("mask"))
            item.pop("mask_origin", None)
            item["instance_id"] = index
            mask_name = f"{Path(image_name).stem}_{index:03d}.png"
            mask_path = masks_dir / mask_name
            cv2.imwrite(str(mask_path), binary * 255)
            item["mask_path"] = str(mask_path)
            if scale is not None:
                quant = quantify_mask(binary, scale)
                item["length_mm"] = round(quant.length_mm, 3)
                item["length_px"] = round(quant.length_px, 2)
                item["total_centerline_px"] = round(quant.total_centerline_px, 2)
                item["branch_length_px"] = round(quant.branch_length_px, 2)
                item["width_mm_p95"] = round(quant.width_mm_p95, 3)
                item["width_mm_max"] = round(quant.width_mm_max, 3)
                item["area_mm2"] = round(quant.area_mm2, 3)
                item["length_method"] = "longest-centreline-path"
                item["quantification_version"] = "V2"
            records.append(item)

    attach_measurement_metadata(records, calibration_metadata)
    (output / "predictions.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    recognition_paths = save_recognition_data(
        output,
        records,
        source_type="image",
        sources=[source],
        model_path=model_path,
        confidence_threshold=conf,
        iou_threshold=iou,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        tiled=False,
        calibration_metadata=calibration_metadata,
    )
    print(json.dumps(records, ensure_ascii=False, indent=2))
    print(f"Saved to {output}")
    print(f"Structured data: {recognition_paths['json']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Segment images and export masks plus JSON.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="outputs/predict_seg")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--scale", type=float, default=None, help="Millimeters per pixel for quantification.")
    parser.add_argument(
        "--calibration",
        default=None,
        help="Calibration V2 JSON; used when --scale is omitted.",
    )
    parser.add_argument("--tile", type=int, default=1024, help="Tile size for large images.")
    parser.add_argument("--overlap", type=int, default=128, help="Tile overlap in pixels.")
    parser.add_argument("--no-stitch", action="store_true", help="Disable mask stitching/de-duplication.")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference on CUDA.")
    args = parser.parse_args(argv)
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


if __name__ == "__main__":
    raise SystemExit(main())
