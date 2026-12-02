"""Create defect-centered square crops from a curated A17 dataset subset."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = {
    0: "crack",
    1: "spalling",
    2: "exposed_rebar",
}

# High-resolution sources selected from train images to cover all three classes.
SELECTED_IMAGES = (
    ("001.jpg", 0),
    ("017.jpg", 0),
    ("020.jpg", 0),
    ("024.jpg", 0),
    ("030.jpg", 0),
    ("042.jpg", 0),
    ("dacl10k_v2_train_0101.jpg", 0),
    ("dacl10k_v2_train_0041.jpg", 1),
    ("dacl10k_v2_train_0060.jpg", 1),
    ("dacl10k_v2_train_0073.jpg", 1),
    ("dacl10k_v2_train_0079.jpg", 1),
    ("dacl10k_v2_train_0177.jpg", 1),
    ("dacl10k_v2_train_0110.jpg", 2),
    ("dacl10k_v2_train_0184.jpg", 2),
    ("dacl10k_v2_train_0201.jpg", 2),
    ("dacl10k_v2_train_0260.jpg", 2),
    ("dacl10k_v2_train_0301.jpg", 2),
)


def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(
        path.suffix or ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def read_polygons(label_path: Path, width: int, height: int) -> list[dict]:
    polygons: list[dict] = []
    if not label_path.is_file():
        return polygons
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8", errors="ignore").splitlines(),
        start=1,
    ):
        parts = line.split()
        if len(parts) < 7:
            continue
        class_id = int(parts[0])
        coordinates = np.asarray([float(value) for value in parts[1:]], dtype=np.float32)
        if coordinates.size % 2:
            coordinates = coordinates[:-1]
        points = coordinates.reshape(-1, 2) * np.asarray([width, height], dtype=np.float32)
        if points.shape[0] < 3:
            continue
        x1 = max(0.0, float(points[:, 0].min()))
        y1 = max(0.0, float(points[:, 1].min()))
        x2 = min(float(width), float(points[:, 0].max()))
        y2 = min(float(height), float(points[:, 1].max()))
        polygons.append(
            {
                "class_id": class_id,
                "class_key": CLASS_NAMES.get(class_id, str(class_id)),
                "points": points,
                "bbox_xyxy": [x1, y1, x2, y2],
                "area_px": float(abs(cv2.contourArea(points.astype(np.float32)))),
                "line_number": line_number,
            }
        )
    return polygons


def crop_at(
    image: np.ndarray,
    x: int,
    y: int,
    crop_size: int,
) -> tuple[np.ndarray, list[int]]:
    height, width = image.shape[:2]
    if crop_size <= 0 or crop_size > width or crop_size > height:
        raise ValueError(
            f"Crop size {crop_size} does not fit source image {width}x{height}."
        )
    x = min(max(0, int(x)), width - crop_size)
    y = min(max(0, int(y)), height - crop_size)
    crop = image[y : y + crop_size, x : x + crop_size].copy()
    return crop, [x, y, x + crop_size, y + crop_size]


def select_target_polygon(polygons: list[dict], class_id: int) -> dict:
    same_class = [polygon for polygon in polygons if polygon["class_id"] == class_id]
    if not same_class:
        raise ValueError(f"No annotation polygon for class_id={class_id}.")
    return max(same_class, key=lambda item: (item["area_px"], -item["line_number"]))


def overlapping_crop_boxes(
    width: int,
    height: int,
    polygon: dict,
    crop_size: int,
    crop_count: int,
    overlap_ratio: float,
) -> list[list[int]]:
    """Return square crops whose adjacent overlap is approximately overlap_ratio."""
    if crop_size <= 0 or crop_size > width or crop_size > height:
        raise ValueError(
            f"Crop size {crop_size} does not fit source image {width}x{height}."
        )
    if crop_count <= 0:
        raise ValueError("crop_count must be positive.")
    if not 0.0 < overlap_ratio < 1.0:
        raise ValueError("overlap_ratio must satisfy 0 < overlap_ratio < 1.")

    x1, y1, x2, y2 = polygon["bbox_xyxy"]
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    if crop_count == 1:
        return [[
            min(max(0, int(round(center_x - crop_size / 2.0))), width - crop_size),
            min(max(0, int(round(center_y - crop_size / 2.0))), height - crop_size),
            crop_size,
            crop_size,
        ]]

    step = int(round(crop_size * (1.0 - overlap_ratio)))
    span = (crop_count - 1) * step
    if width >= height:
        max_span = width - crop_size
        if span > max_span:
            step = max_span // (crop_count - 1)
            span = (crop_count - 1) * step
        center = center_x
        fixed_start = int(round(center_y - crop_size / 2.0))
        fixed_start = min(max(0, fixed_start), height - crop_size)
        axis_length = width
        axial_starts = [
            int(round(center - crop_size / 2.0 - span / 2.0 + index * step))
            for index in range(crop_count)
        ]
    else:
        max_span = height - crop_size
        if span > max_span:
            step = max_span // (crop_count - 1)
            span = (crop_count - 1) * step
        center = center_y
        fixed_start = int(round(center_x - crop_size / 2.0))
        fixed_start = min(max(0, fixed_start), width - crop_size)
        axis_length = height
        axial_starts = [
            int(round(center - crop_size / 2.0 - span / 2.0 + index * step))
            for index in range(crop_count)
        ]

    if axial_starts[0] < 0:
        shift = -axial_starts[0]
        axial_starts = [value + shift for value in axial_starts]
    if axial_starts[-1] + crop_size > axis_length:
        shift = axial_starts[-1] + crop_size - axis_length
        axial_starts = [value - shift for value in axial_starts]

    boxes = []
    for start in axial_starts:
        start = min(max(0, int(start)), axis_length - crop_size)
        if width >= height:
            boxes.append([start, fixed_start, crop_size, crop_size])
        else:
            boxes.append([fixed_start, start, crop_size, crop_size])
    unique_boxes = []
    seen = set()
    for box in boxes:
        key = tuple(box)
        if key not in seen:
            seen.add(key)
            unique_boxes.append(box)
    return unique_boxes


def make_preview(crops: list[dict], output: Path) -> None:
    if not crops:
        return
    columns = 4
    tile_size = 256
    label_height = 30
    rows = math.ceil(len(crops) / columns)
    preview = np.full(
        (rows * (tile_size + label_height), columns * tile_size, 3),
        245,
        dtype=np.uint8,
    )
    for index, crop in enumerate(crops):
        image = cv2.resize(crop["image"], (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        row = index // columns
        column = index % columns
        y = row * (tile_size + label_height)
        x = column * tile_size
        preview[y : y + tile_size, x : x + tile_size] = image
        label = f"{crop['class_key']} | {Path(crop['path']).name}"
        cv2.putText(
            preview,
            label[:42],
            (x + 5, y + tile_size + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
    write_image(output, preview, quality=92)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        default="data/processed/a17_combined",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default="data/cropped_samples")
    parser.add_argument("--crop-size", type=int, default=1024)
    parser.add_argument("--crops-per-image", type=int, default=3)
    parser.add_argument("--overlap-ratio", type=float, default=0.70)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--keep-existing", action="store_true")
    args = parser.parse_args(argv)

    dataset_root = Path(args.dataset_root).resolve()
    images_dir = dataset_root / "images" / args.split
    labels_dir = dataset_root / "labels" / args.split
    output = Path(args.output).resolve()
    images_output = output / "images"
    images_output.mkdir(parents=True, exist_ok=True)
    if not args.keep_existing:
        for old_crop in images_output.glob("*.jpg"):
            old_crop.unlink()

    manifest_crops = []
    preview_crops = []
    class_counts: Counter[str] = Counter()
    source_groups = []
    for image_name, class_id in SELECTED_IMAGES:
        source_path = images_dir / image_name
        label_path = labels_dir / f"{Path(image_name).stem}.txt"
        image = read_image(source_path)
        height, width = image.shape[:2]
        polygons = read_polygons(label_path, width, height)
        polygon = select_target_polygon(polygons, class_id)
        actual_crop_size = min(args.crop_size, width, height)
        boxes = overlapping_crop_boxes(
            width,
            height,
            polygon,
            actual_crop_size,
            args.crops_per_image,
            args.overlap_ratio,
        )
        if len(boxes) != args.crops_per_image:
            raise ValueError(
                f"Could not create {args.crops_per_image} unique overlapping crops "
                f"for {image_name}; created {len(boxes)}."
            )

        group_paths = []
        for index, crop_box in enumerate(boxes, start=1):
            crop, _ = crop_at(image, crop_box[0], crop_box[1], actual_crop_size)
            crop_name = f"{Path(image_name).stem}_{index}.jpg"
            crop_path = images_output / crop_name
            write_image(crop_path, crop, quality=args.quality)
            group_paths.append(str(crop_path))
            class_counts[polygon["class_key"]] += 1
            manifest_crops.append(
                {
                    "path": str(crop_path),
                    "crop_sequence": index,
                    "source_image": str(source_path),
                    "source_split": args.split,
                    "source_width": width,
                    "source_height": height,
                    "crop_xyxy": crop_box,
                    "crop_width": actual_crop_size,
                    "crop_height": actual_crop_size,
                    "requested_crop_size": args.crop_size,
                    "class_id": polygon["class_id"],
                    "class_key": polygon["class_key"],
                    "adjacent_overlap_ratio": args.overlap_ratio,
                    "target_bbox_xyxy": [
                        round(float(value), 2) for value in polygon["bbox_xyxy"]
                    ],
                    "target_polygon_area_px": round(float(polygon["area_px"]), 2),
                    "label_line": polygon["line_number"],
                }
            )
            preview_crops.append(
                {
                    "image": crop,
                    "path": str(crop_path),
                    "class_key": polygon["class_key"],
                }
            )
        source_groups.append(
            {
                "source_image": str(source_path),
                "class_id": polygon["class_id"],
                "class_key": polygon["class_key"],
                "files": group_paths,
            }
        )

    manifest = {
        "dataset_root": str(dataset_root),
        "split": args.split,
        "requested_crop_size": args.crop_size,
        "crop_size_rule": "min(requested_crop_size, source_width, source_height)",
        "crops_per_image": args.crops_per_image,
        "adjacent_overlap_ratio": args.overlap_ratio,
        "source_image_count": len(source_groups),
        "crop_count": len(manifest_crops),
        "class_counts": dict(sorted(class_counts.items())),
        "selection_rule": (
            "Each curated high-resolution source produces three consecutive, "
            "overlapping crops centered around its largest target-class polygon. "
            "Files from one source are named <source_stem>_1.jpg, _2.jpg, and so on."
        ),
        "source_groups": source_groups,
        "crops": manifest_crops,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    make_preview(preview_crops, output / "preview.jpg")
    print(json.dumps({key: manifest[key] for key in (
        "source_image_count",
        "crop_count",
        "class_counts",
    )}, ensure_ascii=False, indent=2))
    print(f"Saved crops to: {images_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
