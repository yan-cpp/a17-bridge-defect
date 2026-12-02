"""Stitch overlapping inspection photos and run defect inference on the panorama."""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from ..calibrate import attach_measurement_metadata
from ..recognition_data import save_recognition_data
from .parallel_tile import predict_tiled_parallel
from .tile_inference import public_records

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
COLORS = {
    "crack": (0, 0, 255),
    "spalling": (255, 0, 0),
    "exposed_rebar": (0, 255, 0),
}
DEFAULT_COLOR = (255, 255, 0)


class StitchError(RuntimeError):
    """Raised when source images cannot be registered into one panorama."""


@dataclass
class FeatureSet:
    """SIFT features computed on a downscaled copy of one image."""

    points: np.ndarray
    descriptors: np.ndarray
    scale: float


@dataclass
class StitchResult:
    """In-memory panorama and registration diagnostics."""

    panorama: np.ndarray
    transforms: list[np.ndarray]
    registrations: list[dict[str, Any]]
    input_sizes: list[list[int]]


def _natural_key(value: object) -> list[object]:
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def read_image(path: Path) -> np.ndarray:
    """Read an image through NumPy so non-ASCII Windows paths work reliably."""
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise StitchError(f"Cannot read image: {path}") from exc
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise StitchError(f"Cannot decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray, quality: int = 95) -> None:
    """Write an image through NumPy so non-ASCII Windows paths work reliably."""
    suffix = path.suffix.lower() or ".jpg"
    params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ok, encoded = cv2.imencode(suffix, image, params)
    if not ok:
        raise StitchError(f"Cannot encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


def resolve_image_paths(sources: Sequence[str | Path]) -> list[Path]:
    """Expand files, folders and glob expressions while preserving explicit order."""
    resolved: list[Path] = []
    seen: set[str] = set()
    for source in sources:
        text = str(source)
        wildcard_matches = glob.glob(text, recursive=True) if glob.has_magic(text) else [text]
        candidates: list[Path] = []
        for match in wildcard_matches:
            path = Path(match)
            if path.is_dir():
                candidates.extend(
                    item
                    for item in path.rglob("*")
                    if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
                )
            elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                candidates.append(path)
        if not candidates:
            raise StitchError(f"Source does not contain a supported image: {source}")

        for path in sorted(candidates, key=_natural_key):
            absolute = path.resolve()
            key = str(absolute).casefold()
            if key in seen:
                continue
            seen.add(key)
            resolved.append(absolute)

    if len(resolved) < 2:
        raise StitchError(
            "At least two overlapping images are required. "
            "Use --source image1.jpg image2.jpg or --source path/to/folder."
        )
    return resolved


def _extract_features(image: np.ndarray, max_dimension: int) -> FeatureSet:
    if max_dimension < 320:
        raise StitchError("max_dimension must be at least 320.")
    height, width = image.shape[:2]
    scale = min(1.0, float(max_dimension) / float(max(height, width)))
    resized = image
    if scale < 1.0:
        resized = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    sift = cv2.SIFT_create(
        nfeatures=8000,
        contrastThreshold=0.01,
        edgeThreshold=12,
    )
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if not keypoints or descriptors is None or len(keypoints) < 8:
        raise StitchError("An input image has too few features for registration.")
    points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    return FeatureSet(points=points, descriptors=descriptors, scale=scale)


def _validate_homography(
    homography: np.ndarray,
    first_shape: tuple[int, int],
    second_shape: tuple[int, int],
) -> bool:
    if not np.isfinite(homography).all() or abs(float(homography[2, 2])) < 1e-9:
        return False
    homography = homography / homography[2, 2]
    linear = homography[:2, :2]
    if float(np.linalg.det(linear)) <= 1e-6:
        return False

    first_height, first_width = first_shape
    second_height, second_width = second_shape
    corners = np.asarray(
        [
            [[0.0, 0.0]],
            [[first_width, 0.0]],
            [[first_width, first_height]],
            [[0.0, first_height]],
        ],
        dtype=np.float32,
    )
    transformed = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    if not np.isfinite(transformed).all():
        return False
    area = abs(float(cv2.contourArea(transformed.astype(np.float32))))
    source_area = float(first_width * first_height)
    second_area = float(second_width * second_height)
    if source_area <= 0 or second_area <= 0:
        return False
    area_ratio = area / second_area
    return 0.15 <= area_ratio <= 6.0


def _register_pair(
    first: FeatureSet,
    second: FeatureSet,
    first_shape: tuple[int, int],
    second_shape: tuple[int, int],
    ratio_test: float,
    ransac_px: float,
    min_inliers: int,
) -> dict[str, Any] | None:
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(first.descriptors, second.descriptors, k=2)
    good = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < ratio_test * pair[1].distance
    ]
    if len(good) < max(8, min_inliers):
        return None

    first_points = np.asarray(
        [first.points[match.queryIdx] for match in good],
        dtype=np.float32,
    )
    second_points = np.asarray(
        [second.points[match.trainIdx] for match in good],
        dtype=np.float32,
    )
    homography, inlier_mask = cv2.findHomography(
        first_points,
        second_points,
        cv2.RANSAC,
        ransac_px,
    )
    if homography is None or inlier_mask is None:
        return None
    inliers = int(np.count_nonzero(inlier_mask))
    inlier_ratio = inliers / len(good)
    if inliers < min_inliers or inlier_ratio < 0.20:
        return None

    first_scale = np.diag([first.scale, first.scale, 1.0])
    second_inverse_scale = np.diag(
        [1.0 / second.scale, 1.0 / second.scale, 1.0]
    )
    full_homography = second_inverse_scale @ homography @ first_scale
    full_homography /= full_homography[2, 2]
    if not _validate_homography(full_homography, first_shape, second_shape):
        return None
    return {
        "homography": full_homography,
        "matches": len(good),
        "inliers": inliers,
        "inlier_ratio": round(inlier_ratio, 4),
    }


def _image_shape(image: np.ndarray) -> tuple[int, int]:
    return int(image.shape[0]), int(image.shape[1])


def _view_corners(shape: tuple[int, int], transform: np.ndarray) -> np.ndarray:
    height, width = shape
    corners = np.asarray(
        [
            [[0.0, 0.0]],
            [[float(width), 0.0]],
            [[float(width), float(height)]],
            [[0.0, float(height)]],
        ],
        dtype=np.float32,
    )
    return cv2.perspectiveTransform(corners, transform).reshape(-1, 2)


def _prepare_canvas(
    images: Sequence[np.ndarray],
    transforms: Sequence[np.ndarray],
    max_canvas_megapixels: float,
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    corner_sets = [
        _view_corners(_image_shape(image), transform)
        for image, transform in zip(images, transforms)
    ]
    all_corners = np.concatenate(corner_sets, axis=0)
    min_x = int(np.floor(float(all_corners[:, 0].min())))
    min_y = int(np.floor(float(all_corners[:, 1].min())))
    max_x = int(np.ceil(float(all_corners[:, 0].max())))
    max_y = int(np.ceil(float(all_corners[:, 1].max())))
    width = max_x - min_x
    height = max_y - min_y
    if width <= 0 or height <= 0:
        raise StitchError("Registration produced an empty panorama.")
    megapixels = width * height / 1_000_000.0
    if megapixels > max_canvas_megapixels:
        raise StitchError(
            f"Panorama would be {width}x{height} ({megapixels:.1f} MP), above "
            f"--max-canvas-megapixels {max_canvas_megapixels:g}. "
            "Resize inputs or increase the limit."
        )

    translation = np.asarray(
        [[1.0, 0.0, -float(min_x)], [0.0, 1.0, -float(min_y)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    canvas_transforms = [translation @ transform for transform in transforms]
    return canvas_transforms, (min_x, min_y, width, height)


def _warp_into_region(
    image: np.ndarray,
    transform: np.ndarray,
    region: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    x, y, width, height = region
    local_translation = np.asarray(
        [[1.0, 0.0, -float(x)], [0.0, 1.0, -float(y)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    local_transform = local_translation @ transform
    warped = cv2.warpPerspective(
        image,
        local_transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    mask = cv2.warpPerspective(
        np.full(image.shape[:2], 255, dtype=np.uint8),
        local_transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, mask


def _blend_images(
    images: Sequence[np.ndarray],
    transforms: Sequence[np.ndarray],
    canvas_size: tuple[int, int],
    feather_px: int,
) -> np.ndarray:
    width, height = canvas_size
    panorama = np.zeros((height, width, 3), dtype=np.uint8)
    accumulated_weight = np.zeros((height, width), dtype=np.uint8)
    feather = max(1.0, float(feather_px))

    for image, transform in zip(images, transforms):
        corners = _view_corners(_image_shape(image), transform)
        x0 = max(0, int(np.floor(float(corners[:, 0].min()))))
        y0 = max(0, int(np.floor(float(corners[:, 1].min()))))
        x1 = min(width, int(np.ceil(float(corners[:, 0].max()))))
        y1 = min(height, int(np.ceil(float(corners[:, 1].max()))))
        if x0 >= x1 or y0 >= y1:
            continue

        region = (x0, y0, x1 - x0, y1 - y0)
        warped, valid = _warp_into_region(image, transform, region)
        active = valid > 0
        if not active.any():
            continue

        distance = cv2.distanceTransform(valid, cv2.DIST_L2, 5)
        new_weight = np.clip(distance / feather, 0.0, 1.0) * 255.0
        new_weight = np.maximum(new_weight, active.astype(np.float32)).astype(np.uint8)

        canvas_region = panorama[y0:y1, x0:x1]
        weight_region = accumulated_weight[y0:y1, x0:x1]
        only_new = active & (weight_region == 0)
        overlap = active & (weight_region > 0)
        canvas_region[only_new] = warped[only_new]

        if overlap.any():
            old_weight = weight_region[overlap].astype(np.float32)
            incoming_weight = new_weight[overlap].astype(np.float32)
            alpha = incoming_weight / np.maximum(old_weight + incoming_weight, 1.0)
            old_pixels = canvas_region[overlap].astype(np.float32)
            new_pixels = warped[overlap].astype(np.float32)
            mixed = old_pixels * (1.0 - alpha[:, None]) + new_pixels * alpha[:, None]
            canvas_region[overlap] = np.clip(mixed, 0, 255).astype(np.uint8)

        weight_region[active] = np.maximum(
            weight_region[active],
            new_weight[active],
        )
    return panorama


def stitch_images(
    images: Sequence[np.ndarray],
    paths: Sequence[Path] | None = None,
    max_dimension: int = 1600,
    ratio_test: float = 0.75,
    ransac_px: float = 3.0,
    min_inliers: int = 12,
    feather_px: int = 32,
    max_canvas_megapixels: float = 120.0,
) -> StitchResult:
    """Register overlapping photos in input order and blend them into a panorama."""
    if len(images) < 2:
        raise StitchError("At least two images are required for stitching.")
    if not 0.1 < ratio_test < 1.0:
        raise StitchError("ratio_test must satisfy 0.1 < ratio_test < 1.")
    if ransac_px <= 0 or min_inliers < 4:
        raise StitchError("ransac_px must be positive and min_inliers must be at least 4.")

    normalized_images = []
    for index, image in enumerate(images):
        if image is None or image.size == 0:
            raise StitchError(f"Image {index + 1} is empty.")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim != 3 or image.shape[2] != 3:
            raise StitchError(f"Image {index + 1} must have 1, 3, or 4 channels.")
        normalized_images.append(np.ascontiguousarray(image, dtype=np.uint8))

    features = [
        _extract_features(image, max_dimension=max_dimension)
        for image in normalized_images
    ]
    transforms: list[np.ndarray | None] = [None] * len(normalized_images)
    transforms[0] = np.eye(3, dtype=np.float64)
    registrations: list[dict[str, Any]] = [
        {
            "image_index": 0,
            "image": str(paths[0]) if paths else "image_1",
            "matched_image_index": None,
            "matches": None,
            "inliers": None,
            "inlier_ratio": None,
            "method": "reference",
        }
    ]

    for current_index in range(1, len(normalized_images)):
        best: dict[str, Any] | None = None
        best_candidate_index = -1
        for candidate_index in range(current_index):
            registration = _register_pair(
                features[candidate_index],
                features[current_index],
                _image_shape(normalized_images[candidate_index]),
                _image_shape(normalized_images[current_index]),
                ratio_test=ratio_test,
                ransac_px=ransac_px,
                min_inliers=min_inliers,
            )
            if registration is None:
                continue
            if best is None or registration["inliers"] > best["inliers"]:
                best = registration
                best_candidate_index = candidate_index

        if best is None:
            raise StitchError(
                f"Image {current_index + 1} cannot be registered to earlier images. "
                "Check that photos are from the same place and contain roughly 20-40% "
                "overlapping, well-textured content. Preserve capture order."
            )

        candidate_transform = transforms[best_candidate_index]
        if candidate_transform is None:
            raise StitchError("Internal registration order error.")
        candidate_to_current = best["homography"]
        try:
            current_to_reference = (
                candidate_transform @ np.linalg.inv(candidate_to_current)
            )
        except np.linalg.LinAlgError as exc:
            raise StitchError("A registration homography is singular.") from exc
        current_to_reference /= current_to_reference[2, 2]
        if not _validate_homography(
            current_to_reference,
            _image_shape(normalized_images[current_index]),
            _image_shape(normalized_images[0]),
        ):
            raise StitchError(
                f"Image {current_index + 1} produced an implausible perspective transform."
            )
        transforms[current_index] = current_to_reference
        registrations.append(
            {
                "image_index": current_index,
                "image": (
                    str(paths[current_index])
                    if paths
                    else f"image_{current_index + 1}"
                ),
                "matched_image_index": best_candidate_index,
                "matches": best["matches"],
                "inliers": best["inliers"],
                "inlier_ratio": best["inlier_ratio"],
                "method": "SIFT+RANSAC",
            }
        )

    concrete_transforms = [transform for transform in transforms if transform is not None]
    canvas_transforms, bounds = _prepare_canvas(
        normalized_images,
        concrete_transforms,
        max_canvas_megapixels=max_canvas_megapixels,
    )
    _, _, width, height = bounds
    panorama = _blend_images(
        normalized_images,
        canvas_transforms,
        canvas_size=(width, height),
        feather_px=feather_px,
    )
    return StitchResult(
        panorama=panorama,
        transforms=canvas_transforms,
        registrations=registrations,
        input_sizes=[
            [_image_shape(image)[1], _image_shape(image)[0]]
            for image in normalized_images
        ],
    )


def _paint_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    origin: Sequence[int] | None,
) -> None:
    x, y = [int(value) for value in (origin or (0, 0))]
    canvas_height, canvas_width = canvas.shape[:2]
    mask_height, mask_width = mask.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(canvas_width, x + mask_width)
    y2 = min(canvas_height, y + mask_height)
    if x1 >= x2 or y1 >= y2:
        return
    selection = mask[y1 - y : y2 - y, x1 - x : x2 - x] > 0
    canvas[y1:y2, x1:x2][selection] = color


def draw_predictions(panorama: np.ndarray, records: Sequence[dict[str, Any]]) -> np.ndarray:
    overlay = panorama.copy()
    for record in records:
        color = COLORS.get(str(record.get("class_key")), DEFAULT_COLOR)
        mask = record.get("mask")
        if mask is not None:
            _paint_mask(
                overlay,
                np.asarray(mask),
                color,
                record.get("mask_origin"),
            )
        bbox = record.get("bbox_xyxy")
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = (
            f"{record.get('class_key', 'defect')} "
            f"{float(record.get('confidence', 0.0)):.2f}"
        )
        cv2.putText(
            overlay,
            label,
            (x1, max(22, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    return cv2.addWeighted(panorama, 0.45, overlay, 0.55, 0)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def process_images(
    model: Any,
    source_paths: Sequence[str | Path],
    output: Path,
    tile: int = 1024,
    overlap: int = 128,
    imgsz: int = 1024,
    confidence: float = 0.10,
    iou: float = 0.5,
    batch_size: int = 4,
    workers: int = 1,
    scale: float | None = None,
    device: str | None = None,
    half: bool = False,
    calibration_metadata: dict[str, Any] | None = None,
    max_dimension: int = 1600,
    ratio_test: float = 0.75,
    ransac_px: float = 3.0,
    min_inliers: int = 12,
    feather_px: int = 32,
    max_canvas_megapixels: float = 120.0,
) -> dict[str, Any]:
    """Stitch source photos and run tiled inference on the resulting panorama."""
    paths = resolve_image_paths(source_paths)
    images = [read_image(path) for path in paths]
    stitch_result = stitch_images(
        images,
        paths=paths,
        max_dimension=max_dimension,
        ratio_test=ratio_test,
        ransac_px=ransac_px,
        min_inliers=min_inliers,
        feather_px=feather_px,
        max_canvas_megapixels=max_canvas_megapixels,
    )
    output.mkdir(parents=True, exist_ok=True)
    panorama_path = output / "panorama.jpg"
    annotated_path = output / "annotated.jpg"
    predictions_path = output / "predictions.json"
    result_path = output / "result.json"
    masks_dir = output / "masks"
    write_image(panorama_path, stitch_result.panorama)

    records = predict_tiled_parallel(
        model,
        stitch_result.panorama,
        tile=tile,
        overlap=overlap,
        imgsz=imgsz,
        conf=confidence,
        iou=iou,
        batch_size=batch_size,
        workers=workers,
        scale=scale,
        masks_dir=masks_dir,
        image_name="panorama.jpg",
        device=device,
        half=half,
        include_masks=True,
    )
    annotated = draw_predictions(stitch_result.panorama, records)
    write_image(annotated_path, annotated)
    predictions = public_records(records)
    attach_measurement_metadata(predictions, calibration_metadata)
    _write_json(predictions_path, predictions)

    class_counts = Counter(str(item.get("class_key", "unknown")) for item in predictions)
    result = {
        "status": "ok",
        "inputs": [
            {
                "path": str(path),
                "width": size[0],
                "height": size[1],
            }
            for path, size in zip(paths, stitch_result.input_sizes)
        ],
        "stitch": {
            "method": "SIFT+RANSAC homography with distance-weighted blending",
            "registrations": stitch_result.registrations,
            "transforms": [
                np.round(transform, 8).tolist()
                for transform in stitch_result.transforms
            ],
            "panorama_width": int(stitch_result.panorama.shape[1]),
            "panorama_height": int(stitch_result.panorama.shape[0]),
            "panorama_path": str(panorama_path.resolve()),
        },
        "inference": {
            "model": str(getattr(model, "model_path", model)),
            "tile": tile,
            "overlap": overlap,
            "imgsz": imgsz,
            "confidence": confidence,
            "detection_count": len(predictions),
            "class_counts": dict(sorted(class_counts.items())),
            "annotated_path": str(annotated_path.resolve()),
            "predictions_path": str(predictions_path.resolve()),
        },
        "predictions": predictions,
    }
    if calibration_metadata:
        result["measurement"] = calibration_metadata
    result["recognition_data"] = save_recognition_data(
        output,
        predictions,
        source_type="stitched_image",
        sources=paths,
        model_path=getattr(model, "model_path", None),
        confidence_threshold=confidence,
        iou_threshold=iou,
        canvas_width=int(stitch_result.panorama.shape[1]),
        canvas_height=int(stitch_result.panorama.shape[0]),
        tiled=True,
        calibration_metadata=calibration_metadata,
        metadata={
            "panorama_path": str(panorama_path.resolve()),
            "annotated_path": str(annotated_path.resolve()),
            "predictions_path": str(predictions_path.resolve()),
            "source_image_count": len(paths),
        },
    )
    _write_json(result_path, result)
    return result


def run(
    model_path: Path,
    source_paths: Sequence[str | Path],
    output: Path,
    tile: int = 1024,
    overlap: int = 128,
    imgsz: int = 1024,
    confidence: float = 0.10,
    iou: float = 0.5,
    batch_size: int = 4,
    workers: int = 1,
    scale: float | None = None,
    device: str | None = None,
    half: bool = False,
    calibration_metadata: dict[str, Any] | None = None,
    max_dimension: int = 1600,
    ratio_test: float = 0.75,
    ransac_px: float = 3.0,
    min_inliers: int = 12,
    feather_px: int = 32,
    max_canvas_megapixels: float = 120.0,
) -> dict[str, Any]:
    validated_paths = resolve_image_paths(source_paths)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise StitchError("ultralytics is required for stitch-predict.") from exc

    model = YOLO(str(model_path))
    try:
        model.model_path = str(model_path)
    except (AttributeError, TypeError):
        pass
    return process_images(
        model,
        validated_paths,
        output,
        tile=tile,
        overlap=overlap,
        imgsz=imgsz,
        confidence=confidence,
        iou=iou,
        batch_size=batch_size,
        workers=workers,
        scale=scale,
        device=device,
        half=half,
        calibration_metadata=calibration_metadata,
        max_dimension=max_dimension,
        ratio_test=ratio_test,
        ransac_px=ransac_px,
        min_inliers=min_inliers,
        feather_px=feather_px,
        max_canvas_megapixels=max_canvas_megapixels,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stitch overlapping photos and detect defects on the panorama."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", nargs="+", required=True)
    parser.add_argument("--output", default="outputs/stitch_predict")
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--max-dimension", type=int, default=1600)
    parser.add_argument("--ratio-test", type=float, default=0.75)
    parser.add_argument("--ransac-px", type=float, default=3.0)
    parser.add_argument("--min-inliers", type=int, default=12)
    parser.add_argument("--feather-px", type=int, default=32)
    parser.add_argument("--max-canvas-megapixels", type=float, default=120.0)
    args = parser.parse_args(argv)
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
        scale=args.scale,
        device=args.device,
        half=args.half,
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


if __name__ == "__main__":
    raise SystemExit(main())
