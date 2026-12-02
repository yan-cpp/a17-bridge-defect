"""A17 病害物理量化：从实例 Mask 计算裂缝长度、最大宽度与面积。

约定：输入为二值 Mask（0/255 或 0/1）。毫米每像素必须由标定提供。
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage import measure, morphology

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


@dataclass
class QuantResult:
    length_mm: float
    width_mm_max: float
    width_mm_p95: float
    area_mm2: float
    scale_mm_per_pixel: float
    skeleton_px: int
    connected_components: int
    length_px: float
    total_centerline_px: float = 0.0
    branch_length_px: float = 0.0
    skeleton_length_method: str = "longest-8-connected-geodesic"


def load_binary_mask(path: Path) -> np.ndarray:
    if Image is None:
        raise RuntimeError("Pillow is required to read masks.")
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"))
    return (array > 127).astype(np.uint8)


def _skeleton_geometry_px(mask: np.ndarray) -> tuple[float, float, int, int, int]:
    """Return main-path length, total centreline length and audit counts.

    The main length is the longest geodesic path in each connected crack
    component. ``total_centerline_px`` includes side branches for auditing, but
    is not used as the physical crack length because segmentation artifacts at
    junctions can otherwise substantially overestimate it.
    """
    labels, num = measure.label(mask, connectivity=2, return_num=True)
    main_path_total = 0.0
    centreline_total = 0.0
    skeleton_px = 0
    kept_components = 0
    directions = ((0, 1), (1, -1), (1, 0), (1, 1))
    for index in range(1, num + 1):
        component = (labels == index)
        if component.sum() < 4:
            continue
        skeleton = morphology.skeletonize(component)
        coordinates = np.argwhere(skeleton)
        if coordinates.size == 0:
            continue
        kept_components += 1
        skeleton_px += len(coordinates)
        pixel_index = {
            (int(y), int(x)): position
            for position, (y, x) in enumerate(coordinates)
        }
        pixels = set(pixel_index)
        rows: list[int] = []
        columns: list[int] = []
        weights: list[float] = []
        component_centreline = 0.0
        for y, x in pixels:
            for dy, dx in directions:
                neighbour = (y + dy, x + dx)
                if neighbour not in pixels:
                    continue
                # When an orthogonal connector already exists, a diagonal edge
                # cuts the corner and under-measures the centreline. Keep
                # diagonal edges for genuinely diagonal lines instead.
                if (
                    dy
                    and dx
                    and (
                        (y, x + dx) in pixels
                        or (y + dy, x) in pixels
                    )
                ):
                    continue
                edge_length = sqrt(dy * dy + dx * dx)
                component_centreline += edge_length
                rows.append(pixel_index[(y, x)])
                columns.append(pixel_index[neighbour])
                weights.append(edge_length)

        centreline_total += component_centreline
        if not rows:
            continue
        graph = csr_matrix(
            (weights, (rows, columns)),
            shape=(len(coordinates), len(coordinates)),
        )
        degree = np.bincount(rows, minlength=len(coordinates))
        endpoints = np.flatnonzero(degree == 1)

        if len(endpoints) > 1:
            distances = dijkstra(
                graph,
                directed=False,
                indices=endpoints,
            )
            finite = distances[np.isfinite(distances)]
            diameter = float(finite.max()) if finite.size else 0.0
        else:
            # A closed loop has no leaf. Two farthest-point sweeps provide a
            # stable centreline diameter and avoid returning zero.
            first = dijkstra(graph, directed=False, indices=0)[0]
            source = int(np.argmax(first))
            second = dijkstra(graph, directed=False, indices=source)[0]
            diameter = float(np.max(second)) if np.isfinite(second).any() else 0.0
        main_path_total += diameter

    return main_path_total, centreline_total, skeleton_px, kept_components


def _robust_width_px(mask: np.ndarray) -> tuple[float, float]:
    """Return (p95 half-width*2 in px, max width in px)."""
    distance = ndimage.distance_transform_edt(mask)
    nonzero = distance[mask > 0]
    if nonzero.size == 0:
        return 0.0, 0.0
    max_width = float(nonzero.max() * 2)
    p95 = float(np.percentile(nonzero, 95) * 2)
    return p95, max_width


def quantify_mask(mask: np.ndarray, mm_per_pixel: float) -> QuantResult:
    if mm_per_pixel <= 0:
        raise ValueError("mm_per_pixel must be greater than zero.")
    binary = (mask > 127).astype(np.uint8) if mask.dtype == np.uint8 and mask.max() > 1 else (mask > 0).astype(np.uint8)
    if binary.sum() == 0:
        return QuantResult(
            length_mm=0.0,
            width_mm_max=0.0,
            width_mm_p95=0.0,
            area_mm2=0.0,
            scale_mm_per_pixel=mm_per_pixel,
            skeleton_px=0,
            connected_components=0,
            length_px=0.0,
            total_centerline_px=0.0,
            branch_length_px=0.0,
        )
    length_px, total_centerline_px, skeleton_px, components = _skeleton_geometry_px(binary)
    width_p95, width_max = _robust_width_px(binary)
    area_px = int(binary.sum())
    return QuantResult(
        length_mm=length_px * mm_per_pixel,
        width_mm_max=width_max * mm_per_pixel,
        width_mm_p95=width_p95 * mm_per_pixel,
        area_mm2=area_px * mm_per_pixel * mm_per_pixel,
        scale_mm_per_pixel=mm_per_pixel,
        skeleton_px=skeleton_px,
        connected_components=components,
        length_px=length_px,
        total_centerline_px=total_centerline_px,
        branch_length_px=max(0.0, total_centerline_px - length_px),
    )


def quantify_mask_file(path: Path, mm_per_pixel: float) -> QuantResult:
    return quantify_mask(load_binary_mask(path), mm_per_pixel)

def main(argv=None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Quantify crack length and width from a binary mask.")
    parser.add_argument("--mask", required=True, help="Path to a binary defect mask.")
    parser.add_argument("--scale", type=float, required=True, help="Millimeters per pixel.")
    args = parser.parse_args(argv)
    result = quantify_mask_file(Path(args.mask), args.scale)
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
