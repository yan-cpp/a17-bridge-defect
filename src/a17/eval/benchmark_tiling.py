"""Benchmark tile size and overlap settings on high-resolution images."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .benchmark_matrix import compare_records
from .parallel_tile import benchmark, predict_tiled_parallel


def _parse_configs(value: str) -> list[tuple[int, int]]:
    configs = []
    for item in value.split(","):
        tile_value, overlap_value = item.strip().split(":", maxsplit=1)
        tile = int(tile_value)
        overlap = int(overlap_value)
        if tile <= 0 or overlap < 0 or overlap >= tile:
            raise ValueError(f"Invalid tile/overlap: {item}")
        configs.append((tile, overlap))
    return configs


def _markdown(payload: dict) -> str:
    header = (
        "| Image | Tile | Overlap | Tiles | Mean ms | P50 ms | P95 ms | "
        "Detections | F1 | Mean IoU |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for row in payload["rows"]:
        parity = row["parity"]
        rows.append(
            f"| {Path(row['image']).name} | {row['tile']} | {row['overlap']} | "
            f"{row['tiles']} | {row['mean_ms']:.2f} | {row['p50_ms']:.2f} | "
            f"{row['p95_ms']:.2f} | {row['detections']} | "
            f"{parity['f1_at_iou']:.4f} | {parity['mean_matched_iou'] or '-'} |"
        )

    aggregate_header = (
        "| Tile | Overlap | Tiles | Scale | Mean of P50 ms | P50 of P50 ms | "
        "Matched / Ref | F1 | Mean IoU |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    aggregate_rows = []
    for item in payload["aggregate"]:
        aggregate_rows.append(
            f"| {item['tile']} | {item['overlap']} | {item['tiles_mean']:.1f} | "
            f"{item['local_scale']:.3f} | {item['mean_p50_ms']:.2f} | "
            f"{item['median_p50_ms']:.2f} | {item['matched']} / "
            f"{item['reference_detections']} | {item['f1_at_iou']:.4f} | "
            f"{item['mean_matched_iou'] or '-'} |"
        )

    recommendation = payload.get("recommendation")
    recommendation_text = (
        f"\nRecommended: `tile={recommendation['tile']}, overlap={recommendation['overlap']}` "
        f"with median image P50 {recommendation['median_p50_ms']:.2f} ms and F1 "
        f"{recommendation['f1_at_iou']:.4f}.\n"
        if recommendation
        else "\nNo configuration met the parity thresholds.\n"
    )
    return (
        "# A17 4K Tiling Optimization\n\n"
        f"- Images: `{payload['config']['image_count']}`\n"
        f"- Reference: `tile={payload['reference']['tile']}, "
        f"overlap={payload['reference']['overlap']}`\n"
        f"- Model: `{payload['config']['model']}`\n"
        f"{recommendation_text}\n"
        "## Aggregate\n\n"
        f"{aggregate_header}{chr(10).join(aggregate_rows)}\n\n"
        "## Per Image\n\n"
        f"{header}{chr(10).join(rows)}\n"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark tile size and overlap settings.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument(
        "--configs",
        default="1024:64,1024:128,1024:256,1152:128,1280:128,1536:128",
    )
    parser.add_argument("--reference", default="1024:128")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--min-parity-f1", type=float, default=0.95)
    parser.add_argument("--min-parity-iou", type=float, default=0.95)
    parser.add_argument("--output", default="outputs/benchmark_tiling")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    configs = _parse_configs(args.configs)
    reference = _parse_configs(args.reference)[0]
    if reference not in configs:
        configs.insert(0, reference)
    ordered_configs = [reference] + [config for config in configs if config != reference]
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    images = []
    for value in args.images:
        path = Path(value)
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"Cannot read image: {path}")
        images.append((path, image))

    model = YOLO(str(model_path))
    rows = []
    for image_path, image in images:
        image_rows = []
        records_by_config = {}
        for tile, overlap in ordered_configs:
            print(
                f"Benchmarking {image_path.name}: tile={tile}, overlap={overlap}",
                flush=True,
            )
            timings = benchmark(
                model,
                image,
                tile=tile,
                overlap=overlap,
                imgsz=args.imgsz,
                batch_size=args.batch_size,
                workers=1,
                repeat=args.repeat,
                device=args.device,
            )
            records = predict_tiled_parallel(
                model,
                image,
                tile=tile,
                overlap=overlap,
                imgsz=args.imgsz,
                batch_size=args.batch_size,
                workers=1,
                device=args.device,
            )
            records_by_config[(tile, overlap)] = records
            image_rows.append(
                {
                    "image": str(image_path),
                    "image_size": f"{image.shape[1]}x{image.shape[0]}",
                    "tile": tile,
                    "overlap": overlap,
                    "local_scale": round(args.imgsz / tile, 4),
                    **timings,
                    "detections": len(records),
                }
            )
        for row in image_rows:
            row["parity"] = compare_records(
                records_by_config[reference],
                records_by_config[(row["tile"], row["overlap"])],
            )
        rows.extend(image_rows)

    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["tile"], row["overlap"])].append(row)

    aggregate = []
    for (tile, overlap), group in grouped.items():
        matched = sum(row["parity"]["matched"] for row in group)
        candidate_count = sum(row["parity"]["candidate_detections"] for row in group)
        reference_count = sum(row["parity"]["reference_detections"] for row in group)
        precision = matched / candidate_count if candidate_count else float(not reference_count)
        recall = matched / reference_count if reference_count else float(not candidate_count)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ious = [
            row["parity"]["mean_matched_iou"]
            for row in group
            if row["parity"]["mean_matched_iou"] is not None
        ]
        aggregate.append(
            {
                "tile": tile,
                "overlap": overlap,
                "local_scale": round(args.imgsz / tile, 4),
                "tiles_mean": round(float(np.mean([row["tiles"] for row in group])), 2),
                "mean_p50_ms": round(float(np.mean([row["p50_ms"] for row in group])), 2),
                "median_p50_ms": round(float(np.median([row["p50_ms"] for row in group])), 2),
                "mean_p95_ms": round(float(np.mean([row["p95_ms"] for row in group])), 2),
                "matched": matched,
                "candidate_detections": candidate_count,
                "reference_detections": reference_count,
                "f1_at_iou": round(f1, 4),
                "mean_matched_iou": round(float(np.mean(ious)), 4) if ious else None,
            }
        )

    eligible = [
        item
        for item in aggregate
        if item["f1_at_iou"] >= args.min_parity_f1
        and item["mean_matched_iou"] is not None
        and item["mean_matched_iou"] >= args.min_parity_iou
    ]
    recommendation = min(eligible, key=lambda item: item["median_p50_ms"]) if eligible else None

    payload = {
        "config": {
            "model": str(model_path),
            "image_count": len(images),
            "imgsz": args.imgsz,
            "batch_size": args.batch_size,
            "repeat": args.repeat,
            "configs": [{"tile": tile, "overlap": overlap} for tile, overlap in ordered_configs],
        },
        "reference": {"tile": reference[0], "overlap": reference[1]},
        "rows": rows,
        "aggregate": aggregate,
        "recommendation": recommendation,
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "tiling_matrix.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "tiling_matrix.md").write_text(_markdown(payload), encoding="utf-8")
    with (output / "tiling_matrix.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = [
            "image",
            "tile",
            "overlap",
            "tiles",
            "local_scale",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "detections",
            "f1_at_iou",
            "mean_matched_iou",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{field: row.get(field) for field in fields},
                    "f1_at_iou": row["parity"]["f1_at_iou"],
                    "mean_matched_iou": row["parity"]["mean_matched_iou"],
                }
            )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
