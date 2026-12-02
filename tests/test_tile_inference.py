from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a17.eval.tile_inference import (  # noqa: E402
    predict_tiled,
    refine_rebar_edge_cracks,
    stitch_mask_records,
    tile_crops,
)


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _Boxes:
    def __init__(self):
        self.xyxy = _Array([[30, 30, 50, 50]])
        self.cls = _Array([0])
        self.conf = _Array([0.9])


class _Masks:
    def __init__(self):
        mask = np.zeros((80, 80), dtype=np.float32)
        mask[30:50, 30:50] = 1.0
        self.data = _Array([mask])


class _Result:
    boxes = _Boxes()
    masks = _Masks()


class _DummyModel:
    names = {0: "crack"}

    def predict(self, **kwargs):
        return [_Result()]


def record(mask: np.ndarray, confidence: float = 0.8) -> dict:
    ys, xs = np.nonzero(mask)
    bbox = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    return {
        "class_key": "crack",
        "confidence": confidence,
        "bbox_xyxy": bbox,
        "mask": mask.astype(np.uint8),
    }


class TileInferenceTests(unittest.TestCase):
    def test_axis_starts_are_unique_at_right_edge(self) -> None:
        image = np.zeros((2048, 2048, 3), dtype=np.uint8)
        crops = list(tile_crops(image, tile=1024, overlap=128))
        self.assertEqual(len(crops), 9)
        starts = [(x, y) for x, y, _ in crops]
        self.assertEqual(starts[0], (0, 0))
        self.assertEqual(starts[-1], (1024, 1024))
        self.assertEqual(len(starts), len(set(starts)))

    def test_overlapping_fragments_are_stitched(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[10:14, 8:24] = 1
        second[10:14, 20:36] = 1
        merged = stitch_mask_records([record(first, 0.9), record(second, 0.7)])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["source_count"], 2)
        self.assertEqual(merged[0]["mask_area_px"], 28 * 4)
        self.assertAlmostEqual(merged[0]["confidence"], 0.9)

    def test_separated_fragments_remain_separate(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[4:8, 4:12] = 1
        second[30:34, 28:36] = 1
        merged = stitch_mask_records([record(first), record(second)])
        self.assertEqual(len(merged), 2)

    def test_nearby_collinear_crack_fragments_are_bridged(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[18:21, 4:18] = 1
        second[18:21, 22:36] = 1
        merged = stitch_mask_records(
            [record(first, 0.7), record(second, 0.4)],
            bridge_px=8,
            bridge_min_confidence=0.2,
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["source_count"], 2)
        self.assertEqual(merged[0]["bridge_count"], 1)
        self.assertGreater(merged[0]["mask"][19, 19], 0)

    def test_nearby_low_confidence_fragment_is_not_bridged(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[18:21, 4:18] = 1
        second[18:21, 22:36] = 1
        merged = stitch_mask_records(
            [record(first, 0.7), record(second, 0.1)],
            bridge_px=8,
            bridge_min_confidence=0.2,
        )
        self.assertEqual(len(merged), 2)

    def test_nearby_perpendicular_cracks_are_not_bridged(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[18:21, 4:18] = 1
        second[22:36, 19:22] = 1
        merged = stitch_mask_records(
            [record(first, 0.7), record(second, 0.6)],
            bridge_px=8,
            bridge_min_confidence=0.2,
        )
        self.assertEqual(len(merged), 2)

    def test_touching_crack_fragments_with_small_overlap_are_merged(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[18:21, 4:20] = 1
        second[18:21, 20:36] = 1
        merged = stitch_mask_records(
            [record(first, 0.7), record(second, 0.4)],
            bridge_px=8,
            bridge_min_confidence=0.2,
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["source_count"], 2)

    def test_aligned_components_inside_one_prediction_are_bridged(self) -> None:
        mask = np.zeros((40, 60), dtype=np.uint8)
        mask[18:23, 4:24] = 1
        mask[18:23, 26:46] = 1
        merged = stitch_mask_records(
            [record(mask, 0.7)],
            bridge_px=8,
            bridge_min_confidence=0.2,
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["bridge_count"], 1)
        self.assertGreater(int(merged[0]["mask"][18:23, 24:26].sum()), 0)

    def test_low_overlap_perpendicular_cracks_are_not_merged(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[18:21, 4:22] = 1
        second[18:36, 19:22] = 1
        merged = stitch_mask_records(
            [record(first, 0.7), record(second, 0.6)],
            bridge_px=8,
            bridge_min_confidence=0.2,
        )
        self.assertEqual(len(merged), 2)

    def test_spalling_fragments_are_not_merged_by_proximity(self) -> None:
        first = np.zeros((40, 40), dtype=np.uint8)
        second = np.zeros((40, 40), dtype=np.uint8)
        first[18:21, 4:18] = 1
        second[18:21, 22:36] = 1
        first_record = record(first, 0.7)
        second_record = record(second, 0.6)
        first_record["class_key"] = "spalling"
        second_record["class_key"] = "spalling"
        merged = stitch_mask_records(
            [first_record, second_record],
            bridge_px=8,
            bridge_min_confidence=0.2,
        )
        self.assertEqual(len(merged), 2)

    def test_localized_tile_masks_are_stitched_without_full_canvas(self) -> None:
        first = np.zeros((20, 40), dtype=np.uint8)
        second = np.zeros((20, 40), dtype=np.uint8)
        first[10:14, 8:24] = 1
        second[10:14, 8:24] = 1
        first_record = record(first, 0.9)
        second_record = record(second, 0.7)
        first_record["mask_origin"] = [100, 100]
        second_record["mask_origin"] = [112, 100]
        first_record["bbox_xyxy"] = [
            value + 100 for value in first_record["bbox_xyxy"]
        ]
        second_record["bbox_xyxy"] = [
            value + (112 if index % 2 == 0 else 100)
            for index, value in enumerate(second_record["bbox_xyxy"])
        ]

        merged = stitch_mask_records([first_record, second_record])

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["source_count"], 2)
        self.assertEqual(merged[0]["mask_origin"], [100, 100])
        self.assertEqual(merged[0]["bbox_xyxy"], [108.0, 110.0, 136.0, 114.0])
        self.assertLess(merged[0]["mask"].size, first.size + second.size)

    def test_spalling_rebar_edge_crack_becomes_consolidated_rebar(self) -> None:
        image = np.full((100, 200, 3), 120, dtype=np.uint8)
        image[40:60, 25:175] = (30, 80, 150)

        spalling_mask = np.zeros((100, 200), dtype=np.uint8)
        spalling_mask[10:90, 10:190] = 1
        crack_mask = np.zeros((100, 200), dtype=np.uint8)
        crack_mask[42:48, 20:180] = 1
        rebar_mask = np.zeros((100, 200), dtype=np.uint8)
        rebar_mask[70:88, 95:105] = 1

        spalling = record(spalling_mask, 0.8)
        spalling["class_key"] = "spalling"
        crack = record(crack_mask, 0.4)
        rebar = record(rebar_mask, 0.3)
        rebar["class_key"] = "exposed_rebar"

        refined = refine_rebar_edge_cracks([spalling, crack, rebar], image)

        self.assertEqual(len(refined), 2)
        self.assertEqual(
            sorted(item["class_key"] for item in refined),
            ["exposed_rebar", "spalling"],
        )
        exposed = next(item for item in refined if item["class_key"] == "exposed_rebar")
        self.assertEqual(exposed["postprocess_rule"], "spalling_rebar_edge")
        self.assertEqual(exposed["reclassified_crack_count"], 1)
        self.assertGreater(exposed["mask_area_px"], int(crack_mask.sum()))
        self.assertGreater(int(exposed["mask"][73, 100]), 0)

    def test_crack_without_rebar_context_is_preserved(self) -> None:
        image = np.full((100, 200, 3), 120, dtype=np.uint8)
        image[40:60, 25:175] = (30, 80, 150)
        spalling_mask = np.zeros((100, 200), dtype=np.uint8)
        spalling_mask[10:90, 10:190] = 1
        crack_mask = np.zeros((100, 200), dtype=np.uint8)
        crack_mask[42:48, 20:180] = 1
        spalling = record(spalling_mask, 0.8)
        spalling["class_key"] = "spalling"

        refined = refine_rebar_edge_cracks([spalling, record(crack_mask, 0.4)], image)

        self.assertEqual(len(refined), 2)
        self.assertEqual(sum(item["class_key"] == "crack" for item in refined), 1)

    def test_grey_crack_inside_rebar_context_is_preserved(self) -> None:
        image = np.full((100, 200, 3), 120, dtype=np.uint8)
        spalling_mask = np.zeros((100, 200), dtype=np.uint8)
        spalling_mask[10:90, 10:190] = 1
        crack_mask = np.zeros((100, 200), dtype=np.uint8)
        crack_mask[42:48, 20:180] = 1
        rebar_mask = np.zeros((100, 200), dtype=np.uint8)
        rebar_mask[70:88, 95:105] = 1
        spalling = record(spalling_mask, 0.8)
        spalling["class_key"] = "spalling"
        rebar = record(rebar_mask, 0.3)
        rebar["class_key"] = "exposed_rebar"

        refined = refine_rebar_edge_cracks(
            [spalling, record(crack_mask, 0.4), rebar],
            image,
        )

        self.assertEqual(len(refined), 3)
        self.assertEqual(sum(item["class_key"] == "crack" for item in refined), 1)

    def test_tiled_predictions_are_mapped_and_merged(self) -> None:
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        records = predict_tiled(
            _DummyModel(),
            image,
            tile=80,
            overlap=16,
            conf=0.1,
            scale=1.0,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["source_count"], 4)
        self.assertEqual(records[0]["bbox_xyxy"], [30.0, 30.0, 66.0, 66.0])
        self.assertGreater(records[0]["length_mm"], 0)


if __name__ == "__main__":
    unittest.main()
