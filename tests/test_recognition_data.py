from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a17.recognition_data import (  # noqa: E402
    RECOGNITION_CSV_NAME,
    RECOGNITION_JSON_NAME,
    RecognitionDataError,
    load_recognition_data,
    save_recognition_data,
)


class RecognitionDataTests(unittest.TestCase):
    def test_saved_result_has_stable_structured_schema(self) -> None:
        records = [
            {
                "instance_id": 1,
                "class_key": "ExposedRebars",
                "confidence": 0.91,
                "bbox_xyxy": [12.0, 20.0, 80.0, 90.0],
                "mask_path": "masks/sample_001.png",
                "mask_storage": "local_roi",
                "mask_origin": [10, 18],
                "mask_size": [70, 74],
                "mask_area_px": 840,
                "length_mm": 104.2,
                "width_mm_p95": 4.8,
                "area_mm2": 521.6,
                "length_px": 248.1,
                "scale_mm_per_pixel": 0.42,
                "measurement_status": "provisional",
                "source_count": 3,
            },
            {
                "instance_id": 2,
                "class_key": "crack",
                "confidence": 0.11,
                "bbox_xyxy": [100.0, 200.0, 160.0, 240.0],
            },
        ]

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            paths = save_recognition_data(
                output,
                records,
                source_type="image",
                sources=[output / "source.jpg"],
                model_path=output / "model.pt",
                confidence_threshold=0.1,
                iou_threshold=0.5,
                canvas_width=1280,
                canvas_height=960,
                tiled=True,
                calibration_metadata={
                    "scale_mm_per_pixel": 0.42,
                    "measurement_status": "provisional",
                    "calibration_id": "test",
                },
            )

            payload = load_recognition_data(paths["json"])
            self.assertEqual(payload["schema_version"], "1.0.0")
            self.assertEqual(payload["canvas"]["width"], 1280)
            self.assertEqual(payload["summary"]["defect_count"], 2)
            self.assertEqual(
                payload["summary"]["class_counts"],
                {"crack": 1, "exposed_rebar": 1},
            )
            self.assertEqual(payload["summary"]["quantified_count"], 1)
            first = payload["defects"][0]
            self.assertEqual(first["class"]["key"], "exposed_rebar")
            self.assertEqual(first["class"]["name_zh"], "钢筋裸露")
            self.assertTrue(first["measurement"]["valid"])
            self.assertEqual(first["attributes"]["source_count"], 3)
            self.assertTrue(first["requires_manual_review"])
            self.assertIn("unverified_measurement_scale", first["review_reasons"])
            self.assertTrue(payload["defects"][1]["requires_manual_review"])

            with (output / RECOGNITION_CSV_NAME).open(
                encoding="utf-8-sig",
                newline="",
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["class_key"], "exposed_rebar")
            self.assertEqual(rows[0]["measurement_status"], "provisional")
            self.assertEqual(rows[1]["review_reasons"], "low_confidence")
            self.assertTrue(paths["json"].endswith(RECOGNITION_JSON_NAME))

    def test_loader_rejects_unknown_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "recognition_data.json"
            path.write_text(
                json.dumps({"schema_version": "9.9", "defects": []}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RecognitionDataError, "Unsupported"):
                load_recognition_data(path)


if __name__ == "__main__":
    unittest.main()
