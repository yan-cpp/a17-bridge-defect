from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a17.calibrate import (  # noqa: E402
    CalibrationError,
    load_calibration,
    mm_per_pixel_from_distance,
    resolve_measurement_scale,
)


class CalibrationTests(unittest.TestCase):
    def test_reference_distance(self) -> None:
        self.assertAlmostEqual(mm_per_pixel_from_distance(1000, 420), 0.42)

    def test_project_calibration_is_marked_provisional(self) -> None:
        scale_path = ROOT / "configs" / "calibration_v2.json"
        scale, metadata = resolve_measurement_scale(None, scale_path)
        self.assertAlmostEqual(scale, 0.42)
        self.assertEqual(metadata["measurement_status"], "provisional")
        self.assertTrue(metadata["calibration_provisional"])

    def test_scale_override_keeps_provenance(self) -> None:
        scale_path = ROOT / "configs" / "calibration_v2.json"
        scale, metadata = resolve_measurement_scale(0.5, scale_path)
        self.assertAlmostEqual(scale, 0.5)
        self.assertEqual(metadata["measurement_status"], "manual_override")
        self.assertEqual(metadata["scale_mm_per_pixel"], 0.5)

    def test_invalid_distance(self) -> None:
        with self.assertRaises(ValueError):
            resolve_measurement_scale(0, None)

    def test_inconsistent_calibration_file_is_rejected(self) -> None:
        payload = json.loads(
            (ROOT / "configs" / "calibration_v2.json").read_text(encoding="utf-8")
        )
        payload["mm_per_pixel"] = 0.5
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(CalibrationError):
                load_calibration(path)


if __name__ == "__main__":
    unittest.main()
