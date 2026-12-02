from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a17.eval.predict_video import process_video  # noqa: E402


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _Boxes:
    def __init__(self):
        self.xyxy = _Array([[20, 20, 40, 40]])
        self.cls = _Array([0])
        self.conf = _Array([0.9])


class _Masks:
    def __init__(self):
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[20:40, 20:40] = 1.0
        self.data = _Array([mask])


class _Result:
    boxes = _Boxes()
    masks = _Masks()
    orig_shape = (64, 64)


class _DummyModel:
    names = {0: "crack"}

    def predict(self, **kwargs):
        return [_Result()]


class VideoInferenceTests(unittest.TestCase):
    def test_video_is_annotated_and_tracks_are_stable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "sample.avi"
            writer = cv2.VideoWriter(
                str(source),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10.0,
                (64, 64),
            )
            for value in (40, 80, 120):
                writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
            writer.release()

            output = root / "result"
            report = process_video(
                _DummyModel(),
                source,
                output,
                output_video=Path("annotated.avi"),
                imgsz=64,
                tile=64,
                overlap=8,
                batch_size=1,
                device=None,
            )

            self.assertTrue((output / "annotated.avi").is_file())
            self.assertTrue((output / "detections.jsonl").is_file())
            self.assertTrue((output / "video_report.json").is_file())
            self.assertTrue((output / "recognition_data.json").is_file())
            self.assertTrue((output / "recognition_data.csv").is_file())
            self.assertEqual(report["processed_frames"], 3)
            self.assertEqual(report["frames_with_detections"], 3)
            self.assertEqual(report["unique_tracks"], 1)
            self.assertEqual(report["tracks"][0]["observed_frames"], 3)
            self.assertEqual(
                (output / "detections.jsonl").read_text(encoding="utf-8").count("\n"),
                3,
            )

    def test_track_survives_frame_sampling_interval(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "sampled.avi"
            writer = cv2.VideoWriter(
                str(source),
                cv2.VideoWriter_fourcc(*"MJPG"),
                12.0,
                (64, 64),
            )
            for value in range(60, 160, 20):
                writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
            writer.release()

            report = process_video(
                _DummyModel(),
                source,
                root / "result",
                output_video=Path("sampled.avi"),
                frame_stride=3,
                imgsz=64,
                tile=64,
                overlap=8,
                batch_size=1,
                device=None,
            )

            self.assertEqual(report["processed_frames"], 2)
            self.assertEqual(report["unique_tracks"], 1)
            self.assertEqual(report["tracks"][0]["observed_frames"], 2)


if __name__ == "__main__":
    unittest.main()
