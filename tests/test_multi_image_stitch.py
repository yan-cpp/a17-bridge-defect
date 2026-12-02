from __future__ import annotations

import json
import os
import shutil
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from a17.eval.multi_image_stitch import (  # noqa: E402
    process_images,
    resolve_image_paths,
    stitch_images,
    write_image,
)


def make_scene(height: int = 260, width: int = 760) -> np.ndarray:
    rng = np.random.default_rng(42)
    image = np.full((height, width, 3), 210, dtype=np.uint8)
    noise = rng.integers(-18, 19, image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    for _ in range(24):
        center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        radius = int(rng.integers(8, 35))
        color = tuple(int(value) for value in rng.integers(20, 235, 3))
        cv2.circle(image, center, radius, color, -1)
    for index in range(8):
        origin = (35 * index, 40 + (index % 4) * 45)
        color = tuple(int(value) for value in rng.integers(0, 220, 3))
        cv2.putText(
            image,
            str(index + 1),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            color,
            3,
        )
    return image


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _Boxes:
    def __init__(self, height: int, width: int):
        self.xyxy = _Array([[30, 30, 80, 50]])
        self.cls = _Array([0])
        self.conf = _Array([0.9])


class _Masks:
    def __init__(self, height: int, width: int):
        mask = np.zeros((height, width), dtype=np.float32)
        mask[30:50, 30:80] = 1.0
        self.data = _Array([mask])


class _Result:
    def __init__(self, height: int, width: int):
        self.boxes = _Boxes(height, width)
        self.masks = _Masks(height, width)
        self.orig_shape = (height, width)


class _DummyModel:
    names = {0: "crack"}

    def predict(self, **kwargs):
        return [_Result(source.shape[0], source.shape[1]) for source in kwargs["source"]]


class MultiImageStitchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = ROOT / (".test-multi-stitch-" + os.urandom(4).hex())
        self.temp.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_overlapping_images_are_registered_into_panorama(self) -> None:
        scene = make_scene()
        first = scene[:, :450]
        second = scene[:, 340:]

        result = stitch_images([first, second])

        self.assertLessEqual(abs(result.panorama.shape[1] - scene.shape[1]), 3)
        self.assertLessEqual(abs(result.panorama.shape[0] - scene.shape[0]), 3)
        self.assertEqual(result.registrations[1]["matched_image_index"], 0)
        self.assertGreaterEqual(result.registrations[1]["inliers"], 12)
        self.assertGreater(int(result.panorama.sum()), 0)

    def test_folder_expansion_uses_natural_order_and_deduplicates(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        for name in ("image10.jpg", "image2.jpg", "image1.jpg"):
            write_image(self.temp / name, image)

        paths = resolve_image_paths([self.temp, self.temp / "image2.jpg"])

        self.assertEqual(
            [path.name for path in paths],
            ["image1.jpg", "image2.jpg", "image10.jpg"],
        )

    def test_stitch_predict_writes_annotated_image_and_detection_json(self) -> None:
        scene = make_scene(height=220, width=620)
        first_path = self.temp / "part_1.png"
        second_path = self.temp / "part_2.png"
        write_image(first_path, scene[:, :380])
        write_image(second_path, scene[:, 280:])
        output = self.temp / "result"

        result = process_images(
            _DummyModel(),
            [first_path, second_path],
            output,
            tile=256,
            overlap=32,
            imgsz=256,
            confidence=0.1,
            batch_size=2,
        )

        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["inference"]["detection_count"], 0)
        self.assertTrue((output / "panorama.jpg").is_file())
        self.assertTrue((output / "annotated.jpg").is_file())
        self.assertTrue((output / "predictions.json").is_file())
        self.assertTrue((output / "result.json").is_file())
        self.assertTrue((output / "recognition_data.json").is_file())
        self.assertTrue((output / "recognition_data.csv").is_file())
        payload = json.loads((output / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertGreater(payload["inference"]["detection_count"], 0)
        self.assertEqual(
            payload["recognition_data"]["json"],
            str((output / "recognition_data.json").resolve()),
        )


if __name__ == "__main__":
    unittest.main()
