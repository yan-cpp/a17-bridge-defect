from __future__ import annotations

import unittest

from a17.demo_server import (
    HTML,
    parse_multipart,
    prediction_label,
    result_html,
    stitch_result_html,
)


class DemoServerTests(unittest.TestCase):
    def test_provisional_length_is_clearly_labelled(self) -> None:
        record = {
            "class_key": "crack",
            "confidence": 0.82,
            "length_mm": 123.4,
            "width_mm_p95": 0.8,
            "measurement_status": "provisional",
        }
        label = prediction_label(record)
        self.assertIn("L≈123.4mm", label)
        self.assertIn("W95=0.80mm", label)

        page = result_html(
            "data:image/jpeg;base64,AA==",
            [record],
            tiled=False,
            confidence=0.1,
            calibration_metadata={
                "measurement_status": "provisional",
                "calibration_id": "demo",
                "scale_mm_per_pixel": 0.42,
            },
            output_dir="outputs/recognition/test",
        )
        self.assertIn("预估长度=123.4mm", page)
        self.assertIn("验收前必须换成现场参考物", page)
        self.assertIn("recognition_data.json", page)

    def test_multipart_parser_preserves_multiple_files_in_order(self) -> None:
        boundary = "demo-boundary"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="part_1.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
            "FIRST"
            f"\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="part_2.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
            "SECOND"
            f"\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="conf"\r\n\r\n'
            "0.10"
            f"\r\n--{boundary}--\r\n"
        ).encode()

        fields = parse_multipart(body, boundary)

        self.assertEqual(
            [item["filename"] for item in fields["files"]],
            ["part_1.jpg", "part_2.jpg"],
        )
        self.assertEqual(fields["files"][0]["data"], b"FIRST")
        self.assertEqual(fields["files"][1]["data"], b"SECOND")
        self.assertEqual(fields["conf"], b"0.10")

    def test_home_page_accepts_multiple_uploads(self) -> None:
        self.assertIn('name="file"', HTML)
        self.assertIn("multiple", HTML)
        self.assertIn("同一地点", HTML)

    def test_stitch_result_page_shows_registration_and_predictions(self) -> None:
        result = {
            "status": "ok",
            "inputs": [
                {"path": "part_1.jpg", "width": 1200, "height": 800},
                {"path": "part_2.jpg", "width": 1200, "height": 800},
            ],
            "stitch": {
                "registrations": [
                    {
                        "image_index": 0,
                        "matched_image_index": None,
                        "method": "reference",
                    },
                    {
                        "image_index": 1,
                        "matched_image_index": 0,
                        "method": "SIFT+RANSAC",
                        "matches": 120,
                        "inliers": 100,
                        "inlier_ratio": 0.8333,
                    },
                ],
                "panorama_width": 2000,
                "panorama_height": 800,
                "panorama_path": "outputs/recognition/pano.jpg",
            },
            "inference": {
                "confidence": 0.1,
                "detection_count": 1,
                "class_counts": {"crack": 1},
                "annotated_path": "outputs/recognition/annotated.jpg",
                "predictions_path": "outputs/recognition/predictions.json",
            },
            "predictions": [
                {
                    "instance_id": 1,
                    "class_key": "crack",
                    "confidence": 0.82,
                    "bbox_xyxy": [10, 20, 100, 200],
                    "source_count": 2,
                    "bridge_count": 1,
                }
            ],
            "recognition_data": {
                "json": "outputs/recognition/recognition_data.json",
                "csv": "outputs/recognition/recognition_data.csv",
            },
        }

        page = stitch_result_html(result)

        self.assertIn("多图拼接识别结果", page)
        self.assertIn("2000 × 800", page)
        self.assertIn("SIFT+RANSAC", page)
        self.assertIn("crack", page)
        self.assertIn("不输出毫米长度", page)
        self.assertIn("结构化 JSON", page)


if __name__ == "__main__":
    unittest.main()
