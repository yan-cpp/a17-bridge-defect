import unittest

import numpy as np

from a17.eval.parallel_tile import predict_tiled_parallel


class _EmptyResult:
    boxes = None


class _CountingModel:
    names = {0: "crack"}

    def __init__(self) -> None:
        self.batch_sizes = []

    def predict(self, **kwargs):
        self.batch_sizes.append(len(kwargs["source"]))
        if kwargs["batch"] != 4:
            raise AssertionError("static engine batch must be padded to 4")
        return [_EmptyResult() for _ in kwargs["source"]]


class ParallelTileTests(unittest.TestCase):
    def test_partial_last_batch_is_padded_to_fixed_engine_size(self) -> None:
        image = np.zeros((60, 100, 3), dtype=np.uint8)
        model = _CountingModel()

        records = predict_tiled_parallel(
            model,
            image,
            tile=80,
            overlap=16,
            batch_size=4,
        )

        self.assertEqual(records, [])
        self.assertEqual(model.batch_sizes, [4])


if __name__ == "__main__":
    unittest.main()
