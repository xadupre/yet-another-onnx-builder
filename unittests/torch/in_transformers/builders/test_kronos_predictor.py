import unittest

import numpy as np

from yobx.ext_test_case import ExtTestCase
from yobx.torch.in_transformers.builders.kronos_predictor import (
    KronosOnnxPredictor,
    calc_time_stamps,
    sample_from_logits,
    top_k_top_p_filtering,
)


class TestKronosPredictor(ExtTestCase):
    def test_calc_time_stamps(self):
        got = calc_time_stamps(
            np.array(["2024-03-05T13:45:10", "2023-12-31T00:00:00"], "datetime64[s]")
        )
        # 2024-03-05 is a Tuesday, 2023-12-31 a Sunday.
        self.assertEqual(got.tolist(), [[45, 13, 1, 5, 3], [0, 0, 6, 31, 12]])

    def test_top_k(self):
        logits = np.array([[1.0, 3.0, 2.0, 0.0]], dtype=np.float32)
        got = top_k_top_p_filtering(logits, top_k=2)
        self.assertEqual(np.isinf(got).tolist(), [[True, False, False, True]])
        self.assertEqual(logits.tolist(), [[1.0, 3.0, 2.0, 0.0]])

    def test_top_p(self):
        logits = np.log(np.array([[0.5, 0.3, 0.15, 0.05]], dtype=np.float32))
        got = top_k_top_p_filtering(logits, top_p=0.7)
        self.assertEqual(np.isinf(got).tolist(), [[False, False, True, True]])

    def test_sample_greedy(self):
        rng = np.random.default_rng(0)
        logits = np.array([[1.0, 3.0, 2.0, 0.0], [5.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        got = sample_from_logits(logits, rng, top_k=1)
        self.assertEqual(got.tolist(), [[1], [0]])

    def test_predict_with_fake_graphs(self):
        # Every graph is a numpy function, the loop must feed a sliding window.
        seen = []

        def encode(feeds):
            x = feeds["x"]
            ids = np.zeros(x.shape[:2], dtype=np.int64)
            return {"s1_ids": ids, "s2_ids": ids}

        def decode_s1(feeds):
            seen.append(feeds["s1_ids"].shape[1])
            b, s = feeds["s1_ids"].shape
            logits = np.zeros((b, s, 4), dtype=np.float32)
            logits[..., 2] = 1
            return {"s1_logits": logits, "context": np.zeros((b, s, 3), dtype=np.float32)}

        def decode_s2(feeds):
            b, s = feeds["context"].shape[:2]
            logits = np.zeros((b, s, 4), dtype=np.float32)
            logits[..., 3] = 1
            return {"s2_logits": logits}

        def decode(feeds):
            ids = feeds["s1_ids"] * 10 + feeds["s2_ids"]
            return {"reconstruction": np.repeat(ids[..., None], 2, axis=-1).astype(np.float32)}

        predictor = KronosOnnxPredictor(encode, decode, decode_s1, decode_s2, max_context=4)
        x = np.arange(12, dtype=np.float32).reshape(6, 2)
        xt = np.arange(6).astype("datetime64[h]")
        yt = np.arange(6, 9).astype("datetime64[h]")
        got = predictor.predict(x, xt, yt, 3, top_k=1, seed=0)
        self.assertEqual(seen, [4, 4, 4])
        self.assertEqual(got.shape, (3, 2))
        std = x.std(axis=0) + 1e-5
        self.assertEqualArray(
            (np.full((3, 2), 23, dtype=np.float32)) * std + x.mean(axis=0), got, atol=1e-4
        )
        with self.assertRaises(ValueError):
            predictor.predict(x, xt, yt, 2)
        with self.assertRaises(ValueError):
            predictor.predict(x, xt[:3], yt, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
