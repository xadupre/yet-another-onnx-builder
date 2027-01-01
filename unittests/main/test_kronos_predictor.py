import importlib.util
import subprocess
import sys
import textwrap
import unittest

import numpy as np

from yobx.ext_test_case import ExtTestCase, has_onnxruntime
from yobx.kronos_predictor import (
    KronosOnnxPredictor,
    calc_time_stamps,
    make_runner,
    sample_from_logits,
    top_k_top_p_filtering,
)


class TestKronosPredictor(ExtTestCase):
    def test_import_without_backends(self):
        code = textwrap.dedent("""
            import importlib.abc
            import sys

            class RejectBackends(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split(".", 1)[0] in {"torch", "onnx_light", "onnxruntime"}:
                        raise AssertionError(f"Unexpected backend import: {fullname}")
                    return None

            sys.meta_path.insert(0, RejectBackends())
            from yobx.kronos_predictor import KronosOnnxPredictor
            """)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_make_runner_onnxruntime(self):
        if importlib.util.find_spec("onnx_light") is None or not has_onnxruntime():
            self.skipTest("Requires onnx-light to build the model and ONNX Runtime to run it.")
        from onnx_light.onnx import TensorProto, helper
        from onnxruntime import InferenceSession, SessionOptions

        model = helper.make_model(
            helper.make_graph(
                [helper.make_node("Identity", ["x"], ["y"])],
                "identity",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=8,
        )
        options = SessionOptions()
        options.intra_op_num_threads = 1
        session = InferenceSession(
            model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"]
        )
        x = np.array([3, -2], dtype=np.float32)
        outputs = make_runner(session)({"x": x})
        self.assertEqual(list(outputs), ["y"])
        self.assertEqualArray(x, outputs["y"])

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

    def test_sample_near_one_excludes_filtered_token(self):
        class NearOneGenerator:
            def random(self, size):
                return np.full(size, 0.99999995)

        logits = np.array([[0] * 12 + [-1]], dtype=np.float32)
        got = sample_from_logits(logits, NearOneGenerator(), top_k=12)
        self.assertEqual(got.tolist(), [[11]])

    def test_invalid_horizon(self):
        def unexpected_run(feeds):
            self.fail("Invalid horizons must be rejected before running a graph.")

        predictor = KronosOnnxPredictor(
            unexpected_run, unexpected_run, unexpected_run, unexpected_run, max_context=2
        )
        x = np.zeros((1, 2, 1), dtype=np.float32)
        stamps = np.zeros((1, 2, 5), dtype=np.int64)
        for pred_len in (0, 3):
            with self.subTest(pred_len=pred_len):
                future = np.zeros((1, pred_len, 5), dtype=np.int64)
                with self.assertRaisesRegex(ValueError, "pred_len.*max_context"):
                    predictor.generate(x, stamps, future, pred_len)

    def test_predict_rejects_nan(self):
        def unexpected_run(feeds):
            self.fail("NaN input must be rejected before running a graph.")

        predictor = KronosOnnxPredictor(
            unexpected_run, unexpected_run, unexpected_run, unexpected_run, max_context=2
        )
        x = np.array([[1, 2], [3, np.nan]], dtype=np.float32)
        xt = np.arange(2).astype("datetime64[h]")
        yt = np.array([2]).astype("datetime64[h]")
        with self.assertRaisesRegex(ValueError, "NaN"):
            predictor.predict(x, xt, yt, 1)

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

        predictor = KronosOnnxPredictor(encode, decode, decode_s1, decode_s2, max_context=3)
        x = np.arange(12, dtype=np.float32).reshape(6, 2)
        xt = np.arange(6).astype("datetime64[h]")
        yt = np.arange(6, 9).astype("datetime64[h]")
        got = predictor.predict(x, xt, yt, 3, top_k=1, seed=0)
        self.assertEqual(seen, [3, 3, 3])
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
