import threading
import unittest
from types import SimpleNamespace

import numpy as np
from onnx_light.onnx import TensorProto, helper

from yobx.ext_test_case import ExtTestCase, requires_torch
from yobx.helpers.to_onnx_helper import (
    CONVERSION_LISTENERS,
    describe_conversion,
    record_conversion,
)


@record_conversion("inner")
def _inner_to_onnx(model, args, target_opset=18):
    return model


@record_conversion("outer")
def _outer_to_onnx(model, args, target_opset=18):
    return _inner_to_onnx(model, args, target_opset=target_opset)


@record_conversion("positional")
def _positional_to_onnx(model, args, target_opset=18):
    return model


@record_conversion("variadic")
def _variadic_to_onnx(model, *inputs, target_opset=18):
    return model


@record_conversion("keyword")
def _keyword_input_to_onnx(model, args=(), kwargs=None, target_opset=18):
    return model


class TestRecordConversion(ExtTestCase):
    def _record(self, fct, *args, **kwargs):
        recorded = []
        CONVERSION_LISTENERS.append(recorded.append)
        try:
            fct(*args, **kwargs)
        finally:
            CONVERSION_LISTENERS.remove(recorded.append)
        return recorded

    def test_records_outermost_conversion(self):
        recorded = self._record(
            _outer_to_onnx, [1], (np.zeros((2, 3), dtype=np.int64), np.zeros(3, np.float32))
        )
        self.assertEqual(
            recorded,
            [dict(library="outer", model_id="list", dtype="fp32", provider="", options="")],
        )

    def test_records_keyword_arguments(self):
        recorded = self._record(
            _inner_to_onnx, model=_inner_to_onnx, args={"x": np.float64}, target_opset=21
        )
        self.assertEqual(
            recorded,
            [
                dict(
                    library="inner",
                    model_id="_inner_to_onnx",
                    dtype="fp64",
                    provider="",
                    options="target_opset=21",
                )
            ],
        )

    def test_records_positional_options(self):
        recorded = self._record(_positional_to_onnx, "model", (np.zeros(1),), 21)
        self.assertEqual("target_opset=21", recorded[0]["options"])

    def test_records_all_variadic_input_dtypes(self):
        class DeviceInput:
            dtype = "torch.float32"
            device = SimpleNamespace(type="cuda")

        recorded = self._record(
            _variadic_to_onnx, "model", np.zeros(1, dtype=np.int64), DeviceInput()
        )
        self.assertEqual("fp32", recorded[0]["dtype"])
        self.assertEqual("cuda", recorded[0]["provider"])

    def test_records_keyword_tensor_inputs(self):
        class DeviceInput:
            dtype = "torch.float16"
            device = SimpleNamespace(type="cuda")

        recorded = self._record(
            _keyword_input_to_onnx, object(), kwargs={"input_x": DeviceInput()}
        )
        self.assertEqual(("fp16", "cuda"), (recorded[0]["dtype"], recorded[0]["provider"]))

    def test_describes_supported_input_schemas(self):
        cases = (
            (("x", np.float32, ("N", 4)), "fp32"),
            ({"x": "float32"}, "fp32"),
            (helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 4]), "fp32"),
        )
        for descriptor, expected in cases:
            with self.subTest(descriptor=descriptor):
                self.assertEqual(
                    expected, describe_conversion("sklearn", object(), (descriptor,), {})["dtype"]
                )

    def test_describes_dataframe_dtypes(self):
        class Dtypes:
            dtype = np.dtype("object")

            def __iter__(self):
                return iter([np.dtype("float32"), np.dtype("int64")])

        class DataFrameInput:
            dtypes = Dtypes()

            def to_numpy(self):
                return np.empty((0, 2))

        description = describe_conversion("sklearn", object(), (DataFrameInput(),), {})
        self.assertEqual("fp32", description["dtype"])

    def test_provider_comes_from_input_defining_dtype(self):
        class CudaInt:
            dtype = "torch.int64"
            device = SimpleNamespace(type="cuda")

        class CpuHalf:
            dtype = "torch.float16"
            device = SimpleNamespace(type="cpu")

        recorded = self._record(_variadic_to_onnx, "model", CudaInt(), CpuHalf())
        self.assertEqual(("fp16", "cpu"), (recorded[0]["dtype"], recorded[0]["provider"]))

    def test_nested_conversion_in_another_thread_is_recorded(self):
        recorded = []

        @record_conversion("outer")
        def outer_to_onnx(model, args):
            thread = threading.Thread(target=_inner_to_onnx, args=(model, args))
            thread.start()
            thread.join()

        CONVERSION_LISTENERS.append(recorded.append)
        try:
            outer_to_onnx("model", ())
        finally:
            CONVERSION_LISTENERS.remove(recorded.append)
        self.assertEqual(["outer", "inner"], [r["library"] for r in recorded])

    @requires_torch()
    def test_export_options_values_distinguish_conversions(self):
        from yobx.torch import ExportOptions

        fp = describe_conversion(
            "torch",
            object(),
            (),
            {"export_options": ExportOptions(strategy="block", block_quantization=None)},
        )
        int4 = describe_conversion(
            "torch",
            object(),
            (),
            {"export_options": ExportOptions(strategy="block", block_quantization="int4")},
        )
        self.assertNotEqual(fp["options"], int4["options"])
        self.assertIn("block_quantization=int4", int4["options"])
        self.assertIn("block_contrib_ops=True", int4["options"])

    def test_litert_model_path_is_not_labeled_as_query(self):
        description = describe_conversion("litert", "models/encoder.tflite", (), {})
        self.assertEqual(description["model_id"], "models/encoder.tflite")

    def test_report_rows_snapshot_annotations_per_conversion(self):
        self.add_report_info(dtype="int2", provider="cpu", options="bits=2")
        self._record_report_conversion(
            dict(library="torch", model_id="model", dtype="fp32", provider="", options="")
        )
        self.add_report_info(dtype="int4", provider="cpu", options="bits=4")
        self._record_report_conversion(
            dict(library="torch", model_id="model", dtype="fp32", provider="", options="")
        )
        rows = self._make_report_rows("passed")
        self.assertEqual(["int2", "int4"], [row["dtype"] for row in rows])
        self.assertEqual(["bits=2", "bits=4"], [row["options"] for row in rows])

    def test_report_rows_keep_identical_conversions(self):
        conversion = dict(library="sklearn", model_id="m", dtype="fp32", provider="", options="")
        self._record_report_conversion(conversion)
        self._record_report_conversion(conversion)
        self.assertEqual(2, len(self._make_report_rows("passed")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
