import unittest

import numpy as np

from yobx.ext_test_case import ExtTestCase
from yobx.helpers.to_onnx_helper import CONVERSION_LISTENERS, record_conversion


@record_conversion("inner")
def _inner_to_onnx(model, args, target_opset=18):
    return model


@record_conversion("outer")
def _outer_to_onnx(model, args, target_opset=18):
    return _inner_to_onnx(model, args, target_opset=target_opset)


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
