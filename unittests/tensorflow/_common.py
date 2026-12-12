from typing import Literal

from yobx.ext_test_case import ExtTestCase
from yobx.tensorflow import to_onnx

ParityMode = Literal["values", "shape", "types"]


class TensorFlowExportTestCase(ExtTestCase):
    """Provides an export hook for reusing the same cases in the parity suite."""

    def export(self, model, args, *, test_inputs=None, parity: ParityMode = "values", **kwargs):
        """Exports the model for the native TensorFlow tests."""
        return to_onnx(model, args, **kwargs)
