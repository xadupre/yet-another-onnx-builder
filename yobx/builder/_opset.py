from functools import partial
from typing import Callable

import numpy


class OpsetAdapter:
    """Normalizes converter shortcuts before dispatching to a graph builder."""

    _multiple_outputs = {"TopK": 2, "Dropout": 2, "MaxPool": 2, "Unique": 4}
    _axes_versions = {
        "Squeeze": 13,
        "Unsqueeze": 13,
        "ReduceSum": 13,
        "ReduceMax": 18,
        "ReduceMin": 18,
        "ReduceMean": 18,
        "ReduceProd": 18,
        "ReduceLogSum": 18,
        "ReduceLogSumExp": 18,
        "ReduceL1": 18,
        "ReduceL2": 18,
        "ReduceSumSquare": 18,
    }

    def __init__(self, builder):
        self.builder = builder

    def __getattr__(self, op_type: str) -> Callable[..., str | tuple[str, ...]]:
        if op_type == "DFTAnyOpset":
            return self._dft_any_opset
        if op_type.endswith("AnyOpset"):
            base = op_type[:-8]
            if base not in self._axes_versions:
                raise NotImplementedError(f"Opset adapter does not support {op_type}.")
            return partial(self._any_opset, base)
        return partial(self.make_node, op_type)

    @property
    def _main_opset(self):
        return self.builder.main_opset

    def _get_constant(self, name):
        return self.builder.get_constant(name)

    def _dft_any_opset(self, data, dft_length="", axis=None, **kwargs):
        if self._main_opset < 17:
            raise ValueError("DFT requires opset 17 or newer.")
        if self._main_opset < 20:
            if axis is not None:
                if isinstance(axis, str):
                    axis = self._get_constant(axis)
                kwargs["axis"] = int(numpy.asarray(axis).item())
            return self.make_node("DFT", data, dft_length, **kwargs)
        if axis is None:
            return self.make_node("DFT", data, dft_length, **kwargs)
        if not isinstance(axis, str):
            axis = numpy.asarray(axis, dtype=numpy.int64).reshape(())
        return self.make_node("DFT", data, dft_length, axis, **kwargs)

    def _any_opset(self, op_type, *inputs, **kwargs):
        if len(inputs) not in (1, 2):
            raise ValueError(f"{op_type} expects one tensor and optional axes.")
        if len(inputs) == 2 and self._main_opset < self._axes_versions[op_type]:
            axes = inputs[1]
            if isinstance(axes, str):
                axes = self._get_constant(axes)
            kwargs["axes"] = numpy.asarray(axes, dtype=numpy.int64).reshape(-1).tolist()
            inputs = inputs[:1]
        return self.make_node(op_type, *inputs, **kwargs)

    def make_node(self, op_type, *inputs, outputs=None, **kwargs):
        """Creates an operator with normalized axes and output specifications."""
        if op_type in self._axes_versions and "axes" in kwargs:
            axes = numpy.asarray(kwargs.pop("axes"), dtype=numpy.int64)
            if self._main_opset >= self._axes_versions[op_type]:
                inputs = (*inputs, axes)
            else:
                kwargs["axes"] = axes.reshape(-1).tolist()
        is_split = op_type == "Split" and kwargs.get("domain", "") in ("", "ai.onnx")
        if outputs is None:
            if is_split:
                if "num_outputs" not in kwargs:
                    raise ValueError("Split requires outputs or a num_outputs attribute.")
                outputs = kwargs["num_outputs"]
            else:
                outputs = self._multiple_outputs.get(op_type, 1)
        if is_split and "num_outputs" in kwargs:
            count = (
                outputs
                if isinstance(outputs, int)
                else 1 if isinstance(outputs, str) else len(outputs)
            )
            if count != kwargs["num_outputs"]:
                raise ValueError("Split outputs count must match its num_outputs attribute.")
        return self._make_node(op_type, *inputs, outputs=outputs, **kwargs)

    def _make_node(self, op_type, *inputs, outputs, **kwargs):
        return self.builder._make_node(op_type, *inputs, outputs=outputs, **kwargs)
