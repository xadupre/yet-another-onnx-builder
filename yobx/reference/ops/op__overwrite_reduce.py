"""Preserves reduction dtypes through the native custom-kernel interface."""

import numpy
from ._native_op import NativeOpKernel


def reduction_axes(axes):
    """Normalizes input or attribute axes, including the reduce-all default."""
    if axes is None:
        return None
    values = numpy.asarray(axes, dtype=numpy.int64).reshape(-1)
    return tuple(values.tolist()) if values.size else None


class ReduceMean(NativeOpKernel):
    """Computes mean reductions without narrowing floating-point inputs."""

    def _run(self, data, axes=None, keepdims=1, noop_with_empty_axes=0):
        axes = reduction_axes(axes)
        if axes is None and noop_with_empty_axes:
            return (data,)
        return (
            numpy.mean(data, axis=axes, keepdims=bool(keepdims)).astype(data.dtype, copy=False),
        )


class ReduceSum(NativeOpKernel):
    """Computes sums with exact integer and widened low-precision accumulation."""

    operation = staticmethod(numpy.sum)

    def _run(self, data, axes=None, keepdims=1, noop_with_empty_axes=0):
        axes = reduction_axes(axes)
        if axes is None and noop_with_empty_axes:
            return (data,)
        dtype = numpy.float32 if data.dtype.name in {"float16", "bfloat16"} else data.dtype
        return (
            self.operation(data, axis=axes, keepdims=bool(keepdims), dtype=dtype).astype(
                data.dtype, copy=False
            ),
        )


class ReduceProd(ReduceSum):
    """Computes products without converting integer inputs to floating point."""

    operation = staticmethod(numpy.prod)


class ReduceL2(NativeOpKernel):
    """Computes Euclidean norms with widened low-precision accumulation."""

    def _run(self, data, axes=None, keepdims=1, noop_with_empty_axes=0):
        axes = reduction_axes(axes)
        if axes is None and noop_with_empty_axes:
            return (data,)
        values = (
            data.astype(numpy.float32) if data.dtype.name in {"float16", "bfloat16"} else data
        )
        result = numpy.sqrt(numpy.sum(values * values, axis=axes, keepdims=bool(keepdims)))
        return (result.astype(data.dtype, copy=False),)
