import numpy as np
from ._native_op import NativeOpKernel


class Greater(NativeOpKernel):
    """Compares broadcast inputs without narrowing float64 values."""

    def _run(self, a, b):
        return (np.greater(a, b),)


class GreaterOrEqual(NativeOpKernel):
    """Compares broadcast inputs without narrowing float64 or integer values."""

    def _run(self, a, b):
        return (np.greater_equal(a, b),)


class Less(NativeOpKernel):
    """Compares broadcast inputs without narrowing float64 values."""

    def _run(self, a, b, broadcast=0, axis=None):
        if broadcast and b.size == 1:
            b = b.reshape(())
        elif broadcast and axis is not None:
            b = b.reshape(b.shape + (1,) * (a.ndim - axis - b.ndim))
        return (np.less(a, b),)


class LessOrEqual(NativeOpKernel):
    """Compares broadcast inputs without narrowing float64 or integer values."""

    def _run(self, a, b):
        return (np.less_equal(a, b),)
