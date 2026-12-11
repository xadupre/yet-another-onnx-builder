"""Provides shape predicates used by Torch ONNX conversions."""

from typing import TYPE_CHECKING, Any, Sequence, Tuple, Union

if TYPE_CHECKING:
    import torch
    from .new_tracing.shape import TracingInt

DYNAMIC_SHAPE = Tuple[Union[int, "torch.SymInt", "torch.SymFloat", "TracingInt", float, str], ...]


def all_int(seq: Sequence[Any]) -> bool:
    """Returns whether every element is an integer."""
    return all(isinstance(item, int) for item in seq)


def all_float(seq: Sequence[Any]) -> bool:
    """Returns whether every element is a float."""
    return all(isinstance(item, float) for item in seq)


def all_int_or_float(seq: Sequence[Any]) -> bool:
    """Returns whether every element is an integer or a float."""
    return all(isinstance(item, (int, float)) for item in seq)


def is_static_shape(shape: DYNAMIC_SHAPE) -> bool:
    """Returns whether every dimension in *shape* is static."""
    if shape is None:
        return False
    return all(map(is_static_dimension, shape))


def is_static_dimension(d: Any) -> bool:
    """Returns whether dimension *d* is a static integer."""
    if isinstance(d, int):
        return True
    if isinstance(d, str):
        return False

    import torch
    from .new_tracing.shape import TracingInt

    if isinstance(d, torch.export.dynamic_shapes._Dim):
        return False
    if isinstance(d, int):
        assert not isinstance(
            d, (torch.SymInt, torch.SymFloat, TracingInt)
        ), f"Unexpected type {type(d)} for a dimension {d!r}"
        return True
    assert isinstance(
        d, (torch.SymInt, torch.SymFloat, TracingInt)
    ), f"Unexpected type {type(d)} for a dimension {d!r}"
    return False
