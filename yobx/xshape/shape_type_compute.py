"""Sets tensor annotations for nodes created by converters."""

from typing import List, Optional, Sequence, Tuple
import numpy as np
from onnx_light.onnx import TensorProto
from onnx_light.onnx_core.expressions import simplify_expression
from ._shape_helper import DYNAMIC_SHAPE, is_static_shape, all_int
from .shape_builder import ShapeBuilder


def broadcast_shape(
    sh1: DYNAMIC_SHAPE, sh2: DYNAMIC_SHAPE, graph_builder: Optional[ShapeBuilder] = None
) -> DYNAMIC_SHAPE:
    """
    Computes the output shape for broadcasting operators (e.g. ``Add``, ``Mul``, ``Where``).

    The function follows NumPy/ONNX broadcasting rules.  Shapes are right-aligned
    and each pair of dimensions ``(a, b)`` is resolved according to the table below:

    +-------------------+-------------------+--------+----------------------------------------+
    | ``a``             | ``b``             | Result | Side effect                            |
    +===================+===================+========+========================================+
    | int (any)         | int (any)         | max    | none                                   |
    +-------------------+-------------------+--------+----------------------------------------+
    | int ``n ≠ 0, 1``  | str (symbolic)    | ``n``  | :meth:`register_constraint_dimension   |
    |                   |                   |        | <yobx.xshape.ShapeBuilder.             |
    |                   |                   |        | register_constraint_dimension>`        |
    |                   |                   |        | ``(b, n)`` if *graph_builder*          |
    +-------------------+-------------------+--------+----------------------------------------+
    | ``1``             | str (symbolic)    | ``b``  | none                                   |
    +-------------------+-------------------+--------+----------------------------------------+
    | str (symbolic)    | int ``n ≠ 0, 1``  | ``n``  | :meth:`register_constraint_dimension   |
    |                   |                   |        | <yobx.xshape.ShapeBuilder.             |
    |                   |                   |        | register_constraint_dimension>`        |
    |                   |                   |        | ``(a, n)`` if *graph_builder*          |
    +-------------------+-------------------+--------+----------------------------------------+
    | str (symbolic)    | ``1``             | ``a``  | none                                   |
    +-------------------+-------------------+--------+----------------------------------------+
    | str ``a == b``    | str ``a == b``    | ``a``  | none                                   |
    +-------------------+-------------------+--------+----------------------------------------+
    | str ``a != b``    | str ``a != b``    | ``a^b``| none (``^`` means ``max``)             |
    +-------------------+-------------------+--------+----------------------------------------+

    When a symbolic dimension is paired with a concrete integer ``n ≠ 1``, the concrete
    value is chosen as the output dimension *and* the equality is stored as a constraint
    via :meth:`register_constraint_dimension
    <yobx.xshape.ShapeBuilder.register_constraint_dimension>`.  This avoids the need to
    backtrack through earlier nodes when the concrete value is discovered later:
    downstream operations immediately see a precise integer shape.

    :param sh1: first shape (tuple of ints and/or symbolic strings)
    :param sh2: second shape (tuple of ints and/or symbolic strings)
    :param graph_builder: if not None, constraints are registered on this builder
        whenever a symbolic dimension is equated to a concrete integer
    :return: resulting broadcast shape
    """
    if sh1 == sh2:
        return sh1
    if len(sh1) == 0:
        return sh2
    if len(sh2) == 0:
        return sh1
    if sh1 == (1,) and len(sh2) >= 1:
        return sh2
    if sh2 == (1,) and len(sh1) >= 1:
        return sh1
    if len(sh1) < len(sh2):
        sh1 = (1,) * (len(sh2) - len(sh1)) + sh1
    elif len(sh1) > len(sh2):
        sh2 = (1,) * (len(sh1) - len(sh2)) + sh2
    new_shape = []
    for a, b in zip(sh1, sh2):
        if isinstance(a, int):
            if a == 0:
                d = 0
            elif isinstance(b, int):
                d = max(a, b) if b > 0 else 0
            elif a == 1:
                d = b
            else:
                # We have two indications, let's take the most strict one.
                d = a
                if graph_builder:
                    graph_builder.register_constraint_dimension(b, a)
        elif isinstance(b, int):
            # a is str
            if b == 0:
                d = 0
            elif b == 1:
                d = a
            elif b != 1:
                # a is not int, it is str
                d = b
                if graph_builder:
                    graph_builder.register_constraint_dimension(a, b)
        else:
            # both str
            if a == b:
                d = a
            else:
                d = simplify_expression(f"({a})^({b})")
        if d is None:
            raise RuntimeError(
                f"Not implemented for sh1={sh1}, sh2={sh2}, a={a}, b={b}, "
                f"type(a)={type(a)}, type(b)={type(b)}, a={a}, b={b}"
            )
        new_shape.append(d)
    return tuple(new_shape)


def set_type_shape_reshape(g: ShapeBuilder, name: str, input_name: str, new_shape: Sequence[int]):
    "Sets the output shape for node type Reshape"
    g.set_type(name, g.get_type(input_name))
    if g.has_device(input_name):
        g.set_device(name, g.get_device(input_name))
    if isinstance(new_shape, str):
        if g.has_shape(new_shape):
            sh = g.get_shape(new_shape)
            assert len(sh) == 1, f"Unexpected value {sh} for shape={new_shape!r}"
            g.set_rank(name, sh[0])
    elif not is_static_shape(new_shape):
        g.set_rank(name, len(new_shape))
    elif min(new_shape) == -1:
        if g.has_shape(input_name):
            shape = list(g.get_shape(input_name))
            if not all_int(shape):
                # Input shape contains dynamic dimensions (strings); we cannot compute
                # the product statically.  Try to propagate a single dynamic dim when
                # arg_size == 1 and the input is effectively 1-D (one dynamic dim,
                # all other dims == 1).  Fall back to rank-only otherwise.
                arg_size = np.prod([a for a in new_shape if a >= 0])
                non_one = [d for d in shape if not isinstance(d, int) or d != 1]
                if arg_size == 1 and len(non_one) == 1 and not isinstance(non_one[0], int):
                    index = new_shape.index(-1)
                    new_shape = list(new_shape)
                    new_shape[index] = non_one[0]
                    g.set_shape(name, tuple(new_shape))
                else:
                    g.set_rank(name, len(new_shape))
            else:
                arg_size = np.prod([a for a in new_shape if a >= 0])
                size = np.prod(shape)
                index = new_shape.index(-1)
                new_shape = list(new_shape)
                if arg_size == 0:
                    assert size == 0, f"Unable to reshape {shape} into {new_shape}"
                    new_shape[index] = 1
                else:
                    new_shape[index] = int(size // arg_size)
                g.set_shape(name, tuple(new_shape))
        else:
            g.set_rank(name, len(new_shape))
    else:
        g.set_shape(name, tuple(new_shape))


def set_type_shape_unary_op(
    g: ShapeBuilder, name: str, input_name: str, itype: Optional[int] = None
) -> bool:
    """Sets the shape and type for an unary operator (abs, exp, ...)."""
    if g.has_device(input_name):
        g.set_device(name, g.get_device(input_name))
    if not itype and not g.has_type(input_name):
        return
    g.set_type(name, itype or g.get_type(input_name))
    if g.has_shape(input_name):
        g.set_shape(name, g.get_shape(input_name), allow_zero=True)
        return g.get_shape(input_name)
    if g.has_rank(input_name):
        g.set_rank(name, g.get_rank(input_name))
        return True
    return


def set_type_shape_binary_op(
    g: ShapeBuilder,
    name: str,
    *input_names: List[str],
    begin: int = 0,
    cmp_op: bool = False,
    itype: Optional[int] = None,
) -> bool:
    """Sets the shape and type for a binary operator (add, mul, ...)."""
    # device
    if all(g.has_device(i) for i in input_names):
        devs = {g.get_device(i) for i in input_names}
        if len(devs) == 1:
            g.set_device(name, devs.pop())
    elif len(input_names) == 2:
        if g.has_device(input_names[0]) and not g.has_device(input_names[1]):
            g.set_device(name, g.get_device(input_names[0]))
        elif not g.has_device(input_names[1]) and g.has_device(input_names[0]):
            g.set_device(name, g.get_device(input_names[1]))
    # type
    dtype = None
    if itype:
        g.set_type(name, itype)
    elif cmp_op:
        # operator comparing values
        g.set_type(name, TensorProto.BOOL)
    else:
        for input_name in input_names[begin:]:
            if g.has_type(input_name):
                dtype = g.get_type(input_name)
                break
        if not dtype and hasattr(g, "as_function") and g.as_function:
            return
        assert dtype, f"Unable to guess type for {name!r} from {input_names}{g.get_debug_msg()}"
        g.set_type(name, dtype)

    # shape
    shape = None
    for input_name in input_names:
        if g.has_shape(input_name):
            input_shape = g.get_shape(input_name)
            if None in input_shape:
                shape = None
                break
            shape = (
                input_shape
                if shape is None
                else broadcast_shape(shape, input_shape, graph_builder=g)
            )
        else:
            # one shape is missing
            shape = None
            break

    if shape is not None:
        g.set_shape(name, shape, allow_zero=True)
        return shape

    # rank otherwise
    rank = None
    for input_name in input_names:
        if g.has_rank(input_name):
            rank = g.get_rank(input_name) if rank is None else max(rank, g.get_rank(input_name))
            continue
        if rank is not None:
            rank = None
        # one shape is missing
        break

    if rank is not None:
        g.set_rank(name, rank)
        return True
    return


def set_type_shape_matmul(g: ShapeBuilder, name: str, x: str, y: str) -> bool:
    "Sets the output shape for node type MatMul."
    # device
    if g.has_device(x) and g.has_device(y) and g.get_device(x) == g.get_device(y):
        g.set_device(name, g.get_device(x))
    if g.has_type(x):
        g.set_type(name, g.get_type(x))
    elif g.has_type(y):
        g.set_type(name, g.get_type(y))
    else:
        return
    if g.has_shape(x) and g.has_shape(y):
        sh1 = g.get_shape(x)
        sh2 = g.get_shape(y)
        if len(sh1) == len(sh2) == 1:
            g.set_shape(name, tuple())
            return
        if len(sh1) >= 2 and len(sh2) >= 2 and len(sh1) != len(sh2):
            if len(sh1) < len(sh2):
                sh1 = (1,) * (len(sh2) - len(sh1)) + sh1
            else:
                sh2 = (1,) * (len(sh1) - len(sh2)) + sh2
        elif len(sh1) == 1:
            sh1 = (1,) * (len(sh2) - len(sh1)) + sh1
        elif len(sh2) == 1:
            sh2 = (1,) * (len(sh1) - len(sh2) - 1) + sh2 + (1,)

        assert len(sh1) == len(sh2), (
            f"not implemented when shapes are {sh1} ({x!r}) and {sh2} ({y!r})"
            f"{g.get_debug_msg()}"
        )
        new_shape = []
        for a, b in zip(sh1[:-2], sh2[:-2]):
            if all_int((a, b)) or a == b:
                new_shape.append(max(a, b))
                continue
            if a == 1:
                new_shape.append(b)
                continue
            if b == 1:
                new_shape.append(a)
                continue
            # We create a new dimension.
            new_shape.append(g.make_dimension_name_if_necessary(a, b, "^"))

        new_shape.append(sh1[-2])
        new_shape.append(sh2[-1])
        new_shape = tuple(new_shape)
        g.set_shape(name, new_shape)
        return new_shape
    if g.has_rank(x) and g.has_rank(y):
        if g.get_rank(x) == g.get_rank(y) == 1:
            return g.set_shape(name, tuple())
        g.set_rank(name, max(g.get_rank(x), g.get_rank(y)))
        return True
    return


def set_type_shape_reduce_op(
    g: ShapeBuilder, name: str, x: str, keepdim: int, axes: Optional[Tuple[int]] = None
):
    "Sets the output shape for any Reduce type."
    assert keepdim in {None, 0, 1}, f"keepdim={keepdim!r} must be in {{0, 1}}"
    if g.has_device(x):
        g.set_device(name, g.get_device(x))
    if keepdim is None:
        keepdim = 1
    if g.has_type(x):
        g.set_type(name, g.get_type(x))
    if axes is None:
        new_shape = ((1,) * g.get_rank(x)) if keepdim else tuple()
        g.set_shape(name, new_shape)
        return new_shape
    elif not g.has_shape(x):
        if g.has_rank(x):
            g.set_rank(name, g.get_rank(x) - (1 - int(keepdim)) * len(axes))
            return True
    else:
        shape = list(g.get_shape(x))
        for d in axes:
            assert d < len(shape), (
                f"shape mismatch for a reduce op shape={shape}, "
                f"axes={axes}{g.get_debug_msg()}"
            )
            shape[d] = 1 if keepdim else None
        shape = tuple(_ for _ in shape if _ is not None)
        g.set_shape(name, shape)
        return shape


########################################
# Implementation for the main algorithm.
########################################
