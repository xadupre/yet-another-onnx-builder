"""
See https://docs.pytorch.org/docs/stable/torch.compiler_ir.html
for the full list of aten functions.
"""

import math
import sys
from enum import Enum
from itertools import pairwise
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import numpy as np
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx import FunctionProto, TensorProto, ValueInfoProto
from onnx_light.onnx.helper import (
    make_graph,
    make_node,
    make_tensor_sequence_value_info,
    make_tensor_type_proto,
    make_tensor_value_info,
)
from onnx_light.onnx.shape_inference import infer_function_output_types
from ...helpers.onnx_helper import (
    tensor_dtype_to_np_dtype,
    np_dtype_to_tensor_dtype,
    dtype_to_tensor_dtype,
    type_info,
    onnx_dtype_name,
    pretty_onnx,
)
from ...xshape._shape_helper import (
    all_float,
    all_int,
    all_int_or_float,
    is_static_dimension,
    is_static_shape,
    DYNAMIC_SHAPE,
)
from ...xshape.shape_type_compute import (
    broadcast_shape,
    set_type_shape_unary_op,
    set_type_shape_binary_op,
    set_type_shape_reduce_op,
    set_type_shape_reshape,
    set_type_shape_matmul,
)
from ..torch_helper import onnx_dtype_to_torch_dtype, torch_dtype_to_onnx_dtype
from ...xbuilder.graph_builder import GraphBuilder
from ._exceptions import FunctionNotFoundError

_FLOAT8_TYPES = {
    getattr(TensorProto, name)
    for name in ("FLOAT8E4M3FN", "FLOAT8E4M3FNUZ", "FLOAT8E5M2", "FLOAT8E5M2FNUZ")
    if hasattr(TensorProto, name)
}


def _get_input_type(g: GraphBuilder, x: Any, python_default: bool) -> int:
    if isinstance(x, int):
        if x is True or x is False:
            return TensorProto.BOOL
        return TensorProto.INT64 if python_default else None
    if isinstance(x, float):
        return TensorProto.FLOAT if python_default else None
    if isinstance(x, complex):
        return TensorProto.COMPLEX64 if python_default else None
    if isinstance(x, str):
        return g.get_type(x)
    if isinstance(x, np.ndarray):
        return np_dtype_to_tensor_dtype(x.dtype)
    # A torch tensor.
    if hasattr(x, "dtype"):
        return torch_dtype_to_onnx_dtype(x.dtype)
    raise RuntimeError(f"Unable to guess type from {type(x)}.")


def _scaled_mm_compute_output_types(
    g: GraphBuilder, x: Any, out_dtype: Optional["dtype"]  # noqa: F821
) -> Tuple[int, int]:
    output_type = g.get_type(x) if out_dtype is None else torch_dtype_to_onnx_dtype(out_dtype)
    compute_type = TensorProto.FLOAT if output_type in _FLOAT8_TYPES else output_type
    if compute_type == TensorProto.BFLOAT16:
        compute_type = TensorProto.FLOAT
    return output_type, compute_type


def _scaled_mm_maybe_cast(g: GraphBuilder, value: Any, to: int, name: str) -> Any:
    if isinstance(value, str) and g.has_type(value) and g.get_type(value) == to:
        return value
    return g.op.Cast(value, to=to, name=name)


def _scaled_mm_set_shape_type(
    g: GraphBuilder, output_name: str, x: Any, y: Any, dtype: int
) -> None:
    g.set_type(output_name, dtype)
    if g.has_shape(x) and g.has_shape(y):
        sx, sy = g.get_shape(x), g.get_shape(y)
        if len(sx) == 2 and len(sy) == 2:
            g.set_shape(output_name, (sx[0], sy[1]))
            return
    g.set_rank(output_name, 2)


def _scaled_mm_normalize_scale(scale: Any, name: str) -> Any:
    if isinstance(scale, list):
        if len(scale) != 1:
            raise NotImplementedError(
                f"{name} expects a single scale tensor, got {len(scale)} values."
            )
        return scale[0]
    return scale


def _scaled_mm_impl(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: Any,
    y: Any,
    scale_a: Any,
    scale_b: Any,
    bias: Optional[Any] = None,
    scale_result: Optional[Any] = None,
    out_dtype: Optional["dtype"] = None,  # noqa: F821
    name: str = "scaled_mm",
) -> Any:
    "scaled mm"
    output_type, compute_type = _scaled_mm_compute_output_types(g, x, out_dtype)
    scale_a = _scaled_mm_normalize_scale(scale_a, "scale_a")
    scale_b = _scaled_mm_normalize_scale(scale_b, "scale_b")

    x_cast = _scaled_mm_maybe_cast(g, x, compute_type, name=name)
    y_cast = _scaled_mm_maybe_cast(g, y, compute_type, name=name)
    scale_a_cast = _scaled_mm_maybe_cast(g, scale_a, compute_type, name=name)
    scale_b_cast = _scaled_mm_maybe_cast(g, scale_b, compute_type, name=name)
    res = g.op.MatMul(
        g.op.Mul(x_cast, scale_a_cast, name=name),
        g.op.Mul(y_cast, scale_b_cast, name=name),
        name=name,
    )

    if bias is not None:
        res = g.op.Add(res, _scaled_mm_maybe_cast(g, bias, compute_type, name=name), name=name)
    if scale_result is not None:
        res = g.op.Mul(
            res, _scaled_mm_maybe_cast(g, scale_result, compute_type, name=name), name=name
        )

    if output_type != compute_type:
        res = g.op.Cast(res, to=output_type, outputs=outputs, name=name)
    else:
        res = g.op.Identity(res, outputs=outputs, name=name)

    if not sts:
        _scaled_mm_set_shape_type(g, outputs[0], x, y, output_type)
    return res


def _get_compute_type(dtypes: Set[int]) -> int:
    order = [
        TensorProto.COMPLEX128,
        TensorProto.DOUBLE,
        TensorProto.COMPLEX64,
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.INT64,
        TensorProto.UINT64,
        TensorProto.INT32,
        TensorProto.UINT32,
        TensorProto.INT16,
        TensorProto.UINT16,
        TensorProto.INT8,
        TensorProto.UINT8,
    ]
    for t in order:
        if t in dtypes:
            return t
    if TensorProto.BOOL in dtypes:
        return TensorProto.INT32
    raise RuntimeError(f"Unable to guess compute type {dtypes}.")


def _cast_inputs(g: GraphBuilder, a: Any, itype: int, name: Optional[str] = None) -> str:
    if isinstance(a, str):
        # a result
        res = g.op.Cast(a, to=itype, name=name)
        g.set_type(res, itype)
        if g.has_shape(a):
            sh = g.get_shape(a)
            g.set_shape(res, sh, allow_zero=0 in sh)
        else:
            g.set_rank(res, g.get_rank(a))
        return res
    if isinstance(a, (int, float, complex)):
        if a is True or a is False:
            a = np.array(a, dtype=np.bool_)
        else:
            a = np.array(a)
    if isinstance(a, np.ndarray):
        new_dtype = tensor_dtype_to_np_dtype(itype)
        na = a.astype(new_dtype)
        return g.make_initializer(
            "",
            na,
            source=(
                f"shape_type_compute._cast_inputs.1({name})"
                if name
                else "shape_type_compute._cast_inputs.0"
            ),
        )
    raise RuntimeError(f"Unexpected type {type(a)}, itype={itype}.")


def _adjust_attributes_of_max_pool(
    expand_size: int,
    kernel_size: Sequence[int],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
) -> Tuple[Sequence[int], Sequence[int], Sequence[int], Sequence[int]]:
    if isinstance(dilation, int):
        dilations = [dilation] * expand_size
    else:
        dilations = dilation

    if isinstance(kernel_size, int):
        kernel_shape = [kernel_size] * expand_size
    else:
        kernel_shape = kernel_size

    if isinstance(padding, int):
        pads = [padding] * expand_size * 2
    elif len(padding) == 1:
        pads = padding * expand_size * 2
    elif len(padding) == 2:
        # 2D padding
        pads = padding * 2
    elif len(padding) == 3:
        # 3D padding
        pads = padding * 2
    else:
        # When padding is already done for all dimensions,
        # we don't need to double it
        # eg: (1, 1, 1, 1, 1, 1)
        pads = padding

    if isinstance(stride, int):
        strides = [stride] * expand_size
    elif not stride:
        strides = kernel_shape
    else:
        strides = stride

    return (kernel_shape, strides, pads, dilations)


def prepare_inputs_homogeneous_operator(
    g: GraphBuilder,
    *args: Sequence[str],
    f: Optional[Callable] = None,
    outputs: Optional[List[str]] = None,
    name: Optional[str] = None,
    sts: Optional[Any] = None,
    check_shape: bool = True,
    op_type: Optional[str] = None,
    use_left: bool = False,
    force_type: Optional[int] = None,
) -> Tuple[str, ...]:
    """
    Casts any inputs to ensure all inputs share the same type.

    op_type can be specified to bypass some cases with ambiguities such as
    a float multiplied with an integer.

    :param g: GraphBuilder
    :param args: operator arguments
    :param f: function calling the operator
    :param outputs: output names
    :param sts: known shapes and types
    :param check_shape: extra verification for shapes
    :param op_type: operator type (onnx name)
    :param use_left: if the operator is in one inplaced modification
        then the type of the left side
    :param force_type: if not None, choose this type and cast the inputs
    :return: new inputs
    """
    dtypes_list = [_get_input_type(g, a, python_default=False) for a in args]
    dtypes_list_not_none = [n for n in dtypes_list if n not in (0, None)]
    if not dtypes_list_not_none:
        # the type cannot be guessed from the input as it is only python types,
        # let's include them
        dtypes_list_not_none = [_get_input_type(g, a, python_default=True) for a in args]
    dtypes = set(dtypes_list_not_none)
    if force_type is not None:
        only = force_type
    elif len(dtypes) == 1:
        only = list(dtypes)[0]  # noqa: RUF015
    elif use_left and dtypes_list[0]:
        only = dtypes_list[0]
    else:
        only = _get_compute_type(set(dtypes))
    assert only > 0, (
        f"Unexpected element type={only}, op_type={op_type!r}, "
        f"dtypes_list={dtypes_list}, dtypes_list_not_none={dtypes_list_not_none}, "
        f"name={name!r}, args={args}{g.get_debug_msg()}"
    )
    inputs = []
    for dt, a in zip(dtypes_list, args):
        if dt == only and isinstance(a, str):
            inputs.append(a)
            continue
        inputs.append(_cast_inputs(g, a, only, name=name))

    if check_shape:
        # Checks that one input is not a scalar without no dimension.
        shapes = []
        new_inputs = []
        for i in inputs:
            if g.has_shape(i):
                shape = g.get_shape(i)
                shapes.append(shape)
                if len(shape) == 0:
                    new_inputs.append(g.op.Reshape(i, np.array([1], dtype=np.int64), name=name))
                    continue
            elif g.has_rank(i) and g.get_rank(i) == 0:
                new_inputs.append(g.op.Reshape(i, np.array([1], dtype=np.int64), name=name))
                continue
            new_inputs.append(i)
        if set(shapes) != {tuple()}:
            inputs = new_inputs

    if f is None:
        return tuple(inputs)
    if tuple(inputs) == tuple(args):
        # No cast.
        res = f(*inputs, outputs=outputs, name=name)
    else:
        assert dtype_to_tensor_dtype, (
            f"Unable to determine the type to Cast back into "
            f"dtypes_list={dtypes_list}, only={only}{g.get_debug_msg()}"
        )
        if sts and sts.get("dtype", None) is not None:
            itype = torch_dtype_to_onnx_dtype(sts["dtype"])
        else:
            itype = None
            set_itypes = set(dtypes_list_not_none)
            if op_type in {"Mul", "Div", "Add", "Sub"} and len(set_itypes) > 1:
                if set_itypes == {TensorProto.FLOAT, TensorProto.INT64}:
                    itype = TensorProto.FLOAT
                elif set_itypes == {TensorProto.FLOAT, TensorProto.DOUBLE} and len(args) == 2:
                    # This is usually the multiplication by a constant.
                    # This is not efficient but that what's the exported program expects.
                    itype = TensorProto.DOUBLE
            assert itype or len(set_itypes) == 1, (
                f"Too many choices for the output type, sts={sts}, itype={itype!r}, "
                f"dtypes_list={dtypes_list}, set_itypes={set_itypes}, name={name!r}, "
                f"dtypes_list_not_none={dtypes_list_not_none}, op_type={op_type!r}, "
                f"\nargs={args}\noutputs={outputs}{g.get_debug_msg()}"
            )
            if not itype:
                itype = dtypes_list_not_none[0]
        tr = f(*inputs, name=name)
        r = set_type_shape_binary_op(g, tr, *inputs)
        assert r or not g._debug_shape_missing, f"Unable to compute shape for node {op_type}."
        res = g.op.Cast(tr, to=itype, outputs=outputs, name=name)
        if outputs is None:
            r = set_type_shape_unary_op(g, res, tr, itype=dtypes_list_not_none[0])
            assert r or not g._debug_shape_missing, f"Unable to compute shape for node {op_type}."
    return (res, *inputs)


T = str

_INT64_MIN = -9223372036854775808
_INT64_MAX = 9223372036854775807


class Reduction(Enum):
    NONE = 0
    MEAN = 1
    SUM = 2


def aten__assert_scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: Any,
    name: str = "_assert_scalar",
):
    "_assert_scalar"
    return g.op.Identity(x, name=name, outputs=outputs)


def aten__assert_tensor_metadata(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    size: Optional[List[int]] = None,
    stride: Optional[List[int]] = None,
    scalar_type: Optional["torch.dtype"] = None,  # noqa: F821
    device: Optional["torch.device"] = None,  # noqa: F821
    layout: Optional[str] = None,
    name: str = "_assert_tensor_metadata",
):
    "_assert_tensor_metadata"
    return g.op.Identity(x, name=name, outputs=outputs)


def aten__log_api_usage_once(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], module_name: str
) -> T:
    "_log_api_usage_once: creates a dummy result."
    return g.make_node("Constant", [], value_ints=[1], name="_log_api_usage_once")


def aten_abs(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "abs"
) -> T:
    "abs"
    assert g.has_type(x), f"missing type for x={x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    if itype in {TensorProto.COMPLEX64, TensorProto.COMPLEX128}:
        g.add_domain("ai.onnx.complex", 1)
        res = g.anyop.ComplexModule(x, name=name, domain="ai.onnx.complex")
        if not sts:
            rtype = TensorProto.FLOAT32 if itype == TensorProto.COMPLEX64 else TensorProto.DOUBLE
            set_type_shape_unary_op(g, res, x, itype=rtype)
        return res
    res = g.make_node("Abs", [x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_acos(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "acos"
    res = g.make_node("Acos", [x], outputs, name="acos")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_acosh(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "acosh"
    res = g.make_node("Acosh", [x], outputs, name="acosh")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_add(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "add",
) -> T:
    "add"
    if (
        isinstance(x, str)
        and isinstance(y, str)
        and g.get_type(x) == TensorProto.BOOL
        and g.get_type(y) == TensorProto.BOOL
    ):
        res = g.op.Or(x, y, name=f"{name}_or", outputs=outputs)
    else:
        res, x, y = prepare_inputs_homogeneous_operator(
            g, x, y, f=g.op.Add, name=name, outputs=outputs, sts=sts, op_type="Add"
        )
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_add_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: Optional[Any] = None,
    name: str = "add_Scalar",
) -> T:
    "add"
    assert alpha in (None, 1), f"alpha={alpha}, not implemented"
    # When the FX graph provides a concrete output dtype (via sts["dtype"]),
    # uses it as force_type so that integer + float_scalar correctly promotes
    # to the floating-point result type that PyTorch produces.
    force_type = None
    if sts and isinstance(sts, dict) and "dtype" in sts:
        dt = sts["dtype"]
        if dt is not None and isinstance(dt, g.torch.dtype):
            force_type = torch_dtype_to_onnx_dtype(dt)
    x, y = prepare_inputs_homogeneous_operator(g, x, y, force_type=force_type)
    res = g.op.Add(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_add_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: Optional[Any] = None,
    name: str = "add_Tensor",
) -> T:
    "add"
    assert alpha in (None, 1), f"alpha={alpha}, not implemented{g.get_debug_msg()}"
    if (
        isinstance(x, str)
        and isinstance(y, str)
        and g.get_type(x) == TensorProto.BOOL
        and g.get_type(y) == TensorProto.BOOL
    ):
        res = g.op.Or(x, y, name=f"{name}_or", outputs=outputs)
    else:
        x, y = prepare_inputs_homogeneous_operator(g, x, y)
        res = g.op.Add(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_add__Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: Optional[Any] = None,
    name: str = "add__Tensor",
) -> T:
    "``add_``"
    # inplace modifications but it seems to be correct,
    # the new name is used instead of the old one
    assert alpha in (None, 1), f"alpha={alpha}, not implemented"
    # for inplace modification, we need to take the type of x (left side)
    x, y = prepare_inputs_homogeneous_operator(g, x, y, use_left=True)
    res = g.op.Add(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_addcmul(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    t1: T,
    t2: T,
    value: float = 1.0,
    name: str = "addcmul",
) -> T:
    "addcmul"
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    cst = np.array([value], dtype=dtype)
    res = g.op.Add(
        x, g.op.Mul(g.op.Mul(t1, t2, name=name), cst, name=name), name=name, outputs=outputs
    )
    return res


def aten_addmm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    a: T,
    b: T,
    c: T,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> T:
    "gemm"
    res = g.op.Gemm(b, c, a, alpha=float(alpha), beta=float(beta), outputs=outputs, name="addmm")
    if not sts:
        g.set_type(res, g.get_type(b))
        g.set_rank(res, 2)
    return res


def aten_addr(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    vec1: T,
    vec2: T,
    beta: float = 1.0,
    alpha: float = 1.0,
    name: str = "addr",
) -> T:
    """Computes the outer product of vec1 and vec2 and adds it to the matrix x.

    Implements ``out = beta * x + alpha * outer(vec1, vec2)``.
    """
    assert g.has_rank(vec1) and g.get_rank(vec1) == 1, f"rank(vec1) must be 1{g.get_debug_msg()}"
    assert g.has_rank(vec2) and g.get_rank(vec2) == 1, f"rank(vec2) must be 1{g.get_debug_msg()}"
    outer = g.op.Mul(
        g.op.UnsqueezeAnyOpset(vec1, g.ONE, name=name),
        g.op.UnsqueezeAnyOpset(vec2, g.ZERO, name=name),
        name=name,
    )
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    if alpha != 1.0:
        outer = g.op.Mul(outer, np.array(alpha, dtype=dtype), name=name)
    if beta != 1.0:
        x = g.op.Mul(x, np.array(beta, dtype=dtype), name=name)
    res = g.op.Add(x, outer, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, itype)
        g.set_rank(res, 2)
    return res


def aten_iadd(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "iadd"
) -> T:
    "iadd"
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    cst = np.array([1], dtype=dtype)
    res = g.op.Add(x, cst, outputs=outputs, name=name)
    if not res:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_all(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "all"
    res = g.op.Cast(
        g.op.ReduceMin(g.op.Cast(x, to=TensorProto.INT32, name="all"), name="all"),
        to=TensorProto.BOOL,
        outputs=outputs,
        name="all",
    )
    if not sts:
        g.set_type(res, TensorProto.BOOL)
        g.set_shape(res, tuple())
    return res


def aten_all_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    keepdim: bool = False,
    name: str = "all_dim",
) -> T:
    "all_dim"
    assert g.has_rank(x), f"{x!r} must have a rank{g.get_debug_msg()}"
    rkx = g.get_rank(x)
    if rkx == 0:
        res = g.op.Cast(x, to=TensorProto.BOOL, outputs=outputs, name=name)
        if not sts:
            g.get_type(res, TensorProto.BOOL)
            g.get_shape(res, tuple())
        return res

    res = g.op.Cast(
        g.op.ReduceMin(
            g.op.Cast(x, to=TensorProto.INT32, name=name),
            np.array([dim], dtype=np.int64),
            keepdims=1 if keepdim else 0,
            name=name,
        ),
        to=TensorProto.BOOL,
        outputs=outputs,
        name=name,
    )
    if not sts:
        g.set_type(res, TensorProto.BOOL)
        g.set_rank(res, rkx if keepdim else (rkx - 1))
    return res


def aten_alias(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "identity"
    return g.make_node("Identity", [x], outputs, name="alias")


def aten_alias_copy(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T
) -> T:
    "identity"
    return g.make_node("Identity", [x], outputs, name="alias_copy")


def aten_amax(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    keepdim: bool = False,
    output_dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "amax",
) -> T:
    "reducemax"
    from ._prims_functions import prims_amax

    return prims_amax(g, sts, outputs, x, dim, keepdim, output_dtype=output_dtype, name=name)


def aten_amin(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    keepdim: bool = False,
    name: str = "amin",
) -> T:
    "Reduces the tensor along specified dimensions using the minimum operation."
    from ._prims_functions import prims_amin

    return prims_amin(g, sts, outputs, x, dim, keepdim, name=name)


def aten_aminmax(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[int] = None,
    keepdim: bool = False,
    name: str = "aminmax",
) -> Tuple[T, T]:
    "Returns both minimum and maximum reductions along the specified dimension."
    if len(outputs) == 1:
        outputs = [f"{outputs[0]}#0", f"{outputs[0]}#1"]
    if dim is None:
        res_min = g.op.ReduceMinAnyOpset(
            x, keepdims=1 if keepdim else 0, outputs=outputs[:1], name=name
        )
        res_max = g.op.ReduceMaxAnyOpset(
            x, keepdims=1 if keepdim else 0, outputs=outputs[1:], name=name
        )
    else:
        axes = np.array([dim], dtype=np.int64)
        res_min = g.op.ReduceMinAnyOpset(
            x, axes, keepdims=1 if keepdim else 0, outputs=outputs[:1], name=name
        )
        res_max = g.op.ReduceMaxAnyOpset(
            x, axes, keepdims=1 if keepdim else 0, outputs=outputs[1:], name=name
        )
    if not sts:
        set_type_shape_reduce_op(g, outputs[0], x, keepdim=keepdim)
        set_type_shape_reduce_op(g, outputs[1], x, keepdim=keepdim)
    return res_min, res_max


def aten_and(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "and",
) -> T:
    "and"
    res, x, y = prepare_inputs_homogeneous_operator(
        g, x, y, f=g.op.And, name=name, outputs=outputs, sts=sts, force_type=TensorProto.BOOL
    )
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, itype=TensorProto.BOOL)
    return res


def aten___and___Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__and___Tensor",
) -> T:
    "inplace and, we assume inplace modifications were removed"
    return aten_bitwise_and(g, sts, outputs, x, y, name=name)


def aten___and___Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__and___Scalar",
) -> T:
    "inplace and, we assume inplace modifications were removed"
    return aten_bitwise_and(g, sts, outputs, x, y, name=name)


def aten___or___Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__or___Tensor",
) -> T:
    "inplace `or`, we assume inplace modifications were removed"
    return aten_bitwise_or(g, sts, outputs, x, y, name=name)


def aten___or___Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__or___Scalar",
) -> T:
    "inplace `or`, we assume inplace modifications were removed"
    return aten_bitwise_or(g, sts, outputs, x, y, name=name)


def aten___xor___Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__xor___Tensor",
) -> T:
    "inplace xor, we assume inplace modifications were removed"
    return aten_bitwise_xor(g, sts, outputs, x, y, name=name)


def aten_one_hot(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    num_classes=-1,
    name="one_hot",
) -> T:
    "one_hot"
    assert num_classes != 0, f"num_classes={num_classes} is not expected{g.get_debug_msg()}"
    assert g.has_type(x), f"missing type for {x!r}{g.get_debug_msg()}"
    if num_classes > 0:
        t_num_classes = np.array(num_classes, dtype=np.int64)
    else:
        t_num_classes = g.op.ReduceMax(x, name=name)
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    res = g.op.OneHot(x, t_num_classes, np.array([0, 1], dtype=dtype), name=name, outputs=outputs)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            if isinstance(num_classes, int):
                g.set_shape(res, (*g.get_shape(x), num_classes))
            else:
                new_dim = g.unique_dimension_name("one_hot")
                g.set_shape(res, (*g.get_shape(x), new_dim))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x) + 1)
    return res


def aten_or(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="or"
) -> T:
    "or"
    res, x, y = prepare_inputs_homogeneous_operator(
        g, x, y, f=g.op.Or, name=name, outputs=outputs, sts=sts, force_type=TensorProto.BOOL
    )
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, itype=TensorProto.BOOL)
    return res


def aten_outer(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="outer"
) -> T:
    "outer"
    assert g.has_rank(x) and g.get_rank(x) == 1, f"rank(x) must be 1{g.get_debug_msg()}"
    assert g.has_rank(y) and g.get_rank(y) == 1, f"rank(y) must be 1{g.get_debug_msg()}"
    res = g.op.Mul(
        g.op.UnsqueezeAnyOpset(x, g.ONE, name=name),
        g.op.UnsqueezeAnyOpset(y, g.ZERO, name=name),
        name=name,
        outputs=outputs,
    )
    if not sts:
        if g.has_shape(x) and g.has_shape(y):
            shx = g.get_shape(x)
            shy = g.get_shape(y)
            g.set_shape(res, shx + shy)
        else:
            g.set_shape(res, 2)
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        elif g.has_type(y):
            g.set_type(res, g.get_type(y))
    return res


def aten_and_(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="and_"
) -> T:
    "inplace `and`, we assume inplace modifications were removed"
    return aten_and(g, sts, outputs, x, y, name=name)


def aten_angle(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "angle"
) -> T:
    """Computes the angle of a real tensor: 0 if x >= 0, pi if x < 0."""
    assert g.has_type(x), f"Type missing for {x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    np_dtype = tensor_dtype_to_np_dtype(itype)
    zero = np.array(0, dtype=np_dtype)
    pi = np.array(np.pi, dtype=np_dtype)
    res = g.op.Where(g.op.Less(x, zero, name=name), pi, zero, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_logical_and(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="and"
) -> T:
    "and"
    return aten_and(g, sts, outputs, x, y, name="logical_and")


def aten_logical_or(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="or"
) -> T:
    "or"
    return aten_or(g, sts, outputs, x, y, name="logical_or")


def aten_xor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "xor",
) -> T:
    "xor"
    res, x, y = prepare_inputs_homogeneous_operator(
        g, x, y, f=g.op.Xor, name=name, outputs=outputs, sts=sts, force_type=TensorProto.BOOL
    )
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, itype=TensorProto.BOOL)
    return res


def aten_logical_xor(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="xor"
) -> T:
    "xor"
    return aten_xor(g, sts, outputs, x, y, name="logical_xor")


def aten_any(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "any"
) -> T:
    """any"""

    if g.has_shape(x):
        shape = g.get_shape(x)
        if shape in (tuple(), (1,)):
            return g.op.Cast(x, to=TensorProto.BOOL, name=name, outputs=outputs)

    if g.main_opset >= 20:
        self_bool = g.op.Cast(x, to=TensorProto.BOOL, name=name)
        res = g.op.ReduceMax(self_bool, keepdims=0, name=name, outputs=outputs)
    else:
        self_int = g.op.Cast(x, to=TensorProto.INT32, name=name)
        res = g.op.Cast(
            g.op.ReduceMax(self_int, keepdims=0, name=name), to=TensorProto.BOOL, outputs=outputs
        )

    if not sts:
        g.set_type(res, TensorProto.BOOL)
        g.set_shape(res, tuple())
    return res


def aten_any_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    keepdim: bool = False,
    name: str = "all_dim",
) -> T:
    "all_dim"
    assert g.has_rank(x), f"{x!r} must have a rank{g.get_debug_msg()}"
    rkx = g.get_rank(x)
    if rkx == 0:
        res = g.op.Cast(x, to=TensorProto.BOOL, outputs=outputs, name=name)
        if not sts:
            g.get_type(res, TensorProto.BOOL)
            g.get_shape(res, tuple())
        return res

    x_bool = g.op.Cast(x, to=TensorProto.BOOL, name=name)
    res = g.op.Cast(
        g.op.ReduceMax(
            g.op.Cast(x_bool, to=TensorProto.INT32, name=name),
            np.array([dim], dtype=np.int64),
            keepdims=1 if keepdim else 0,
            name=name,
        ),
        to=TensorProto.BOOL,
        outputs=outputs,
        name=name,
    )
    if not sts:
        g.set_type(res, TensorProto.BOOL)
        g.set_rank(res, rkx if keepdim else (rkx - 1))
    return res


def aten_arange(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: int = 1,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    name: str = "arange",
    requires_grad: bool = False,
) -> T:
    "arange"
    assert (
        layout is None
    ), f"arange not implemented for layout={layout!r} is not None{g.get_debug_msg()}"
    assert not pin_memory, f"arange not implemented for pin_memory=True{g.get_debug_msg()}"
    assert (
        not requires_grad
    ), f"arange not implemented when requires_grad is True{g.get_debug_msg()}"
    if start is not None and end is None:
        end = start
        start = 0

    if dtype is None:
        import torch
        from torch._prims_common import IntLike, FloatLike

        # coming from function arange in torch/_refs.__init__.py
        args = (start, end, step)
        dt = torch.int64
        for a in args:
            if isinstance(a, IntLike):
                continue
            if isinstance(a, FloatLike):
                dt = torch.float32
                continue
            if isinstance(a, str):
                it = g.get_type(a)
                if it != TensorProto.INT64:
                    dt = onnx_dtype_to_torch_dtype(it)
        if dt is None:
            dt = torch.get_default_dtype(dt)
        if dt is not None:
            dtype = torch_dtype_to_onnx_dtype(dt)

    if dtype is None:
        if isinstance(end, str):
            itype = g.get_type(end)
        elif isinstance(end, int):
            itype = TensorProto.INT64
        elif isinstance(end, float):
            itype = TensorProto.FLOAT
        else:
            itype = torch_dtype_to_onnx_dtype(type(end))
    elif isinstance(dtype, int):
        itype = dtype
    else:
        itype = torch_dtype_to_onnx_dtype(dtype)

    def _may_cast(a, it):
        assert g.has_rank(a), f"Missing rank for {a!r}{g.get_debug_msg()}"
        rk = g.get_rank(a)
        if rk == 1:
            # It must be a scalar.
            dt = g.get_type(a)
            a = g.op.SqueezeAnyOpset(a, g.ZERO, name=name)
            g.set_type(a, dt)
            g.set_shape(a, tuple())
        gi = g.get_type(a)
        if gi == it:
            return a
        return g.op.Cast(a, to=it, name=name)

    # ONNX Range does not support FLOAT16 inputs.
    range_type = TensorProto.FLOAT if itype == TensorProto.FLOAT16 else itype
    npdtype = tensor_dtype_to_np_dtype(range_type)
    if step is None:
        step = 1
    assert start is not None, "start cannot be None"
    assert end is not None, "end cannot be None"
    assert step is not None, "step cannot be None"
    i_start = (
        _may_cast(start, range_type) if isinstance(start, str) else np.array(start, dtype=npdtype)
    )
    i_end = _may_cast(end, range_type) if isinstance(end, str) else np.array(end, dtype=npdtype)
    i_step = (
        _may_cast(step, range_type) if isinstance(step, str) else np.array(step, dtype=npdtype)
    )

    if range_type == itype:
        res = g.op.Range(i_start, i_end, i_step, outputs=outputs, name=name)
    else:
        res = g.op.Cast(
            g.op.Range(i_start, i_end, i_step, name=name), to=itype, outputs=outputs, name=name
        )
    if not sts:
        g.set_type(res, itype)
        if isinstance(end, str) or isinstance(start, str) or isinstance(step, str):
            g.set_rank(res, 1)
        else:
            g.set_shape(res, ((end - start) // step,))
        if device is not None:
            g.set_device(res, device)
    return res


def aten_arange_start(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    start: Optional[int] = None,
    end: Optional[int] = None,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
) -> T:
    "arange"
    assert layout in (None, g.torch.strided), f"arange not implemented for layout={layout!r}"
    assert not pin_memory, "arange not implemented for pin_memory=True"
    return aten_arange(g, sts, outputs, start, end, dtype=dtype, device=device)


def aten_arange_start_step(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: int = 1,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
) -> T:
    "arange"
    assert layout in (
        None,
        g.torch.strided,
    ), f"arange not implemented for layout={layout!r} is not None"
    assert not pin_memory, "arange not implemented for pin_memory=True"
    return aten_arange(g, sts, outputs, start, end, step, dtype, device=device)


def aten_argmax(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[int] = None,
    keepdim: bool = False,
) -> T:
    "argmax"
    if dim is None:
        xf = g.op.Reshape(x, g.MINUS_ONE)
        if keepdim and g.get_rank(x):
            res = g.op.Reshape(
                g.op.ArgMax(xf, keepdims=0),
                np.ones(g.get_rank(x), dtype=np.int64),
                outputs=outputs,
                name="argmax",
            )
        else:
            res = g.op.ArgMax(xf, keepdims=0, outputs=outputs, name="argmax")
    elif isinstance(dim, int):
        res = g.op.ArgMax(
            x, axis=dim, keepdims=1 if keepdim else 0, outputs=outputs, name="argmax"
        )
    else:
        raise RuntimeError(f"Unexpected type {type(dim)} for dim")
    if not sts:
        set_type_shape_reduce_op(g, res, x, int(keepdim), None if dim is None else (dim,))
        g.set_type(res, TensorProto.INT64)
    return res


def aten_argmin(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[int] = None,
    keepdim: bool = False,
) -> T:
    "argmin"
    if dim is None:
        xf = g.op.Reshape(x, g.MINUS_ONE)
        if keepdim and g.get_rank(x):
            res = g.op.Reshape(
                g.op.ArgMin(xf, keepdims=0),
                np.ones(g.get_rank(x), dtype=np.int64),
                outputs=outputs,
                name="argmin",
            )
        else:
            res = g.op.ArgMin(xf, keepdims=0, outputs=outputs, name="argmin")
    elif isinstance(dim, int):
        res = g.op.ArgMin(
            x, axis=dim, keepdims=1 if keepdim else 0, outputs=outputs, name="argmin"
        )
    else:
        raise RuntimeError(f"Unexpected type {type(dim)} for dim")
    if not sts:
        set_type_shape_reduce_op(g, res, x, int(keepdim), None if dim is None else (dim,))
        g.set_type(res, TensorProto.INT64)
    return res


def aten_argsort(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    descending: bool = False,
    stable: bool = False,
    name: str = "argsort",
):
    "argsort"
    n_elems = (
        g.op.Shape(x, start=dim, end=dim + 1, name=name)
        if dim >= 0
        else g.op.Shape(x, start=dim, name=name)
    )
    _value, indices = g.op.TopK(x, n_elems, axis=dim, largest=int(descending), name=name)
    res = g.op.Identity(indices, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=TensorProto.INT64)
    return res


def _aten_sort_impl(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    descending: bool = False,
    stable: bool = False,
    name: str = "sort",
) -> Tuple[T, T]:
    """This function maps sort to ONNX TopK and returns ``(values, indices)``.

    ONNX TopK has no stable-sort toggle, therefore *stable* is ignored.
    """
    del stable
    if len(outputs) == 1:
        outputs = [f"{outputs[0]}#0", f"{outputs[0]}#1"]
    assert len(outputs) == 2, f"sort not implemented for outputs={outputs}{g.get_debug_msg()}"
    n_elems = (
        g.op.Shape(x, start=dim, end=dim + 1, name=name)
        if dim >= 0
        else g.op.Shape(x, start=dim, name=name)
    )
    values, indices = g.op.TopK(
        x, n_elems, axis=dim, largest=int(descending), sorted=1, outputs=outputs, name=name
    )
    if not sts:
        set_type_shape_unary_op(g, values, x)
        set_type_shape_unary_op(g, indices, x, itype=TensorProto.INT64)
    return values, indices


def aten_sort(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    descending: bool = False,
    stable: bool = False,
    name: str = "sort",
) -> Tuple[T, T]:
    """Returns ``(values, indices)`` sorted along *dim* via ONNX TopK."""
    return _aten_sort_impl(
        g, sts, outputs, x, dim=dim, descending=descending, stable=stable, name=name
    )


def aten_sort_stable(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    stable: bool = False,
    dim: int = -1,
    descending: bool = False,
    name: str = "sort_stable",
) -> Tuple[T, T]:
    """This function returns ``(values, indices)`` sorted along *dim* via ONNX TopK.

    The stable flag is accepted for API compatibility but ignored.
    """
    return _aten_sort_impl(
        g, sts, outputs, x, dim=dim, descending=descending, stable=stable, name=name
    )


def aten_argwhere(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "argwhere",
) -> T:
    """
    Returns the indices where the input is non-zero,
    equivalent to ``nonzero(x, as_tuple=False)``.
    """
    return aten_nonzero(g, sts, outputs, x, name=name, as_tuple=False)


def aten_atleast_1d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "atleast_1d",
) -> T:
    """atleast_1d — Ensures the result has at least 1 dimension.

    A 0-D (scalar) tensor is unsqueezed to shape ``(1,)``.
    Tensors with rank >= 1 are returned unchanged.
    """
    if g.has_rank(x) and g.get_rank(x) == 0:
        res = g.op.UnsqueezeAnyOpset(x, np.array([0], dtype=np.int64), outputs=outputs, name=name)
        if not sts:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, (1,))
        return res
    res = g.op.Identity(x, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(res, g.get_shape(x))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_atleast_2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "atleast_2d",
) -> T:
    """atleast_2d — Ensures the result has at least 2 dimensions.

    * rank 0 → shape ``(1, 1)``
    * rank 1 → shape ``(1, n)``
    * rank >= 2 → unchanged
    """
    if g.has_rank(x):
        rank = g.get_rank(x)
        if rank == 0:
            cst = g.make_initializer("", np.array([1, 1], dtype=np.int64), source="atleast_2d.0")
            res = g.make_node("Reshape", [x, cst], outputs, name=name)
            if not sts:
                g.set_type(res, g.get_type(x))
                g.set_shape(res, (1, 1))
            return res
        if rank == 1:
            res = g.op.UnsqueezeAnyOpset(
                x, np.array([0], dtype=np.int64), outputs=outputs, name=name
            )
            if not sts:
                g.set_type(res, g.get_type(x))
                if g.has_shape(x):
                    n = g.get_shape(x)[0]
                    g.set_shape(res, (1, n))
                else:
                    g.set_rank(res, 2)
            return res
    res = g.op.Identity(x, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(res, g.get_shape(x))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_atleast_3d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "atleast_3d",
) -> T:
    """atleast_3d — Ensures the result has at least 3 dimensions.

    * rank 0 → shape ``(1, 1, 1)``
    * rank 1 → shape ``(1, n, 1)``
    * rank 2 → shape ``(m, n, 1)``
    * rank >= 3 → unchanged
    """
    if g.has_rank(x):
        rank = g.get_rank(x)
        if rank == 0:
            cst = g.make_initializer(
                "", np.array([1, 1, 1], dtype=np.int64), source="atleast_3d.0"
            )
            res = g.make_node("Reshape", [x, cst], outputs, name=name)
            if not sts:
                g.set_type(res, g.get_type(x))
                g.set_shape(res, (1, 1, 1))
            return res
        if rank == 1:
            if g.has_shape(x):
                n = g.get_shape(x)[0]
                if isinstance(n, int):
                    cst = g.make_initializer(
                        "", np.array([1, n, 1], dtype=np.int64), source="atleast_3d.1_static"
                    )
                    res = g.make_node("Reshape", [x, cst], outputs, name=name)
                    if not sts:
                        g.set_type(res, g.get_type(x))
                        g.set_shape(res, (1, n, 1))
                    return res
            else:
                n = None
            # dynamic n: build shape [1, n, 1] at runtime
            dim_n = g.op.Shape(x, start=0, end=1, name=name)
            shape_1n1 = g.op.Concat(
                g.make_initializer("", np.array([1], dtype=np.int64), source="atleast_3d.1_a"),
                dim_n,
                g.make_initializer("", np.array([1], dtype=np.int64), source="atleast_3d.1_b"),
                axis=0,
                name=name,
            )
            res = g.make_node("Reshape", [x, shape_1n1], outputs, name=name)
            if not sts:
                g.set_type(res, g.get_type(x))
                if n is not None:
                    g.set_shape(res, (1, n, 1))
                else:
                    g.set_rank(res, 3)
            return res
        if rank == 2:
            res = g.op.UnsqueezeAnyOpset(
                x, np.array([-1], dtype=np.int64), outputs=outputs, name=name
            )
            if not sts:
                g.set_type(res, g.get_type(x))
                if g.has_shape(x):
                    shape = g.get_shape(x)
                    g.set_shape(res, (*shape, 1))
                else:
                    g.set_rank(res, 3)
            return res
    res = g.op.Identity(x, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(res, g.get_shape(x))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_as_strided(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    size: List[int],
    stride: List[int],
    storage_offset: Optional[int] = None,
    name: str = "as_strided",
) -> T:
    "as_strided"
    if is_static_shape(size) and all_int(stride):
        n_elems = np.prod(size)
        indices = np.zeros(np.prod(size), dtype=np.int64)
        shape_c = [1]
        for r in reversed(size[1:]):
            shape_c.append(shape_c[-1] * r)
        shape_c = tuple(reversed(shape_c))
        for dim, dimc, strid in zip(size, shape_c, stride):
            i = ((np.arange(n_elems) // dimc) % dim) * strid
            indices += i
        if storage_offset:
            indices += storage_offset

        flat = g.op.Reshape(x, g.MINUS_ONE, name=name)
        g.set_type(flat, g.get_type(x))
        if g.has_shape(x) and is_static_shape(g.get_shape(x)):
            g.set_shape(flat, (int(np.prod(g.get_shape(x))),))
        new_values = g.op.Gather(flat, indices, name=name)
        g.set_type(new_values, g.get_type(x))
        g.set_shape(new_values, (int(np.prod(size)),))
        return g.op.Reshape(
            new_values, np.array(size, dtype=np.int64), name=name, outputs=outputs
        )

    raise AssertionError(
        f"The implementation is still incorrect, x={x!r}, "
        f"shape={g.get_shape(x)}, size={size}, "
        f"stride={stride}, storage_offset={storage_offset}{g.get_debug_msg()}"
    )

    import torch
    from torch.fx.experimental.proxy_tensor import maybe_disable_fake_tensor_mode

    assert g.has_shape(x), f"not implemented when shape of x is not known{g.get_debug_msg()}"
    shape = g.get_shape(x)
    n = np.prod(shape)
    indices = np.arange(n).reshape(shape)
    with maybe_disable_fake_tensor_mode():
        tindices = torch.tensor(indices)
        try:
            strided = torch.as_strided(tindices, size, stride, storage_offset)
        except RuntimeError as e:
            raise RuntimeError(
                f"error with as_strided, x={x!r}, shape={shape!r}, n={n}, "
                f"storage_offset={storage_offset}, "
                f"size={size}, stride={stride}: {e}{g.get_debug_msg()}"
            ) from e
        np_strided = strided.detach().numpy().ravel()

    flat = g.op.Reshape(x, g.MINUS_ONE, name=name)
    xflat = g.op.Gather(flat, np_strided.astype(np.int64), name=name)
    res = g.op.Reshape(xflat, np.array(size, dtype=np.int64), outputs=outputs, name=name)

    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_shape(res, tuple(size))
    return res


def aten_asin(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "asin"
    res = g.make_node("Asin", [x], outputs, name="asin")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_asinh(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "asinh"
    res = g.make_node("Asinh", [x], outputs, name="asinh")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_atan(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "atan"
    res = g.make_node("Atan", [x], outputs, name="atan")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_atan2(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    y: T,
    x: T,
    name: str = "atan2",
) -> T:
    """Computes element-wise two-argument arctangent atan2(y, x)."""
    assert g.has_type(y), f"Type missing for {y!r}{g.get_debug_msg()}"
    itype = g.get_type(y)
    np_dtype = tensor_dtype_to_np_dtype(itype)
    zero = np.array(0, dtype=np_dtype)
    one = np.array(1, dtype=np_dtype)
    pi = np.array(np.pi, dtype=np_dtype)
    pi_2 = np.array(np.pi / 2, dtype=np_dtype)

    # When x == 0, division by x is undefined; replace with 1 to avoid NaN in atan.
    x_is_zero = g.op.Equal(x, zero, name=name)
    safe_x = g.op.Where(x_is_zero, one, x, name=name)
    atan_base = g.op.Atan(g.op.Div(y, safe_x, name=name), name=name)

    # Quadrant correction for x < 0.
    x_lt_zero = g.op.Less(x, zero, name=name)
    y_lt_zero = g.op.Less(y, zero, name=name)
    correction = g.op.Where(y_lt_zero, g.op.Neg(pi, name=name), pi, name=name)
    result_x_neg = g.op.Add(atan_base, correction, name=name)

    # Special values when x == 0.
    y_gt_zero = g.op.Greater(y, zero, name=name)
    result_x_zero = g.op.Where(
        y_gt_zero,
        pi_2,
        g.op.Where(y_lt_zero, g.op.Neg(pi_2, name=name), zero, name=name),
        name=name,
    )

    res = g.op.Where(
        x_is_zero,
        result_x_zero,
        g.op.Where(x_lt_zero, result_x_neg, atan_base, name=name),
        name=name,
        outputs=outputs,
    )
    if not sts:
        set_type_shape_binary_op(g, res, y, x)
    return res


def aten_atanh(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "atanh"
    res = g.make_node("Atanh", [x], outputs, name="atanh")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_auto_functionalized(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    wrapped_func,
    *args: Sequence[T],
    **kwargs,
) -> T:
    "identity, calling a local function"
    assert all(
        isinstance(_, str) for _ in args
    ), f"Unexpected input types args={args}{g.get_debug_msg()}"
    assert all(
        isinstance(_, str) for _ in kwargs.values()
    ), f"Unexpected input types kwargs={kwargs}{g.get_debug_msg()}"

    full_name = str(wrapped_func)
    # something like OpOverload(op='mylib.numpy_sin', overload='default'
    spl = full_name.split("op='")[-1].split("',")[0].split(".")
    assert len(spl) == 2, (
        f"Unable to extract function name and domain name in {full_name!r}, "
        f"spl={spl}{g.get_debug_msg()}"
    )
    fdomain, fname = spl

    assert g.has_local_function(fname, domain=fdomain), (
        f"No local function {fname!r}, domain={fdomain!r}, "
        f"wrapped_func={wrapped_func!r}\n{g.pretty_text()}"
    )

    local_outputs = g.get_local_function_outputs(fname, domain=fdomain)
    if len(outputs) == len(local_outputs):
        return g.make_node(
            fname,
            args,
            outputs,
            name="auto_functionalized",
            domain=fdomain,
            doc_string="auto_functionalized-E",
        )
    assert len(outputs) == 1, (
        f"Unexpected outputs={outputs} but local_outputs={local_outputs} "
        f"for function {fdomain}:{fname!r}{g.get_debug_msg()}"
    )
    new_outputs = [f"{outputs[0]}#{i}" for i in range(len(local_outputs))]
    return g.make_node(fname, args, new_outputs, name="auto_functionalized-N", domain=fdomain)


def _adjust_attributes_of_avg_pool(
    expand_size: int,
    kernel_size: Union[Sequence[int], int],
    stride: Union[Sequence[int], int],
    padding: Union[Sequence[int], int],
) -> Tuple[Sequence[int], Sequence[int], Sequence[int]]:
    """Adjust attributes of avg_pool to match ONNX specification."""

    kernel_shape = [kernel_size] * expand_size if isinstance(kernel_size, int) else kernel_size

    if isinstance(padding, int):
        pads = [padding] * expand_size * 2
    elif len(padding) == 1:
        pads = padding * expand_size * 2
    elif len(padding) == 2:
        pads = padding * expand_size
    else:
        pads = padding * 2

    if isinstance(stride, int):
        strides = [stride] * expand_size
    elif not stride:
        strides = kernel_shape
    else:
        strides = stride

    return (kernel_shape, strides, pads)


def _make_avg_pool(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: Optional[List[str]],
    x: T,
    expand_size: int,
    kernel_shape: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    ceil_mode: bool,
    count_include_pad: bool,
    name: str,
) -> T:
    """Emit an ONNX AveragePool, working around the opset<19 mismatch where
    AveragePool with ``ceil_mode=1`` and ``count_include_pad=1`` includes the
    extra padding inserted by ``ceil_mode`` in the averaging denominator,
    while PyTorch ``avg_poolNd`` does not.

    For opset<19 with both flags enabled, we replace the AveragePool by

        data_avg = AveragePool(Pad(x, pads, 0), pads=0, cip=1, ceil_mode=1)
        mask_avg = AveragePool(OnesLike(padded_x),  pads=0, cip=1, ceil_mode=1)
        result   = data_avg / mask_avg

    The two ``AveragePool`` operators share the same denominator (``k**N``) at
    every position, so the ratio reduces to ``sum_of_values / count_of_cells``,
    where ``count_of_cells`` is the number of in-input-plus-original-padding
    cells inside each window (ceil-induced padding contributes zero to both
    numerator and the mask, so it is correctly excluded). This matches the
    PyTorch semantics regardless of any ``Pad`` + ``AveragePool`` fusion ORT
    may perform, because the fusion is mathematically a no-op when
    ``count_include_pad=1``.
    """
    needs_workaround = ceil_mode and count_include_pad and g.main_opset < 19

    if not needs_workaround:
        result = g.op.AveragePool(
            x,
            ceil_mode=1 if ceil_mode else 0,
            count_include_pad=1 if count_include_pad else 0,
            kernel_shape=list(kernel_shape),
            pads=list(pads),
            strides=list(strides),
            outputs=outputs,
            name=name,
        )
        if not sts:
            g.set_type(result, g.get_type(x))
            g.set_rank(result, g.get_rank(x))
        return result

    # Pre-pad the data with zeros if the user requested any padding, so that
    # the original padding becomes part of the input (always counted) and
    # only the ceil-induced padding remains as "real" pads for AveragePool.
    has_orig_pads = any(p != 0 for p in pads)
    if has_orig_pads:
        rank = expand_size + 2
        onnx_pads = [0] * rank * 2
        for i in range(expand_size):
            onnx_pads[2 + i] = pads[i]
            onnx_pads[rank + 2 + i] = pads[expand_size + i]
        padded_x = g.op.Pad(x, np.array(onnx_pads, dtype=np.int64), name=name)
    else:
        padded_x = x

    avg_pads = [0] * (expand_size * 2)
    data_avg = g.op.AveragePool(
        padded_x,
        ceil_mode=1,
        count_include_pad=1,
        kernel_shape=list(kernel_shape),
        pads=avg_pads,
        strides=list(strides),
        name=name,
    )
    g.set_type(data_avg, g.get_type(x))
    g.set_rank(data_avg, g.get_rank(x))

    # Build a mask with the same shape as ``padded_x`` whose values are 1.0
    # over the in-input-plus-original-padding region. ``ConstantOfShape``
    # cannot be fused with AveragePool, so the denominator path is robust.
    itype = g.get_type(x)
    np_dtype = tensor_dtype_to_np_dtype(itype) if itype else np.float32
    one_tensor = onh.from_array(np.array([1], dtype=np_dtype))
    shape_padded = g.op.Shape(padded_x, name=name)
    g.set_type(shape_padded, TensorProto.INT64)
    g.set_rank(shape_padded, 1)
    mask = g.op.ConstantOfShape(shape_padded, value=one_tensor, name=name)
    g.set_type(mask, itype or TensorProto.FLOAT)
    g.set_rank(mask, g.get_rank(x))
    mask_avg = g.op.AveragePool(
        mask,
        ceil_mode=1,
        count_include_pad=1,
        kernel_shape=list(kernel_shape),
        pads=avg_pads,
        strides=list(strides),
        name=name,
    )
    g.set_type(mask_avg, itype or TensorProto.FLOAT)
    g.set_rank(mask_avg, g.get_rank(x))

    result = g.op.Div(data_avg, mask_avg, outputs=outputs, name=name)

    if not sts:
        g.set_type(result, g.get_type(x))
        g.set_rank(result, g.get_rank(x))

    return result


def aten_avg_pool2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int] = (),
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: Optional[int] = None,
    name: str = "avg_pool2d",
) -> T:
    """Converts 2-D average pooling for batched and unbatched inputs."""
    assert divisor_override is None, (
        f"avg_pool2d not implemented for divisor_override="
        f"{divisor_override}{g.get_debug_msg()}"
    )

    expand_size = 2

    kernel_shape, strides, pads = _adjust_attributes_of_avg_pool(
        expand_size, kernel_size, stride, padding
    )

    unbatched = g.has_rank(x) and g.get_rank(x) == 3
    if unbatched:
        x = g.op.UnsqueezeAnyOpset(x, g.ZERO, name=name)

    result = _make_avg_pool(
        g,
        sts,
        None if unbatched else outputs,
        x,
        expand_size,
        kernel_shape,
        strides,
        pads,
        ceil_mode,
        count_include_pad,
        name,
    )
    if unbatched:
        return g.op.SqueezeAnyOpset(result, g.ZERO, outputs=outputs, name=name)
    return result


def aten_avg_pool3d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int] = (),
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: Optional[int] = None,
    name: str = "avg_pool3d",
) -> T:
    "AveragePool"
    assert divisor_override is None, (
        f"avg_pool3d not implemented for divisor_override="
        f"{divisor_override}{g.get_debug_msg()}"
    )

    expand_size = 3

    kernel_shape, strides, pads = _adjust_attributes_of_avg_pool(
        expand_size, kernel_size, stride, padding
    )

    return _make_avg_pool(
        g,
        sts,
        outputs,
        x,
        expand_size,
        kernel_shape,
        strides,
        pads,
        ceil_mode,
        count_include_pad,
        name,
    )


def aten_avg_pool2d_backward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    x: T,
    kernel_size: Sequence[int] = (),
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: Optional[int] = None,
    **kwargs,
) -> T:
    "AveragePoolGrad (not a standard onnx operator)"
    assert divisor_override is None, (
        f"avg_pool2d_backward not implemented for divisor_override="
        f"{divisor_override}{g.get_debug_msg()}"
    )
    assert (
        not kwargs
    ), f"avg_pool2d_backward not implemented for kwargs={kwargs}{g.get_debug_msg()}"

    expand_size = 2

    kernel_shape, strides, pads = _adjust_attributes_of_avg_pool(
        expand_size, kernel_size, stride, padding
    )

    grad = g.make_node(
        "AveragePoolGrad",
        grad_output,
        auto_pad="NOTSET",
        ceil_mode=1 if ceil_mode else 0,
        count_include_pad=1 if count_include_pad else 0,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
        outputs=outputs,
        # domain="com.microsoft",
        name="avg_pool2d_backward",
    )

    # It is an average, so x is not used to compute the gradient.
    # result = g.op.Add(x, grad, name="avg_pool2d_backward", outputs=outputs)
    if not sts:
        g.set_type(grad, g.get_type(x))
        g.set_rank(grad, g.get_rank(x))
    return grad


def aten_baddbmm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    batch1: T,
    batch2: T,
    beta: Optional[T] = None,
    alpha: Optional[T] = None,
    name: str = "baddbmm",
) -> T:
    """baddbmm"""
    assert g.has_type(x), f"baddbmm: type is unknown for {x!r}{g.get_debug_msg()}"
    assert alpha is None or isinstance(
        alpha, (float, int)
    ), f"baddbmmnexpected type {type(alpha)} for alpha{g.get_debug_msg()}"
    assert beta is None or isinstance(
        beta, (float, int)
    ), f"baddbmmnexpected type {type(beta)} for alpha{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    batch_mul = g.op.MatMul(batch1, batch2, name=name)
    mul_a = (
        batch_mul
        if alpha is None
        else g.op.Mul(batch_mul, np.array([alpha], dtype=dtype), name=name)
    )
    mul_b = x if alpha is None else g.op.Mul(x, np.array([beta], dtype=dtype), name=name)
    res = g.op.Add(mul_a, mul_b, name=name)
    return res


def aten_bilinear(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input1: T,
    input2: T,
    weight: T,
    bias: Optional[T] = None,
    name: str = "bilinear",
) -> T:
    """Computes the bilinear form.

    Computes ``output[..., k] = Σ_{i,j} input1[..., i] * weight[k, i, j] * input2[..., j]``.

    Args:
        g: graph builder
        sts: optional shape/type information
        outputs: output names
        input1: first input tensor of shape (..., H1)
        input2: second input tensor of shape (..., H2)
        weight: weight tensor of shape (out, H1, H2)
        bias: optional bias tensor of shape (out,)
        name: node name prefix

    Returns:
        Returns the output tensor of shape (..., out).
    """
    # Implements the bilinear transform using matmul and reshape:
    #   weight: (out, H1, H2) -transpose-> (H1, out, H2) -reshape-> (H1, out*H2)
    #   x1_w:  input1 @ weight_r            -> (..., out*H2)
    #   x1_w_r: reshape x1_w               -> (..., out, H2)
    #   output: (x1_w_r * unsqueeze(input2, -2)).sum(-1) -> (..., out)
    weight_shape = g.op.Shape(weight, name=name)
    out_dim = g.op.Gather(weight_shape, np.array(0, dtype=np.int64), name=name)
    h2_dim = g.op.Gather(weight_shape, np.array(2, dtype=np.int64), name=name)
    out_x_h2 = g.op.Mul(out_dim, h2_dim, name=name)
    h1_shape = g.op.Slice(
        weight_shape, np.array([1], dtype=np.int64), np.array([2], dtype=np.int64), name=name
    )

    # Transpose weight: (out, H1, H2) -> (H1, out, H2)
    weight_t = g.op.Transpose(weight, perm=[1, 0, 2], name=name)

    # Reshape weight: (H1, out, H2) -> (H1, out*H2)
    new_weight_shape = g.op.Concat(
        h1_shape,
        g.op.Unsqueeze(out_x_h2, np.array([0], dtype=np.int64), name=name),
        axis=0,
        name=name,
    )
    weight_r = g.op.Reshape(weight_t, new_weight_shape, name=name)

    # x1_w = input1 @ weight_r -> (..., out*H2)
    x1_w = g.op.MatMul(input1, weight_r, name=name)

    # Reshape x1_w: (..., out*H2) -> (..., out, H2)
    input1_shape = g.op.Shape(input1, name=name)
    batch_shape = g.op.Slice(
        input1_shape, np.array([0], dtype=np.int64), np.array([-1], dtype=np.int64), name=name
    )
    x1_w_shape = g.op.Concat(
        batch_shape,
        g.op.Unsqueeze(out_dim, np.array([0], dtype=np.int64), name=name),
        g.op.Unsqueeze(h2_dim, np.array([0], dtype=np.int64), name=name),
        axis=0,
        name=name,
    )
    x1_w_r = g.op.Reshape(x1_w, x1_w_shape, name=name)

    # Unsqueeze input2: (..., H2) -> (..., 1, H2)
    input2_e = g.op.Unsqueeze(input2, np.array([-2], dtype=np.int64), name=name)

    # Element-wise multiply and reduce: (..., out, H2) * (..., 1, H2) -> sum -> (..., out)
    mul_result = g.op.Mul(x1_w_r, input2_e, name=name)
    if bias is not None:
        reduced = g.op.ReduceSum(
            mul_result, np.array([-1], dtype=np.int64), keepdims=0, name=name
        )
        res = g.op.Add(reduced, bias, outputs=outputs, name=name)
    else:
        res = g.op.ReduceSum(
            mul_result, np.array([-1], dtype=np.int64), keepdims=0, outputs=outputs, name=name
        )
    if not sts:
        if g.has_type(input1):
            g.set_type(res, g.get_type(input1))
        if g.has_shape(input1) and g.has_shape(weight):
            i1_shape = g.get_shape(input1)
            w_shape = g.get_shape(weight)
            g.set_shape(res, (*i1_shape[:-1], w_shape[0]))
        elif g.has_rank(input1):
            g.set_rank(res, g.get_rank(input1))
    return res


def aten_binary_cross_entropy(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    weight: Optional[T] = None,
    reduction: int = Reduction.MEAN.value,
    size_average: Optional[bool] = None,
    reduce: Optional[bool] = None,
    name: str = "binary_cross_entropy",
) -> T:
    """binary_cross_entropy

    Computes ``-[target * log(x) + (1 - target) * log(1 - x)]`` then applies *weight*
    and *reduction*.

    *size_average* and *reduce* are deprecated legacy arguments.  When present
    they are mapped to the *reduction* enum value following PyTorch semantics.
    """
    # Handle deprecated size_average / reduce kwargs.
    if size_average is not None or reduce is not None:
        _size_average = True if size_average is None else size_average
        _reduce = True if reduce is None else reduce
        if not _reduce:
            reduction = Reduction.NONE.value
        elif _size_average:
            reduction = Reduction.MEAN.value
        else:
            reduction = Reduction.SUM.value
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    eps = np.array([1e-12], dtype=dtype)
    # Clamp x to avoid log(0): log(max(x, eps)) and log(max(1-x, eps))
    log_x = g.op.Log(g.op.Clip(x, eps, name=name), name=name)
    one_minus_x = g.op.Sub(np.array([1.0], dtype=dtype), x, name=name)
    log_1mx = g.op.Log(g.op.Clip(one_minus_x, eps, name=name), name=name)
    one_minus_target = g.op.Sub(np.array([1.0], dtype=dtype), target, name=name)
    term1 = g.op.Mul(target, log_x, name=name)
    term2 = g.op.Mul(one_minus_target, log_1mx, name=name)
    loss_elem = g.op.Neg(g.op.Add(term1, term2, name=name), name=name)
    if weight is not None:
        loss_elem = g.op.Mul(loss_elem, weight, name=name)
    if reduction in (Reduction.MEAN.value, "mean"):
        res = g.op.ReduceMeanAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.SUM.value, "sum"):
        res = g.op.ReduceSumAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.NONE.value, "none"):
        res = g.op.Identity(loss_elem, name=name, outputs=outputs)
    else:
        raise NotImplementedError(
            f"binary_cross_entropy with reduction={reduction!r} is not implemented"
            f"{g.get_debug_msg()}"
        )
    if not sts:
        if reduction in (Reduction.NONE.value, "none"):
            set_type_shape_unary_op(g, res, x)
        else:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, ())
    return res


def aten_binary_cross_entropy_with_logits(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    weight: Optional[T] = None,
    pos_weight: Optional[T] = None,
    reduction: int = Reduction.MEAN.value,
    size_average: Optional[bool] = None,
    reduce: Optional[bool] = None,
    name: str = "binary_cross_entropy_with_logits",
) -> T:
    """binary_cross_entropy_with_logits

    Numerically stable formula:
    ``max(x, 0) - x * target + log(1 + exp(-abs(x)))``.
    When *pos_weight* is given, the positive term is scaled.

    *size_average* and *reduce* are deprecated legacy arguments.  When present
    they are mapped to the *reduction* enum value following PyTorch semantics.
    """
    # Handle deprecated size_average / reduce kwargs.
    if size_average is not None or reduce is not None:
        _size_average = True if size_average is None else size_average
        _reduce = True if reduce is None else reduce
        if not _reduce:
            reduction = Reduction.NONE.value
        elif _size_average:
            reduction = Reduction.MEAN.value
        else:
            reduction = Reduction.SUM.value
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    one = np.array([1.0], dtype=dtype)
    relu_x = g.op.Relu(x, name=name)
    if pos_weight is not None:
        # loss = (1 - target) * x + (1 + (pos_weight - 1) * target) * log(1 + exp(-|x|))
        log_weight = g.op.Add(
            one, g.op.Mul(g.op.Sub(pos_weight, one, name=name), target, name=name), name=name
        )
        neg_abs_x = g.op.Neg(g.op.Abs(x, name=name), name=name)
        log_arg = g.op.Add(one, g.op.Exp(neg_abs_x, name=name), name=name)
        log_term = g.op.Mul(log_weight, g.op.Log(log_arg, name=name), name=name)
        loss_elem = g.op.Add(
            g.op.Sub(relu_x, g.op.Mul(x, target, name=name), name=name), log_term, name=name
        )
    else:
        log_term = g.op.Log(
            g.op.Add(
                one, g.op.Exp(g.op.Neg(g.op.Abs(x, name=name), name=name), name=name), name=name
            ),
            name=name,
        )
        loss_elem = g.op.Add(
            g.op.Sub(relu_x, g.op.Mul(x, target, name=name), name=name), log_term, name=name
        )
    if weight is not None:
        loss_elem = g.op.Mul(loss_elem, weight, name=name)
    if reduction in (Reduction.MEAN.value, "mean"):
        res = g.op.ReduceMeanAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.SUM.value, "sum"):
        res = g.op.ReduceSumAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.NONE.value, "none"):
        res = g.op.Identity(loss_elem, name=name, outputs=outputs)
    else:
        raise NotImplementedError(
            f"binary_cross_entropy_with_logits with reduction={reduction!r} is not implemented"
            f"{g.get_debug_msg()}"
        )
    if not sts:
        if reduction in (Reduction.NONE.value, "none"):
            set_type_shape_unary_op(g, res, x)
        else:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, ())
    return res


def aten_bitwise_not(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "bitwise_not",
) -> T:
    "bitwise not"
    if g.get_type(x) == TensorProto.BOOL:
        res = g.op.Not(x, outputs=outputs, name=name)
    else:
        res = g.op.BitwiseNot(x, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_invert(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "invert"
) -> T:
    "bitwise invert"
    return aten_bitwise_not(g, sts, outputs, x, name=name)


def aten_adaptive_avg_pool1d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: Tuple[int, ...],
    name="aten.adaptive_avg_pool1d",
):
    """adaptative AvgPool"""
    return _aten_adaptive_avg_poolnd(g, sts, outputs, x, output_size, d=1, name=name)


def aten_adaptive_avg_pool2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: Tuple[int, ...],
    name="aten.adaptive_avg_pool2d",
):
    """adaptative AvgPool"""
    return _aten_adaptive_avg_poolnd(g, sts, outputs, x, output_size, d=2, name=name)


def aten__adaptive_avg_pool2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: Tuple[int, ...],
    name="aten._adaptive_avg_pool2d",
):
    """adaptative AvgPool"""
    return _aten_adaptive_avg_poolnd(g, sts, outputs, x, output_size, d=2, name=name)


def aten_adaptive_avg_pool3d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: Tuple[int, ...],
    name="aten.adaptive_avg_pool3d",
):
    """adaptative AvgPool"""
    return _aten_adaptive_avg_poolnd(g, sts, outputs, x, output_size, d=3, name=name)


def _aten_adaptive_avg_poolnd(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: Tuple[int, ...],
    d: int,
    name="aten.adaptive_avg_poolnd",
):
    """adaptative AvgPool"""
    assert (
        len(output_size) == d
    ), f"Dimension mismatch between d={2} and output_size={output_size}{g.get_debug_msg()}"
    if output_size == [1] * len(output_size):
        res = g.op.GlobalAveragePool(x, outputs=outputs, name=name)
        if not sts:
            g.set_type(res, g.get_type(x))
            if g.has_shape(x):
                shape = g.get_shape(x)
                new_shape = (*shape[:-d], *output_size)
                g.set_shape(res, new_shape)
            elif g.has_rank(x):
                rk = g.get_rank(x)
                g.get_shape(res, rk)
        return res

    shape = g.get_shape(x) if g.has_shape(x) else None

    if (
        d == 2
        and shape is not None
        and is_static_shape(shape[-d:])
        and shape[-2] % output_size[-2] == 0
        and shape[-1] % output_size[-1] == 0
    ):
        # Optimization coming from pytorch decomposition
        stride = tuple(i // o for i, o in zip(shape[-2:], output_size))
        kernel = tuple(i - (o - 1) * s for i, o, s in zip(shape[-2:], output_size, stride))
        return aten_avg_pool2d(g, sts, outputs, x, kernel_size=kernel, stride=stride, name=name)

    raise AssertionError(
        f"_aten_adaptive_avg_poolnd (d={d}, output_size={output_size}, "
        f"input_shape={g.get_shape(x) if g.has_shape(x) else '?'}) "
        f"not yet implemented{g.get_debug_msg()}"
    )


def aten_bitwise_and(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_and",
) -> T:
    "bitwise and"
    if g.get_type(x) == TensorProto.BOOL and g.get_type(y) == TensorProto.BOOL:
        x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
        res = g.op.And(x, y, outputs=outputs, name=name)
        if not sts:
            set_type_shape_binary_op(g, outputs[0], x, y)
        return res

    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    res = g.op.BitwiseAnd(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_bitwise_and_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_and",
) -> T:
    "bitwise and"
    return aten_bitwise_and(g, sts, outputs, x, y, name=name)


def aten_bitwise_and_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_and_Scalar",
) -> T:
    "bitwise and"
    return aten_bitwise_and(g, sts, outputs, x, y, name=name)


def aten_bitwise_and__Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_and__Tensor",
) -> T:
    "bitwise and"
    # The fx graph is using the output, the modified inplace input.
    return aten_bitwise_and_Tensor(g, sts, outputs, x, y, name=name)


def aten_bitwise_or(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_or",
) -> T:
    "bitwise or"
    if g.get_type(x) == TensorProto.BOOL and g.get_type(y) == TensorProto.BOOL:
        x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
        res = g.op.Or(x, y, outputs=outputs, name=name)
        if not sts:
            set_type_shape_binary_op(g, outputs[0], x, y)
        return res

    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    res = g.op.BitwiseOr(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_bitwise_or_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_or_Tensor",
) -> T:
    "bitwise or"
    return aten_bitwise_or(g, sts, outputs, x, y, name=name)


def aten_bitwise_or_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_or_Scalar",
) -> T:
    "bitwise or"
    return aten_bitwise_or(g, sts, outputs, x, y, name=name)


def aten_bitwise_or__Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_or__Tensor",
) -> T:
    "bitwise or"
    # The fx graph is using the output, the modified inplace input.
    return aten_bitwise_or_Tensor(g, sts, outputs, x, y, name=name)


def aten_bitwise_xor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_xor",
) -> T:
    "bitwise xor"
    if g.get_type(x) == TensorProto.BOOL and g.get_type(y) == TensorProto.BOOL:
        x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
        res = g.op.Xor(x, y, outputs=outputs, name=name)
        if not sts:
            set_type_shape_binary_op(g, outputs[0], x, y)
        return res

    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    res = g.op.BitwiseXor(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_bitwise_xor_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_xor_Tensor",
) -> T:
    "bitwise xor"
    return aten_bitwise_xor(g, sts, outputs, x, y, name=name)


def aten_bitwise_xor__Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_xor__Tensor",
) -> T:
    "bitwise xor"
    # The fx graph is using the output, the modified inplace input.
    return aten_bitwise_xor_Tensor(g, sts, outputs, x, y, name=name)


def _is_signed_integer_type(itype: int) -> bool:
    return itype in {TensorProto.INT8, TensorProto.INT16, TensorProto.INT32, TensorProto.INT64}


def _make_shift_factor(g: GraphBuilder, x: T, y: T, name: str) -> Tuple[T, int]:
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    factor = g.op.Pow(np.array(2, dtype=dtype), y, name=name)
    if g.has_shape(y):
        g.set_shape(factor, g.get_shape(y), allow_zero=0 in g.get_shape(y))
    elif g.has_rank(y):
        g.set_rank(factor, g.get_rank(y))
    g.set_type(factor, itype)
    return factor, itype


def aten_bitwise_left_shift(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_left_shift",
) -> T:
    "bitwise left shift"
    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    if _is_signed_integer_type(g.get_type(x)):
        factor, _ = _make_shift_factor(g, x, y, name=name)
        res = g.op.Mul(x, factor, outputs=outputs, name=name)
    else:
        res = g.op.BitShift(x, y, direction="LEFT", outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_bitwise_left_shift_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_left_shift_Tensor",
) -> T:
    "bitwise left shift"
    return aten_bitwise_left_shift(g, sts, outputs, x, y, name=name)


def aten_bitwise_left_shift_Tensor_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_left_shift_Tensor_Scalar",
) -> T:
    "bitwise left shift"
    return aten_bitwise_left_shift(g, sts, outputs, x, y, name=name)


def aten_bitwise_right_shift(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_right_shift",
) -> T:
    "bitwise right shift"
    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    if _is_signed_integer_type(g.get_type(x)):
        factor, itype = _make_shift_factor(g, x, y, name=name)
        div = g.op.Div(x, factor, name=name)
        prod = g.op.Mul(div, factor, name=name)
        rem = g.op.Sub(x, prod, name=name)
        zero = np.array(0, dtype=tensor_dtype_to_np_dtype(itype))
        neg = g.op.Less(x, zero, name=name)
        rem_nz = g.op.Not(g.op.Equal(rem, zero, name=name), name=name)
        correction = g.op.Cast(g.op.And(neg, rem_nz, name=name), to=itype, name=name)
        res = g.op.Sub(div, correction, outputs=outputs, name=name)
    else:
        res = g.op.BitShift(x, y, direction="RIGHT", outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_bitwise_right_shift_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_right_shift_Tensor",
) -> T:
    "bitwise right shift"
    return aten_bitwise_right_shift(g, sts, outputs, x, y, name=name)


def aten_bitwise_right_shift_Tensor_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "bitwise_right_shift_Tensor_Scalar",
) -> T:
    "bitwise right shift"
    return aten_bitwise_right_shift(g, sts, outputs, x, y, name=name)


def aten___lshift___Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__lshift___Tensor",
) -> T:
    "left shift"
    return aten_bitwise_left_shift(g, sts, outputs, x, y, name=name)


def aten___lshift___Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__lshift___Scalar",
) -> T:
    "left shift"
    return aten_bitwise_left_shift(g, sts, outputs, x, y, name=name)


def aten___rshift___Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__rshift___Tensor",
) -> T:
    "right shift"
    return aten_bitwise_right_shift(g, sts, outputs, x, y, name=name)


def aten___rshift___Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "__rshift___Scalar",
) -> T:
    "right shift"
    return aten_bitwise_right_shift(g, sts, outputs, x, y, name=name)


def aten_block_diag(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], *tensors: T
) -> T:
    """Creates a block diagonal matrix from the provided tensors.

    Each input is normalised to 2-D (0-D scalars become ``[1, 1]``, 1-D
    vectors of length ``n`` become ``[1, n]``) and then placed on the
    diagonal of the output 2-D matrix.

    The function handles two FX graph representations of
    ``aten::block_diag``:

    - ``torch.export.export`` lowers to ``aten.block_diag.default`` whose
      schema is ``Tensor[] tensors``, so the interpreter passes a single
      ``list`` argument; in that case ``tensors`` is a 1-tuple containing
      the list.
    - The ``CustomTracer`` path keeps the Python-level
      ``torch.block_diag(x, t1, t2, ...)`` call intact, so each tensor
      name arrives as a separate positional argument.

    Both forms are normalised to a flat sequence of tensor names.
    """
    _name = "block_diag"
    if len(tensors) == 1 and isinstance(tensors[0], list):
        tensors = tensors[0]
    assert len(tensors) > 0, f"block_diag: empty tensor list{g.get_debug_msg()}"
    assert all(
        g.has_type(t) for t in tensors
    ), f"block_diag: missing type for at least one tensor{g.get_debug_msg()}"
    itype = g.get_type(tensors[0])

    # Normalise every input to 2-D.
    mats = []
    for t in tensors:
        rank = g.get_rank(t) if g.has_rank(t) else None
        if rank == 0:
            m = g.op.Reshape(t, np.array([1, 1], dtype=np.int64), name=_name)
        elif rank == 1:
            m = g.op.UnsqueezeAnyOpset(t, np.array([0], dtype=np.int64), name=_name)
        else:
            m = t
        mats.append(m)

    if len(mats) == 1:
        res = g.op.Identity(mats[0], outputs=outputs, name=_name)
        if not sts:
            g.set_type(res, itype)
            g.set_rank(res, 2)
        return res

    # Compute per-tensor shape tensors as 1-D INT64 tensors of shape [1].
    row_sizes = [g.op.Shape(m, start=0, end=1, name=_name) for m in mats]
    col_sizes = [g.op.Shape(m, start=1, end=2, name=_name) for m in mats]

    # Total rows and columns (shape [1]).
    total_rows = g.op.ReduceSumAnyOpset(
        g.op.Concat(*row_sizes, axis=0, name=_name), keepdims=1, name=_name
    )
    total_cols = g.op.ReduceSumAnyOpset(
        g.op.Concat(*col_sizes, axis=0, name=_name), keepdims=1, name=_name
    )

    # Pad each 2-D matrix to [total_rows, total_cols] and sum the results.
    # Running cumulative offsets start at [0].
    row_before: Any = g.ZERO
    col_before: Any = g.ZERO
    padded = []
    for m, row_size, col_size in zip(mats, row_sizes, col_sizes):
        row_after = g.op.Sub(g.op.Sub(total_rows, row_before, name=_name), row_size, name=_name)
        col_after = g.op.Sub(g.op.Sub(total_cols, col_before, name=_name), col_size, name=_name)
        pads = g.op.Concat(row_before, col_before, row_after, col_after, axis=0, name=_name)
        padded.append(g.op.Pad(m, pads, name=_name))
        row_before = g.op.Add(row_before, row_size, name=_name)
        col_before = g.op.Add(col_before, col_size, name=_name)

    # Sum the padded (non-overlapping) blocks.
    res = padded[0]
    for p in padded[1:]:
        res = g.op.Add(res, p, name=_name)
    res = g.op.Identity(res, outputs=outputs, name=_name)
    if not sts:
        g.set_type(res, itype)
        # Set the exact output shape when all normalised shapes are static.
        if all(g.has_shape(m) and is_static_shape(g.get_shape(m)) for m in mats):
            total_r_val = sum(g.get_shape(m)[0] for m in mats)
            total_c_val = sum(g.get_shape(m)[1] for m in mats)
            g.set_shape(res, (total_r_val, total_c_val))
        else:
            g.set_rank(res, 2)
    return res


def aten_bmm(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T) -> T:
    "bmm"
    assert g.get_type(x) == g.get_type(y), (
        f"type mismatch between {x!r}:{g.get_type(x)} and "
        f"{y!r}:{g.get_type(y)}{g.get_debug_msg()}"
    )
    res = g.op.MatMul(x, y, outputs=outputs, name="bmm")
    if not sts:
        set_type_shape_matmul(g, res, x, y)
    return res


def aten_broadcast_tensors(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    tensors: List[str],
    name: str = "broadcast_tensors",
) -> List[T]:
    "reshape into same shapes"
    assert (
        len(tensors) > 1
    ), f"This function should be removed as tensors={tensors!r}{g.get_debug_msg()}"
    assert all(
        g.has_type(t) for t in tensors
    ), f"One tensors in {tensors!r} has no type.{g.get_debug_msg()}"
    assert (
        len(outputs) == 1
    ), f"Mismatch between tensors={tensors} and outputs={outputs}{g.get_debug_msg()}"
    # Use #-indexed sub-outputs so that downstream getitem nodes can find
    # each broadcast tensor by name (f"{outputs[0]}#{i}").  This also lets
    # _set_shape_and_type detect a list result via r[0].endswith("#0").
    sub_outputs = [f"{outputs[0]}#{i}" for i in range(len(tensors))]
    if all((g.has_shape(t) and is_static_shape(g.get_shape(t))) for t in tensors):
        shapes = [g.get_shape(t) for t in tensors]
        if len(tensors) == 2:
            new_shape = broadcast_shape(*shapes, graph_builder=g)
            if new_shape == ():
                # Both tensors are scalars; broadcast is a no-op — use Identity.
                new_tensors = [
                    g.op.Identity(t, outputs=[o], name=f"{name}_{i}")
                    for i, (t, o) in enumerate(zip(tensors, sub_outputs))
                ]
            else:
                np_shape = np.array(new_shape, dtype=np.int64)
                new_tensors = [
                    g.op.Reshape(t, np_shape, outputs=[o], name=f"{name}_{i}")
                    for i, (t, o) in enumerate(zip(tensors, sub_outputs))
                ]
            if not sts:
                for nt in new_tensors:
                    g.set_type(nt, g.get_type(tensors[0]))
                    g.set_shape(nt, new_shape)
            return tuple(new_tensors)
        raise NotImplementedError(
            f"broadcast_tensors applies on more than 2 tensors {tensors!r}{g.get_debug_msg()}"
        )
    raise NotImplementedError(
        f"broadcast_tensors: at least one shape is dynamic in {tensors!r}{g.get_debug_msg()}"
    )


def aten_bucketize_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    boundaries: T,
    right: bool = False,
    out_int32: bool = False,
    name: str = "bucketize",
) -> T:
    "bucketize"
    tu = g.op.UnsqueezeAnyOpset(x, g.MINUS_ONE, name=name)
    cmp = (
        g.op.GreaterOrEqual(tu, boundaries, name=name)
        if right
        else g.op.Greater(tu, boundaries, name=name)
    )
    itype = TensorProto.INT32 if out_int32 else TensorProto.INT64
    res = g.op.ReduceSumAnyOpset(
        g.op.Cast(cmp, to=itype, name=name), g.MINUS_ONE, outputs=outputs, name=name, keepdims=0
    )
    if not sts:
        set_type_shape_unary_op(g, res, x, dtype=itype)
    return res


def aten_bincount(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weights: Optional[T] = None,
    minlength: int = 0,
    name: str = "bincount",
) -> T:
    """Converts ``aten.bincount`` to ONNX.

    Uses ScatterElements with reduction="add" instead of OneHot+ReduceSum to
    avoid the O(N × depth) memory overhead of the one-hot matrix for large
    depth values (e.g. large vocabularies).
    """
    assert (
        isinstance(minlength, int) and minlength >= 0
    ), f"minlength must be a non-negative integer, got {minlength!r}{g.get_debug_msg()}"
    assert weights is None, f"weights is not supported for bincount{g.get_debug_msg()}"
    assert g.has_type(x), f"Type must be known for {x!r}{g.get_debug_msg()}"
    x64 = (
        x if g.get_type(x) == TensorProto.INT64 else g.op.Cast(x, to=TensorProto.INT64, name=name)
    )
    flat = g.op.Reshape(x64, g.MINUS_ONE, name=name)
    # Appends a 0 so ReduceMax is defined even when ``flat`` is empty.  The
    # sentinel only determines the output size and never contributes to counts.
    max_x = g.op.UnsqueezeAnyOpset(
        g.op.ReduceMax(
            g.op.Concat(flat, np.array([0], dtype=np.int64), axis=0, name=name),
            keepdims=0,
            name=name,
        ),
        np.array([0], dtype=np.int64),
        name=name,
    )
    # Multiply by a non-empty flag so an empty input yields depth 0 instead
    # of 1 (the 0-sentinel would otherwise make max_x == 0, giving depth 1).
    non_empty = g.op.UnsqueezeAnyOpset(
        g.op.Cast(
            g.op.Greater(g.op.Size(flat, name=name), np.array(0, dtype=np.int64), name=name),
            to=TensorProto.INT64,
            name=name,
        ),
        np.array([0], dtype=np.int64),
        name=name,
    )
    depth = g.op.Mul(
        g.op.Add(max_x, np.array([1], dtype=np.int64), name=name), non_empty, name=name
    )
    if minlength > 0:
        depth = g.op.Max(depth, np.array([minlength], dtype=np.int64), name=name)
    # Scatter-add 1 for each occurrence into a zero vector of length ``depth``.
    zeros = g.op.Expand(np.array(0, dtype=np.int64), depth, name=name)
    # Use ConstantOfShape instead of Expand so that shape inference succeeds when
    # ``flat`` is empty (Shape(flat) == [0] triggers an assertion in Expand's
    # shape-inference path that requires all dimensions to be > 0).
    ones = g.op.ConstantOfShape(
        g.op.Shape(flat, name=name),
        value=onh.from_array(np.array([1], dtype=np.int64)),
        name=name,
    )
    res = g.op.ScatterElements(
        zeros, flat, ones, axis=0, reduction="add", outputs=outputs, name=name
    )
    if not sts:
        g.set_type(res, TensorProto.INT64)
        g.set_rank(res, 1)
    return res


def aten_cartesian_prod(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    tensors: Sequence[T],
    name: str = "cartesian_prod",
) -> T:
    """Computes the Cartesian product of input 1D tensors.

    Returns a 1D tensor when a single input is given, or a 2D tensor where
    each row contains one combination of elements from the input tensors.
    """
    n = len(tensors)
    if n == 1:
        # torch.cartesian_prod of a single 1D tensor returns that tensor unchanged.
        res = g.op.Identity(tensors[0], outputs=outputs, name=name)
        if not sts:
            itype = g.get_type(tensors[0])
            g.set_type(res, itype)
            g.set_rank(res, 1)
        return res

    # Collects the 1-element shape tensors [s_i] for each input 1D tensor.
    shapes = [g.op.Shape(t, name=name) for t in tensors]
    # Concatenates to form the full grid shape [s_0, s_1, ..., s_{n-1}].
    full_shape = g.op.Concat(*shapes, axis=0, name=name)

    flat_cols = []
    for i, t in enumerate(tensors):
        # Reshapes 1D tensor [s_i] to [1, ..., s_i, ..., 1] with s_i at axis i.
        new_shape = np.ones(n, dtype=np.int64)
        new_shape[i] = -1
        r = g.op.Reshape(t, new_shape, name=name)
        # Expands to the full grid shape [s_0, s_1, ..., s_{n-1}].
        e = g.op.Expand(r, full_shape, name=name)
        # Flattens to [s_0 * s_1 * ... * s_{n-1}].
        flat = g.op.Reshape(e, g.MINUS_ONE, name=name)
        flat_cols.append(flat)

    # Unsqueezes each flat column to [total, 1] then concatenates along axis 1.
    unsqueezed = [g.op.UnsqueezeAnyOpset(f, g.ONE, name=name) for f in flat_cols]
    res = g.op.Concat(*unsqueezed, axis=1, outputs=outputs, name=name)
    if not sts:
        itype = g.get_type(tensors[0])
        g.set_type(res, itype)
        g.set_rank(res, 2)
    return res


def aten_cat(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    tensors: Tuple[T, ...],
    dim: int = 0,
    name="cat",
) -> T:
    "concat"
    assert len(tensors) > 0, f"No tensor to concat{g.get_debug_msg()}"
    for i, c in enumerate(tensors):
        if isinstance(c, str) and g.has_rank(c) and g.get_rank(c) == 0:
            raise AssertionError(f"Input {i} ({c!r}) is a scalar{g.get_debug_msg()}")

    # let's remove null shapes
    new_tensors = []
    for t in tensors:
        if g.has_shape(t) and 0 in g.get_shape(t):
            continue
        new_tensors.append(t)
    tensors = new_tensors

    if len(tensors) == 1:
        # Nothing to concatenate.
        return g.op.Identity(tensors[0], name=name, outputs=outputs)

    rk = None
    for t in tensors:
        if g.has_rank(t):
            r = g.get_rank(t)
            if rk is None:
                rk = r
            else:
                assert rk == r, (
                    f"Rank mismatch with t={t!r}, tensors={tensors}, "
                    f"r={r}, rk={rk!r}{g.get_debug_msg()}"
                )
    input_types = [(g.get_type(t) if isinstance(t, str) else None) for t in tensors]
    if len(set(input_types)) != 1:
        # Type conflicts: we use the output type
        itype = g.get_type_known(outputs[0])
        new_inputs = []
        for t, dt in zip(tensors, input_types):
            if dt == itype:
                new_inputs.append(t)
                continue
            new_inputs.append(g.op.Cast(t, to=itype, name=name))
        name += "c"
    else:
        new_inputs = tensors

    res = g.op.Concat(*new_inputs, axis=dim, outputs=outputs, name="cat")
    if not sts:
        dt0 = g.get_type(tensors[0])
        assert all(g.get_type(t) == dt0 for t in tensors)
        r0 = g.get_rank(tensors[0])
        assert all(g.get_rank(t) == r0 for t in tensors)
        g.set_type(outputs[0], dt0)
        g.set_rank(outputs[0], r0)
    return res


def aten_ceil(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "ceil"
) -> T:
    "ceil"
    res = g.op.Ceil(x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_celu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    alpha: float = 1.0,
    inplace: bool = False,
    name: str = "celu",
) -> T:
    "celu"
    assert not inplace, f"inplace computation is not allowed with onnx{g.get_debug_msg()}"
    itype = g.get_type(x)
    if itype == TensorProto.FLOAT16:
        # ONNX Celu does not support float16; promote to float32, apply, cast back.
        xf = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
        res_f = g.op.Celu(xf, alpha=float(alpha), name=name)
        res = g.op.Cast(res_f, to=TensorProto.FLOAT16, name=name, outputs=outputs)
    else:
        res = g.op.Celu(x, alpha=float(alpha), name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_chunk(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    chunks: int,
    dim: int = 0,
    use_sequence: bool = False,
    name: str = "chunk",
) -> List[T]:
    """chunk"""
    if chunks == 1:
        return g.op.Identity(x, outputs=outputs, name=name)
    if use_sequence:
        if g.has_shape(x):
            shape_x = g.get_shape(x)
            if is_static_dimension(shape_x[dim]):
                split_size = shape_x[dim] // chunks
                split_sizes = [split_size for _ in range(chunks)]
                if shape_x[dim] % chunks != 0:
                    split_sizes[-1] = shape_x[dim] - split_size * chunks
                return g.op.SplitToSequence(
                    x,
                    np.array(split_sizes, dtype=np.int64),
                    keepdims=1,
                    axis=dim,
                    outputs=outputs,
                    name=name,
                )
        raise AssertionError(
            f"aten_chunk not implemented with use_sequence={use_sequence} "
            f"and x has no static dimension for dim={dim}{g.get_debug_msg()}"
        )

    assert len(outputs) in (1, chunks), f"Unexpected values for chunk={chunks}{g.get_debug_msg()}"
    if len(outputs) == 1:
        outputs = [f"{outputs[0]}#{i}" for i in range(chunks)]
    return g.op.Split(x, axis=dim, num_outputs=chunks, name=name, outputs=outputs)


def aten_clamp(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    min: Optional[float] = None,
    max: Optional[float] = None,
    name: str = "clamp",
) -> T:
    """clip"""
    if min is None and max is None:
        return g.op.Identity(x, outputs=outputs, name=name)

    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    if max is None:
        res = g.op.Clip(x, np.array([min], dtype=dtype), outputs=outputs, name=name)
    elif min is None:
        res = g.op.Clip(x, None, np.array([max], dtype=dtype), outputs=outputs, name=name)
    else:
        res = g.op.Clip(
            x,
            np.array([min], dtype=dtype),
            np.array([max], dtype=dtype),
            outputs=outputs,
            name=name,
        )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_clamp_max(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    max_: T,
    name: str = "clamp_max",
) -> T:
    """clamp_max"""
    if isinstance(max_, (float, int)):
        assert g.has_type(x), f"Missing type for x={x!r}{g.get_debug_msg()}"
        dtype = tensor_dtype_to_np_dtype(g.get_type(x))
        max_value = np.array([max_], dtype=dtype)
        res = g.op.Clip(x, None, max_value, name=name, outputs=outputs)
    else:
        assert isinstance(max_, str), f"Unexpected type {type(max_)}{g.get_debug_msg()}"
        res = g.op.Min(x, max_, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_clamp_min(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    min_: T,
    name: str = "clamp_min",
) -> T:
    """clamp_min"""
    if isinstance(min_, (float, int)):
        if g.has_type(x):
            dtype = tensor_dtype_to_np_dtype(g.get_type(x))
            min_value = np.array([min_], dtype=dtype)
        else:
            min_value = g.op.CastLike(np.array([min_]), x, name=name)
        res = g.op.Clip(x, min_value, name=name, outputs=outputs)
    else:
        assert isinstance(min_, str), f"Unexpected type {type(min_)}{g.get_debug_msg()}"
        res = g.op.Max(x, min_, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_clamp_max_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    max_: T,
    name: str = "clamp_max_Tensor",
) -> T:
    """Clamps maximum with a tensor upper bound."""
    if g.get_type(max_) != g.get_type(x):
        max_ = g.op.Cast(max_, to=g.get_type(x), name=name)
    res = g.op.Min(x, max_, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_clamp_min_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    min_: T,
    name: str = "clamp_min_Tensor",
) -> T:
    """Clamps minimum with a tensor lower bound."""
    if g.get_type(min_) != g.get_type(x):
        min_ = g.op.Cast(min_, to=g.get_type(x), name=name)
    res = g.op.Max(x, min_, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_clamp_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    min_t: Optional[T],
    max_t: Optional[T],
    name: str = "clamp_Tensor",
) -> T:
    """clip"""
    assert (
        min_t is not None or max_t is not None
    ), f"Not implemented yet when min_t or max_t is None{g.get_debug_msg()}"

    if min_t is None:
        if g.get_type(max_t) != g.get_type(x):
            max_t = g.op.Cast(max_t, to=g.get_type(x), name=name)
        res = g.op.Clip(x, max_t, outputs=outputs, name=name)
    elif max_t is None:
        if g.get_type(min_t) != g.get_type(x):
            min_t = g.op.Cast(min_t, to=g.get_type(x), name=name)
        res = g.op.Clip(x, None, min_t, outputs=outputs, name=name)
    else:
        if g.get_type(min_t) != g.get_type(x):
            min_t = g.op.Cast(min_t, to=g.get_type(x), name=name)
        if g.get_type(max_t) != g.get_type(x):
            max_t = g.op.Cast(max_t, to=g.get_type(x), name=name)
        res = g.op.Clip(x, min_t, max_t, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_clip(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    min: Optional[float] = None,
    max: Optional[float] = None,
    name: str = "clip",
) -> T:
    "clip"
    return aten_clamp(g, sts, outputs, x, min=min, max=max, name=name)


def aten_clone(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    memory_format: Optional[str] = None,
    name="clone",
) -> T:
    "identity"
    import torch

    assert (
        memory_format is None
        or memory_format == torch.contiguous_format
        or memory_format == torch.preserve_format
    ), f"Unexpected value for memory_format={memory_format!r}{g.get_debug_msg()}"
    return g.make_node("Identity", [x], outputs, name=name)


def aten_cond(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    cond: T,
    true_graph: str,
    false_graph: str,
    inputs: List[T],
    name="cond",
) -> T:
    "cond"
    assert g.has_local_function(
        true_graph, g.local_domain
    ), f"Unable to find local function {true_graph!r}{g.get_debug_msg()}"
    assert g.has_local_function(
        false_graph, g.local_domain
    ), f"Unable to find local function {false_graph!r}{g.get_debug_msg()}"

    def mkv(name):
        value_info_proto = ValueInfoProto()
        value_info_proto.name = name
        return value_info_proto

    if g._debug_node_type and g._debug_node_type == true_graph:
        raise AssertionError(
            f"Stop requested as {g._debug_node_type!r} appears in "
            f"{true_graph}({', '.join(inputs)}) -> {', '.join(outputs)}"
            f"{g.get_debug_msg()}"
        )
    if g._debug_node_type and g._debug_node_type == false_graph:
        raise AssertionError(
            f"Stop requested as {g._debug_node_type!r} appears in "
            f"{false_graph}({', '.join(inputs)}) -> {', '.join(outputs)}"
            f"{g.get_debug_msg()}"
        )

    then_f = g.get_local_function(true_graph, g.local_domain)
    else_f = g.get_local_function(false_graph, g.local_domain)
    assert len(then_f.output) == len(else_f.output), (
        f"Function {then_f.name!r} and {else_f.name} must have the same number of "
        f"outputs but instead, {then_f.output} != {else_f.output}"
        f"{g.get_debug_msg()}"
    )
    if len(then_f.output) != 1 and len(outputs) == 1:
        # We cannot use a sequence here since it is not guaranteed
        # that all outputs have the same type.
        # We change the outputs to match the number of outputs in both branches.
        outputs = [f"{outputs[0]}#{i}" for i in range(len(then_f.output))]

    # Ensure every element of *inputs* is an ONNX variable name string.
    # When a torch.cond operand is a plain Python scalar (e.g. vocab_size=1025),
    # the interpreter leaves it as a Python int/float in the list.  We need to
    # materialize it as an ONNX initializer so the branch local function can
    # receive it as a typed input.
    import numpy as np

    tensor_inputs = []
    for inp in inputs:
        if isinstance(inp, str):
            # Already an ONNX variable name.
            tensor_inputs.append(inp)
        elif isinstance(inp, int):
            cst_name = g.unique_name("cst_scalar_int")
            g.make_initializer(cst_name, np.array(inp, dtype=np.int64), source="aten_cond_scalar")
            tensor_inputs.append(cst_name)
        elif isinstance(inp, float):
            cst_name = g.unique_name("cst_scalar_float")
            g.make_initializer(
                cst_name, np.array(inp, dtype=np.float32), source="aten_cond_scalar"
            )
            tensor_inputs.append(cst_name)
        else:
            # Fallback for any other type (should not normally occur since
            # _process_arg resolves FX Nodes to their string names first).
            tensor_inputs.append(inp)

    res = g.make_node(
        "If",
        [cond],
        outputs,
        name=name,
        then_branch=make_graph(
            [
                make_node(
                    true_graph,
                    tensor_inputs,
                    outputs,
                    domain=g.local_domain,
                    name=g.unique_node_name(f"{name}_then"),
                )
            ],
            true_graph,
            [],
            [mkv(o) for o in outputs],
        ),
        else_branch=make_graph(
            [
                make_node(
                    false_graph,
                    tensor_inputs,
                    outputs,
                    domain=g.local_domain,
                    name=g.unique_node_name(f"{name}_else"),
                )
            ],
            false_graph,
            [],
            [mkv(o) for o in outputs],
        ),
    )
    return res


def aten_contiguous(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    memory_format=None,
    name: str = "contiguous",
) -> T:
    "contiguous -> Identity"
    assert memory_format in (
        None,
        0,
    ), f"not implemented for memory_format={memory_format!r}{g.get_debug_msg()}"
    return g.op.Identity(x, name=name, outputs=outputs)


def aten_convolution(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input: T,
    weight: T,
    bias: T = None,
    stride: Sequence[int] = (1,),
    padding: Union[str, Sequence[int]] = (0, 0),
    dilation: Sequence[int] = (1,),
    transposed: bool = False,
    output_padding: Sequence[int] = (0,),
    groups: int = 1,
    auto_pad: str = "NOTSET",
    d: int = 0,
    name: str = "convolution",
) -> T:
    "conv"
    if (
        not transposed
        and output_padding
        and (min(output_padding) != 0 or max(output_padding) != 0)
    ):
        raise FunctionNotFoundError(
            f"aten_convolution does not support output_padding={output_padding}."
        )
    if isinstance(padding, str):
        assert padding in ("same", "valid"), (
            f"output should have the same dimensions but padding={padding!r}"
            f"{g.get_debug_msg()}"
        )
        assert d > 0, f"Dimension must be known d={d}{g.get_debug_msg()}"
        assert output_padding == (
            0,
        ), f"Not implemented when output_padding={output_padding!r}{g.get_debug_msg()}"
        assert g.has_shape(
            weight
        ), f"Not implemented when weight has no shape={output_padding!r}{g.get_debug_msg()}"
        shapew = g.get_shape(weight)
        assert len(shapew) == 4, f"Unexpected shape={shapew} for the weights{g.get_debug_msg()}"
        if padding == "valid":
            padding = []
            for _i in shapew[2:]:
                padding.extend([0])
        else:
            # same
            assert set(i % 2 for i in shapew[2:]) == {
                1
            }, f"Not implemented for even shape for the weight: {shapew}{g.get_debug_msg()}"
            padding = []
            for i in shapew[2:]:
                padding.extend([i // 2])

    if not isinstance(padding, Sequence):
        padding = (padding, padding)
    pads = [*padding, *padding]

    if not isinstance(dilation, Sequence):
        dilation = (dilation, dilation)
    dilations = list(dilation)

    if not isinstance(stride, Sequence):
        stride = (stride, stride)
    strides = list(stride)

    if transposed:
        res = g.make_node(
            "ConvTranspose",
            [input, weight, bias] if bias is not None else [input, weight],
            outputs,
            strides=strides,
            pads=pads,
            group=groups,
            dilations=dilations,
            output_padding=output_padding,
            name=name,
        )
    else:
        res = g.make_node(
            "Conv",
            [input, weight, bias] if bias is not None else [input, weight],
            outputs,
            strides=strides,
            pads=pads,
            group=groups,
            dilations=dilations,
            name=name,
        )
    if not sts:
        g.set_type(res, g.get_type(input))
        g.set_rank(res, g.get_rank(input))
    return res


def aten_conv1d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: T = None,
    stride: Sequence[int] = (1,),
    padding: Union[str, Sequence[int]] = (0,),
    dilation: Sequence[int] = (1,),
    groups: int = 1,
    auto_pad: str = "NOTSET",
    name: str = "conv1d",
) -> T:
    "conv1d"
    return aten_convolution(
        g,
        sts,
        outputs,
        x,
        weight=weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        auto_pad=auto_pad,
        name=name,
        d=1,
    )


def aten_conv2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: T = None,
    stride: Sequence[int] = (1, 1),
    padding: Union[str, Sequence[int]] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    groups: int = 1,
    auto_pad: str = "NOTSET",
    name: str = "conv2d",
) -> T:
    "conv2d"
    return aten_convolution(
        g,
        sts,
        outputs,
        x,
        weight=weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        auto_pad=auto_pad,
        name=name,
        d=2,
    )


def aten_conv3d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: T = None,
    stride: Sequence[int] = (1, 1),
    padding: Union[str, Sequence[int]] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    groups: int = 1,
    auto_pad: str = "NOTSET",
    name: str = "conv3d",
) -> T:
    "conv3d"
    return aten_convolution(
        g,
        sts,
        outputs,
        x,
        weight=weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        auto_pad=auto_pad,
        name=name,
        d=3,
    )


def aten_conv2d_padding(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: T = None,
    stride: Sequence[int] = (1, 1),
    padding: Union[str, Sequence[int]] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    groups: int = 1,
    name: str = "conv2d_padding",
) -> T:
    "conv"
    return aten_convolution(
        g,
        sts,
        outputs,
        x,
        weight=weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        name=name,
        d=2,
    )


def _convolution(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    benchmark,
    deterministic,
    cudnn_enabled,
    allow_tf32=None,
    name: str = "_convolution",
):
    assert g.has_shape(weight), f"weight={weight!r} has no shape{g.get_debug_msg()}"
    weight_size = g.get_shape(weight)
    kernel_shape = weight_size[2:]
    assert is_static_shape(
        tuple(kernel_shape)
    ), f"Not implemented for weight shape {weight_size}{g.get_debug_msg()}"

    args = [x, weight]

    add_bias = False
    if bias is not None and bias != "":
        if g.has_rank(bias) and g.get_rank(bias) == 1:
            # ONNX only supports 1D bias
            args.append(bias)
        else:
            add_bias = True

    kwargs = {
        "kernel_shape": list(weight_size[2:]),
        "strides": list(stride),
        # ONNX supports asymmetric padding, whereas PyTorch supports only
        # symmetric padding
        "pads": list(padding + padding),
        "dilations": list(dilation),
        "group": groups,
    }

    if any(o != 0 for o in output_padding):
        # ONNX supports both output_shape and output_padding. they are equivalent expressive.
        # output_padding is more straightforward, so we use it here.
        # output_shape = stride * (input_shape - 1) +
        #                output_padding + kernel_shape - padding * 2
        assert transposed, f"transposed not specified{g.get_debug_msg()}"
        assert len(stride) == len(
            output_padding
        ), f"Length mismath {len(stride)} != {len(output_padding)}{g.get_debug_msg()}"
        kwargs["output_padding"] = list(output_padding)

    n = (
        g.op.ConvTranspose(*args, name=name, **kwargs)
        if transposed
        else g.op.Conv(*args, name=name, **kwargs)
    )
    g.set_type(n, g.get_type(x))

    if add_bias:
        return g.op.Add(n, bias, outputs=outputs, name=name)
    return g.op.Identity(n, outputs=outputs, name=name)


def aten_conv_transpose2d_input(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: T,
    stride: List[int],
    padding: List[int],
    output_padding: List[int],
    groups: List[int],
    dilation: List[int],
    name: str = "conv_transpose2d_input",
) -> T:
    "conv_transpose2d"
    return _convolution(
        g,
        sts,
        outputs,
        x,
        weight,
        bias,
        stride,
        padding,
        dilation,
        True,
        output_padding,
        groups,
        None,
        None,
        None,
        None,
        name=name,
    )


def aten_conv_transpose3d_input(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: T,
    stride: List[int],
    padding: List[int],
    output_padding: List[int],
    groups: List[int],
    dilation: List[int],
    name: str = "conv_transpose3d_input",
) -> T:
    "conv_transpose3d"
    return _convolution(
        g,
        sts,
        outputs,
        x,
        weight,
        bias,
        stride,
        padding,
        dilation,
        True,
        output_padding,
        groups,
        None,
        None,
        None,
        None,
        name=name,
    )


def aten_count_nonzero(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    name: str = "count_nonzero",
) -> T:
    """Counts the number of non-zero elements."""
    # Cast to bool (non-zero → True) then to int64 before summing.
    int_x = g.op.Cast(
        g.op.Cast(x, to=TensorProto.BOOL, name=name), to=TensorProto.INT64, name=name
    )
    if dim is None:
        result = g.op.ReduceSumAnyOpset(int_x, keepdims=0, outputs=outputs, name=name)
    else:
        adim = np.array([dim] if isinstance(dim, int) else dim, dtype=np.int64)
        result = g.op.ReduceSumAnyOpset(int_x, adim, keepdims=0, outputs=outputs, name=name)
    if not sts:
        # count_nonzero always returns INT64 regardless of the input dtype.
        # Pass int_x (already INT64) so set_type_shape_reduce_op propagates the
        # correct type and avoids a conflict with the input's original dtype.
        set_type_shape_reduce_op(
            g,
            outputs[0],
            int_x,
            keepdim=0,
            axes=None if dim is None else ((dim,) if isinstance(dim, int) else tuple(dim)),
        )
    return result


def aten_count_nonzero_dim_IntList(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Union[int, List[int]],
    name: str = "count_nonzero_dim_IntList",
) -> T:
    """Counts the number of non-zero elements along specified dimensions."""
    return aten_count_nonzero(g, sts, outputs, x, dim=dim, name=name)


def aten_copy(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    src: T,
    non_blocking: bool = False,
    name: str = "copy",
) -> T:
    "identity"
    assert not non_blocking, "copy implemented when non_blocking is True"
    if g.get_type(x) == g.get_type(src):
        return g.op.Identity(src, name=name, outputs=outputs)
    return g.op.CastLike(src, x, name=name, outputs=outputs)


def aten_copy_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    src: T,
    non_blocking: bool = False,
) -> T:
    "identity"
    raise RuntimeError(
        f"These calls should be removed from the fx graph as it is inplace modification "
        f"(aten_copy_){g.get_debug_msg()}"
    )


def aten_cos(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "cos"
) -> T:
    "cos"
    res = g.make_node("Cos", [x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_cosh(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "cosh"
    res = g.make_node("Cosh", [x], outputs, name="cosh")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_cross_entropy_loss(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    weight: Optional[T] = None,
    reduction: int = Reduction.MEAN.value,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> T:
    """cross_entropy_loss"""
    assert (
        label_smoothing == 0.0
    ), f"Unexpected value for label_smoothing={label_smoothing}{g.get_debug_msg()}"

    if reduction == Reduction.NONE.value:
        reduction_name = "none"
    elif reduction == Reduction.SUM.value:
        reduction_name = "sum"
    elif reduction == Reduction.MEAN.value:
        reduction_name = "mean"
    else:
        raise AssertionError(f"Unexpected value for reduction={reduction}{g.get_debug_msg()}")

    res = g.op.SoftmaxCrossEntropyLoss(
        x, target, weight, reduction=reduction_name, ignore_index=ignore_index, outputs=outputs
    )

    if not sts:
        itype = g.get_type(x)
        g.set_type(outputs[0], itype)
        if reduction_name == "none":
            # Output shape matches the target shape (N or N,d1,d2,...).
            if g.has_shape(target):
                g.set_shape(outputs[0], g.get_shape(target))
            elif g.has_rank(target):
                g.set_rank(outputs[0], g.get_rank(target))
        else:
            # mean/sum reduction → scalar output.
            g.set_shape(outputs[0], ())
        if len(outputs) > 1:
            g.set_type(outputs[1], itype)
            g.set_shape(outputs[1], ())

    return res


def aten_cross_entropy(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    weight: Optional[T] = None,
    size_average: Optional[bool] = None,
    ignore_index: int = -100,
    reduce: Optional[bool] = None,
    reduction: Union[int, str] = "mean",
    label_smoothing: float = 0.0,
    name: str = "cross_entropy",
) -> T:
    """cross_entropy — wrapper for torch.nn.functional.cross_entropy.

    Handles the deprecated *size_average* and *reduce* kwargs and delegates
    to :func:`aten_cross_entropy_loss`.
    """
    if size_average is not None or reduce is not None:
        _size_average = True if size_average is None else size_average
        _reduce = True if reduce is None else reduce
        if not _reduce:
            reduction = Reduction.NONE.value
        elif _size_average:
            reduction = Reduction.MEAN.value
        else:
            reduction = Reduction.SUM.value
    elif isinstance(reduction, str):
        if reduction == "none":
            reduction = Reduction.NONE.value
        elif reduction == "mean":
            reduction = Reduction.MEAN.value
        elif reduction == "sum":
            reduction = Reduction.SUM.value
        else:
            raise NotImplementedError(
                f"cross_entropy with reduction={reduction!r} is not implemented"
                f"{g.get_debug_msg()}"
            )
    return aten_cross_entropy_loss(
        g,
        sts,
        outputs,
        x,
        target,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def aten_cumsum(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "cumsum",
) -> T:
    """cumsum"""
    assert isinstance(dim, int), f"Not implemented for dim={dim!r}{g.get_debug_msg()}"

    if dtype is None:
        itype = g.get_type(x)
        if itype == TensorProto.INT32 or itype == TensorProto.BOOL:
            # computation is done with INT64
            itype = TensorProto.INT64
            xi = g.op.Cast(x, to=itype, name=name)
        else:
            xi = x

    else:
        itype = dtype if isinstance(dtype, int) else torch_dtype_to_onnx_dtype(dtype)
        xi = g.op.Cast(x, to=itype, name=name)

    res = g.op.CumSum(xi, np.array([dim], dtype=np.int64), outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=itype)
    return res


def aten_cumprod(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "cumprod",
) -> T:
    """cumprod

    ONNX has no native ``CumProd`` op. For floating-point dtypes we lower
    to ``Exp(CumSum(Log(|x|))) * sign`` where the cumulative sign is
    computed in O(n) memory via the parity of the running count of
    negative elements. For integer/bool dtypes we fall back to a
    lower-triangular masked :func:`ReduceProd`: ``vals[..., i, j] = x[..., j]``
    if ``j <= i`` and ``1`` otherwise, then ``ReduceProd`` along ``j``.
    """
    assert isinstance(dim, int), f"Not implemented for dim={dim!r}{g.get_debug_msg()}"

    if dtype is None:
        itype = g.get_type(x)
        if itype == TensorProto.INT32 or itype == TensorProto.BOOL:
            itype = TensorProto.INT64
            xi = g.op.Cast(x, to=itype, name=name)
        else:
            xi = x
    else:
        itype = dtype if isinstance(dtype, int) else torch_dtype_to_onnx_dtype(dtype)
        xi = g.op.Cast(x, to=itype, name=name)

    rank = g.get_rank(xi)
    pdim = dim + rank if dim < 0 else dim
    np_dtype = tensor_dtype_to_np_dtype(itype)

    float_types = {
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.DOUBLE,
    }
    if itype in float_types:
        # Float path: exp(cumsum(log|x|)) * sign, with sign tracked as
        # 1 - 2 * (cumsum(x<0) % 2). log(0) -> -inf -> exp(-inf) = 0, so
        # once a zero appears the cumulative product stays 0, matching torch.
        axes = np.array(pdim, dtype=np.int64)
        log_abs = g.op.Log(g.op.Abs(xi, name=name), name=name)
        cum_log = g.op.CumSum(log_abs, axes, name=name)
        # Count negatives along dim using Relu(-Sign(x)) -> 1 if x<0 else 0.
        neg_indicator = g.op.Relu(g.op.Neg(g.op.Sign(xi, name=name), name=name), name=name)
        cum_neg = g.op.CumSum(neg_indicator, axes, name=name)
        two = np.array([2], dtype=np_dtype)
        parity = g.op.Mod(cum_neg, two, fmod=1, name=name)
        sign = g.op.Sub(
            np.array([1], dtype=np_dtype), g.op.Mul(parity, two, name=name), name=name
        )
        res = g.op.Mul(g.op.Exp(cum_log, name=name), sign, outputs=outputs, name=name)
        if not sts:
            set_type_shape_unary_op(g, res, x, itype=itype)
        return res

    # n = size of axis `pdim`, shape (1,)
    n_dim = g.op.Gather(
        g.op.Shape(xi, name=name), np.array([pdim], dtype=np.int64), axis=0, name=name
    )

    # lower triangular mask of shape (n, n), as bool
    nn_shape = g.op.Concat(n_dim, n_dim, axis=0, name=name)
    ones_nn = g.op.ConstantOfShape(
        nn_shape, value=onh.from_array(np.array([1], dtype=np.int64)), name=name
    )
    mask_int = g.op.Trilu(ones_nn, upper=0, name=name)
    mask_bool = g.op.Cast(mask_int, to=TensorProto.BOOL, name=name)

    # Reshape mask to (1,...,1, n, n, 1,...,1) so it broadcasts with the
    # input unsqueezed at axis `pdim` (which introduces the "i" axis).
    parts = [g.ONE] * pdim + [n_dim, n_dim] + [g.ONE] * (rank - pdim - 1)
    new_shape = g.op.Concat(*parts, axis=0, name=name)
    mask_reshaped = g.op.Reshape(mask_bool, new_shape, name=name)

    x_unsq = g.op.UnsqueezeAnyOpset(xi, np.array([pdim], dtype=np.int64), name=name)

    one_val = g.op.ConstantOfShape(
        np.array([1], dtype=np.int64),
        value=onh.from_array(np.array([1], dtype=np_dtype)),
        name=name,
    )

    vals = g.op.Where(mask_reshaped, x_unsq, one_val, name=name)
    res = g.op.ReduceProdAnyOpset(
        vals, np.array([pdim + 1], dtype=np.int64), keepdims=0, outputs=outputs, name=name
    )
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=itype)
    return res


def aten_detach(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "identity"
    return g.make_node("Identity", [x], outputs, name="detach")


def aten_detach_(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "identity"
    return g.make_node("Identity", [x], outputs, name="detach_")


def aten_diff(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    n: int = 1,
    dim: int = -1,
    prepend: Optional[T] = None,
    append: Optional[T] = None,
    name="diff",
) -> T:
    "diff"
    assert isinstance(n, int), f"diff not implemented for type(n)={type(n)}{g.get_debug_msg()}"
    assert isinstance(
        dim, int
    ), f"diff not implemented for type(dim)={type(dim)}{g.get_debug_msg()}"
    concat = [_ for _ in [prepend, x, append] if _]
    if len(concat) != 1:
        x = g.op.Concat(*concat, axis=dim, name=name)

    diff_input = x
    for i in range(n):
        lag0 = g.op.Slice(
            diff_input,
            g.ZERO,
            g.MINUS_ONE,
            np.array([dim], dtype=np.int64),
            name=name,
            _infer_shapes=False,
        )
        lag1 = g.op.Slice(
            diff_input,
            g.ONE,
            g.END,
            np.array([dim], dtype=np.int64),
            name=name,
            _infer_shapes=False,
        )
        if g.has_type(diff_input):
            g.set_type(lag0, g.get_type(diff_input))
            g.set_type(lag1, g.get_type(diff_input))
        if g.has_shape(diff_input):
            lag_shape = list(g.get_shape(diff_input))
            dimension = lag_shape[dim]
            lag_shape[dim] = (
                max(dimension - 1, 0) if isinstance(dimension, int) else f"({dimension})-1"
            )
            g.set_shape(lag0, tuple(lag_shape))
            g.set_shape(lag1, tuple(lag_shape))
        elif g.has_rank(diff_input):
            g.set_rank(lag0, g.get_rank(diff_input))
            g.set_rank(lag1, g.get_rank(diff_input))
        if i == n - 1:
            res = g.op.Sub(lag1, lag0, name=name, outputs=outputs)
        else:
            diff_input = g.op.Sub(lag1, lag0, name=name)

    if not sts:
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = g.get_shape(x)
            d = shape[dim]
            new_shape = list(shape)
            new_shape[dim] = (d - n) if isinstance(d, int) else f"({new_shape[dim]})-{n}"
            g.set_shape(res, tuple(new_shape))
        elif g._has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_diag(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    diagonal: int = 0,
    name: str = "diag",
) -> T:
    """Constructs a diagonal matrix from a 1-D tensor or extracts the diagonal of a 2-D tensor."""
    assert g.has_rank(x), f"diag: missing rank for {x!r}{g.get_debug_msg()}"
    rank = g.get_rank(x)
    assert rank in (1, 2), f"diag: expected rank 1 or 2, got {rank}{g.get_debug_msg()}"
    assert g.has_type(x), f"diag: missing type for {x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    row_start = max(0, -diagonal)
    col_start = max(0, diagonal)

    if rank == 1:
        # 1-D vector -> 2-D diagonal matrix via (range == range.T) + cast + mul
        n = g.op.SqueezeAnyOpset(g.op.Shape(x, name=name), name=name)
        abs_k = abs(diagonal)
        if abs_k == 0:
            size = n
        else:
            size = g.op.Add(n, np.array(abs_k, dtype=np.int64), name=name)
        # arange [0, ..., size-1]; r is a column vector, c is a row vector ("range.T")
        arange = g.op.Range(g.ZERO_NO_DIM, size, g.ONE_NO_DIM, name=name)
        r = g.op.Reshape(arange, np.array([-1, 1], dtype=np.int64), name=name)
        c = g.op.Reshape(arange, np.array([1, -1], dtype=np.int64), name=name)
        # mask[i, j] is True where j - i == diagonal
        mask = g.op.Equal(
            g.op.Sub(c, r, name=name), np.array(diagonal, dtype=np.int64), name=name
        )
        mask_float = g.op.Cast(mask, to=itype, name=name)
        # Pad x to length size (row_start zeros before, col_start zeros after)
        x_col = g.op.Reshape(
            g.op.Pad(x, np.array([row_start, col_start], dtype=np.int64), name=name),
            np.array([-1, 1], dtype=np.int64),
            name=name,
        )
        res = g.op.Mul(mask_float, x_col, name=name, outputs=outputs)
        if not sts:
            g.set_type(res, itype)
            g.set_rank(res, 2)
        return res
    else:
        # 2-D matrix -> 1-D diagonal vector
        m = g.op.SqueezeAnyOpset(g.op.Shape(x, start=0, end=1, name=name), name=name)
        n = g.op.SqueezeAnyOpset(g.op.Shape(x, start=1, end=2, name=name), name=name)
        # length = max(0, min(m - row_start, n - col_start))
        m_avail = g.op.Sub(m, np.array(row_start, dtype=np.int64), name=name)
        n_avail = g.op.Sub(n, np.array(col_start, dtype=np.int64), name=name)
        length_raw = g.op.Min(m_avail, n_avail, name=name)
        length = g.op.Max(length_raw, g.ZERO_NO_DIM, name=name)
        # Row indices [row_start, ..., row_start + length - 1]
        row_end = g.op.Add(length, np.array(row_start, dtype=np.int64), name=name)
        row_idx = g.op.Range(
            np.array(row_start, dtype=np.int64), row_end, g.ONE_NO_DIM, name=name
        )
        # Col indices [col_start, ..., col_start + length - 1]
        col_end = g.op.Add(length, np.array(col_start, dtype=np.int64), name=name)
        col_idx = g.op.Range(
            np.array(col_start, dtype=np.int64), col_end, g.ONE_NO_DIM, name=name
        )
        # Combine into [length, 2] index tensor
        row_2d = g.op.Reshape(row_idx, np.array([-1, 1], dtype=np.int64), name=name)
        col_2d = g.op.Reshape(col_idx, np.array([-1, 1], dtype=np.int64), name=name)
        indices = g.op.Concat(row_2d, col_2d, axis=1, name=name)
        # Gather diagonal elements
        res = g.op.GatherND(x, indices, batch_dims=0, name=name, outputs=outputs)
        if not sts:
            g.set_type(res, itype)
            g.set_rank(res, 1)
        return res


def aten_diag_embed(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    offset: int = 0,
    dim1: int = -2,
    dim2: int = -1,
    name: str = "diag_embed",
) -> T:
    """Embeds the values of x as diagonals in a new 2-D subspace of the output tensor."""
    assert g.has_rank(x), f"diag_embed: missing rank for {x!r}{g.get_debug_msg()}"
    assert g.has_type(x), f"diag_embed: missing type for {x!r}{g.get_debug_msg()}"
    rank = g.get_rank(x)  # input rank (>= 1)
    itype = g.get_type(x)
    out_rank = rank + 1  # output rank
    row_start = max(0, -offset)
    col_start = max(0, offset)

    # Normalize dim1, dim2 relative to the output rank
    dim1_norm = dim1 if dim1 >= 0 else dim1 + out_rank
    dim2_norm = dim2 if dim2 >= 0 else dim2 + out_rank

    # n = last dimension of x (length of the diagonal to embed)
    n = g.op.SqueezeAnyOpset(g.op.Shape(x, start=rank - 1, end=rank, name=name), name=name)
    abs_k = abs(offset)
    if abs_k == 0:
        size = n
    else:
        size = g.op.Add(n, np.array(abs_k, dtype=np.int64), name=name)

    # Build [size, size] mask via range == range.T: mask[i, j] = (j - i == offset)
    arange = g.op.Range(g.ZERO_NO_DIM, size, g.ONE_NO_DIM, name=name)
    r = g.op.Reshape(arange, np.array([-1, 1], dtype=np.int64), name=name)
    c = g.op.Reshape(arange, np.array([1, -1], dtype=np.int64), name=name)
    mask = g.op.Equal(g.op.Sub(c, r, name=name), np.array(offset, dtype=np.int64), name=name)
    mask_float = g.op.Cast(mask, to=itype, name=name)  # [size, size]

    # Pad x along the last dimension: [row_start zeros] ++ x ++ [col_start zeros]
    # ONNX Pad pads: [begin_0, ..., begin_{rank-1}, end_0, ..., end_{rank-1}]
    pads = np.array(
        [0] * (rank - 1) + [row_start] + [0] * (rank - 1) + [col_start], dtype=np.int64
    )
    padded = g.op.Pad(x, pads, name=name)  # (*batch, size)

    # Add trailing dim for broadcast: (*batch, size, 1)
    x_col = g.op.UnsqueezeAnyOpset(padded, g.MINUS_ONE, name=name)

    # Multiply: (*batch, size, 1) * (size, size) -> (*batch, size, size)
    # The 2-D diagonal plane is currently at the last two dims (out_rank-2, out_rank-1)
    result = g.op.Mul(mask_float, x_col, name=name)

    # If dim1/dim2 are not the last two dims, transpose to put them in the right positions
    if dim1_norm != out_rank - 2 or dim2_norm != out_rank - 1:
        # Build permutation: output position d comes from:
        #   dim1_norm -> rank-1   (first plane dim in result, = out_rank-2)
        #   dim2_norm -> out_rank-1 (second plane dim in result)
        #   others    -> batch dims 0..rank-2 in order
        batch_idx = 0
        perm = [0] * out_rank
        for d in range(out_rank):
            if d == dim1_norm:
                perm[d] = rank - 1
            elif d == dim2_norm:
                perm[d] = out_rank - 1
            else:
                perm[d] = batch_idx
                batch_idx += 1
        res = g.op.Transpose(result, perm=perm, name=name, outputs=outputs)
    else:
        res = g.op.Identity(result, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, itype)
        g.set_rank(res, out_rank)
    return res


def aten_div(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="div"
) -> T:
    "div"
    res, x, y = prepare_inputs_homogeneous_operator(
        g, x, y, f=g.op.Div, name=name, outputs=outputs, sts=sts
    )
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_div_Scalar(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "div"
    return aten_div(g, sts, outputs, x, y, name="div_Scalar")


def aten_div_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: Optional[Any] = None,
    name: str = "div_Tensor",
) -> T:
    "div"
    assert alpha in (None, 1), f"alpha={alpha}, not implemented"
    x, y = prepare_inputs_homogeneous_operator(g, x, y)
    res = g.op.Div(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_div__Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: Optional[Any] = None,
    name: str = "div__Tensor",
) -> T:
    "div"
    return aten_div_Tensor(g, sts, outputs, x, y, alpha, name=name)


def aten_div_Tensor_mode(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    rounding_mode: Optional[str] = None,
    name: str = "div_Tensor_mode",
) -> T:
    "div_Tensor_mode"
    if rounding_mode is None:
        # if it is an integer, we should check is it consistent
        return aten_div(g, sts, outputs, x, y, name=name)

    assert g.has_type(x) or g.has_type(
        y
    ), f"Missing type for {x!r} or {y!r} for 'div_Tensor_mode'{g.get_debug_msg()}"
    assert rounding_mode in {"trunc", "floor"}, (
        f"aten_div_Tensor_mode: nexpected value for round_mode={rounding_mode!r}"
        f"{g.get_debug_msg()}"
    )
    # Div does not support int64...
    itype = g.get_type(x) if g.has_type(x) else g.get_type(y)
    if rounding_mode == "trunc":
        if itype in {TensorProto.INT64, TensorProto.INT32}:
            name = f"{name}_{rounding_mode}_int"
            x, y = prepare_inputs_homogeneous_operator(g, x, y, force_type=TensorProto.FLOAT)
            div = g.op.Div(x, y, name=name)
            trunc = g.op.Mul(
                g.op.Floor(g.op.Abs(div, name=name), name=name),
                g.op.Sign(div, name=name),
                name=name,
            )
            return g.op.Cast(trunc, to=itype, name=name, outputs=outputs)
        name = f"{name}_{rounding_mode}_float"
        x, y = prepare_inputs_homogeneous_operator(g, x, y)
        div = g.op.Div(x, y, name=name)
        return g.op.Mul(
            g.op.Floor(g.op.Abs(div, name=name), name=name),
            g.op.Sign(div, name=name),
            name=name,
            outputs=outputs,
        )
    # rounding_mode == "floor"
    if itype in {TensorProto.INT64, TensorProto.INT32}:
        name = f"{name}_{rounding_mode}_int"
        x, y = prepare_inputs_homogeneous_operator(g, x, y, force_type=TensorProto.FLOAT)
        return g.op.Cast(
            g.op.Floor(g.op.Div(x, y, name=name), name=name), to=itype, name=name, outputs=outputs
        )
    name = f"{name}_{rounding_mode}_float"
    x, y = prepare_inputs_homogeneous_operator(g, x, y)
    return g.op.Floor(g.op.Div(x, y, name=name), name=name, outputs=outputs)


def aten_dot(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T) -> T:
    """Computes the dot product of two 1-D tensors."""
    res = g.op.MatMul(x, y, outputs=outputs, name="dot")
    if not sts:
        set_type_shape_matmul(g, res, x, y)
    return res


def aten_dropout(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    p: T = 0.5,  # float
    training: T = True,  # bool
    name: str = "dropout",
) -> T:
    "dropout"
    if len(outputs) == 1:
        outputs = outputs.copy()
        outputs.append("")
    if isinstance(p, float):
        p = np.array(p, dtype=tensor_dtype_to_np_dtype(g.get_type(x)))
    if isinstance(training, bool):
        training = np.array(training, dtype=np.bool_)
    result, _ = g.op.Dropout(x, p, training, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return result


def aten_feature_dropout(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    p: float,
    train: bool,
    name: str = "feature_dropout",
) -> T:
    """feature_dropout"""
    assert not train, f"feature dropout not implemented for train={train}{g.get_debug_msg()}"
    return aten_dropout(g, sts, outputs, x, p=p, training=train, name=name)


def aten_dropout_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    p: T = 0.5,  # float
    training: T = True,  # bool
    name: str = "dropout_",
) -> T:
    "inplace dropout, we assume inplace modifications were removed"
    return aten_dropout(g, sts, outputs, x, p=p, training=training, name=name)


def aten_einsum(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    equation: str,
    tensors: Sequence[T],
    path: Optional[int] = None,
    name: str = "einsum",
) -> T:
    """einsum"""
    assert path is None, f"not implemented when path={path}{g.get_debug_msg()}"
    return g.op.Einsum(*tensors, equation=equation, outputs=outputs, name=name)


def aten_elu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    alpha: float = 1.0,
    scale: float = 1.0,
    input_scale: int = 1,
    inplace: bool = False,
    name="elu",
) -> T:
    "elu"
    assert input_scale == 1, f"not implemented when input_scale={input_scale}{g.get_debug_msg()}"
    assert not inplace, f"inplace computation is not allowed with onnx{g.get_debug_msg()}"
    if scale == 1:
        res = g.op.Elu(x, alpha=float(alpha), name=name, outputs=outputs)
    else:
        nptype = tensor_dtype_to_np_dtype(g.get_type(x))
        elu = g.op.Elu(x, alpha=float(alpha), name=name)
        res = g.op.Mul(np.array([scale], dtype=nptype), elu, name=name, outputs=outputs)
        set_type_shape_unary_op(g, elu, x)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_elu_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    alpha: float = 1.0,
    scale: float = 1.0,
    input_scale: int = 1,
    inplace: bool = False,
    name="elu_",
) -> T:
    "`elu_`, inplace modifications are not allowed, we assume they were removed"
    assert isinstance(inplace, bool), f"wrong type for inplace{g.get_debug_msg()}"
    return aten_elu(
        g,
        sts,
        outputs,
        x,
        alpha=alpha,
        scale=scale,
        input_scale=input_scale,
        inplace=False,
        name=name,
    )


def aten_embedding(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    weight: T,
    indices: T,
    padding_idx: Optional[int] = None,
    max_norm: Optional[int] = None,
    norm_type: float = 2.0,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
    name: str = "embedding",
) -> T:
    """
    embedding

    ``padding_idx`` is only used for training,
    see :func:`torch.nn.functional.embedding`.
    It is not taken into account.
    """
    if scale_grad_by_freq or sparse or max_norm is not None:
        exc = True
        if g.has_shape(weight):
            shape = g.get_shape(weight)
            if len(shape) > 0 and isinstance(shape[0], int) and shape[0] == padding_idx + 1:
                # padding_idx should probably be -1, shape are probably dynamic
                padding_idx = -1
                exc = False
        if exc:
            raise NotImplementedError(
                f"Not implemented when padding_idx={padding_idx}, or "
                f"scale_grad_by_freq={scale_grad_by_freq} or sparse={sparse} "
                f"or max_norm={max_norm} or norm_type={norm_type} "
                f"are different from the default values, "
                f"weight: {g.get_shape(weight) if g.has_shape(weight) else '?'}, "
                f"indices: {g.get_shape(indices) if g.has_shape(indices) else '?'}"
                f"{g.get_debug_msg()}"
            )
    if (g.has_type(weight) and g.get_type(weight) in (TensorProto.INT64, TensorProto.INT32)) or (
        g.has_type(indices)
        and g.get_type(indices)
        not in (TensorProto.UNDEFINED, TensorProto.INT64, TensorProto.INT32)
    ):
        # Sometimes it is switched
        indices, weight = weight, indices
        assert (
            g.has_type(indices) and g.get_type(indices) in (TensorProto.INT64, TensorProto.INT32)
        ) or (
            g.has_type(weight)
            and g.get_type(weight)
            not in (TensorProto.INT64, TensorProto.INT32, TensorProto.UNDEFINED)
        ), (
            f"indices ({indices!r}) must be integer not "
            f"{g.get_type(indices) if g.has_type(indices) else '-'}, "
            f"weight ({weight!r}) is "
            f"{g.get_type(weight) if g.has_type(weight) else '-'} (switched)"
            f"{g.get_debug_msg()}"
        )
    else:
        assert (
            g.has_type(indices) and g.get_type(indices) in (TensorProto.INT64, TensorProto.INT32)
        ) or (
            g.has_type(weight)
            and g.get_type(weight)
            not in (TensorProto.INT64, TensorProto.INT32, TensorProto.UNDEFINED)
        ), (
            f"indices ({indices!r}) must be integer not "
            f"{g.get_type(indices) if g.has_type(indices) else 0}, "
            f"weight ({weight!r}) is "
            f"{g.get_type(weight) if g.has_type(weight) else 0}"
            f"{g.get_debug_msg()}"
        )

    res = g.op.Gather(weight, indices, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(weight))
        g.set_rank(res, g.get_rank(weight) + g.get_rank(indices) - 1)
    return res


def aten__embedding_bag(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    weight: T,
    indices: T,  # INT64
    offsets: T,  # INT64
    scale_grad_by_freq: bool = False,
    mode: int = 0,  # [0,1,2] indicate ["sum", "mean", "max"]
    sparse: bool = False,
    per_sample_weights: Optional[T] = None,
    include_last_offset: bool = False,
    padding_idx: Optional[int] = None,
    name: str = "_embedding_bag",
) -> Tuple[T, T, T, T]:
    "_embedding_bag"
    return aten_embedding_bag_padding_idx(
        g,
        sts,
        outputs,
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode=mode,
        sparse=sparse,
        per_sample_weights=per_sample_weights,
        include_last_offset=include_last_offset,
        padding_idx=padding_idx if padding_idx is not None and padding_idx >= 0 else None,
        name=name,
    )


def aten_embedding_bag_padding_idx(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    weight: T,
    indices: T,  # INT64
    offsets: T,  # INT64
    scale_grad_by_freq: bool = False,
    mode: int = 0,  # [0,1,2] indicate ["sum", "mean", "max"]
    sparse: bool = False,
    per_sample_weights: Optional[T] = None,
    include_last_offset: bool = False,
    padding_idx: Optional[int] = None,
    name: str = "embedding_bag.padding_idx",
) -> Tuple[T, T, T, T]:
    "embedding_bag.padding_idx"
    assert g.has_type(weight), f"unknown type for weight={weight!r}{g.get_debug_msg()}"
    # There is no sparse tensor in onnx so that should not matter.
    # assert not sparse, (
    #     f"aten_embedding_bag_padding_idx implemented when "
    #     f"sparse is True{g.get_debug_msg()}"
    # )
    assert not scale_grad_by_freq, (
        f"aten_embedding_bag_padding_idx implemented when "
        f"scale_grad_by_freq is True{g.get_debug_msg()}"
    )
    itype = g.get_type(weight)
    name = f"{name}M{mode}"

    if mode == 0:  # sum
        assert (
            g.main_opset >= 13
        ), f"Not implemented for opset={g.main_opset} and mode={mode}{g.get_debug_msg()}"
        op_type = "ReduceSum"
    elif mode == 1:  # mean
        assert (
            g.main_opset >= 18
        ), f"Not implemented for opset={g.main_opset} and mode={mode}{g.get_debug_msg()}"
        op_type = "ReduceMean"
    elif mode == 2:
        assert (
            g.main_opset >= 18
        ), f"Not implemented for opset={g.main_opset} and mode={mode}{g.get_debug_msg()}"
        op_type = "ReduceMax"
    else:
        raise AssertionError(f"Unexpected value for mode={mode}{g.get_debug_msg()}")

    # loop_condition = g.op("Constant", value_t=torch.tensor(1))
    # loop_condition = g.op("Cast", loop_condition, to_i=_C_onnx.TensorProtoDataType.BOOL)
    # zero = g.op("Constant", value_t=torch.tensor([0]))
    loop_condition = g.make_initializer(
        "", np.array(True, dtype=np.bool_), source="aten_embedding_bag_padding_idx.loop"
    )
    zero = g.make_initializer("", g.ZERO, source="aten_embedding_bag_padding_idx.zero")
    one = g.make_initializer("", g.ONE, source="aten_embedding_bag_padding_idx.one")
    very_end = g.make_initializer(
        "",
        np.array([sys.maxsize], dtype=np.int64),
        source="aten_embedding_bag_padding_idx.very_end",
    )

    # indices_len = _unsqueeze_helper(g,
    #   _size_helper(g, indices, g.op("Constant", value_t=torch.tensor(0))),[0],)
    indices_len = g.op.UnsqueezeAnyOpset(
        g.op.Gather(g.op.Shape(indices, name=name), np.array(0, dtype=np.int64), name=name),
        zero,
        name=name,
    )
    if not include_last_offset:
        offsets = g.op.Concat(offsets, indices_len, axis=0, name=name)

    # Offsets holds the starting index position of each bag.
    # So we create a list of the indices slices (determined by
    # offsets) and gather those indices in indices_row.
    # Then we use this subset of indices to gather from embeddings.
    # The embeddings output is a loop scan output,
    # so we can avoid creating a sequence and inserting elements in.
    offsets_starts = g.op.Slice(offsets, zero, very_end, zero, name=name)
    offsets_ends = g.op.Slice(offsets, one, very_end, zero, name=name)

    # loop_len = _size_helper(g, offsets_ends, g.op("Constant", value_t=torch.tensor(0)))
    loop_len = g.op.Gather(g.op.Shape(offsets_ends, name=name), zero, name=name)

    assert (
        g.main_opset >= 18
    ), f"Not implemented for opset={g.main_opset} and mode={mode}{g.get_debug_msg()}"

    nodes = [
        make_node("Gather", [offsets_starts, "block_input_iter"], ["indices_starts"], axis=0),
        make_node("Gather", [offsets_ends, "block_input_iter"], ["indices_ends"], axis=0),
        make_node("Unsqueeze", ["indices_starts", "zero"], ["indices_start"]),
        make_node("Unsqueeze", ["indices_ends", "zero"], ["indices_end"]),
        make_node("Slice", [indices, "indices_start", "indices_end", "zero"], ["indices_row"]),
    ]
    bag_indices = "indices_row"
    if padding_idx is not None:
        padding: Union[T, np.ndarray] = np.array(padding_idx, dtype=np.int64)
        if padding_idx < 0:
            # Unlike _embedding_bag, embedding_bag.padding_idx accepts negative row indices.
            num_embeddings = g.op.Gather(
                g.op.Shape(weight, name=name), np.array(0, dtype=np.int64), name=name
            )
            padding = g.op.Add(num_embeddings, padding, name=name)
        padding = g.op.CastLike(padding, indices, name=name)
        bag_indices = "filtered_indices"
        nodes.extend(
            [
                make_node("Equal", ["indices_row", padding], ["is_padding"]),
                make_node("Not", ["is_padding"], ["keep_index"]),
                make_node("Compress", ["indices_row", "keep_index"], [bag_indices], axis=0),
            ]
        )

    embeddings = "embeddings"
    nodes.append(make_node("Gather", [weight, bag_indices], [embeddings], axis=0))
    if per_sample_weights is not None:
        sample_weights = g.unique_name("sample_weights_row")
        nodes.append(
            make_node(
                "Slice",
                [per_sample_weights, "indices_start", "indices_end", "zero"],
                [sample_weights],
            )
        )
        if padding_idx is not None:
            filtered_weights = g.unique_name("filtered_sample_weights")
            nodes.append(
                make_node("Compress", [sample_weights, "keep_index"], [filtered_weights], axis=0)
            )
            sample_weights = filtered_weights
        nodes.extend(
            [
                make_node("Unsqueeze", [sample_weights, "one"], ["sample_weights_column"]),
                make_node("Mul", [embeddings, "sample_weights_column"], ["weighted_embeddings"]),
            ]
        )
        embeddings = "weighted_embeddings"

    if padding_idx is not None:
        # Add one zero row only to empty bags, which PyTorch reduces to zero in every mode.
        nodes.extend(
            [
                make_node("Shape", [bag_indices], ["bag_size"]),
                make_node("Equal", ["bag_size", "zero"], ["empty_bag"]),
                make_node("Cast", ["empty_bag"], ["extra_rows"], to=TensorProto.INT64),
                make_node("Concat", ["zero", "zero", "extra_rows", "zero"], ["pads"], axis=0),
                make_node("Pad", [embeddings, "pads"], ["nonempty_embeddings"], mode="constant"),
            ]
        )
        embeddings = "nonempty_embeddings"
    nodes.extend(
        [
            make_node(op_type, [embeddings, "zero"], ["reduced_embedings"], keepdims=0),
            make_node("Identity", ["cond"], ["cond_out"]),
        ]
    )
    for i, node in enumerate(nodes):
        node.name = f"loop.embedding_bag_padding_idx.{i}"

    loop_body = make_graph(
        nodes,
        f"loop_body_{name}",
        [
            make_tensor_value_info("block_input_iter", TensorProto.INT64, []),
            make_tensor_value_info("cond", TensorProto.BOOL, []),
        ],
        [
            make_tensor_value_info("cond_out", TensorProto.BOOL, []),
            make_tensor_value_info("reduced_embedings", itype, None),
        ],
        [onh.from_array(g.ZERO, name="zero"), onh.from_array(g.ONE, name="one")],
    )

    g.make_node("Loop", [loop_len, loop_condition], [outputs[0]], body=loop_body, name=name)

    if len(outputs) == 1:
        return outputs[0]

    offsets_shape = g.op.Shape(offsets, name=name)
    if op_type == "ReduceSum":
        offset2bag_shape = g.op.Shape(indices, name=name)
        bag_size_shape = (
            offsets_shape if include_last_offset else g.op.Sub(offsets_shape, one, name=name)
        )
        max_indices_shape = bag_size_shape
    elif op_type == "ReduceMean":
        offset2bag_shape = g.op.Shape(indices, start=0, end=1, name=name)
        bag_size_shape = g.op.Sub(offsets_shape, one, name=name)
        max_indices_shape = bag_size_shape
    elif op_type == "ReduceMax":
        offset2bag_shape = g.op.Shape(indices, start=0, end=1, name=name)
        bag_size_shape = g.op.Sub(offsets_shape, one, name=name)
        # shape = (bag_size.dim[0], weight.dim[1])
        dim_0 = g.op.Gather(bag_size_shape, zero, name=name)
        dim_1 = g.op.Shape(weight, start=1, end=2, name=name)
        max_indices_shape = g.op.Concat(dim_0, dim_1, axis=0, name=name)
    else:
        raise AssertionError(f"Unexpected op_type={op_type!r}{g.get_debug_msg()}")

    offset2bag = g.op.ConstantOfShape(
        offset2bag_shape, value=onh.from_array(g.ZERO), name=name, outputs=[outputs[1]]
    )
    new_outputs = [outputs[0], offset2bag]
    if len(outputs) > 2:
        bag_size = g.op.ConstantOfShape(
            bag_size_shape, value=onh.from_array(g.ZERO), name=name, outputs=[outputs[2]]
        )
        new_outputs.append(bag_size)
    if len(outputs) > 3:
        max_indices = g.op.ConstantOfShape(
            max_indices_shape, value=onh.from_array(g.ZERO), name=name, outputs=[outputs[3]]
        )
        new_outputs.append(max_indices)
    return tuple(new_outputs)


def aten_empty_like(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    memory_format=None,
) -> T:
    "constantofshape"
    return aten_full_like(
        g, sts, outputs, x, 0, dtype=dtype or g.get_type(x), name="empty_like", device=device
    )


def aten_empty_memory_format(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    size: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    requires_grad: bool = False,
    memory_format=None,
    name: str = "zeros",
) -> T:
    "constantofshape"
    assert memory_format is None, f"memory_format={memory_format}{g.get_debug_msg()}"
    return aten_full(
        g,
        sts,
        outputs,
        size,
        fill_value=None,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        requires_grad=requires_grad,
        name=name,
    )


def aten_empty_permuted(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    size: T,
    physical_layout: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    requires_grad: bool = False,
    pin_memory: bool = False,
    name: str = "empty_permuted",
) -> T:
    "constantofshape"
    # strided is unused.
    assert list(physical_layout) == list(range(len(physical_layout))), (
        f"empty_permuted not implemented when physical_layout={physical_layout}, "
        f"size={size}{g.get_debug_msg()}"
    )
    return aten_zeros(
        g,
        sts,
        outputs,
        size,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        requires_grad=requires_grad,
        name=name,
    )


def aten_empty_strided(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    size: T,
    stride: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    requires_grad: bool = False,
    pin_memory: bool = False,
    name: str = "empty_strided",
) -> T:
    "constantofshape"
    # strided is unused.
    return aten_zeros(
        g,
        sts,
        outputs,
        size,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        requires_grad=requires_grad,
        name=name,
    )


def aten__enter_autocast(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], *args: List[Any]
) -> T:
    """
    Returns the function returns a dummy which will be removed
    after the graph is created.
    """
    assert all((not isinstance(x, str) or x in {"cpu", "cuda"}) for x in args), (
        f"The function should not take any tensors as input but types are "
        f"{[type(_) for _ in args]}: {args}{g.get_debug_msg()}"
    )
    return g.make_node("Constant", [], value_ints=[1], name="_enter_autocast")


def aten_erf(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "erf"
) -> T:
    """erf"""

    res = g.op.Erf(x, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_erfc(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "erfc"
) -> T:
    """Computes the complementary error function, erfc(x) = 1 - erf(x)."""
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    one = np.array([1], dtype=dtype)
    res = g.op.Sub(one, g.op.Erf(x, name=name), name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_erfinv(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "erfinv"
) -> T:
    """Computes the inverse error function via Winitzki approximation + Newton refinement."""
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    # Winitzki (2008) single-formula approximation:
    #   u = ln((1 - x) * (1 + x))            [= ln(1 - x^2), negative for |x| < 1]
    #   p = 2/(pi*a) + u/2,  a = 0.147
    #   erfinv(x) ~ sign(x) * sqrt(sqrt(p^2 - u/a) - p)
    # max error ~ 1.2e-4; three Newton steps bring it to float32 precision.
    a = 0.147
    two_over_pi_a = np.array([2.0 / (math.pi * a)], dtype=dtype)
    inv_a = np.array([1.0 / a], dtype=dtype)
    half = np.array([0.5], dtype=dtype)
    one = np.array([1], dtype=dtype)
    sqrt_pi_over_2 = np.array([math.sqrt(math.pi) / 2.0], dtype=dtype)

    # u = ln((1 - x) * (1 + x))  — more numerically stable than ln(1 - x^2)
    u = g.op.Log(
        g.op.Mul(g.op.Sub(one, x, name=name), g.op.Add(one, x, name=name), name=name), name=name
    )
    # p = 2/(pi*a) + u/2
    p = g.op.Add(two_over_pi_a, g.op.Mul(half, u, name=name), name=name)
    # inner = sqrt(p^2 - u/a) - p  (always >= 0 for |x| < 1)
    inner = g.op.Sub(
        g.op.Sqrt(
            g.op.Sub(g.op.Mul(p, p, name=name), g.op.Mul(inv_a, u, name=name), name=name),
            name=name,
        ),
        p,
        name=name,
    )
    # Initial estimate: y = sign(x) * sqrt(inner)
    y = g.op.Mul(g.op.Sign(x, name=name), g.op.Sqrt(inner, name=name), name=name)
    # Newton refinement: y -= (erf(y) - x) * sqrt(pi)/2 * exp(y^2)
    # Step 1
    y2 = g.op.Mul(y, y, name=name)
    err = g.op.Sub(g.op.Erf(y, name=name), x, name=name)
    corr = g.op.Mul(err, g.op.Mul(sqrt_pi_over_2, g.op.Exp(y2, name=name), name=name), name=name)
    y = g.op.Sub(y, corr, name=name)
    # Step 2
    y2 = g.op.Mul(y, y, name=name)
    err = g.op.Sub(g.op.Erf(y, name=name), x, name=name)
    corr = g.op.Mul(err, g.op.Mul(sqrt_pi_over_2, g.op.Exp(y2, name=name), name=name), name=name)
    y = g.op.Sub(y, corr, name=name)
    # Step 3 (final, writes to outputs)
    y2 = g.op.Mul(y, y, name=name)
    err = g.op.Sub(g.op.Erf(y, name=name), x, name=name)
    corr = g.op.Mul(err, g.op.Mul(sqrt_pi_over_2, g.op.Exp(y2, name=name), name=name), name=name)
    res = g.op.Sub(y, corr, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_eq(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="eq"
) -> T:
    "equal"
    x, y = prepare_inputs_homogeneous_operator(g, x, y)
    res = g.op.Equal(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, cmp_op=True)
    return res


def aten_eq_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name="eq_Tensor",
) -> T:
    "equal"
    return aten_eq(g, sts, outputs, x, y, name=name)


def aten_eq_Scalar(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "equal"
    return aten_eq(g, sts, outputs, x, y)


def aten_exp(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "exp"
) -> T:
    "exp"
    res = g.make_node("Exp", [x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_exp2(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "exp2"
) -> T:
    """exp2 — Computes ``2 ** x``, casting integer inputs to float32 first."""
    assert g.has_type(x), f"exp2: type of {x!r} must be known{g.get_debug_msg()}"
    itype = g.get_type(x)
    if itype not in {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
    }:
        # torch.exp2 returns float32 for integer inputs
        x = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
        itype = TensorProto.FLOAT
    dtype = tensor_dtype_to_np_dtype(itype)
    ln2 = np.array(math.log(2), dtype=dtype)
    res = g.op.Exp(g.op.Mul(x, ln2, name=name), name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_expm1(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "expm1"
) -> T:
    """expm1"""
    assert g.get_type(x), f"Type of {x!r} is unknown{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    res = g.op.Sub(g.op.Exp(x, name=name), np.array([1], dtype=dtype), name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten__exit_autocast(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    output_of_enter_auto_cast: T,
) -> T:
    """
    Returns the function returns a dummy which will be removed
    after the graph is created.
    """
    return g.make_node("Identity", [output_of_enter_auto_cast], name="_exit_autocast")


def aten_expand(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    sizes: Union[T, List[Union[int, str]]],
    implicit: bool = False,
    name: str = "expand",
) -> T:
    "expand"
    assert not implicit, f"Unexpected value for implicit={implicit!r}"

    if not isinstance(sizes, str) and all_int(sizes) and min(sizes) >= 0:
        # static sizes
        name = f"{name}_A"
        res = g.op.Expand(x, np.array(sizes, dtype=np.int64), outputs=outputs, name=name)
        if not sts:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, tuple(sizes))
        return res

    if not isinstance(sizes, str) and g.has_shape(x):
        name = f"{name}_B"
        true_shape = shape = g.get_shape(x)
        while len(shape) < len(sizes):
            shape = (1, *shape)
        assert len(shape) == len(sizes), (
            f"Unable to expand x with shape={true_shape} (expanded shape={shape}"
            f"because sizes={sizes}{g.get_debug_msg()}"
        )
        expanded_n = len(shape) - len(true_shape)
        new_shape = []
        is_static = True
        if expanded_n == 0:
            for b in sizes:
                if b == -1:
                    assert isinstance(b, int), (
                        f"Not implemented when the shape is not fully known, "
                        f"shape={shape} for x as sizes={sizes}{g.get_debug_msg()}"
                    )
                    new_shape.append(1)
                    is_static &= False
                else:
                    new_shape.append(b)
                    is_static &= isinstance(b, int)
        else:
            for di, (a, b) in enumerate(zip(shape, sizes)):
                if b == -1:
                    assert isinstance(b, int), (
                        f"Not implemented when the shape is not fully known, "
                        f"shape={shape} for x as sizes={sizes}{g.get_debug_msg()}"
                    )
                    if isinstance(a, int):
                        new_shape.append(a)
                    else:
                        if (
                            a in g.dynamic_objects
                            and isinstance(g.dynamic_objects[a], str)
                            and g.has_name(g.dynamic_objects[a])
                        ):
                            new_shape.append(g.dynamic_objects[a])
                        else:
                            # Here the shape is a string,
                            # it must be a dynamic shape, not a result.
                            # example: a = "dyn", b = -1
                            ds = g.op.Shape(
                                x, start=di - expanded_n, end=di + 1 - expanded_n, name=name
                            )
                            new_shape.append(ds)
                            g.add_dynamic_object(a, ds)
                        is_static = False
                else:
                    new_shape.append(b)
                    is_static = False
        i_new_shape = (
            np.array(new_shape, dtype=np.int64)
            if is_static
            else g.make_shape_from_results(new_shape, name=f"{name}_neg")
        )
        res = g.op.Expand(x, i_new_shape, outputs=outputs, name=f"{name}_neg")
        if not sts:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, tuple(new_shape))
        return res

    if isinstance(sizes, (list, tuple)):
        # A combination of static and dynamic dimensions.
        new_shape = g.make_shape_from_results(list(sizes), name=f"{name}_dyn")
    else:
        new_shape = sizes

    res = g.op.Expand(
        x, g.op.Abs(new_shape, name=f"{name}_dyn"), outputs=outputs, name=f"{name}_dyn"
    )
    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_rank(res, len(sizes))
    return res


def aten_expand_as(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    like: T,
    name: str = "expand_as",
) -> T:
    """expand_as"""

    shape = g.op.Shape(like, name=name)
    res = g.op.Expand(x, shape, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, like, itype=g.get_type(x))
    return res


def aten__fftn_onnx(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    n: Optional[Union[int, Tuple[int, ...]]],
    dim: List[int],
    norm: Union[str, int],
    inverse: bool,
    onesided: bool,
    name: str = "_fftn_onnx",
) -> T:
    """_fftn_onnx"""
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    assert (
        n is not None or dim is not None
    ), f"FFT Not implemented yet when dim={dim} and n={n}{g.get_debug_msg()}"
    if n is None:
        n = [None for _ in range(len(dim))]
    assert (
        dim is not None and n is not None and all_int(dim) and len(dim) == len(n)
    ), f"FFT Not implemented yet when dim={dim} and n={n}{g.get_debug_msg()}"
    n_fft = len(dim)

    float_types = {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.BFLOAT16,
        TensorProto.FLOAT16,
    }
    itype = g.get_type(x)
    ritype = itype
    assert itype in float_types, f"Unexpected type {itype} for x={x!r}{g.get_debug_msg()}"

    nsq = g.op.UnsqueezeAnyOpset(x, np.array([-1], dtype=np.int64), name=name)

    dims, ns = [], []
    if n_fft == 1:
        d_ = dim[0] + (-1 if dim[0] < 0 else 0)
        res = g.op.DFTAnyOpset(
            nsq,
            None if n[0] is None else np.array(n[0], dtype=np.int64),
            np.array(d_, dtype=np.int64),
            inverse=1 if inverse else 0,
            onesided=1 if onesided else 0,
            name=name,
        )
        dims.append(d_)
        ns.append(n)
    else:
        res = nsq
        dims, ns = [], []
        for axis, lth in zip(dim, n):
            d_ = axis + (-1 if axis < 0 else 0)
            res = g.op.DFTAnyOpset(
                res,
                None if lth is None else np.array(lth, dtype=np.int64),
                np.array(d_, dtype=np.int64),
                inverse=1 if inverse else 0,
                onesided=1 if onesided else 0,
                name=name,
            )
            ns.append(lth)
            dims.append(d_)

    # Normalization constant
    sample = None
    if norm in (1, "forward", 2, "ortho"):
        # rk = g.get_rank(x)
        ones = []
        for axis, lth in zip(dim, n):
            if lth is None:
                s = (
                    g.op.Shape(x, start=axis, name=name)
                    if axis == -1
                    else g.op.Shape(x, start=axis, end=axis + 1, name=name)
                )
                ones.append(s)
            else:
                ones.append(lth)

        conc = [(np.array([i], dtype=np.int64) if isinstance(i, int) else i) for i in ones]
        if len(conc) == 1:
            sample = g.op.Cast(conc[0], to=ritype, name=name)
        else:
            sample = g.op.ReduceProdAnyOpset(
                g.op.Cast(g.op.Concat(*conc, axis=0, name=name), to=ritype, name=name),
                g.ZERO,
                name=name,
                keepdims=1,
            )

    # Normalization
    if norm in (1, "forward"):
        if inverse:
            normalized = g.op.Mul(res, sample, name=name)
        else:
            normalized = g.op.Div(res, sample, name=name)
    elif norm in (0, "backward", None):
        normalized = res
    elif norm in (2, "ortho"):
        if inverse:
            normalized = g.op.Mul(res, g.op.Sqrt(sample, name=name), name=name)
        else:
            normalized = g.op.Div(res, g.op.Sqrt(sample, name=name), name=name)
    else:
        raise AssertionError(f"Unexpected value for norm={norm!r}{g.get_debug_msg()}")

    # At this stage, the result form ONNX is real, we create a complex number.
    if itype in float_types:
        if itype == TensorProto.FLOAT:
            fitype = TensorProto.COMPLEX64
        elif itype == TensorProto.DOUBLE:
            fitype = TensorProto.COMPLEX128
        else:
            raise AssertionError(
                f"Not implemented at this stage with itype={itype} "
                f"for x={x!r}{g.get_debug_msg()}"
            )
    else:
        # Already complex
        fitype = itype

    g.add_domain("ai.onnx.complex", 1)
    final = g.anyop.ToComplex(normalized, name=name, outputs=outputs, domain="ai.onnx.complex")
    if not sts:
        g.set_type(final, fitype)
    return final


def aten__fft_r2c(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    n: Optional[int],
    dim: List[int],
    norm: Union[str, int],
    onesided: bool,
    inverse: bool = False,
    name: str = "_fft_r2c",
) -> T:
    """_fft_r2c"""
    return aten__fftn_onnx(
        g, sts, outputs, x, n=n, dim=dim, norm=norm, inverse=inverse, onesided=onesided, name=name
    )


def aten_fft_fft(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    n: Optional[int] = None,
    dim: int = -1,
    norm: Optional[str] = None,
    name: str = "fft_fft",
) -> T:
    """fft_fft"""
    return aten__fft_r2c(
        g,
        sts,
        outputs,
        x,
        n=[n] if isinstance(n, int) else n,
        dim=[dim] if isinstance(dim, int) else dim,
        norm=norm,
        name=name,
        onesided=False,
    )


def aten_fft_ifft(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    n: Optional[int] = None,
    dim: int = -1,
    norm: Optional[str] = None,
    name: str = "fft_ifft",
) -> T:
    """fft_ifft"""
    return aten__fft_r2c(
        g,
        sts,
        outputs,
        x,
        n=[n] if isinstance(n, int) else n,
        dim=[dim] if isinstance(dim, int) else dim,
        norm=norm,
        name=name,
        onesided=False,
        inverse=True,
    )


def aten_fft_fft2(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    s: Optional[Tuple[int, int]] = None,
    dim: Tuple[int, int] = -1,
    norm: Optional[str] = None,
    name: str = "fft_fft",
) -> T:
    """fft_fft2"""
    return aten__fft_r2c(g, sts, outputs, x, n=s, dim=dim, norm=norm, name=name, onesided=False)


def aten_fft_ifft2(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    s: Optional[Tuple[int, int]] = None,
    dim: Tuple[int, int] = -1,
    norm: Optional[str] = None,
    name: str = "fft_ifft2",
) -> T:
    """fft_fft2"""
    return aten__fft_r2c(
        g, sts, outputs, x, n=s, dim=dim, norm=norm, name=name, inverse=True, onesided=False
    )


def aten__fft_c2r(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Union[List[int], Tuple[int, ...]],
    normalization: int,
    last_dim_size: int,
    name: str = "_fft_c2r",
) -> T:
    """_fft_c2r"""
    dim_name = g.make_initializer("", np.array(dim, dtype=np.int64), source=f"{name}.dim")
    normalization_name = g.make_initializer(
        "", np.array(normalization, dtype=np.int64), source=f"{name}.normalization"
    )
    last_dim_size_name = g.make_initializer(
        "", np.array(last_dim_size, dtype=np.int64), source=f"{name}.last_dim_size"
    )
    g.add_domain("ai.onnx.complex", 1)
    res = g.make_node(
        "FftC2r",
        [x, dim_name, normalization_name, last_dim_size_name],
        outputs=outputs,
        domain="ai.onnx.complex",
        name=name,
    )
    if not sts and g.has_type(x):
        itype = g.get_type(x)
        if itype == TensorProto.COMPLEX64:
            otype = TensorProto.FLOAT
        elif itype == TensorProto.COMPLEX128:
            otype = TensorProto.DOUBLE
        else:
            otype = itype
        g.set_type(res, otype)
        if g.has_shape(x):
            shape_x = list(g.get_shape(x))
            rank = len(shape_x)
            if rank > 0:
                dim_pos = [d + rank if d < 0 else d for d in dim]
                if dim_pos and 0 <= dim_pos[-1] < rank:
                    shape_x[dim_pos[-1]] = last_dim_size
            g.set_shape(res, tuple(shape_x))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_fft_irfft2(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    s: Optional[Tuple[int, int]] = None,
    dim: Tuple[int, int] = (-2, -1),
    norm: Optional[str] = None,
    name: str = "fft_irfft2",
) -> T:
    """fft_irfft2"""
    dim_name = g.make_initializer("", np.array(dim, dtype=np.int64), source=f"{name}.dim")
    s_name = g.make_initializer(
        "", np.array([-1, -1] if s is None else list(s), dtype=np.int64), source=f"{name}.s"
    )
    norm_code = {None: 0, "backward": 0, "forward": 1, "ortho": 2}
    assert norm in norm_code, f"Unexpected value for norm={norm!r}{g.get_debug_msg()}"
    norm_name = g.make_initializer(
        "", np.array(norm_code[norm], dtype=np.int64), source=f"{name}.norm"
    )

    g.add_domain("ai.onnx.complex", 1)
    res = g.make_node(
        "FftIrfft2",
        [x, s_name, dim_name, norm_name],
        outputs=outputs,
        domain="ai.onnx.complex",
        name=name,
    )
    if not sts and g.has_type(x):
        itype = g.get_type(x)
        if itype == TensorProto.COMPLEX64:
            otype = TensorProto.FLOAT
        elif itype == TensorProto.COMPLEX128:
            otype = TensorProto.DOUBLE
        else:
            otype = itype
        g.set_type(res, otype)
        if g.has_shape(x):
            shape_x = list(g.get_shape(x))
            rank = len(shape_x)
            dim_pos = [d + rank if d < 0 else d for d in dim]
            if dim_pos and 0 <= dim_pos[-1] < rank:
                if s is not None:
                    shape_x[dim_pos[-1]] = s[-1]
                else:
                    size = shape_x[dim_pos[-1]]
                    shape_x[dim_pos[-1]] = None if size in (None, "?") else (size - 1) * 2
            if s is not None and len(dim_pos) >= 2 and 0 <= dim_pos[-2] < rank:
                shape_x[dim_pos[-2]] = s[-2]
            g.set_shape(res, tuple(shape_x))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_istft(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    n_fft: int,
    hop_length: Optional[int] = None,
    win_length: Optional[int] = None,
    window: Optional[T] = None,
    center: bool = True,
    normalized: bool = False,
    onesided: Optional[bool] = None,
    length: Optional[int] = None,
    return_complex: bool = False,
    name: str = "istft",
) -> T:
    """istft"""
    assert isinstance(n_fft, int), f"Unexpected type {type(n_fft)} for n_fft{g.get_debug_msg()}"
    if hop_length is None:
        hop_length = n_fft // 4
    if win_length is None:
        win_length = n_fft

    n_fft_name = g.make_initializer("", np.array(n_fft, dtype=np.int64), source=f"{name}.n_fft")
    hop_length_name = g.make_initializer(
        "", np.array(hop_length, dtype=np.int64), source=f"{name}.hop_length"
    )
    win_length_name = g.make_initializer(
        "", np.array(win_length, dtype=np.int64), source=f"{name}.win_length"
    )
    center_name = g.make_initializer(
        "", np.array(int(center), dtype=np.int64), source=f"{name}.center"
    )
    normalized_name = g.make_initializer(
        "", np.array(int(normalized), dtype=np.int64), source=f"{name}.normalized"
    )
    onesided_name = g.make_initializer(
        "",
        np.array(-1 if onesided is None else int(onesided), dtype=np.int64),
        source=f"{name}.onesided",
    )
    length_name = g.make_initializer(
        "",
        np.array(-1 if length is None else int(length), dtype=np.int64),
        source=f"{name}.length",
    )
    return_complex_name = g.make_initializer(
        "", np.array(int(return_complex), dtype=np.int64), source=f"{name}.return_complex"
    )

    inputs = [
        x,
        n_fft_name,
        hop_length_name,
        win_length_name,
        center_name,
        normalized_name,
        onesided_name,
        length_name,
        return_complex_name,
    ]
    if window is not None:
        inputs.append(window)

    g.add_domain("ai.onnx.complex", 1)
    res = g.make_node("Istft", inputs, outputs=outputs, domain="ai.onnx.complex", name=name)
    if not sts and g.has_type(x):
        itype = g.get_type(x)
        if return_complex:
            otype = itype
        elif itype == TensorProto.COMPLEX64:
            otype = TensorProto.FLOAT
        elif itype == TensorProto.COMPLEX128:
            otype = TensorProto.DOUBLE
        else:
            otype = itype
        g.set_type(res, otype)
        if g.has_shape(x):
            shape_x = g.get_shape(x)
            out_shape = (*tuple(shape_x[:-2]), length if length is not None else None)
            g.set_shape(res, out_shape)
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x) - 1)
    return res


def aten_fft_fftshift(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    name: str = "fft_fftshift",
) -> T:
    """Shifts the zero-frequency component to the center of the spectrum.

    Equivalent to rolling each specified dimension by ``n // 2`` where ``n``
    is the size of that dimension.  Supports dynamic shapes.
    """
    assert g.has_rank(x), f"Missing rank for {x!r}{g.get_debug_msg()}"
    rank = g.rank(x)

    if dim is None:
        dims = list(range(rank))
    elif isinstance(dim, int):
        dims = [dim]
    else:
        dims = list(dim)

    result = x
    for d in dims:
        # n = size along dimension d (1-D int64 tensor of length 1)
        n_tensor = g.op.Shape(result, start=d, end=d + 1, name=name)
        # floor_half = n // 2, ceil_half = n - n // 2
        floor_half = g.op.Div(n_tensor, np.array([2], dtype=np.int64), name=name)
        ceil_half = g.op.Sub(n_tensor, floor_half, name=name)
        # fftshift: split at ceil(n/2): head=x[:ceil], tail=x[ceil:]; result=concat(tail, head)
        split_sizes = g.op.Concat(ceil_half, floor_half, axis=0, name=name)
        head, tail = g.op.Split(result, split_sizes, axis=d, outputs=2, name=name)
        result = g.op.Concat(tail, head, axis=d, name=name)
        g.set_type(result, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(result, g.get_shape(x))

    return g.op.Identity(result, name=name, outputs=outputs)


def aten_fft_ifftshift(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    name: str = "fft_ifftshift",
) -> T:
    """Computes the inverse of fftshift.

    Equivalent to rolling each specified dimension by ``-(n // 2)`` (i.e.
    rolling by ``+n // 2`` in the opposite direction), where ``n`` is the
    size of that dimension.  Supports dynamic shapes.
    """
    assert g.has_rank(x), f"Missing rank for {x!r}{g.get_debug_msg()}"
    rank = g.rank(x)

    if dim is None:
        dims = list(range(rank))
    elif isinstance(dim, int):
        dims = [dim]
    else:
        dims = list(dim)

    result = x
    for d in dims:
        # n = size along dimension d (1-D int64 tensor of length 1)
        n_tensor = g.op.Shape(result, start=d, end=d + 1, name=name)
        # floor_half = n // 2, ceil_half = n - n // 2
        floor_half = g.op.Div(n_tensor, np.array([2], dtype=np.int64), name=name)
        ceil_half = g.op.Sub(n_tensor, floor_half, name=name)
        # ifftshift: split at floor(n/2): head=x[:floor], tail=x[floor:];
        # result=concat(tail, head)
        split_sizes = g.op.Concat(floor_half, ceil_half, axis=0, name=name)
        head, tail = g.op.Split(result, split_sizes, axis=d, outputs=2, name=name)
        result = g.op.Concat(tail, head, axis=d, name=name)
        g.set_type(result, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(result, g.get_shape(x))

    return g.op.Identity(result, name=name, outputs=outputs)


def aten_fill_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    v: T,
    name: str = "fill_Scalar",
) -> T:
    "constantofshape"
    if g.has_shape(x) and is_static_shape(g.get_shape(x)):
        return aten_full(
            g, sts, outputs, g.get_shape(x), v, dtype=g.get_type(x), name=f"{name}_static"
        )
    return aten_full_like(
        g, sts, outputs, x, v, dtype=g.get_type(x), name=f"{name}_dynamic"  # full like
    )


def aten_fill_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    v: T,
    name: str = "fill_Tensor",
) -> T:
    "constantofshape"
    assert g.get_type(x) == g.get_type(
        v
    ), f"Type mismatch {g.get_type(x)} != {g.get_type(v)}{g.get_debug_msg()}"
    shape = g.op.Shape(x, name=name)
    return g.op.Expand(v, shape, name=name, outputs=outputs)


def aten_flatten(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    start_dim: int = 1,
    end_dim: int = -1,
    name: str = "flatten",
) -> T:
    "flatten"
    return aten_flatten_using_ints(
        g, sts, outputs, x, start_dim=start_dim, end_dim=end_dim, name=name
    )


def aten_flatten_using_ints(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    start_dim: int = 1,
    end_dim: int = -1,
    name: str = "flatten_using_ints",
) -> T:
    "flatten"
    if start_dim < 0:
        assert g.has_rank(x), f"Current implementation requires rank of {x!r}{g.get_debug_msg()}"
        rk = g.get_rank(x)
        start_dim += rk
    if start_dim != 0:
        if g.has_rank(x):
            rk = g.get_rank(x)
            if end_dim == rk - 1:
                end_dim = -1
        if end_dim == -1:
            name = f"{name}f1"
            take = g.op.Shape(x, name=name, start=0, end=start_dim)
            resh = g.op.Concat(take, g.MINUS_ONE, axis=0, name=name)
            return g.op.Reshape(x, resh, outputs=outputs, name=name)

        name = f"{name}f2"
        take1 = g.op.Shape(x, name=name, start=0, end=start_dim)
        take2 = g.op.Shape(x, name=name, start=end_dim + 1)
        resh = g.op.Concat(take1, g.MINUS_ONE, take2, axis=0, name=name)
        return g.op.Reshape(x, resh, outputs=outputs, name=name)

    # start_dim == 0
    if end_dim == -1:
        # Flattens everything
        name = f"{name}f3"
        res = g.op.Reshape(x, g.MINUS_ONE, outputs=outputs, name=name)
    else:
        name = f"{name}f4"
        if end_dim < 0:
            assert g.has_rank(
                x
            ), f"Current implementation requires rank of {x!r}{g.get_debug_msg()}"
            rk = g.get_rank(x)
            start_dim += rk
        shape_x = g.op.Shape(x, start=end_dim + 1, name=name)
        new_shape = g.op.Concat(g.MINUS_ONE, shape_x, axis=0, name=name)
        res = g.op.Reshape(x, new_shape, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
    return res


def aten_flip(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dims: List[int],
    name: str = "flip",
) -> T:
    """flip"""
    if not dims:
        res = g.op.Identity(x, outputs=outputs, name=name)
    else:
        cst = np.array([-1] * len(dims), dtype=np.int64)
        cst_end = np.array([_INT64_MIN] * len(dims), dtype=np.int64)
        res = g.op.Slice(
            x, cst, cst_end, np.array(dims, dtype=np.int64), cst, outputs=outputs, name=name
        )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_fliplr(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "fliplr"
) -> T:
    """Flips the input tensor left-to-right (along dimension 1)."""
    cst_neg1 = np.array([-1], dtype=np.int64)
    cst_min = np.array([_INT64_MIN], dtype=np.int64)
    res = g.op.Slice(
        x, cst_neg1, cst_min, np.array([1], dtype=np.int64), cst_neg1, outputs=outputs, name=name
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_flipud(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "flipud"
) -> T:
    """Flips the input tensor up-to-down (along dimension 0)."""
    cst_neg1 = np.array([-1], dtype=np.int64)
    cst_min = np.array([_INT64_MIN], dtype=np.int64)
    res = g.op.Slice(
        x, cst_neg1, cst_min, np.array([0], dtype=np.int64), cst_neg1, outputs=outputs, name=name
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_floor(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    """floor"""
    res = g.op.Floor(x, name="floor", outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_floordiv(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    """floor + div"""
    return aten_floor_divide(g, sts, outputs, x, y, name="floordiv")


def aten_floor_divide(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name="floor_divide",
) -> T:
    """floor + div"""
    if isinstance(y, str) and isinstance(x, str):
        div = g.op.Div(x, y, name=name)
        itype = g.get_type(x)
        g.set_rank(div, max(g.get_rank(x), g.get_rank(y)))
    elif isinstance(x, str) and isinstance(y, int):
        assert g.has_rank(x), f"missing rank for {x!r}{g.get_debug_msg()}"
        itype = g.get_type(x)
        dtype = tensor_dtype_to_np_dtype(itype)
        cst = np.array([y] if g.get_rank(x) > 0 else y, dtype=dtype)
        div = g.op.Div(x, cst, name=name)
        if g.has_shape(x):
            g.set_shape(div, g.get_shape(x))
        else:
            g.set_rank(div, g.get_rank(x))
    elif isinstance(x, int) and isinstance(y, str):
        assert g.has_rank(y), f"missing rank for {y!r}{g.get_debug_msg()}"
        itype = g.get_type(y)
        dtype = tensor_dtype_to_np_dtype(itype)
        div = g.op.Div(np.array([x] if g.get_rank(y) > 0 else x, dtype=dtype), y, name=name)
        if g.has_shape(y):
            g.set_shape(div, g.get_shape(y))
        else:
            g.set_rank(div, g.get_rank(y))
    else:
        raise AssertionError(
            f"Unable to implement floordiv for types {[type(x), type(y)]}{g.get_debug_msg()}"
        )

    g.set_type(div, itype)
    if itype in {TensorProto.INT64, TensorProto.INT32, TensorProto.UINT64, TensorProto.UINT32}:
        res = g.op.Identity(div, outputs=outputs, name=name)
    else:
        assert itype in {
            TensorProto.FLOAT,
            TensorProto.DOUBLE,
            TensorProto.FLOAT16,
            TensorProto.BFLOAT16,
        }, f"Unexpected itype={itype}{g.get_debug_msg()}"
        res = g.op.Floor(div, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, itype)
        if g.has_shape(div):
            g.set_shape(res, g.get_shape(div))
        else:
            g.set_rank(res, g.get_rank(div))
    return res


def aten_frac(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "frac"
) -> T:
    """Computes the fractional part of each element: ``frac(x) = x - trunc(x)``."""
    trunc_x = g.op.Mul(
        g.op.Floor(g.op.Abs(x, name=name), name=name), g.op.Sign(x, name=name), name=name
    )
    res = g.op.Sub(x, trunc_x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_frexp(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "frexp"
) -> Tuple[T, T]:
    """Delegates ``torch.frexp`` to :func:`aten_frexp_Tensor`."""
    return aten_frexp_Tensor(g, sts, outputs, x, name=name)


def aten_frexp_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "frexp_Tensor",
) -> Tuple[T, T]:
    """Decomposes ``x`` into mantissa and exponent so that
    ``x = mantissa * 2 ** exponent`` with ``0.5 <= |mantissa| < 1``.

    Returns:
        A tuple ``(mantissa, exponent)`` where *mantissa* has the same dtype as
        *x* and *exponent* is an ``INT32`` tensor with the same shape.
    """
    if len(outputs) == 1:
        outputs = [f"{outputs[0]}#0", f"{outputs[0]}#1"]
    assert len(outputs) == 2, f"frexp expects 2 outputs, got {len(outputs)}{g.get_debug_msg()}"
    assert g.has_type(x), f"frexp: type of {x!r} must be known{g.get_debug_msg()}"
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)

    abs_x = g.op.Abs(x, name=name)
    is_zero = g.op.Equal(abs_x, np.array(0, dtype=dtype), name=name)

    # Replace 0 with 1 to avoid log(0) = -inf when computing the exponent.
    safe_abs = g.op.Where(is_zero, np.array(1, dtype=dtype), abs_x, name=name)

    # exponent = floor(log2(|x|)) + 1  (gives 0.5 <= |mantissa| < 1)
    log2_abs = g.op.Div(
        g.op.Log(safe_abs, name=name), np.array(math.log(2), dtype=dtype), name=name
    )
    exp_float = g.op.Add(g.op.Floor(log2_abs, name=name), np.array(1, dtype=dtype), name=name)

    # Cast exponent to INT32, forcing zero wherever the input was zero.
    exp_int_raw = g.op.Cast(exp_float, to=TensorProto.INT32, name=name)
    exp_int = g.op.Where(
        is_zero, np.array(0, dtype=np.int32), exp_int_raw, name=name, outputs=outputs[1:]
    )

    # mantissa = x / 2^exponent = x * 2^(-exponent)
    mantissa = g.op.Mul(
        x,
        g.op.Pow(np.array(2, dtype=dtype), g.op.Neg(exp_float, name=name), name=name),
        name=name,
        outputs=outputs[:1],
    )

    if not sts:
        set_type_shape_unary_op(g, mantissa, x)
        g.set_type(exp_int, TensorProto.INT32)
        if g.has_rank(x):
            g.set_rank(exp_int, g.get_rank(x))
    return mantissa, exp_int


def aten_full(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    size: T,
    fill_value: Optional[float],
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    requires_grad: bool = False,
    name: str = "full",
) -> T:
    "constantofshape"
    assert layout in (None, g.torch.strided), (
        f"full not implemented for layout={layout!r} is not None, "
        f"size={size!r}, dtype={dtype}{g.get_debug_msg()}"
    )
    assert not requires_grad, "aten_full does not implement requires_grad"
    assert not pin_memory, "full not implemented for pin_memory=True"
    assert fill_value is None or isinstance(
        fill_value, (float, int)
    ), f"Unexpected type {type(fill_value)} for fill_value."

    new_shape = None

    if isinstance(size, tuple) and all_int(size):
        if len(size) == 0:
            tsize = None
        else:
            tsize = np.array(size, dtype=np.int64)
            new_shape = size
    elif isinstance(size, (list, tuple)):
        if len(size) == 0:
            tsize = None
        elif all_int(size):
            tsize = np.array(size, dtype=np.int64)
            new_shape = size
        else:
            tsize = g.make_shape_from_results(size, name=f"{name}_make_shape")
    elif isinstance(size, str):
        if g.has_shape(size) and is_static_shape(size):
            tsize = np.array(g.get_shape(size), dtype=np.int64)
        else:
            tsize = size
    else:
        raise RuntimeError(f"Unexpected type {type(size)} for size.")

    if dtype is None:
        if fill_value is None or isinstance(fill_value, float):
            value = np.array(
                fill_value if fill_value is not None else 0, dtype=np.float32
            ).reshape((1,))
            itype = TensorProto.FLOAT
            suffx = "A"
        elif isinstance(fill_value, int):
            value = np.array(fill_value, dtype=np.int64).reshape((1,))
            itype = TensorProto.INT64
            suffx = "B"
        else:
            itype = torch_dtype_to_onnx_dtype(type(fill_value))
            ntype = tensor_dtype_to_np_dtype(itype)
            value = np.array(fill_value, dtype=ntype).reshape((1,))
            suffx = "C"
    else:
        if isinstance(dtype, str):
            assert g.is_constant(dtype), f"{dtype!r} should be a constant{g.get_debug_msg()}"
            itype = int(g.get_constant(dtype, computed_value=True))
        else:
            itype = dtype if isinstance(dtype, int) else torch_dtype_to_onnx_dtype(dtype)
        ntype = tensor_dtype_to_np_dtype(itype)
        value = np.array(0 if fill_value is None else fill_value, dtype=ntype).reshape((1,))
        suffx = "D"

    if tsize is None:
        # A scalar
        v = onh.from_array(value.squeeze())
        res = g.op.Constant(value=v, outputs=outputs, name=f"{name}{suffx}1")
        if not sts:
            g.set_type(res, itype)
            g.set_shape(res, tuple())
            if device is not None:
                g.set_device(res, device)
        return res

    res = g.op.ConstantOfShape(
        tsize, value=onh.from_array(value), outputs=outputs, name=f"{name}{suffx}2"
    )
    if not sts:
        g.set_type(res, itype)
        if new_shape:
            g.set_shape(res, new_shape)
        if device is not None:
            g.set_device(res, device)
    return res


def aten_full_like(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    fill_value: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    memory_format=None,
    name: str = "full_like",
) -> T:
    "constantofshape"
    import torch

    assert layout is None, f"empty_like not implemented for layout={layout!r} is not None"
    assert not pin_memory, "empty_like not implemented for pin_memory=True"
    assert (
        memory_format is None or memory_format == torch.preserve_format
    ), f"empty_like not implemented for memory_format={memory_format}"
    if fill_value is None or isinstance(fill_value, (int, float, bool)):
        if fill_value is None:
            fill_value = 0
        if g.has_shape(x) and is_static_shape(g.get_shape(x)):
            # simple case
            return aten_full(
                g,
                sts,
                outputs,
                g.get_shape(x),
                fill_value,
                dtype=dtype or g.get_type(x),
                name=name,
                device=device,
            )
        return aten_full(
            g,
            sts,
            outputs,
            g.op.Shape(x, name=name),
            fill_value,
            dtype=dtype or g.get_type(x),
            name=name,
            device=device,
        )

    if dtype is None:
        assert g.has_type(x), f"missing type for {x!r}{g.get_debug_msg()}"
        itype = g.get_type(x)
    else:
        itype = dtype if isinstance(dtype, int) else torch_dtype_to_onnx_dtype(dtype)
    fill = g.op.Cast(fill_value, to=itype, name=name)
    if g.has_shape(x) and is_static_shape(g.get_shape(x)):
        # simple case
        res = g.op.Expand(
            fill, np.array(g.get_shape(x), dtype=np.int64), name=name, outputs=outputs
        )
    else:
        res = g.op.Expand(fill, g.op.Shape(x, name=name), name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=itype, device=device)
    return res


def aten_FunctionCtx(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], *args, **kwargs
):
    "not implemented"
    if len(args) == 0 and len(kwargs) == 0:
        return
    raise NotImplementedError(f"args={args}, kwargs={kwargs}")


def aten__fused_rms_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input: T,
    normalized_shape: List[int],
    weight: Optional[T],
    eps: Optional[float],
    name: str = "_fused_rms_norm",
) -> Tuple[T, T]:
    "_fused_rms_norm"
    assert g.has_rank(input), f"missing rank for {input!r}{g.get_debug_msg()}"
    rk = g.get_rank(input)
    dims_to_reduce: list[int] = []
    for i in range(len(normalized_shape)):
        dims_to_reduce.append(rk - i - 1)

    itype = g.get_type(input) if g.has_type(input) else 0
    if itype != TensorProto.FLOAT:
        input_cast = g.op.Cast(input, to=TensorProto.FLOAT, name=name)
    else:
        input_cast = input

    # computation_dtype would be one of [Double, Float, ComplexFloat, ComplexDouble]
    if eps is None:
        eps = np.finfo(np.float32).eps

    pow = g.op.Pow(input_cast, np.array([2], dtype=np.float32), name=name)
    red = g.op.ReduceMeanAnyOpset(pow, np.array(dims_to_reduce, dtype=np.int64), name=name)
    add = g.op.Add(red, np.array([eps], dtype=np.float32), name=name)
    rqrst_input = g.op.Reciprocal(g.op.Sqrt(add, name=name), name=name, outputs=outputs[1:])

    upcasted_result = g.op.Mul(input_cast, rqrst_input, name=name)

    if weight is not None:
        upcasted_result = g.op.Mul(upcasted_result, weight, name=name)

    result = (
        g.op.Cast(upcasted_result, to=itype, name=name, outputs=outputs[:1])
        if itype != 0
        else g.op.Identity(upcasted_result, name=name, outputs=outputs[:1])
    )
    if not sts:
        set_type_shape_unary_op(g, result, input)
        g.set_type(rqrst_input, TensorProto.FLOAT)
    return result, rqrst_input


def aten_gather(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    sparse_grad: bool = False,
    name: str = "gather",
) -> T:
    """gather"""
    assert not sparse_grad, f"not implemented with sparse_grad={sparse_grad}{g.get_debug_msg()}"
    assert isinstance(index, str), f"not implemented with index={index}{g.get_debug_msg()}"
    assert g.has_shape(index), f"Missing shape for index={index}{g.get_debug_msg()}"

    shape = g.has_shape(index)
    if shape in (tuple(), (1,)):
        # index is a scalar
        raise AssertionError(f"shape={shape!r} a scalar{g.get_debug_msg()}")

    if g.get_type(index) != TensorProto.INT64:
        new_index = g.op.Cast(index, to=TensorProto.INT64, name=name)
    else:
        new_index = index

    res = g.op.GatherElements(x, new_index, axis=dim, name=name, outputs=outputs)

    # if g.is_constant(index)
    # if IsScalar(index):  # When (index) is empty, return (self)
    #    result = self
    # else:
    #    if IsScalar(self):  # Unsqueeze for GatherElements op
    #        self = op.Reshape(self, op.Constant(value_ints=[-1]))
    #    if op.Size(index) == 0:  # Return empty array
    #        result = op.CastLike(index, self)

    if not sts:
        g.set_type(res, g.get_type(x))
    return res


def aten_ge(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "ge",
) -> T:
    "greater or equal"
    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    res = g.op.GreaterOrEqual(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, cmp_op=True)
    return res


def aten_ge_Scalar(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "greater or equal"
    return aten_ge(g, sts, outputs, x, y, name="ge_Scalar")


def aten_ge_Tensor(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "greater or equal"
    return aten_ge(g, sts, outputs, x, y, name="ge_Tensor")


def aten_geqrf(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "geqrf"
) -> Tuple[T, T]:
    """Computes the LAPACK-style packed QR factorization via Householder reflectors.

    Returns ``(a, tau)`` where *a* (shape ``(m, n)``) holds the upper-triangular
    *R* factor in its upper triangle and the normalised Householder vectors in
    its strictly lower triangle, and *tau* (shape ``(min(m, n),)``) holds the
    corresponding scalar factors.

    The input must have a statically-known 2-D shape because the Householder
    loop is unrolled at graph-construction time.
    """
    assert g.has_shape(x), (
        f"aten_geqrf requires a statically known shape; "
        f"use a concrete input shape{g.get_debug_msg()}"
    )
    shape = g.get_shape(x)
    assert len(shape) == 2 and all(isinstance(d, int) for d in shape), (
        f"aten_geqrf requires a 2-D matrix with static integer dimensions, "
        f"got shape={shape}{g.get_debug_msg()}"
    )
    m, n = shape
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    num_reflectors = min(m, n)

    if len(outputs) == 1:
        outputs = [f"{outputs[0]}#0", f"{outputs[0]}#1"]

    # a_mat is updated through a chain of Add operations; tau is accumulated similarly.
    a_mat: T = x
    tau: T = np.zeros(num_reflectors, dtype=dtype)

    for k in range(num_reflectors):
        # ------------------------------------------------------------------
        # 1. Extract the k-th column from row k downward: col = a_mat[k:, k]
        # ------------------------------------------------------------------
        col_2d = g.op.Slice(
            a_mat,
            np.array([k, k], dtype=np.int64),
            np.array([m, k + 1], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            name=name,
        )  # (m-k, 1)
        col = g.op.Squeeze(col_2d, np.array([1], dtype=np.int64), name=name)  # (m-k,)

        # ------------------------------------------------------------------
        # 2. Full column norm (used for u0 and v_rest denominator).
        #    Note: norm = ||col|| differs from xnorm = ||col[1:]|| (sub-vector
        #    norm computed below); they are NOT the same and serve different
        #    purposes — norm feeds the Householder vector computation while
        #    xnorm drives the LAPACK dlarfg identity-reflector check.
        # ------------------------------------------------------------------
        norm = g.op.ReduceL2(
            col, np.array([0], dtype=np.int64), keepdims=0, name=name
        )  # scalar ()
        norm_1d = g.op.Unsqueeze(norm, np.array([0], dtype=np.int64), name=name)  # (1,)
        norm_is_zero = g.op.Equal(norm_1d, np.array([0.0], dtype=dtype), name=name)  # (1,) bool

        # ------------------------------------------------------------------
        # 3. col[0] = alpha; sign(alpha) defaulting to +1 when alpha == 0.
        # ------------------------------------------------------------------
        alpha = g.op.Slice(
            col,
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([0], dtype=np.int64),
            name=name,
        )  # (1,)
        sign_alpha = g.op.Sign(alpha, name=name)  # (1,)
        sign_alpha = g.op.Where(
            g.op.Equal(sign_alpha, np.array([0.0], dtype=dtype), name=name),
            np.array([1.0], dtype=dtype),
            sign_alpha,
            name=name,
        )  # (1,)

        # u0 = alpha + sign(alpha) * norm  (numerically stable; u0 != 0 when norm != 0)
        u0 = g.op.Add(alpha, g.op.Mul(sign_alpha, norm_1d, name=name), name=name)  # (1,)

        # ------------------------------------------------------------------
        # 4. Build normalized Householder vector v = [1, col[1:] / u0]
        #    and compute tau_k following the LAPACK dlarfg convention:
        #      tau = 0  when xnorm == 0  (LAPACK dlarfg early-return, H = I)
        #      tau = 2/(v^T v)  when xnorm != 0
        #    where xnorm = ||col[1:]|| (sub-vector norm, as in LAPACK dlarfg).
        #    Note: LAPACK checks only xnorm, not sign(alpha).  The sign of
        #    alpha does NOT affect the early-return; tau=0 even when alpha<0.
        # ------------------------------------------------------------------
        if m - k > 1:
            col_rest = g.op.Slice(
                col,
                np.array([1], dtype=np.int64),
                np.array([m - k], dtype=np.int64),
                np.array([0], dtype=np.int64),
                name=name,
            )  # (m-k-1,)
            # xnorm = ||col_rest|| — the LAPACK dlarfg early-return test
            xnorm_sc = g.op.ReduceL2(
                col_rest, np.array([0], dtype=np.int64), keepdims=0, name=name
            )  # scalar
            xnorm_1d = g.op.Unsqueeze(xnorm_sc, np.array([0], dtype=np.int64), name=name)  # (1,)
            xnorm_is_zero = g.op.Equal(
                xnorm_1d, np.array([0.0], dtype=dtype), name=name
            )  # (1,) bool
            v_rest_raw = g.op.Div(col_rest, u0, name=name)  # (m-k-1,); NaN when u0==0
            # Guard: replace NaN (u0==0 iff norm==0) with zeros
            v_rest: T = g.op.Where(
                norm_is_zero, np.zeros(m - k - 1, dtype=dtype), v_rest_raw, name=name
            )  # (m-k-1,)
            v: T = g.op.Concat(np.array([1.0], dtype=dtype), v_rest, axis=0, name=name)  # (m-k,)
            # tau_k = 2 / (1 + ||v_rest||^2)
            v_rest_sq_sum_sc = g.op.ReduceSum(
                g.op.Mul(v_rest, v_rest, name=name),
                np.array([0], dtype=np.int64),
                keepdims=0,
                name=name,
            )  # scalar
            v_rest_sq_sum_1d = g.op.Unsqueeze(
                v_rest_sq_sum_sc, np.array([0], dtype=np.int64), name=name
            )  # (1,)
            tau_k_computed: T = g.op.Div(
                np.array([2.0], dtype=dtype),
                g.op.Add(np.array([1.0], dtype=dtype), v_rest_sq_sum_1d, name=name),
                name=name,
            )  # (1,)
            # LAPACK early-return: tau = 0 when xnorm == 0 (H = I), regardless
            # of the sign of alpha
            tau_k_raw: T = g.op.Where(
                xnorm_is_zero, np.array([0.0], dtype=dtype), tau_k_computed, name=name
            )  # (1,)
        else:
            # m - k == 1: sub-vector is empty, so xnorm = 0 always.
            # LAPACK dlarfg: tau = 0 (H = I); alpha is left unchanged.
            v = np.array([1.0], dtype=dtype)  # (1,)
            tau_k_raw: T = np.array([0.0], dtype=dtype)  # (1,)

        # Handle all-zero column (norm == 0 iff every element of col is zero):
        # identity reflector (tau = 0)
        tau_k = g.op.Where(
            norm_is_zero, np.array([0.0], dtype=dtype), tau_k_raw, name=name
        )  # (1,)

        # ------------------------------------------------------------------
        # 5. Apply Householder reflection to a_mat[k:, k:]
        #    a_sub_new = a_sub - tau_k * v_col @ (v_row @ a_sub)
        # ------------------------------------------------------------------
        a_sub = g.op.Slice(
            a_mat,
            np.array([k, k], dtype=np.int64),
            np.array([m, n], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            name=name,
        )  # (m-k, n-k)
        v_col = g.op.Unsqueeze(v, np.array([1], dtype=np.int64), name=name)  # (m-k, 1)
        v_row = g.op.Unsqueeze(v, np.array([0], dtype=np.int64), name=name)  # (1, m-k)
        # proj = v^T @ a_sub -> (1, m-k) @ (m-k, n-k) = (1, n-k)
        proj = g.op.MatMul(v_row, a_sub, name=name)  # (1, n-k)
        # tau_k_2d for broadcasting: (1,) -> (1, 1)
        tau_k_2d = g.op.Unsqueeze(tau_k, np.array([0], dtype=np.int64), name=name)  # (1, 1)
        scaled_proj = g.op.Mul(tau_k_2d, proj, name=name)  # (1, n-k)
        # outer = v_col @ scaled_proj -> (m-k, 1) @ (1, n-k) = (m-k, n-k)
        outer = g.op.MatMul(v_col, scaled_proj, name=name)  # (m-k, n-k)
        a_sub_new = g.op.Sub(a_sub, outer, name=name)  # (m-k, n-k)

        # ------------------------------------------------------------------
        # 6. Scatter a_sub_new back into a_mat at position [k:, k:]
        #    diff = a_sub_new - a_sub; a_mat = a_mat + Pad(diff, [k, k, 0, 0])
        #    ONNX Pad pads format (rank-2): [row_begin, col_begin, row_end, col_end]
        # ------------------------------------------------------------------
        diff = g.op.Sub(a_sub_new, a_sub, name=name)  # (m-k, n-k)
        pad_diff = np.array([k, k, 0, 0], dtype=np.int64)
        padded_diff = g.op.Pad(diff, pad_diff, name=name)  # (m, n)
        a_mat = g.op.Add(a_mat, padded_diff, name=name)  # (m, n)

        # ------------------------------------------------------------------
        # 7. Overwrite a_mat[k+1:, k] with v_rest (LAPACK Householder storage)
        #    The reflection already zeroed a_mat[k+1:, k]; add v_rest there.
        # ------------------------------------------------------------------
        if m - k > 1:
            v_rest_col = g.op.Unsqueeze(
                v_rest, np.array([1], dtype=np.int64), name=name
            )  # (m-k-1, 1)
            # Pad to (m, n): pads = [row_begin=k+1, col_begin=k, row_end=0, col_end=n-k-1]
            pad_house = np.array([k + 1, k, 0, n - k - 1], dtype=np.int64)
            v_rest_full = g.op.Pad(v_rest_col, pad_house, name=name)  # (m, n)
            a_mat = g.op.Add(a_mat, v_rest_full, name=name)  # (m, n)

        # ------------------------------------------------------------------
        # 8. Accumulate tau[k] = tau_k
        #    pad_tau = [k zeros before, num_reflectors-k-1 zeros after]
        # ------------------------------------------------------------------
        pad_tau = np.array([k, num_reflectors - k - 1], dtype=np.int64)
        tau_update = g.op.Pad(tau_k, pad_tau, name=name)  # (num_reflectors,)
        tau = g.op.Add(tau, tau_update, name=name)  # (num_reflectors,)

    # Write outputs
    a_out = g.op.Identity(a_mat, outputs=outputs[:1], name=name)
    tau_out = g.op.Identity(tau, outputs=outputs[1:], name=name)

    if not sts:
        g.set_type(a_out, itype)
        g.set_shape(a_out, (m, n))
        g.set_type(tau_out, itype)
        g.set_shape(tau_out, (num_reflectors,))

    return a_out, tau_out


def aten_gelu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    approximate: str = "none",
    name: str = "gelu",
) -> T:
    """gelu"""

    if g.main_opset >= 20:
        res = g.op.Gelu(x, approximate=approximate, name=name, outputs=outputs)
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    if approximate == "none":
        # GELU(x) = 0.5 * x * [1 + ERF(x/sqrt(2)]
        dtype = tensor_dtype_to_np_dtype(g.get_type(x))
        inner = g.op.Div(x, np.array([1.4142135623730951], dtype=dtype), name=name)
        erf = g.op.Erf(inner, name=name)
        inner = g.op.Add(erf, np.array([1], dtype=dtype), name=name)
        inner = g.op.Mul(x, inner, name=name)
        res = g.op.Mul(np.array([0.5], dtype=dtype), inner, name=name, outputs=outputs)
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    if approximate == "tanh":
        # GELU(x) = 0.5 * x * {1 + Tanh[\sqrt(2/pi) * (x + 0.044715 * x^3)]}
        dtype = tensor_dtype_to_np_dtype(g.get_type(x))
        cubed = g.op.Pow(x, np.array([3], dtype=np.int64), name=name)
        inner = g.op.Mul(np.array([0.044715], dtype=dtype), cubed, name=name)
        inner = g.op.Add(x, inner, name=name)
        # Prefer explicit graph construction over precomputed constants for clarity.
        inner = g.op.Mul(np.array([(2 / math.pi) ** 0.5], dtype=dtype), inner, name=name)
        inner = g.op.Tanh(inner, name=name)
        inner = g.op.Add(inner, np.array([1], dtype=dtype), name=name)
        inner = g.op.Mul(x, inner, name=name)
        res = g.op.Mul(np.array([0.5], dtype=dtype), inner, outputs=outputs, name=name)
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    raise AssertionError(f"Unexpected value for approximate={approximate!r}{g.get_debug_msg()}")


def aten_getattr(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    attr_name: str,
    name: str = "getattr",
) -> T:
    "getattr"
    if attr_name == "shape":
        shape = g.op.Shape(x, name=f"{name}_shape", outputs=outputs)
        if not sts:
            g.set_type(shape, TensorProto.INT64)
            if g.has_rank(x):
                g.set_shape(shape, (g.get_rank(x),))
            else:
                g.set_rank(shape, 1)
        return shape

    if attr_name == "dtype":
        assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
        res = g.op.Identity(np.array(g.get_type(x), dtype=np.int64), outputs=outputs, name=name)
        if not sts:
            g.set_type(res, TensorProto.INT64)
            g.set_shape(res, tuple())
        return res

    if attr_name == "device":
        assert g.has_device(x), f"Missing device for {x!r}{g.get_debug_msg()}"
        res = g.op.Identity(np.array(g.get_device(x), dtype=np.int64), outputs=outputs, name=name)
        if not sts:
            g.set_type(res, TensorProto.INT64)
            g.set_shape(res, tuple())
        return res

    raise AssertionError(
        f"attr_name={attr_name!r} is not implemented with x={x!r}{g.get_debug_msg()}"
    )


def aten_glu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    name: str = "glu",
) -> T:
    """glu"""
    first, second = g.op.Split(x, axis=dim, num_outputs=2, name=name)
    res = g.op.Mul(first, g.op.Sigmoid(second, name=name), name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_grid_sampler(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    grid: T,
    interpolation_mode: int,
    padding_mode: int,
    align_corners: bool,
    name: str = "grid_sampler",
) -> T:
    """grid_sampler"""
    inter_mode_options = ("bilinear", "nearest", "bicubic")
    inter_mode_str = inter_mode_options[interpolation_mode]

    padding_mode_options = ("zeros", "border", "reflection")
    padding_mode_str = padding_mode_options[padding_mode]

    return g.op.GridSample(
        x,
        grid,
        align_corners=align_corners,
        mode=inter_mode_str,
        padding_mode=padding_mode_str,
        outputs=outputs,
        name=name,
    )


def aten_grid_sampler_2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    grid: T,
    interpolation_mode: int,
    padding_mode: int,
    align_corners: bool,
    name: str = "grid_sampler_2d",
) -> T:
    """grid_sampler_2d"""
    inter_mode_options = ("bilinear", "nearest", "bicubic")
    inter_mode_str = inter_mode_options[interpolation_mode]

    padding_mode_options = ("zeros", "border", "reflection")
    padding_mode_str = padding_mode_options[padding_mode]

    return g.op.GridSample(
        x,
        grid,
        align_corners=align_corners,
        mode=inter_mode_str,
        padding_mode=padding_mode_str,
        name=name,
    )


def aten_group_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    num_groups: int,
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    eps: float = 1e-05,
    cudnn_enabled: bool = True,
    name: str = "group_norm",
) -> T:
    "instance_normalization"
    assert g.has_rank(x), f"rank for {x!r} is unknown{g.get_debug_msg()}"
    assert g.has_shape(x), f"shape for {x!r} is unknown{g.get_debug_msg()}"
    assert g.has_type(x), f"type for {x!r} is unknown{g.get_debug_msg()}"

    shape_x = g.get_shape(x)
    assert len(shape_x) > 1, f"Unexpected shape {shape_x} for {x!r}{g.get_debug_msg()}"
    channel_size = shape_x[1]
    assert is_static_dimension(
        channel_size
    ), f"number of channels cannot be dynamic, shape={shape_x}{g.get_debug_msg()}"
    assert channel_size % num_groups == 0, (
        f"number of channels {channel_size} must a multiple of num_groups="
        f"{num_groups}{g.get_debug_msg()}"
    )
    input_rank = g.get_rank(x)

    # 0 in the shape list keeps dimension value unchanged.
    new_shape = (
        np.array([shape_x[0], num_groups, -1], dtype=np.int64)
        if is_static_dimension(shape_x[0])
        else g.op.Concat(
            g.op.Shape(x, start=0, end=1, name=name),
            np.array([num_groups, -1], dtype=np.int64),
            name=name,
            axis=0,
        )
    )
    input_reshaped = g.op.Reshape(x, new_shape, name=name)

    # C is always divisible by num_groups
    # Due to shape difference. we need to apply weight and bias after
    # instance norm computation and reshape
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    weight_ = np.array([1] * num_groups, dtype=dtype)
    bias_ = np.array([0] * num_groups, dtype=dtype)

    norm_reshaped = g.op.InstanceNormalization(
        input_reshaped, weight_, bias_, epsilon=eps, name=name
    )
    g.set_type(norm_reshaped, itype)
    shape_x_name = (
        np.array(shape_x, dtype=np.int64)
        if is_static_shape(shape_x)
        else g.op.Shape(x, name=name)
    )
    norm = g.op.Reshape(norm_reshaped, shape_x_name, name=name)
    g.set_type(norm, itype)
    g.set_shape(norm, shape_x)

    np_axes = np.array(list(range(1, input_rank - 1)), dtype=np.int64)
    w = (
        np.array([1], dtype=dtype)
        if weight is None
        else g.op.Unsqueeze(weight, np_axes, name=name)
    )
    b = np.array([0], dtype=dtype) if bias is None else g.op.Unsqueeze(bias, np_axes, name=name)

    # Norm has shape [N, C, *] so we reshape weight and bias to [C, *]
    res = g.op.Add(g.op.Mul(norm, w, name=name), b, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten__grouped_mm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    mat_a: T,
    mat_b: T,
    offs: Optional[T] = None,
    bias: Optional[T] = None,
    out_dtype: Optional["dtype"] = None,  # noqa: F821
    name: str = "aten_grouped_mm",
) -> T:
    "grouped_mm"
    assert out_dtype is None, f"not implemented yet when {out_dtype=}{g.get_debug_msg()}"
    assert bias is None, f"not implemented yet when bias shape is {bias.shape}{g.get_debug_msg()}"
    assert g.has_rank(mat_a), f"not type for {mat_a=}{g.get_debug_msg()}"
    assert g.has_rank(mat_b), f"not type for {mat_b=}{g.get_debug_msg()}"
    dtype_a, dtype_b = g.get_type(mat_a), g.get_type(mat_b)
    assert dtype_a == dtype_b, (
        f"not implemented when {dtype_a=} != {dtype_b=} "
        f"for mat_a={mat_a!r} and mat_b={mat_b!r}{g.get_debug_msg()}"
    )
    assert dtype_a in {
        TensorProto.BFLOAT16,
        TensorProto.FLOAT,
        TensorProto.FLOAT16,
    }, f"unexpected type for mat_a={mat_a!r}: {dtype_a=}{g.get_debug_msg()}"
    if offs is None:
        if dtype_a == TensorProto.BFLOAT16:
            # OnnxRuntime does not support bfloat16 MatMul on CPU, upcast to float32
            ma = g.op.Cast(mat_a, to=TensorProto.FLOAT, name=name)
            mb = g.op.Cast(mat_b, to=TensorProto.FLOAT, name=name)
            mm = g.op.MatMul(ma, mb, name=name)
            res = g.op.Cast(mm, to=dtype_a, name=name, outputs=outputs)
        else:
            # float32 and float16 are natively supported by OnnxRuntime
            res = g.op.MatMul(mat_a, mat_b, name=name, outputs=outputs)
        if not sts:
            set_type_shape_matmul(g, res, mat_a, mat_b)
        return res

    if isinstance(offs, list) or g.is_constant(offs):
        if isinstance(offs, list):
            offsets = offs
        else:
            cst = g.get_constant(offs, computed_value=True)
            assert (
                cst is not None
            ), f"unable to retrieve constant offs={offs!r} is not a constant{g.get_debug_msg()}"
            offsets = cst.tolist()

        if dtype_a == TensorProto.BFLOAT16:
            # OnnxRuntime does not support bfloat16 MatMul on CPU, upcast to float32
            ma = g.op.Cast(mat_a, to=TensorProto.FLOAT, name=name)
            mb = g.op.Cast(mat_b, to=TensorProto.FLOAT, name=name)
        else:
            ma, mb = mat_a, mat_b

        cats = []
        last = 0
        for off in offsets:
            start = np.array([last], dtype=np.int64)
            end = np.array([off], dtype=np.int64)
            mm = g.op.MatMul(
                g.op.Slice(ma, start, end, g.MINUS_ONE, name=name),
                g.op.Slice(mb, start, end, g.MINUS_TWO, name=name),
                name=name,
            )
            cats.append(g.op.UnsqueezeAnyOpset(mm, g.ZERO, name=name))
            last = off
        concatenation = g.op.Concat(*cats, axis=0, name=name)
        if dtype_a == TensorProto.BFLOAT16:
            concatenation = g.op.Cast(concatenation, to=dtype_a, name=name)
        res = g.op.Identity(concatenation, name=name, outputs=outputs)
        if not sts:
            g.set_type(res, dtype_a)
            if g.has_shape(mat_a) and g.has_shape(mat_b):
                g.set_shape(res, (len(offsets), *g.get_shape(mat_a)[:-1], g.get_shape(mat_b)[-1]))
            else:
                g.set_rank(res, g.get_rank(mat_a) + 1)
        return res

    if g.has_shape(offs) and is_static_shape(g.get_shape(offs)):
        # static shape
        assert (
            g.get_rank(offs) == 1
        ), f"Unexpected rank for {offs=}, rank={g.get_rank(offs)}{g.get_debug_msg()}"
        loop_size = g.get_shape(offs)[0]
        total_size = g.op.Shape(mat_a, start=-1, name=name)
        last_split = g.op.Slice(
            offs, g.MINUS_ONE, np.array([loop_size], dtype=np.int64), g.ZERO, name=name
        )

        if dtype_a == TensorProto.BFLOAT16:
            # OnnxRuntime does not support bfloat16 MatMul on CPU, upcast to float32
            ma = g.op.Cast(mat_a, to=TensorProto.FLOAT, name=name)
            mb = g.op.Cast(mat_b, to=TensorProto.FLOAT, name=name)
        else:
            ma, mb = mat_a, mat_b

        starts = g.op.Concat(
            np.array([0], dtype=tensor_dtype_to_np_dtype(g.get_type(offs))),
            g.op.Slice(offs, g.ZERO, g.MINUS_ONE, g.ZERO, name=name),
            axis=0,
            name=name,
        )
        ends = offs
        g.set_shape(starts, (loop_size,))
        g.set_shape(ends, (loop_size,))
        split_size_miss = g.op.Cast(
            g.op.Sub(ends, starts, name=name), to=TensorProto.INT64, name=name
        )
        cast_last_split = g.op.Cast(last_split, to=TensorProto.INT64, name=name)
        g.set_shape(cast_last_split, (1,))
        left = g.op.Sub(total_size, cast_last_split, name=name)
        split_size = g.op.Concat(split_size_miss, left, axis=0, name=name)

        assert (
            g.get_rank(mat_a) == 2
        ), f"Unexpected rank {g.get_rank(mat_a)} for {mat_a!r}{g.get_debug_msg()}"
        split_a = [g.unique_name(f"gma#{i}") for i in range(loop_size + 1)]
        g.make_node("Split", [ma, split_size], split_a, axis=-1, name=name)

        # setting shapes
        dims = []
        if g.has_shape(mat_a):
            shape_ma = list(g.get_shape(mat_a))
            for i in range(len(split_a)):
                shape_ma[-2] = g.unique_dimension_name(f"NEWDIM_mm_split{i}_dim")
                dims.append(shape_ma[-2])
                g.set_shape(split_a[i], tuple(shape_ma))
        else:
            shape_ma = None

        # transformers.grouped_mm.fallback supports rank(mat_a) == 2 and rank(mat_b) == 3
        assert (
            g.get_rank(mat_b) == 2
        ), f"Unexpected rank {g.get_rank(mat_b)} for {mat_b!r}{g.get_debug_msg()}"
        split_b = [g.unique_name(f"gmb#{i}") for i in range(loop_size + 1)]
        g.make_node("Split", [mb, split_size], split_b, axis=-2, name=name)

        if g.has_shape(mat_b):
            shape_mb = list(g.get_shape(mat_b))
            for i in range(len(split_b)):
                shape_mb[-2] = (
                    dims[i] if dims else g.unique_dimension_name(f"NEWDIM_mm_split{i}_dim")
                )
                g.set_shape(split_b[i], tuple(shape_mb))

        cats = []
        last = 0
        for msa, msb in zip(split_a[:-1], split_b[:-1]):
            mm = g.op.MatMul(msa, msb, name=name)
            cats.append(g.op.UnsqueezeAnyOpset(mm, g.ZERO, name=name))

        concatenation = g.op.Concat(*cats, axis=0, name=name)
        if dtype_a == TensorProto.BFLOAT16:
            concatenation = g.op.Cast(concatenation, to=dtype_a, name=name)
        res = g.op.Identity(concatenation, name=name, outputs=outputs)
        if not sts:
            g.set_type(res, dtype_a)
            if g.has_shape(mat_a) and g.has_shape(mat_b):
                g.set_shape(res, (loop_size, *g.get_shape(mat_a)[:-1], g.get_shape(mat_b)[-1]))
            else:
                g.set_rank(res, g.get_rank(mat_a) + 1)
        return res

    assert (
        g.get_rank(mat_a) == 2
    ), f"Unexpected rank {g.get_rank(mat_a)} for {mat_a!r}{g.get_debug_msg()}"
    assert (
        g.get_rank(mat_b) == 2
    ), f"Unexpected rank {g.get_rank(mat_b)} for {mat_b!r}{g.get_debug_msg()}"

    # generic case, no constant
    if dtype_a == TensorProto.BFLOAT16:
        # OnnxRuntime does not support bfloat16 MatMul on CPU, upcast to float32
        ma = g.op.Cast(mat_a, to=TensorProto.FLOAT, name=name)
        mb = g.op.Cast(mat_b, to=TensorProto.FLOAT, name=name)
    else:
        ma, mb = mat_a, mat_b

    offsun = g.op.UnsqueezeAnyOpset(offs, g.ONE, name=name)
    starts = g.op.Concat(
        np.array([[0]], dtype=tensor_dtype_to_np_dtype(g.get_type(offs))),
        g.op.Slice(offsun, g.ZERO, g.MINUS_ONE, g.ZERO, name=name),
        axis=0,
        name=name,
    )
    ends = offsun
    off_itype = g.get_type(offs)
    off_dtype = tensor_dtype_to_np_dtype(off_itype)
    g.set_type(starts, off_itype)
    g.set_type(ends, off_itype)
    if g.has_shape(offs):
        new_shape = (*g.get_shape(offs), 1)
        g.set_shape(starts, new_shape)
        g.set_shape(ends, new_shape)

    body = make_graph(
        [
            make_node(
                "Slice", [ma, "start", "end", "mm_last"], ["mpa"], name=g.unique_node_name(name)
            ),
            make_node(
                "Slice",
                [mb, "start", "end", "mm_before_last"],
                ["mpb"],
                name=g.unique_node_name(name),
            ),
            make_node("MatMul", ["mpa", "mpb"], ["mmu"], name=g.unique_node_name(name)),
        ],
        "graph_grouped_mm",
        [
            make_tensor_value_info("start", off_itype, [1]),
            make_tensor_value_info("end", off_itype, [1]),
        ],
        [
            make_tensor_value_info(
                "mmu",
                TensorProto.FLOAT if dtype_a == TensorProto.BFLOAT16 else dtype_a,
                [None, None],
            )
        ],
        [
            onh.from_array(np.array([-1], dtype=off_dtype), name="mm_last"),
            onh.from_array(np.array([-2], dtype=off_dtype), name="mm_before_last"),
        ],
    )
    scan_output = g.unique_name("grouped_mm_out")
    g.make_node(
        "Scan",
        [starts, ends],
        [scan_output],
        name=g.unique_node_name(name),
        body=body,
        num_scan_inputs=2,
        scan_input_directions=[0, 0],
        scan_input_axes=[0, 0],
        scan_output_axes=[0],
        scan_output_directions=[0],
    )
    g.set_type(scan_output, TensorProto.FLOAT if dtype_a == TensorProto.BFLOAT16 else dtype_a)
    if dtype_a == TensorProto.BFLOAT16:
        res = g.op.Cast(scan_output, to=dtype_a, name=name, outputs=outputs)
    else:
        res = g.op.Identity(scan_output, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, dtype_a)
        if g.has_shape(mat_a) and g.has_shape(mat_b) and g.has_shape(offs):
            g.set_shape(
                res, (g.get_shape(offs)[0], *g.get_shape(mat_a)[:-1], g.get_shape(mat_b)[-1])
            )
        else:
            g.set_rank(res, g.get_rank(mat_a) + 1)
    return res


def aten__scaled_mm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    scale_a: T,
    scale_b: T,
    bias: Optional[T] = None,
    scale_result: Optional[T] = None,
    out_dtype: Optional["dtype"] = None,  # noqa: F821
    use_fast_accum: bool = False,
    name: str = "aten_scaled_mm",
) -> T:
    "scaled mm"
    assert not use_fast_accum, f"Not implemented when use_fast_accum={use_fast_accum!r}."
    return _scaled_mm_impl(
        g,
        sts,
        outputs,
        x,
        y,
        scale_a,
        scale_b,
        bias=bias,
        scale_result=scale_result,
        out_dtype=out_dtype,
        name=name,
    )


def aten__scaled_mm_v2(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    scale_a: List[T],
    recipe_a: Sequence[int],
    swizzle_a: Sequence[int],
    scale_b: List[T],
    recipe_b: Sequence[int],
    swizzle_b: Sequence[int],
    bias: Optional[T] = None,
    out_dtype: Optional["dtype"] = None,  # noqa: F821
    contraction_dim: Sequence[int] = (),
    use_fast_accum: bool = False,
    name: str = "aten_scaled_mm_v2",
) -> T:
    "scaled mm v2"
    import torch

    tensorwise = int(torch.nn.functional.ScalingType.TensorWise)
    assert (
        len(recipe_a) == 1 and recipe_a[0] == tensorwise
    ), f"Not implemented for recipe_a={recipe_a!r}{g.get_debug_msg()}"
    assert (
        len(recipe_b) == 1 and recipe_b[0] == tensorwise
    ), f"Not implemented for recipe_b={recipe_b!r}{g.get_debug_msg()}"
    assert len(swizzle_a) == 0, f"Not implemented for swizzle_a={swizzle_a!r}{g.get_debug_msg()}"
    assert len(swizzle_b) == 0, f"Not implemented for swizzle_b={swizzle_b!r}{g.get_debug_msg()}"
    assert (
        len(contraction_dim) == 0
    ), f"Not implemented for contraction_dim={contraction_dim!r}{g.get_debug_msg()}"
    assert not use_fast_accum, f"Not implemented when use_fast_accum={use_fast_accum!r}."
    return _scaled_mm_impl(
        g, sts, outputs, x, y, scale_a, scale_b, bias=bias, out_dtype=out_dtype, name=name
    )


def aten_gt(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "gt",
) -> T:
    "greater"
    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    res = g.op.Greater(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, cmp_op=True)
    return res


def aten_gt_Scalar(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "greater"
    return aten_gt(g, sts, outputs, x, y, name="gt_Scalar")


def aten_gt_Tensor(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "greater"
    return aten_gt(g, sts, outputs, x, y, name="gt_Tensor")


def aten_hardsigmoid(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "hardsigmoid",
) -> T:
    """hardsigmoid"""
    res = g.op.HardSigmoid(x, alpha=1.0 / 6, beta=0.5, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_hardswish(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "hardswish",
) -> T:
    """hardswish"""
    assert not inplace, f"Unexpected value for inplace{inplace}{g.get_debug_msg()}"
    res = g.op.HardSwish(x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_hardswish_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "hardswish_",
) -> T:
    "`hardswish_`, inplace modifications are not allowed, we assume they were removed"
    assert isinstance(inplace, bool), f"wrong type for inplace{g.get_debug_msg()}"
    return aten_hardswish(g, sts, outputs, x, name=name)


def aten_hardtanh(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    min_val: float = -1.0,
    max_val: float = 1.0,
    inplace: bool = False,
    name: str = "hardtanh",
) -> T:
    """hardtanh(Tensor self, Scalar min_val=-1, Scalar max_val=1) -> Tensor"""
    assert not inplace, f"unexpected value for inplace={inplace}{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    res = g.op.Clip(
        x,
        np.array(min_val, dtype=dtype),
        np.array(max_val, dtype=dtype),
        name=name,
        outputs=outputs,
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_hardtanh_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    min_val: float = -1.0,
    max_val: float = 1.0,
    inplace: bool = False,
    name: str = "hardtanh_",
) -> T:
    "`hardtanh_`, inplace modifications are not allowed, we assume they were removed"
    assert isinstance(inplace, bool), f"wrong type for inplace{g.get_debug_msg()}"
    return aten_hardtanh(
        g, sts, outputs, x, min_val=min_val, max_val=max_val, inplace=False, name=name
    )


def aten_hardtanh_backward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    x: T,
    min_val: float,
    max_val: float,
    name: str = "hardtanh_backward",
) -> T:
    """hardtanh_backward"""
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    max_mask = g.op.Where(
        g.op.Greater(x, np.array([max_val], dtype=dtype), name=name),
        np.array([0.0], dtype=dtype),
        np.array([1.0], dtype=dtype),
        name=name,
    )
    min_mask = g.op.Where(
        g.op.Less(x, np.array([min_val], dtype=dtype), name=name),
        np.array([0.0], dtype=dtype),
        np.array([1.0], dtype=dtype),
        name=name,
    )
    res = g.op.Mul(
        g.op.Mul(grad_output, max_mask, name=name), min_mask, name=name, outputs=outputs
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_heaviside(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    values: T,
    name: str = "heaviside",
) -> T:
    """heaviside — Computes 0 where *x* < 0, *values* where *x* == 0, and 1 where *x* > 0."""
    assert g.has_type(x), f"heaviside: type of {x!r} must be known{g.get_debug_msg()}"
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    # Where x < 0 → 0; where x == 0 → values; where x > 0 → 1
    assert g.has_rank(x), f"Missing rank for {x!r}{g.get_debug_msg()}"
    assert g.has_rank(values), f"Missing rank for {values!r}{g.get_debug_msg()}"
    if g.get_rank(x) == g.get_rank(values) == 0:
        zero = np.array(0, dtype=dtype)
        one = np.array(1, dtype=dtype)
    else:
        zero = np.array([0], dtype=dtype)
        one = np.array([1], dtype=dtype)
    x_eq_zero = g.op.Equal(x, zero, name=name)
    x_lt_zero = g.op.Less(x, zero, name=name)
    inner = g.op.Where(x_eq_zero, values, one, name=name)
    res = g.op.Where(x_lt_zero, zero, inner, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, values)
    return res


def aten_histc(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    bins: int,
    min: T,
    max: T,
    name: str = "histc",
) -> T:
    "histc"
    assert isinstance(min, (int, float)) and isinstance(
        max, (int, float)
    ), f"histc not implemented when {min=}, {max=}, {bins=}{g.get_debug_msg()}"
    use_min_x = min == max == 0
    assert g.has_type(x), f"Missing type for {x=}{g.get_debug_msg()}"
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    flat_x = g.op.Reshape(x, g.MINUS_ONE, name=name)
    if use_min_x:
        if itype in {TensorProto.INT32, TensorProto.INT64}:
            keep_x = flat_x
        else:
            nan_x = g.op.IsNaN(flat_x, name=name)
            keep_x = g.op.Where(nan_x, np.array([-np.inf], dtype=dtype), flat_x, name=name)

        min_x = g.op.ReduceMinAnyOpset(
            g.op.Compress(flat_x, g.op.Not(nan_x, name=name), name=name), name=name, keepdims=0
        )
        max_x = g.op.ReduceMaxAnyOpset(keep_x, name=name, keepdims=0)
        # torch does not say what happens if max_x == min_x, it produces something.
        delta = g.op.Div(
            g.op.Sub(max_x, min_x, name=name), np.array(bins, dtype=dtype), name=name
        )
        thresholds = g.op.UnsqueezeAnyOpset(
            g.op.Range(
                min_x,
                g.op.Sub(max_x, g.op.Div(delta, np.array(2, dtype=dtype), name=name), name=name),
                delta,
                name=name,
            ),
            g.ONE,
            name=name,
        )
        thresholds = g.op.Concat(
            thresholds,
            g.op.Add(max_x, g.op.Mul(delta, np.array([[2]], dtype=dtype), name=name), name=name),
            axis=0,
            name=name,
        )
    else:
        if min == max:
            min -= 1
            max += 1
        if itype in {TensorProto.INT32, TensorProto.INT64}:
            # No NaN
            cond = g.op.And(
                g.op.GreaterOrEqual(flat_x, np.array([min], dtype=dtype), name=name),
                g.op.LessOrEqual(flat_x, np.array([max], dtype=dtype), name=name),
                name=name,
            )
        else:
            cond = g.op.And(
                g.op.Not(g.op.IsNaN(flat_x, name=name), name=name),
                g.op.And(
                    g.op.GreaterOrEqual(flat_x, np.array([min], dtype=dtype), name=name),
                    g.op.LessOrEqual(flat_x, np.array([max], dtype=dtype), name=name),
                    name=name,
                ),
                name=name,
            )
        keep_x = g.op.Where(cond, flat_x, np.array([min - 1], dtype=dtype), name=name)

        # bins = np.array([min + delta * i for i in range(bins + 1)], dtype=dtype)

        # Torch code is the following.
        # const step_t step =
        #       (static_cast<step_t>(end) - static_cast<step_t>(start)) / (steps - 1);
        # int64_t halfway = steps / 2;
        # at::parallel_for(0, steps, internal::GRAIN_SIZE, [&](int64_t p_begin, int64_t p_end) {
        # int64_t idx(p_begin);
        #   TensorIterator it(iter);
        #   cpu_serial_kernel(
        #   it,
        #   [start, end, step, halfway, steps, &idx]() -> scalar_t {
        #     if (idx < halfway) { return start + step * (idx++); }
        #     else { return end - step * (steps - (idx++) - 1); }
        #   }, {p_begin, p_end});
        # });

        delta = (float(max) - float(min)) / float(bins)
        ctype = np.float16
        delta = np.array(delta, dtype=ctype)
        min = np.array(min, dtype=ctype)
        max = np.array(max, dtype=ctype)
        bins = int(bins)
        thresholds = np.zeros((bins + 1,), dtype=dtype)
        halfway = bins + 1 - (bins + 1) // 2
        for i in range(halfway):
            thresholds[i] = min + delta * i
        for i in range(halfway, bins + 1):
            thresholds[i] = max - delta * (bins - i)

        # see https://github.com/pytorch/pytorch/issues/174668
        # thresholds = _tune_thresholds_histc(
        #     thresholds.astype(dtype), bins=bins, fmin=min, fmax=max
        # )

        # max is included.
        thresholds[-1] = (
            (thresholds[-1] + 1)
            if np.issubdtype(dtype, np.integer)
            else np.nextafter(thresholds[-1], np.array(np.inf, dtype=dtype), dtype=dtype)
        )
        thresholds = thresholds.reshape((-1, 1))

    less = g.op.Cast(
        g.op.Less(
            g.op.Cast(
                g.op.UnsqueezeAnyOpset(keep_x, g.ZERO, name=name), to=TensorProto.FLOAT, name=name
            ),
            (
                thresholds.astype(np.float32)
                if isinstance(thresholds, np.ndarray)
                else g.op.Cast(thresholds, to=TensorProto.FLOAT, name=name)
            ),
            name=name,
        ),
        to=itype,
        name=name,
    )
    sums = g.op.ReduceSumAnyOpset(less, g.ONE, name=name, keepdims=0)
    res = g.op.Sub(
        g.op.Slice(sums, g.ONE, g.op.Shape(sums, name=name), g.ZERO, name=name),
        g.op.Slice(sums, g.ZERO, g.MINUS_ONE, g.ZERO, name=name),
        name=name,
        outputs=outputs,
    )

    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_shape(res, (bins,))
    return res


def _get_im2col_indices_along_dim(
    input_d: DYNAMIC_SHAPE, kernel_size_d: int, dilation_d: int, padding_d: int, stride_d: int
):
    # Input is always 4-D (N, C, H, W)
    # Calculate indices of sliding blocks along spatial dimension
    # Slide kernel over input each dim d:
    # each dimension d ranges from 0 to input[d]+2xpadding[d]-dilation[d]x(kernel_size[d]-1)
    # with steps = stride

    if is_static_dimension(input_d):
        blocks_d = input_d + ((padding_d * 2) - (dilation_d * (kernel_size_d - 1)))

        # Stride kernel over input and find starting indices along dim d
        blocks_d_indices = np.array([list(range(0, blocks_d, stride_d))], dtype=np.int64)

        # Apply dilation on kernel and find its indices along dim d
        kernel_mask = np.array(
            [list(range(0, kernel_size_d * dilation_d, dilation_d))], dtype=np.int64
        ).T

        # Broadcast and add kernel staring positions (indices) with
        # kernel_grid along dim d, to get block indices along dim d
        block_mask = blocks_d_indices + kernel_mask
        return block_mask

    raise AssertionError(f"Not implemented yet for dynamic shapes, input_d={input_d!r}")


def aten_im2col(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int],
    dilation: Sequence[int] = (1, 1),
    padding: Sequence[int] = (0, 0),
    stride: Sequence[int] = (1, 1),
    name: str = "im2col",
) -> T:
    """im2col"""
    if not isinstance(kernel_size, Sequence):
        kernel_size = (kernel_size, kernel_size)
    kernel_sizes = list(kernel_size)

    if not isinstance(dilation, Sequence):
        dilation = (dilation, dilation)
    dilations = list(dilation)

    if not isinstance(padding, Sequence):
        padding = (padding, padding)
    pads = list(padding)

    if isinstance(stride, int):
        stride = (stride, stride)
    strides = list(stride)

    stride_h, stride_w = strides[0], strides[1]
    padding_h, padding_w = pads[0], pads[1]
    dilation_h, dilation_w = dilations[0], dilations[1]
    kernel_h, kernel_w = kernel_sizes[0], kernel_sizes[1]

    if g.has_shape(x) and is_static_shape(g.get_shape(x)):
        input_shape = g.get_shape(x)
        input_h = input_shape[2]
        input_w = input_shape[3]

        blocks_row_indices = _get_im2col_indices_along_dim(
            input_h, kernel_h, dilation_h, padding_h, stride_h
        )
        blocks_col_indices = _get_im2col_indices_along_dim(
            input_w, kernel_w, dilation_w, padding_w, stride_w
        )

        batch_dim = input_shape[0]
        channel_dim = input_shape[1]
        channel_unfolded = channel_dim * kernel_h * kernel_w
        output_shape = np.array([batch_dim, channel_unfolded, -1], dtype=np.int64)

        padded_input = g.op.Pad(
            x,
            np.array([0, 0, padding_h, padding_w, 0, 0, padding_h, padding_w], dtype=np.int64),
            name=name,
        )
        g.set_type(padded_input, g.get_type(x))

        output = g.op.Gather(padded_input, blocks_row_indices, axis=2, name=name)
        g.set_type(output, g.get_type(x))
        output = g.op.Gather(output, blocks_col_indices, axis=4, name=name)
        g.set_type(output, g.get_type(x))
        output = g.op.Transpose(output, perm=[0, 1, 2, 4, 3, 5], name=name)
        g.set_type(output, g.get_type(x))
        return g.op.Reshape(output, output_shape, outputs=outputs, name=name)

    raise AssertionError(f"Not implemented with dynamic shape for {x!r}{g.get_debug_msg()}")


def aten_index_add(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    axis: int,
    indices: T,
    values: T,
    alpha: float = 1,
    name: str = "index_add",
    accumulate: bool = True,
):
    "index_copy"
    assert g.has_rank(x), f"Rank missing for {x!r} in index_add{g.get_debug_msg()}"
    assert g.has_rank(indices), f"Rank missing for {indices!r} in index_add{g.get_debug_msg()}"
    assert g.has_rank(values), f"Rank missing for {values!r} in index_add{g.get_debug_msg()}"
    assert isinstance(indices, T), f"indices must be a Tensor{g.get_debug_msg()}"

    if alpha != 1:
        assert g.has_type(values), f"missing type for {values!r}{g.get_debug_msg()}"
        dtype = tensor_dtype_to_np_dtype(g.get_type(values))
        values = g.op.Mul(values, np.array([alpha], dtype=dtype), name=name)

    if g.get_rank(x) == g.get_rank(values) and g.get_rank(indices) == 1:
        if axis == 0 or g.get_rank(x) == 1:
            # ScatterND
            name = f"{name}.A"
            res = g.op.ScatterND(
                x,
                g.op.UnsqueezeAnyOpset(indices, g.MINUS_ONE, name=name),
                values,
                reduction="add" if accumulate else "none",
                name=name,
                outputs=outputs,
            )
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res

        # axis > 0:
        name = f"{name}.B"
        new_shape = np.array([1] * g.get_rank(values), dtype=np.int64)
        new_shape[axis] = -1
        res = g.op.ScatterElements(
            x,
            g.op.Expand(
                g.op.Reshape(indices, new_shape, name=name),
                g.op.Shape(values, name=name),
                name=name,
            ),
            values,
            reduction="add" if accumulate else "none",
            name=name,
            outputs=outputs,
            axis=axis,
        )
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    new_indices = [None for _i in range(g.get_rank(x))]
    new_indices[axis] = indices
    return aten_index_put(
        g, sts, outputs, x, new_indices, values, name=name, accumulate=accumulate
    )


def aten_index_copy(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    axis: int,
    indices: T,
    values: T,
    name: str = "index_copy",
):
    "index_copy"
    return aten_index_add(g, sts, outputs, x, axis, indices, values, name=name, accumulate=False)


def aten_index_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: List[int],
    name: str = "index_Tensor",
) -> T:
    "[..., :, ...]"
    assert isinstance(indices, (list, tuple)), f"Unexpected type {type(indices)} for indices"
    if len(indices) == 1 and isinstance(indices[0], str):
        # index_Tensor_a
        return aten_index_select(g, sts, outputs, x, dim=0, index=indices[0], name=f"{name}_a")

    n_none = len([i for i in indices if i is None])
    name = f"{name}_n{n_none}"
    # index_Tensor_n...
    if n_none == 0:
        # No none dimension, example:
        # indices = [A, B]
        # shape(X) = (4, 1024, 2)
        # shape(A) = (4,)
        # shape(B) = (B,)
        # X[A, B] = ...
        ranks = [g.get_rank(i) for i in indices]
        set_ranks = set(ranks)
        if len(set_ranks) == 1 and set_ranks.pop() == 2 and len(indices) == 2:
            name = f"{name}_rk2"
            ind1, ind2 = indices
            t1 = g.op.GatherND(x, ind1, batch_dims=0, name=name)
            res = g.op.GatherElements(t1, ind2, axis=1, outputs=outputs, name=name)
            if not sts:
                g.set_type(res, g.get_type(x))
            return res

        name = f"{name}_rk1"
        shapes = [g.get_shape(i) for i in indices]
        same_shape = shapes[0]
        if len(set(shapes)) == 1 and len(same_shape) == 1:
            reshaped = [
                g.op.Reshape(i, np.array([-1, 1], dtype=np.int64), name=name) for i in indices
            ]
            concat = g.op.Concat(*reshaped, axis=-1, name=name)
            res = g.op.GatherND(x, concat, batch_dims=0, outputs=outputs, name=name)
            if not sts:
                g.set_type(res, g.get_type(x))
            return res

        # Other cases
        assert g.get_rank(x) == 2, (
            f"aten_index is not implemented for shapes={shapes} (2), x={x!r}, "
            f"shape(x)={g.get_shape(x) if g.has_shape(x) else '?'}, "
            f"dtype(x)={g.get_type(x) if g.has_type(x) else '?'}, "
            f"len(indices)={len(indices)}, "
            f"types(indices)={[g.get_type(i) for i in indices]}, "
            f"{g.get_debug_msg()}"
        )
        last = g.op.Shape(x, start=-1, name=name)
        ind = g.op.Add(indices[1], g.op.Mul(indices[0], last, name=name), name=name)
        flat = g.op.Gather(
            g.op.Reshape(x, g.MINUS_ONE, name=name),
            g.op.Reshape(ind, g.MINUS_ONE, name=name),
            name=name,
        )
        res = g.op.Reshape(flat, g.op.Shape(ind, name=name), name=name, outputs=outputs)
        if not sts:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, g.get_shape(indices[0]))
        return res

    if n_none == 1 and indices[0] is None and len(indices) == 3:
        ranks = [g.get_rank(i) for i in indices if i is not None]
        if set(ranks) == {1}:
            # index_Tensor_n...t31
            name = f"{name}_t31"
            # y[b, i] = x[b, i1[i], i2[i]]
            dim2 = g.op.Shape(x, start=2, end=3, name=name)
            flat_index = g.op.Add(g.op.Mul(indices[1], dim2, name=name), indices[2], name=name)
            reshaped_x = g.op.Reshape(x, np.array([0, -1], dtype=np.int64), name=name)
            res = g.op.Gather(reshaped_x, flat_index, axis=1, name=name, outputs=outputs)
            if not sts:
                g.set_type(res, g.get_type(x))
            return res

        assert len(set(ranks)) == 2, (
            f"aten_index is not implemented for ranks={ranks} (1), "
            f"indices={indices}{g.get_debug_msg()}"
        )
        i_rank = ranks[-1]
        name = f"{name}_d"
        dim2 = g.op.Shape(x, start=2, end=3, name=name)
        flat_index = g.op.Reshape(
            g.op.Add(g.op.Mul(indices[1], dim2, name=name), indices[2], name=name),
            g.MINUS_ONE,
            name=name,
        )
        reshaped_x = g.op.Reshape(x, np.array([0, -1], dtype=np.int64), name=name)
        gathered = g.op.Gather(reshaped_x, flat_index, axis=1, name=name)
        final_shape = g.op.Concat(
            g.ZERO,
            g.op.Shape(indices[1], end=i_rank, name=name),
            g.op.Shape(indices[2], name=name),
            name=name,
            axis=0,
        )
        g.set_type(final_shape, TensorProto.INT64)
        g.set_shape(final_shape, (1 + i_rank * 2,))
        res = g.op.Reshape(gathered, final_shape, name=name)
        if not sts:
            g.set_type(res, g.get_type(x))
        return res

    if n_none == 2 and indices[0] is None and indices[1] is None and len(indices) == 4:
        # index_Tensor_n...e
        ranks = [g.get_rank(i) for i in indices if i is not None]
        assert (
            len(set(ranks)) == 2
        ), f"aten_index is not implemented for ranks={ranks} (1){g.get_debug_msg()}"
        i_rank = ranks[-1]
        name = f"{name}_e"
        dim3 = g.op.Shape(x, start=3, end=4, name=name)
        flat_index = g.op.Reshape(
            g.op.Add(g.op.Mul(indices[2], dim3, name=name), indices[3], name=name),
            g.MINUS_ONE,
            name=name,
        )
        reshaped_x = g.op.Reshape(x, np.array([0, 0, -1], dtype=np.int64), name=name)
        gathered = g.op.Gather(reshaped_x, flat_index, axis=2, name=name)
        final_shape = g.op.Concat(
            np.array([0, 0], dtype=np.int64),
            g.op.Shape(indices[2], end=i_rank, name=name),
            g.op.Shape(indices[3], name=name),
            name=name,
            axis=0,
        )
        g.set_type(final_shape, TensorProto.INT64)
        g.set_shape(final_shape, (2 + i_rank * 2,))
        res = g.op.Reshape(gathered, final_shape, name=name)
        if not sts:
            g.set_type(res, g.get_type(x))
        return res

    if n_none == 2 and indices[0] is None and indices[1] is None and len(indices) == 5:
        # index_Tensor_n...d
        ranks = [g.get_rank(i) for i in indices if i is not None]
        assert (
            len(set(ranks)) == 3
        ), f"aten_index is not implemented for ranks={ranks} (3){g.get_debug_msg()}"
        i_rank = ranks[-1]
        name = f"{name}_d"
        dim3 = g.op.Shape(x, start=3, end=4, name=name)
        dim4 = g.op.Shape(x, start=4, end=5, name=name)
        flat_index = g.op.Reshape(
            g.op.Add(
                g.op.Mul(indices[2], g.op.Mul(dim3, dim4, name=name), name=name),
                g.op.Add(g.op.Mul(indices[3], dim4, name=name), indices[4], name=name),
            ),
            g.MINUS_ONE,
            name=name,
        )
        reshaped_x = g.op.Reshape(x, np.array([0, 0, -1], dtype=np.int64), name=name)
        gathered = g.op.Gather(reshaped_x, flat_index, axis=2, name=name)
        final_shape = g.op.Concat(
            np.array([0, 0], dtype=np.int64),
            g.op.Shape(indices[2], end=i_rank, name=name),
            g.op.Shape(indices[3], end=i_rank, name=name),
            g.op.Shape(indices[4], name=name),
            name=name,
            axis=0,
        )
        g.set_type(final_shape, TensorProto.INT64)
        g.set_shape(final_shape, (2 + i_rank * 3,))
        res = g.op.Reshape(gathered, final_shape, name=name)
        if not sts:
            g.set_type(res, g.get_type(x))
        return res

    if n_none == len(indices) - 1:
        # only one dimension is not None, the others must be added
        position = min(i for i, v in enumerate(indices) if v is not None)
        index = indices[position]
        if isinstance(index, str):
            # index_Tensor_n...b
            res = aten_index_select(g, sts, None, x, dim=position, index=index, name=f"{name}_b")
            to_add = [i for i in range(len(indices)) if i != position]
            assert len(to_add) > 0, (
                f"Unexpected value for to_add={to_add}, "
                f"position={position}, indices={indices}"
            )
            return g.op.Identity(res, name=f"{name}_b", outputs=outputs)

    raise NotImplementedError(f"indices={indices}{g.get_debug_msg()}")


def aten_index_put(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: List[T],
    values: T,
    accumulate: bool = False,
    name="index_put",
) -> T:
    "M[..., :, ...] = ..."
    assert isinstance(indices, list), f"Unexpected type {type(indices)}{g.get_debug_msg()}"
    assert g.has_shape(x), f"Missing shape for {x!r}{g.get_debug_msg()}"
    assert g.has_rank(values), f"Missing rank for {values!r}{g.get_debug_msg()}"
    assert not accumulate or g.main_opset >= 13, (
        f"index_put with accumulate=True cannot be implemented for opset < 13 "
        f"because ScatterND does not support reduction{g.get_debug_msg()}"
    )

    if len(indices) == 1:
        name = f"{name}1"
        index = indices[0]  # tensor
        index_dtype = g.get_type(index)
        if index_dtype == TensorProto.BOOL:
            # index_put1b_ or index_put_1b_
            name += "b_"
            use_where = False
            shape_values = g.get_shape(values) if g.has_shape(values) else None
            if shape_values is not None and (
                shape_values in (tuple(), (1,))
                or (
                    len(shape_values) > 0
                    and 0 not in shape_values
                    and g.has_shape(x)
                    and g.get_shape(x)[-len(shape_values) :] == shape_values
                )
            ):
                # No broadcast is possible
                use_where = True

            if use_where:
                name += "_where"
                assert not accumulate, (
                    f"accumulate is True but it does not make sense in that case"
                    f"{g.get_debug_msg()}"
                )
                assert g.has_rank(x) and g.has_rank(index) and g.has_rank(values), (
                    f"One rank is missing: ?rk(x)={g.has_rank(x)}, "
                    f"rk(index)={g.has_rank(index)}, ?rk(values)={g.has_rank(values)}, "
                    f"{g.get_debug_msg()}"
                )
                if g.get_rank(x) != g.get_rank(index):
                    rkx = g.get_rank(x)
                    rki = g.get_rank(index)
                    assert (
                        rki < rkx
                    ), f"Unexpected ranks rk(x)={rkx}, rk(index)={rki}{g.get_debug_msg()}"
                    shape_i = g.op.Shape(index, name=name)
                    new_shape = g.op.Concat(
                        shape_i,
                        np.array([1 for _ in range(rkx - rki)], dtype=np.int64),
                        axis=0,
                        name=name,
                    )
                    index = g.op.Reshape(index, new_shape, name=name)
                assert (
                    not accumulate
                ), f"Not implemented yet if accumulate is True{g.get_debug_msg()}"
                res = g.op.Where(index, values, x, outputs=outputs, name=name)
                if not sts:
                    g.set_type(res, g.get_type(x))
                    g.set_shape(res, g.get_shape(x))
                return res

            # Let's make the indices as integers then.
            # Use NonZero + ScatterND to handle multi-dimensional x/values
            # correctly, avoiding the flat-array mismatch that arises when the
            # number of True entries times the trailing slice size differs from
            # the total element count of values.
            name += "_sc"
            assert g.has_rank(x), f"Missing rank for {x!r}{g.get_debug_msg()}"
            assert g.has_rank(index), f"Missing rank for {index!r}{g.get_debug_msg()}"
            self_rank = g.get_rank(x)
            mask_rank = g.get_rank(index)
            # Expand a lower-rank mask to the full shape of x so NonZero returns
            # one coordinate per element that is selected.
            expanded_mask = index
            for _ in range(self_rank - mask_rank):
                expanded_mask = g.op.UnsqueezeAnyOpset(expanded_mask, g.MINUS_ONE, name=name)
            expanded_mask = g.op.Expand(expanded_mask, g.op.Shape(x, name=name), name=name)
            # selected_indices: shape (num_true, self_rank)
            selected_indices = g.op.Transpose(
                g.op.NonZero(expanded_mask, name=name), perm=[1, 0], name=name
            )
            # Broadcast values to (num_true, *x.shape[mask_rank:]) then flatten
            # to one scalar update per selected element.
            num_true = g.op.UnsqueezeAnyOpset(
                g.op.ReduceSumAnyOpset(
                    g.op.Cast(
                        g.op.Reshape(index, g.MINUS_ONE, name=name),
                        to=TensorProto.INT64,
                        name=name,
                    ),
                    keepdims=0,
                    name=name,
                ),
                np.array([0], dtype=np.int64),
                name=name,
            )
            if mask_rank < self_rank:
                trailing_shape = g.op.Shape(x, start=mask_rank, name=name)
                selection_shape = g.op.Concat(num_true, trailing_shape, axis=0, name=name)
            else:
                selection_shape = num_true
            flat_values = g.op.Reshape(
                g.op.Expand(values, selection_shape, name=name), g.MINUS_ONE, name=name
            )
            res = g.op.ScatterND(
                x,
                selected_indices,
                flat_values,
                reduction="add" if accumulate else "none",
                name=name,
                outputs=outputs,
            )
            if not sts:
                g.set_type(res, g.get_type(x))
                if g.has_shape(x):
                    g.set_shape(res, g.get_shape(x))
                elif g.has_rank(x):
                    g.set_rank(res, g.get_rank(x))
            return res

        if g.get_rank(index) > 1:
            assert g.has_shape(index), f"Missing shape for index={index}{g.get_debug_msg()}"
            r = g.get_rank(values) - 1
            assert r > 0, (
                f"r={r}, rank(values)={g.get_rank(values)}, unable to convert "
                f"index_put with indices={indices}, rank(x)={g.get_rank(x)}"
                f"{g.get_debug_msg()}"
            )
            shape_index = g.get_shape(index)
            if set(shape_index[:1]) == {1}:
                index = g.op.SqueezeAnyOpset(index, np.arange(r, dtype=np.int64), name=name)

        new_index = g.op.UnsqueezeAnyOpset(index, g.MINUS_ONE, name=name)
        g.set_type(new_index, index_dtype)
        assert g.has_rank(values), f"Missing shape for {values!r}{g.get_debug_msg()}"
        if g.get_rank(values) == 0:
            # A scalar, let's expand
            values = g.op.Expand(values, g.op.Shape(index, name=name), name=name)
        if g.has_shape(index):
            # index_put1s_ or index_put_1s_
            name += "s_"
            g.set_shape(new_index, (*g.get_shape(index), 1))
        else:
            # index_put1r_ or index_put_1r_
            name += "r_"
            g.set_rank(new_index, g.get_rank(index) + 1)

        res = g.op.ScatterND(
            x,
            new_index,
            values,
            name=name,
            reduction="add" if accumulate else "none",
            outputs=outputs,
        )

        if not sts:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, g.get_shape(x))
        return res

    def _make_range_or_cast(
        ind: Any, shape_x: DYNAMIC_SHAPE, static_shape: bool, dim: int, name: str
    ) -> Tuple[Any, bool]:
        if ind is not None:
            if g.get_type(ind) != TensorProto.INT64:
                return g.op.Cast(ind, to=TensorProto.INT64, name=name), False
            return ind, False
        if static_shape:
            return np.arange(shape_x[dim]).astype(np.int64), True
        return (
            g.op.Range(
                g.ZERO_NO_DIM,
                g.op.SqueezeAnyOpset(g.op.Shape(x, start=dim, end=dim + 1, name=name), name=name),
                g.ONE_NO_DIM,
                name=name,
            ),
            True,
        )

    if len(indices) == 2:
        # copy[kv_index, indices] = update.transpose(1, 0)
        ind0, ind1 = indices
        if (
            (
                ind0 is None
                or (
                    g.has_rank(ind0)
                    and g.get_rank(ind0) == 1
                    and g.get_type(ind0) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and (
                ind1 is None
                or (
                    g.has_rank(ind1)
                    and g.get_rank(ind1) == 1
                    and g.get_type(ind1) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and g.has_rank(values)
            and g.has_rank(x)
        ):
            if g.get_rank(x) == 2:
                # index_put2i... or index_put_2i...
                name = (
                    f"{name}2i{'o' if ind0 is None else g.get_rank(ind0)}"
                    f"i{'o' if ind1 is None else g.get_rank(ind1)}"
                    f"x{g.get_rank(x)}_v{g.get_rank(values)}"
                )
                assert g.get_rank(x) == 2 and (
                    g.get_rank(values) <= 1 or ind0 is None or ind1 is None
                ), (
                    f"No implementation for index_put when indices={indices}, "
                    f"rk(x)={g.get_rank(x)}, rk(values)={g.get_rank(values)} "
                    f"shapes = {g._get_shape_(x)}, {g._get_shape_(ind0)}, "
                    f"{g._get_shape_(ind1)}, {g._get_shape_(values)}"
                    f"{g.get_debug_msg()}"
                )
                if g.has_shape(x) and is_static_shape(g.get_shape(x)):
                    static_shape = True
                    shape_x = np.array(g.get_shape(x), dtype=np.int64)
                    n_cols = shape_x[1:2]
                    size = np.prod(shape_x).astype(np.int64)
                    arange_1d = np.arange(0, size).astype(np.int64)
                else:
                    static_shape = False
                    shape_x = g.op.Shape(x, name=name)
                    n_cols = g.op.GatherElements(shape_x, g.ONE, name=name)
                    size = g.op.Size(x, name=name)
                    arange_1d = g.op.Range(g.ZERO_NO_DIM, size, g.ONE_NO_DIM, name=name)

                ind0, do_expand0 = _make_range_or_cast(ind0, shape_x, static_shape, 0, name)
                ind1, do_expand1 = _make_range_or_cast(ind1, shape_x, static_shape, 1, name)

                if do_expand0 or do_expand1:
                    if (
                        isinstance(ind0, np.ndarray)
                        or (g.has_shape(ind0) and is_static_shape(g.get_shape(ind0)))
                    ) and (
                        isinstance(ind1, np.ndarray)
                        or (g.has_shape(ind1) and is_static_shape(g.get_shape(ind1)))
                    ):
                        sh0 = ind0.shape if isinstance(ind0, np.ndarray) else g.get_shape(ind0)
                        sh1 = ind1.shape if isinstance(ind1, np.ndarray) else g.get_shape(ind1)
                        new_shape = np.hstack([sh0, sh1]).astype(np.int64)
                    else:
                        new_shape = g.op.Concat(
                            g.op.Shape(ind0, name=name),
                            g.op.Shape(ind1, name=name),
                            axis=0,
                            name=name,
                        )
                    expanded = g.op.Expand(values, new_shape, name=name)
                    indices_2d = g.op.Add(
                        g.op.Mul(
                            g.op.Reshape(ind0, np.array([1, -1], dtype=np.int64), name=name),
                            n_cols,
                            name=name,
                        ),
                        g.op.Reshape(ind1, np.array([1, -1], dtype=np.int64), name=name),
                        name=name,
                    )
                else:
                    indices_2d = g.op.Add(g.op.Mul(ind0, n_cols, name=name), ind1, name=name)
                    if g.get_rank(values) == 1:
                        expanded = values
                    else:
                        assert (
                            g.get_rank(values) == 0
                        ), f"rk(values) not in {{0, 1}} in index_put{g.get_debug_msg()}"
                        expanded = g.op.Expand(values, g.op.Shape(ind0, name=name), name=name)

                indices_1d = g.op.GatherElements(
                    arange_1d, g.op.Reshape(indices_2d, g.MINUS_ONE, name=name), name=name
                )

                expanded = g.op.Reshape(expanded, g.MINUS_ONE, name=name)
                flat_x = g.op.Reshape(x, g.MINUS_ONE, name=name)
                flat_up_x = g.op.ScatterElements(
                    flat_x,
                    indices_1d,
                    expanded,
                    name=name,
                    reduction="add" if accumulate else "none",
                )
                g.set_type(flat_up_x, g.get_type(x))

                res = g.op.Reshape(flat_up_x, shape_x, name=name, outputs=outputs)
                if not sts:
                    set_type_shape_unary_op(g, res, x)
                return res

            # index_put2j... or index_put_2j...
            name = (
                f"{name}2j{'o' if ind0 is None else g.get_rank(ind0)}"
                f"i{'o' if ind1 is None else g.get_rank(ind1)}"
                f"x{g.get_rank(x)}_v{g.get_rank(values)}"
            )
            assert (
                g.get_rank(x) > 2
                and g.get_rank(x) > g.get_rank(values)
                and g.get_rank(values) > 0
                and (ind0 is None or g.get_rank(ind0) == 1)
                and (ind1 is None or g.get_rank(ind1) == 1)
            ), (
                f"No implementation for index_put when indices={indices}, "
                f"rk(x)={g.get_rank(x)}, rk(values)={g.get_rank(values)} "
                f"shapes = {g._get_shape_(x)}, {g._get_shape_(ind0)}, "
                f"{g._get_shape_(ind1)}, {g._get_shape_(values)}"
                f"{g.get_debug_msg()}"
            )
            if g.has_shape(x) and is_static_shape(g.get_shape(x)):
                static_shape = True
                shape_x = np.array(g.get_shape(x), dtype=np.int64)
            else:
                static_shape = False
                shape_x = g.op.Shape(x, name=name)
            ind0, _ = _make_range_or_cast(ind0, shape_x, static_shape, 0, name)
            rk_values = g.get_rank(values)
            n_cols = g.op.Shape(x, name=name, start=-rk_values, end=-rk_values + 1)
            indices_1d = g.op.Reshape(
                g.op.Add(g.op.Mul(ind0, n_cols, name=name), ind1, name=name),
                np.array([-1, 1], dtype=np.int64),
                name=name,
            )
            flat_x = g.op.Reshape(
                x,
                g.op.Concat(
                    g.MINUS_ONE, g.op.Shape(x, start=-rk_values + 1, name=name), name=name, axis=0
                ),
                name=name,
            )
            flat_up_x = g.op.ScatterND(
                flat_x, indices_1d, values, name=name, reduction="add" if accumulate else "none"
            )
            g.set_type(flat_up_x, g.get_type(x))

            res = g.op.Reshape(flat_up_x, g.op.Shape(x, name=name), name=name, outputs=outputs)
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res

        raise AssertionError(
            f"No implementation for index_put when indices={indices}, "
            f"rk(x)={g.get_rank(x)}, rk(values)={g.get_rank(values)} "
            f"{g.get_debug_msg()}"
        )

    n_none = [i for i, ind in enumerate(indices) if ind is not None]
    if (
        len(n_none) == 1
        and g.get_rank(indices[n_none[0]]) == 1
        and g.get_rank(x) == g.get_rank(values)
    ):
        name = f"{name}.ndi"
        unsq = g.op.Unsqueeze(indices[n_none[0]], g.ONE, name=name)
        if n_none[0] == 0:
            name = f"{name}.0"
            res = g.op.ScatterND(x, unsq, values, name=name, outputs=outputs)
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res

        name = f"{name}.t{n_none[0]}"
        perm = list(range(g.get_rank(x)))
        perm[n_none[0]], perm[0] = perm[0], perm[n_none[0]]
        res = g.op.Transpose(
            g.op.ScatterND(
                g.op.Transpose(x, perm=perm, name=name),
                unsq,
                g.op.Transpose(values, perm=perm, name=name),
                name=name,
                reduction="add" if accumulate else "none",
            ),
            perm=perm,
            name=name,
            outputs=outputs,
        )
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    # generic simple case: all indices have rank 1
    rk1s = []
    for ind in indices:
        rk1s.append(
            ind is None
            or (
                g.has_rank(ind)
                and g.get_rank(ind) == 1
                and g.get_type(ind) in (TensorProto.INT64, TensorProto.INT32)
            )
        )

    assert all(rk1s) and len(rk1s) == g.get_rank(x), (
        f"input_put not implemented for indices={indices}, "
        f"where rk1s={rk1s}, rank(x)={g.get_rank(x)}{g.get_debug_msg()}"
    )
    shape_x = g.op.Shape(x, name=name)
    exped = []
    fixed = []
    reshape_value_shape2 = []
    expand_value_shape = []
    for i, ind in enumerate(indices):
        ind, expanded = _make_range_or_cast(ind, shape_x, False, i, name)
        if expanded:
            exped.append((i, ind))
            expand_value_shape.append(g.op.Shape(x, start=i, end=i + 1, name=name))
            reshape_value_shape2.append(g.ONE)
        else:
            expand_value_shape.append(g.ONE)
            reshape_value_shape2.append(g.op.Shape(ind, name=name))
            fixed.append((i, ind))

    reshape_value_shape1 = np.ones(len(indices), dtype=np.int64)
    if fixed:
        reshape_value_shape1[fixed[-1][0]] = -1
    if all(isinstance(t, np.ndarray) for t in reshape_value_shape2):
        reshape_value_shape2 = np.hstack(reshape_value_shape2)
    if all(isinstance(t, np.ndarray) for t in expand_value_shape):
        expand_value_shape = np.hstack(expand_value_shape)
    if len(fixed) <= 1:
        reshape_value_shape1 = None

    name = f"{name}G{g.get_rank(x)}f{len(fixed)}e{len(exped)}G"

    def _mkstride(g, x, i, name):
        if i >= g.get_rank(x) - 1:
            return g.ONE
        if i == g.get_rank(x) - 2:
            return g.op.Shape(x, start=i + 1, name=name)
        return g.op.ReduceProd(g.op.Shape(x, start=i + 1, name=name), name=name, keepdims=1)

    shape = [1] * (g.get_rank(x) + 1)
    mfixed = []
    if fixed:
        new_shape = np.array(shape, dtype=np.int64)
        new_shape[-1] = -1
        mfixed = [
            g.op.Reshape(g.op.Mul(_mkstride(g, x, i, name), f), new_shape, name=name)
            for i, f in fixed
        ]

    mexped = []
    for i, e in exped:
        new_shape = np.array(shape, dtype=np.int64)
        new_shape[i] = -1
        mexped.append(g.op.Reshape(g.op.Mul(_mkstride(g, x, i, name), e), new_shape, name=name))

    # final sum
    unflat = None
    for a in [*mfixed, *mexped]:
        if unflat is None:
            unflat = a
            continue
        unflat = g.op.Add(unflat, a, name=name)

    # value_shape
    expanded_values = values
    if reshape_value_shape1 is not None:
        expanded_values = g.op.Reshape(
            expanded_values,
            (
                g.op.Concat(*reshape_value_shape1, axis=0, name=name)
                if isinstance(reshape_value_shape1, list)
                else reshape_value_shape1
            ),
            name=name,
        )
    expanded_values = g.op.Expand(
        expanded_values,
        (
            g.op.Concat(*expand_value_shape, axis=0, name=name)
            if isinstance(expand_value_shape, list)
            else expand_value_shape
        ),
        name=name,
    )
    flat_ind = g.op.Reshape(unflat, g.MINUS_ONE, name=name)
    expanded_values = g.op.Reshape(expanded_values, g.MINUS_ONE, name=name)
    flat_x = g.op.Reshape(x, g.MINUS_ONE, name=name)
    scat_kwargs = {"reduction": "add"} if accumulate else {}
    flat_up_x = g.op.ScatterElements(flat_x, flat_ind, expanded_values, name=name, **scat_kwargs)

    g.set_type(flat_up_x, g.get_type(x))
    res = g.op.Reshape(flat_up_x, shape_x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res
    """
    if len(indices) == 3:
        # copy[index, middle, indices] = update.transpose(1, 0)
        # index_put.default(args = (%clone, [%kv_index, %arange], %view), kwargs = {})
        ind0, ind1, ind2 = indices
        if (
            (
                ind0 is None
                or (
                    g.has_rank(ind0)
                    and g.get_rank(ind0) == 1
                    and g.get_type(ind0) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and (
                ind1 is None
                or (
                    g.has_rank(ind1)
                    and g.get_rank(ind1) == 1
                    and g.get_type(ind1) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and (
                ind2 is None
                or (
                    g.has_rank(ind2)
                    and g.get_rank(ind2) == 1
                    and g.get_type(ind2) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and g.has_rank(values)
            and g.has_rank(x)
        ):
            # index_put3i...
            name = (
                f"{name}3i{'o' if ind0 is None else g.get_rank(ind0)}"
                f"i{'o' if ind1 is None else g.get_rank(ind1)}"
                f"i{'o' if ind2 is None else g.get_rank(ind2)}"
                f"x{g.get_rank(x)}v{g.get_rank(values)}_"
            )
            assert g.get_rank(x) == 3 and (
                g.get_rank(values) == 1 or ind0 is None or ind1 is None or ind2 is None
            ), (
                f"No implementation for index_put when indices={indices}, "
                f"rk(x)={g.get_rank(x)}, rk(values)={g.get_rank(values)} "
                f"{g.get_debug_msg()}"
            )

            if g.has_shape(x) and is_static_shape(g.get_shape(x)):
                static_shape = True
                shape_x = np.array(g.get_shape(x), dtype=np.int64)
                stride_1 = np.prod(shape_x[1:3]).reshape((-1,)).astype(np.int64)
                stride_2 = shape_x[2:3]
                size = np.prod(shape_x).astype(np.int64)
                arange_1d = np.arange(0, size).reshape((-1,)).astype(np.int64)
            else:
                static_shape = False
                shape_x = g.op.Shape(x, name=name)
                stride_1 = g.op.ReduceProd(
                    g.op.GatherElements(
                        shape_x, np.array([1, 2], dtype=np.int64), name=name, keepdims=1
                    ),
                    name=name,
                    keepdims=1,
                )
                stride_2 = g.op.GatherElements(shape_x, np.array([2], dtype=np.int64), name=name)
                size = g.op.Size(x, name=name)
                arange_1d = g.op.Range(g.ZERO_NO_DIM, size, g.ONE_NO_DIM, name=name)

            ind0, expanded0 = _make_range_or_cast(ind0, shape_x, static_shape, 0, name)
            ind1, expanded1 = _make_range_or_cast(ind1, shape_x, static_shape, 1, name)
            ind2, expanded2 = _make_range_or_cast(ind2, shape_x, static_shape, 2, name)

            expands = int(expanded0) + int(expanded1) + int(expanded2)
            if expands >= 2:
                ind0_ = g.op.Reshape(ind0, np.array([-1, 1, 1], dtype=np.int64), name=name)
                ind1_ = g.op.Reshape(ind1, np.array([1, -1, 1], dtype=np.int64), name=name)
                ind2_ = g.op.Reshape(ind2, np.array([1, 1, -1], dtype=np.int64), name=name)

                if (
                    (
                        isinstance(ind0, np.ndarray)
                        or (g.has_shape(ind0) and is_static_shape(g.get_shape(ind0)))
                    )
                    and (
                        isinstance(ind1, np.ndarray)
                        or (g.has_shape(ind1) and is_static_shape(g.get_shape(ind1)))
                    )
                    and (
                        isinstance(ind2, np.ndarray)
                        or (g.has_shape(ind2) and is_static_shape(g.get_shape(ind2)))
                    )
                ):
                    sh0 = ind0.shape if isinstance(ind0, np.ndarray) else g.get_shape(ind0)
                    sh1 = ind1.shape if isinstance(ind1, np.ndarray) else g.get_shape(ind1)
                    sh2 = ind2.shape if isinstance(ind2, np.ndarray) else g.get_shape(ind2)
                    new_shape = np.hstack([sh0, sh1, sh2]).astype(np.int64)
                else:
                    new_shape = g.op.Concat(
                        g.op.Shape(ind0, name=name),
                        g.op.Shape(ind1, name=name),
                        g.op.Shape(ind2, name=name),
                        axis=0,
                        name=name,
                    )
                expanded = g.op.Expand(values, new_shape, name=name)
                indices_3d = g.op.Add(
                    g.op.Add(
                        g.op.Mul(ind0_, stride_1, name=name),
                        g.op.Mul(ind1_, stride_2, name=name),
                        name=name,
                    ),
                    ind2_,
                    name=name,
                )
            elif expands == 1 and expanded0:
                ind0_ = g.op.Reshape(ind0, np.array([-1, 1], dtype=np.int64), name=name)
                ind12 = g.op.Reshape(
                    g.op.Add(
                        g.op.Mul(ind1, stride_2, name=name),
                        ind2,
                        name=name,
                    ),
                    np.array([1, -1]),
                    name=name,
                )
                indices_3d = g.op.Add(
                    g.op.Mul(ind0_, stride_1, name=name),
                    ind12,
                    name=name,
                )
                expanded = g.op.Expand(
                    g.op.Reshape(values, np.array([1, -1], dtype=np.int64), name=name),
                    g.op.Concat(
                        g.op.Shape(x, start=0, end=1, name=name),
                        np.array([1, 1], dtype=np.int64),
                        axis=0,
                        name=name,
                    ),
                    name=name,
                )
            elif expands == 0:
                expanded = values
                indices_3d = g.op.Add(
                    g.op.Add(
                        g.op.Mul(ind0, stride_1, name=name),
                        g.op.Mul(ind1, stride_2, name=name),
                        name=name,
                    ),
                    ind2,
                    name=name,
                )
            else:
                raise NotImplementedError(
                    f"Case expands={(expanded0, expanded1, expanded2)} "
                    f"not supported yet{g.get_debug_msg()}"
                )

            indices_1d = g.op.GatherElements(
                arange_1d,
                g.op.Reshape(indices_3d, g.MINUS_ONE, name=name),
                name=name,
            )

            expanded = g.op.Reshape(expanded, g.MINUS_ONE, name=name)

            flat_x = g.op.Reshape(x, g.MINUS_ONE, name=name)
            if accumulate:
                flat_up_x = g.op.ScatterElements(
                    flat_x, indices_1d, expanded, name=name, reduction="add"
                )
            else:
                flat_up_x = g.op.ScatterElements(flat_x, indices_1d, expanded, name=name)

            g.set_type(flat_up_x, g.get_type(x))
            res = g.op.Reshape(flat_up_x, shape_x, name=name, outputs=outputs)
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res

        def _s(ind):
            if ind is None:
                return "-"
            if g.has_shape(ind):
                s = str(g.get_shape(ind)).replace(" ", "")
                return f"{s}:{g.get_type(ind)}"
            return str(ind)

        raise AssertionError(
            f"No implementation for index_put when indices={indices}, "
            f"rk(x)={g.get_rank(x)}, rk(values)={g.get_rank(values)} "
            f"ind0={_s(ind0)}, ind1={_s(ind1)}, ind2={_s(ind2)}, "
            f"INT64={TensorProto.INT64}, INT32={TensorProto.INT32}"
            f"{g.get_debug_msg()}"
        )

    if len(indices) == 4:
        # copy[index, middle, indices] = update.transpose(1, 0)
        # index_put.default(args = (%clone, [%kv_index, %arange], %view), kwargs = {})
        ind0, ind1, ind2, ind3 = indices
        if (
            (
                ind0 is None
                or (
                    g.has_rank(ind0)
                    and g.get_rank(ind0) == 1
                    and g.get_type(ind0) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and (
                ind1 is None
                or (
                    g.has_rank(ind1)
                    and g.get_rank(ind1) == 1
                    and g.get_type(ind1) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and (
                ind2 is None
                or (
                    g.has_rank(ind2)
                    and g.get_rank(ind2) == 1
                    and g.get_type(ind2) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and (
                ind3 is None
                or (
                    g.has_rank(ind3)
                    and g.get_rank(ind3) == 1
                    and g.get_type(ind3) in {TensorProto.INT64, TensorProto.INT32}
                )
            )
            and g.has_rank(values)
            and g.has_rank(x)
        ):
            # index_put4i...
            name = (
                f"{name}4i{'o' if ind0 is None else g.get_rank(ind0)}"
                f"i{'o' if ind1 is None else g.get_rank(ind1)}"
                f"i{'o' if ind2 is None else g.get_rank(ind2)}"
                f"i{'o' if ind3 is None else g.get_rank(ind3)}"
                f"x{g.get_rank(x)}v{g.get_rank(values)}_"
            )
            assert g.get_rank(x) == 4 and (
                g.get_rank(values) == 1
                or ind0 is None
                or ind1 is None
                or ind2 is None
                or ind3 is None
            ), (
                f"No implementation for index_put when indices={indices}, "
                f"rk(x)={g.get_rank(x)}, rk(values)={g.get_rank(values)} "
                f"{g.get_debug_msg()}"
            )

            if g.has_shape(x) and is_static_shape(g.get_shape(x)):
                static_shape = True
                shape_x = np.array(g.get_shape(x), dtype=np.int64)
                stride_1 = np.prod(shape_x[1:4]).reshape((-1,)).astype(np.int64)
                stride_2 = np.prod(shape_x[2:4]).reshape((-1,)).astype(np.int64)
                stride_3 = shape_x[3:4]
                size = np.prod(shape_x).astype(np.int64)
                arange_1d = np.arange(0, size).reshape((-1,)).astype(np.int64)
            else:
                static_shape = False
                shape_x = g.op.Shape(x, name=name)
                stride_1 = g.op.ReduceProd(
                    g.op.Shape(x, start=1, name=name), name=name, keepdims=1
                )
                stride_2 = g.op.ReduceProd(
                    g.op.Shape(x, start=2, name=name), name=name, keepdims=1
                )
                stride_3 = g.op.ReduceProd(
                    g.op.Shape(x, start=3, name=name), name=name, keepdims=1
                )
                size = g.op.Size(x, name=name)
                arange_1d = g.op.Range(g.ZERO_NO_DIM, size, g.ONE_NO_DIM, name=name)

            ind0, expanded0 = _make_range_or_cast(ind0, shape_x, static_shape, 0, name)
            ind1, expanded1 = _make_range_or_cast(ind1, shape_x, static_shape, 1, name)
            ind2, expanded2 = _make_range_or_cast(ind2, shape_x, static_shape, 2, name)
            ind3, expanded3 = _make_range_or_cast(ind3, shape_x, static_shape, 3, name)

            if expanded0 or expanded1 or expanded2 or expanded3:
                ind0_ = g.op.Reshape(ind0, np.array([-1, 1, 1, 1], dtype=np.int64), name=name)
                ind1_ = g.op.Reshape(ind1, np.array([1, -1, 1, 1], dtype=np.int64), name=name)
                ind2_ = g.op.Reshape(ind2, np.array([1, 1, -1, 1], dtype=np.int64), name=name)
                ind3_ = g.op.Reshape(ind3, np.array([1, 1, 1, -1], dtype=np.int64), name=name)

                if (
                    (
                        isinstance(ind0, np.ndarray)
                        or (g.has_shape(ind0) and is_static_shape(g.get_shape(ind0)))
                    )
                    and (
                        isinstance(ind1, np.ndarray)
                        or (g.has_shape(ind1) and is_static_shape(g.get_shape(ind1)))
                    )
                    and (
                        isinstance(ind2, np.ndarray)
                        or (g.has_shape(ind2) and is_static_shape(g.get_shape(ind2)))
                    )
                    and (
                        isinstance(ind3, np.ndarray)
                        or (g.has_shape(ind3) and is_static_shape(g.get_shape(ind3)))
                    )
                ):
                    sh0 = ind0.shape if isinstance(ind0, np.ndarray) else g.get_shape(ind0)
                    sh1 = ind1.shape if isinstance(ind1, np.ndarray) else g.get_shape(ind1)
                    sh2 = ind2.shape if isinstance(ind2, np.ndarray) else g.get_shape(ind2)
                    sh3 = ind3.shape if isinstance(ind3, np.ndarray) else g.get_shape(ind3)
                    new_shape = np.hstack([sh0, sh1, sh2, sh3]).astype(np.int64)
                else:
                    new_shape = g.op.Concat(
                        g.op.Shape(ind0, name=name),
                        g.op.Shape(ind1, name=name),
                        g.op.Shape(ind2, name=name),
                        g.op.Shape(ind3, name=name),
                        axis=0,
                        name=name,
                    )
                expanded = g.op.Expand(values, new_shape, name=name)
                indices_4d = g.op.Add(
                    g.op.Mul(ind0_, stride_1, name=name),
                    g.op.Add(
                        g.op.Add(
                            g.op.Mul(ind1_, stride_2, name=name),
                            g.op.Mul(ind2_, stride_3, name=name),
                            name=name,
                        ),
                        ind3_,
                        name=name,
                    ),
                    name=name,
                )
            else:
                expanded = values
                indices_4d = g.op.Add(
                    g.op.Mul(ind0, stride_1, name=name),
                    g.op.Add(
                        g.op.Add(
                            g.op.Mul(ind1, stride_2, name=name),
                            g.op.Mul(ind2, stride_3, name=name),
                            name=name,
                        ),
                        ind2,
                        name=name,
                    ),
                    name=name,
                )

            indices_1d = g.op.GatherElements(
                arange_1d,
                g.op.Reshape(indices_4d, g.MINUS_ONE, name=name),
                name=name,
            )

            expanded = g.op.Reshape(expanded, g.MINUS_ONE, name=name)

            flat_x = g.op.Reshape(x, g.MINUS_ONE, name=name)
            if accumulate:
                flat_up_x = g.op.ScatterElements(
                    flat_x, indices_1d, expanded, name=name, reduction="add"
                )
            else:
                flat_up_x = g.op.ScatterElements(flat_x, indices_1d, expanded, name=name)

            g.set_type(flat_up_x, g.get_type(x))
            res = g.op.Reshape(flat_up_x, shape_x, name=name, outputs=outputs)
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res

        if (
            indices[0] is None
            and indices[1] is None
            and indices[2] is not None
            and indices[3] is not None
        ):
            # rank is not one
            # Let's reshape before and after.
            # shape of indices[2] is (a, b, 1, 1)
            # shape of indices[3] is (a, b)
            name = f"{name}_4_2"
            new_indices = [
                i if i is None else g.op.Reshape(i, g.MINUS_ONE, name=name) for i in indices
            ]
            new_shape = g.op.Concat(
                g.op.Shape(values, start=0, end=2, name=name),
                g.MINUS_ONE,
                g.op.Shape(new_indices[-1], name=name),
                name=name,
                axis=0,
            )
            new_values = g.op.Reshape(values, new_shape, name=name)
            # index_put
            res = aten_index_put(
                g,
                sts,
                outputs,
                x,
                new_indices,
                new_values,
                accumulate=accumulate,
                name=f"{name}_in",
            )
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res

        def _s(ind):
            if ind is None:
                return "-"
            if g.has_shape(ind):
                s = str(g.get_shape(ind)).replace(" ", "")
                return f"{s}:{g.get_type(ind)}"
            return str(ind)

        raise AssertionError(
            f"No implementation for index_put when indices={indices}, "
            f"rk(x)={g.get_rank(x)}, rk(values)={g.get_rank(values)} "
            f"ind0={_s(ind0)}, ind1={_s(ind1)}, ind2={_s(ind2)}, ind3={_s(ind3)}, "
            f"values={_s(values)}, INT64={TensorProto.INT64}, INT32={TensorProto.INT32}"
            f"{g.get_debug_msg()}"
        )

    raise AssertionError(
        f"No implementation for index_put when indices={indices}{g.get_debug_msg()}"
    )
    """


def aten_index_put_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: List[T],
    values: T,
    accumulate: bool = False,
    name="index_put_",
) -> T:
    "M[..., :, ...] = ..."
    # index_put_ is expected to be an inplace modification but the fx graph does
    # not reflect that.
    return aten_index_put(g, sts, outputs, x, indices, values, accumulate=accumulate, name=name)


def aten__unsafe_index_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: Sequence[Optional[T]],
    name: str = "_unsafe_index_Tensor",
) -> T:
    """_unsafe_index_Tensor"""
    assert g.has_rank(x), f"Rank is missing for {x!r}{g.get_debug_msg()}"
    assert all(
        g.has_rank(index) for index in indices if index is not None
    ), f"Not all inputs have a rank{g.get_debug_msg()}"

    index_ranks = [g.get_rank(index) for index in indices if index is not None]
    x_rank = g.get_rank(x)
    advanced_indexing_rank = max(index_ranks)

    # reordered_positions is the permutation of the index positions where
    # positions with None are move to the end of the list
    # For example, if indices = [None, 1, None, 2], then reordered_positions = [1, 3, 0, 2]
    reordered_positions = sorted(range(len(indices)), key=lambda i: (indices[i] is None, i))

    # Fill the list with the remaining indices up to the rank of the tensor self.
    # For example, if indices = [None, 1, None, 2], and the rank of self is 6,
    # then reordered_positions = [1, 3, 0, 2, 4, 5]
    reordered_positions = [*reordered_positions, *range(len(reordered_positions), x_rank)]
    # Transpose self according to the reordered positions
    xt = g.op.Transpose(x, perm=reordered_positions, name=name)

    # Broadcast the indices to the same shape then concatenate
    not_none_indices = [idx for idx in indices if idx is not None]

    broadcasted = g.op.Max(*not_none_indices, name=name)
    broadcast_shape = g.op.Shape(broadcasted, name=name)

    final_index = g.op.Concat(
        *(
            g.op.Unsqueeze(g.op.Expand(idx, broadcast_shape, name=name), g.MINUS_ONE, name=name)
            for idx in not_none_indices
        ),
        axis=-1,
    )

    xtg = g.op.GatherND(xt, final_index, batch_dims=0, name=name)

    not_none_indices = [i for i, idx in enumerate(indices) if idx is not None]
    if not not_none_indices:
        no_middle = True
    else:
        no_middle = not_none_indices == list(
            range(min(not_none_indices), max(not_none_indices) + 1)
        )

    if no_middle:
        # If there is None in the middle, Advanced Indexing cannot decide where to put
        # the new dimensions. So it places them in the front, like GatherND does.
        return g.op.Identity(xtg, outputs=outputs, name=name)

    first_not_none_position = reordered_positions[0]
    starting_position_of_none_in_back = advanced_indexing_rank + first_not_none_position
    result_rank = x_rank - len(not_none_indices) + advanced_indexing_rank
    perm = [
        *range(advanced_indexing_rank, starting_position_of_none_in_back),
        *range(advanced_indexing_rank),
        *range(starting_position_of_none_in_back, result_rank),
    ]

    return g.op.Transpose(xtg, perm=perm, outputs=outputs, name=name)


def aten__unsafe_index_put(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    self: T,
    indices: List[T],
    values: T,
    accumulate: bool = False,
    name: str = "_unsafe_index_put",
) -> T:
    "[..., :, ...]"
    return aten_index_put(g, sts, outputs, self, indices, values, accumulate, name=name)


def aten_index_select(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    name: str = "index_select",
) -> T:
    "[..., :, ...]"
    assert g.has_type(index), f"aten_index_select: index type must be knonw{g.get_debug_msg()}"
    if g.get_type(index) == TensorProto.BOOL:
        assert g.has_rank(index), f"missing rank for index={index!r}{g.get_debug_msg()}"
        rk = g.get_rank(index)
        if rk > 1:
            index = g.op.Reshape(index, g.MINUS_ONE, name=name)
            new_shape = (
                np.array([-1, *g.get_shape(x)[rk:]], dtype=np.int64)
                if g.has_shape(x) and all_int(g.get_shape(x)[rk:])
                else g.op.Concat(
                    g.MINUS_ONE, g.op.Shape(x, start=rk, name=name), axis=0, name=name
                )
            )
            x = g.op.Reshape(x, new_shape, name=name)
        res = g.op.Compress(x, index, axis=dim, outputs=outputs, name=name)
    else:
        res = g.op.Gather(x, index, axis=dim, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x) and g.has_shape(index):
            shape = list(g.get_shape(x))
            index_shape = g.get_shape(index)
            shape[dim] = index_shape[0]
            g.set_shape(res, tuple(shape))
        else:
            g.set_rank(res, g.get_rank(x))
    return res


def aten_instance_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    running_mean: Optional[T] = None,
    running_var: Optional[T] = None,
    use_input_stats: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-05,
    cudnn_enabled: bool = False,
    name: str = "instance_norm",
) -> T:
    """instance_norm"""
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)

    if weight is None and g.has_shape(x):
        sh = g.get_shape(x)
        if is_static_dimension(sh[1]):
            weight = np.ones(sh[1:2], dtype=dtype)
    if weight is None:
        sh = g.op.Shape(x, start=1, end=2, name=name)
        weight = g.op.Expand(np.array([1], dtype=dtype), sh, name=name)

    if bias is None and g.has_shape(x):
        sh = g.get_shape(x)
        if is_static_dimension(sh[1]):
            bias = np.zeros(sh[1:2], dtype=dtype)
    if bias is None:
        sh = g.op.Shape(x, start=1, end=2, name=name)
        bias = g.op.Expand(np.array([1], dtype=dtype), sh, name=name)

    if use_input_stats:
        # If `use_input_stats` is set to True,
        # ignore 'running_mean' and 'running_var' and
        # compute using input statistics.
        # Otherwise, compute using the running statistics.
        return g.op.InstanceNormalization(
            x, weight, bias, epsilon=eps, name=name, outputs=outputs
        )

    assert (
        running_mean is not None and running_var is not None
    ), "running_mean and running_var must be provided when use_input_stats is False"

    batch_size = None
    if g.has_shape(x):
        sh = g.get_shape(x)
        if is_static_dimension(sh[0]):
            batch_size = np.array([sh[0]], dtype=np.int64)

    if batch_size is None:
        batch_size = g.op.Shape(input, start=0, end=1, name=name)

    bias = g.op.Tile(bias, batch_size, name=name)
    weight = g.op.Tile(weight, batch_size, name=name)
    n_running_mean = g.op.Tile(running_mean, batch_size, name=name)
    n_running_var = g.op.Tile(running_var, batch_size, name=name)

    bn_input = None
    shape_x = None
    if g.has_shape(x):
        sh = g.get_shape(x)
        if is_static_shape(sh[2:]):
            cst = np.array([1, -1, *sh[2:]], dtype=np.int64)
            bn_input = g.op.Reshape(x, cst, name=name)
            shape_x = np.array(sh, dtype=np.int64)
    if bn_input is None:
        sh2 = g.op.Concat([1, -1], g.op.Shape(input, start=2, name=name), axis=0, name=name)
        bn_input = g.op.Reshape(x, sh2, name=name)
        shape_x = g.op.Shape(x, name=name)

    assert (
        len(outputs) == 1
    ), f"Only one output can be requested but outputs={outputs}{g.get_debug_msg()}"
    bi_name = g.unique_name(f"{outputs[0]}_bn")
    g.make_node(
        "BatchNormalization",
        [bn_input, weight, bias, n_running_mean, n_running_var],
        [bi_name],
        epsilon=eps,
        momentum=1.0 - momentum,
        training_mode=0,
        name=name,
    )

    return g.op.Reshape(bi_name, shape_x, name=name, outputs=outputs)


def aten_isin(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    elements: T,
    test_elements: T,
    assume_unique: bool = False,
    invert: bool = False,
    name: str = "isin",
) -> T:
    "isin"
    assert g.has_rank(elements), f"Rank is missing for {elements!r}{g.get_debug_msg()}"
    rk = g.get_rank(elements)
    test_elements_reshaped = g.op.Unsqueeze(
        test_elements, np.arange(rk).astype(np.int64), name=name
    )
    eq = g.op.Equal(
        g.op.UnsqueezeAnyOpset(elements, np.array([rk], dtype=np.int64), name=name),
        test_elements_reshaped,
        name=name,
    )
    rm = g.op.ReduceMax(
        g.op.Cast(eq, to=TensorProto.INT32, name=name),
        np.array([-1], dtype=np.int64),
        keepdims=0,
        name=name,
    )
    if invert:
        res = g.op.Not(g.op.Cast(rm, to=TensorProto.BOOL, name=name), name=name, outputs=outputs)
    else:
        res = g.op.Cast(rm, to=TensorProto.BOOL, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, elements, itype=TensorProto.BOOL)
    return res


def aten_isin_Tensor_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    elements: T,
    test_elements: T,
    assume_unique: bool = False,
    invert: bool = False,
    name: str = "isin_Tensor_Tensor",
) -> T:
    "isin_Tensor_Tensor"
    return aten_isin(
        g,
        sts,
        outputs,
        elements,
        test_elements,
        assume_unique=assume_unique,
        invert=invert,
        name=name,
    )


def aten_isclose(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    a: T,
    b: T,
    rtol: float = 1e-05,
    atol: float = 1e-08,
    equal_nan: bool = False,
    name: str = "isclose",
) -> T:
    """Checks element-wise closeness: ``|a - b| <= atol + rtol * |b|``."""
    assert g.has_type(a), f"isclose: type of {a!r} must be known{g.get_debug_msg()}"
    itype = g.get_type(a)
    _float_types = {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
    }
    if itype not in _float_types:
        fa = g.op.Cast(a, to=TensorProto.DOUBLE, name=name)
        fb = g.op.Cast(b, to=TensorProto.DOUBLE, name=name)
        dtype = np.float64
    else:
        fa = a
        fb = b
        dtype = tensor_dtype_to_np_dtype(itype)
    diff = g.op.Abs(g.op.Sub(fa, fb, name=name), name=name)
    abs_b = g.op.Abs(fb, name=name)
    c_rtol = np.array(rtol, dtype=dtype)
    c_atol = np.array(atol, dtype=dtype)
    threshold = g.op.Add(c_atol, g.op.Mul(c_rtol, abs_b, name=name), name=name)
    if equal_nan:
        close = g.op.LessOrEqual(diff, threshold, name=name)
        nan_a = g.op.IsNaN(fa, name=name)
        nan_b = g.op.IsNaN(fb, name=name)
        both_nan = g.op.And(nan_a, nan_b, name=name)
        res = g.op.Or(close, both_nan, outputs=outputs, name=name)
    else:
        res = g.op.LessOrEqual(diff, threshold, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], a, b, cmp_op=True)
    return res


def aten_isfinite(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "isfinite",
) -> T:
    """Checks whether each element is finite (not NaN and not infinity)."""
    if g.get_type(x) in {TensorProto.FLOAT, TensorProto.DOUBLE} or (
        g.main_opset >= 20 and g.get_type(x) in {TensorProto.FLOAT16, TensorProto.BFLOAT16}
    ):
        xi = x
    else:
        # opset < 20 only supports float32/float64; integer types are never NaN/inf.
        xi = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
    is_nan = g.op.IsNaN(xi, name=name)
    is_inf = g.op.IsInf(xi, name=name)
    nan_or_inf = g.op.Or(is_nan, is_inf, name=name)
    res = g.op.Not(nan_or_inf, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=TensorProto.BOOL)
    return res


def aten_isinf(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "isinf"
) -> T:
    "isinf"
    if g.main_opset >= 20 or g.get_type(x) in {TensorProto.FLOAT, TensorProto.DOUBLE}:
        res = g.op.IsInf(x, outputs=outputs, name=name)
    else:
        # opset < 20, IsInf only supports float32, float64.
        res = g.op.IsInf(
            g.op.Cast(x, to=TensorProto.FLOAT, name=name), outputs=outputs, name=name
        )
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=TensorProto.BOOL)
    return res


def aten_isnan(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "isnan"
) -> T:
    "isnan"
    if g.main_opset >= 20 or g.get_type(x) in {TensorProto.FLOAT, TensorProto.DOUBLE}:
        res = g.op.IsNaN(x, outputs=outputs, name=name)
    else:
        # opset < 20, IsInf only supports float32, float64.
        res = g.op.IsNaN(
            g.op.Cast(x, to=TensorProto.FLOAT, name=name), outputs=outputs, name=name
        )
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=TensorProto.BOOL)
    return res


def aten_isneginf(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "isneginf",
) -> T:
    """Checks whether each element is negative infinity."""
    if g.get_type(x) in {TensorProto.FLOAT, TensorProto.DOUBLE} or (
        g.main_opset >= 20 and g.get_type(x) in {TensorProto.FLOAT16, TensorProto.BFLOAT16}
    ):
        xi = x
    else:
        # opset < 20 only supports float32/float64; integer types are never inf.
        xi = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
    res = g.op.IsInf(xi, detect_negative=1, detect_positive=0, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=TensorProto.BOOL)
    return res


def aten_isposinf(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "isposinf",
) -> T:
    """Checks whether each element is positive infinity."""
    if g.get_type(x) in {TensorProto.FLOAT, TensorProto.DOUBLE} or (
        g.main_opset >= 20 and g.get_type(x) in {TensorProto.FLOAT16, TensorProto.BFLOAT16}
    ):
        xi = x
    else:
        # opset < 20 only supports float32/float64; integer types are never inf.
        xi = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
    res = g.op.IsInf(xi, detect_negative=0, detect_positive=1, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=TensorProto.BOOL)
    return res


def aten_item(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "item"
) -> T:
    "item"
    assert g.has_shape(x) and g.get_shape(x) in (tuple(), (1,)), (
        f"Unexpected shape for x={x!r}, shape="
        f"{g.get_shape(x) if g.has_shape(x) else 'missing'}{g.get_debug_msg()}"
    )
    if g.get_shape(x) == (1,):
        return g.op.SqueezeAnyOpset(x, g.ZERO, outputs=outputs, name=name)
    return g.op.Identity(x, outputs=outputs, name=name)


def aten__local_scalar_dense(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "_local_scalar_dense",
) -> T:
    """Converts ``aten._local_scalar_dense`` (``tensor.item()``) to ONNX via :func:`aten_item`."""
    return aten_item(g, sts, outputs, x, name=name)


def aten_l1_loss(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    reduction: str = "mean",
    size_average: Optional[bool] = None,
    reduce: Optional[bool] = None,
    name: str = "l1_loss",
) -> T:
    "l1_loss"

    # Handle deprecated size_average / reduce kwargs.
    if size_average is not None or reduce is not None:
        _size_average = True if size_average is None else size_average
        _reduce = True if reduce is None else reduce
        if not _reduce:
            reduction = "none"
        elif _size_average:
            reduction = "mean"
        else:
            reduction = "sum"
    diff_abs = g.op.Abs(g.op.Sub(x, target, name=name), name=name)
    if reduction in (1, "mean"):
        res = g.op.ReduceMeanAnyOpset(diff_abs, name=name, outputs=outputs, keepdims=0)
    elif reduction == "sum":
        res = g.op.ReduceSumAnyOpset(diff_abs, name=name, outputs=outputs, keepdims=0)
    elif reduction == "none":
        res = g.op.Identity(diff_abs, name=name, outputs=outputs)
    else:
        raise NotImplementedError(
            f"l1_loss with reduction={reduction!r} is not implemented{g.get_debug_msg()}"
        )
    if not sts:
        if reduction == "none":
            set_type_shape_unary_op(g, res, x)
        else:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, tuple())
    return res


def aten_layer_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    normalized_shape: Sequence[int],
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    eps: float = 1e-05,
    cudnn_enable: bool = False,  # not used
    name="layer_norm",
) -> T:
    "layer_norm"
    axes = np.array([-i for i in range(len(normalized_shape), 0, -1)], dtype=np.int64)
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)

    two_cst = np.array([2.0], dtype=dtype)
    eps_cst = np.array([eps], dtype=dtype)

    mean = g.op.ReduceMeanAnyOpset(x, axes, name=name, keepdims=1)
    numerator = g.op.Sub(x, mean, name=name)
    variance = g.op.ReduceMeanAnyOpset(
        g.op.Pow(numerator, two_cst, name=name), axes, keepdims=1, name=name
    )
    denominator = g.op.Sqrt(g.op.Add(variance, eps_cst, name=name), name=name)
    normalized = g.op.Div(numerator, denominator, name=name)

    if weight is not None:
        normalized = g.op.Mul(normalized, weight, name=name)
    if bias is not None:
        normalized = g.op.Add(normalized, bias, name=name)

    # rdenominator = g.op.Reciprocal(denominator)
    return normalized  # , mean, rdenominator


def aten_le(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "le",
) -> T:
    "less or equal"
    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name)
    res = g.op.LessOrEqual(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, cmp_op=True)
    return res


def aten_le_Scalar(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "less or equal"
    return aten_le(g, sts, outputs, x, y, name="le_Scalar")


def aten_le_Tensor(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "less or equal"
    return aten_le(g, sts, outputs, x, y, name="le_Tensor")


def aten_leaky_relu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    a: T,
    negative_slope: float = 0.01,
    inplace: bool = False,
    name: str = "leaky_relu",
) -> T:
    "leaky relu"
    assert not inplace, f"inplace not implemented for leaky_relu{g.get_debug_msg()}"

    res = g.op.LeakyRelu(a, alpha=float(negative_slope), outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, a)
    return res


def aten_leaky_relu_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    a: T,
    negative_slope: float = 0.01,
    inplace: bool = False,
    name: str = "leaky_relu_",
) -> T:
    "`leaky_relu_`, inplace modifications are not allowed, we assume they were removed"
    assert isinstance(inplace, bool), f"wrong type for inplace{g.get_debug_msg()}"
    return aten_leaky_relu(g, sts, outputs, a, negative_slope, inplace=False, name=name)


def aten_leaky_relu_backward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    x: T,
    negative_slope: float,
    self_is_result: bool,
    name="leaky_relu_backward",
) -> T:
    "leaky relu"
    dtype = tensor_dtype_to_np_dtype(g.get_type(grad_output))
    slope = np.array([negative_slope], dtype=dtype)
    res = g.op.Where(
        g.op.Greater(x, np.array([0], dtype=dtype), name=name),
        grad_output,
        g.op.Mul(grad_output, slope, name=name),
        outputs=outputs,
        name=name,
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_lift_fresh_copy(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T
) -> T:
    "identity"
    return g.op.Identity(x, outputs=outputs, name="lift_fresh_copy")


# def _aten__linalg_det(
#     g: GraphBuilder,
#     sts: Optional[Dict[str, Any]],
#     outputs: List[str],
#     x: T,
#     name: str = "_linalg_det",
# ) -> T:
#     """_linalg_det expected 3 outputs, det, LU decomposition, pivots"""
#     res = g.op.Det(x, outputs=outputs, name=name)
#     if not sts:
#         g.set_type(res, g.get_type(x))
#         if g.has_shape(x):
#             shape = g.get_shape(x)
#             g.set_shape(res, shape[:-2])
#         elif g.has_rank(x):
#             g.set_rank(res, g.get_rank(x) - 2)
#     return res


def aten_linalg_cross(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    dim: int = -1,
    name: str = "linalg_cross",
) -> T:
    """Computes the cross product of two 3-element vectors along *dim*."""
    assert g.has_rank(x), f"linalg_cross: rank of {x!r} must be known{g.get_debug_msg()}"
    rank = g.get_rank(x)
    dim = dim if dim >= 0 else dim + rank

    def _slice(t: T, i: int) -> T:
        starts = np.array([i], dtype=np.int64)
        ends = np.array([i + 1], dtype=np.int64)
        axes = np.array([dim], dtype=np.int64)
        return g.op.Slice(t, starts, ends, axes, name=name)

    x0, x1, x2 = _slice(x, 0), _slice(x, 1), _slice(x, 2)
    y0, y1, y2 = _slice(y, 0), _slice(y, 1), _slice(y, 2)

    r0 = g.op.Sub(g.op.Mul(x1, y2, name=name), g.op.Mul(x2, y1, name=name), name=name)
    r1 = g.op.Sub(g.op.Mul(x2, y0, name=name), g.op.Mul(x0, y2, name=name), name=name)
    r2 = g.op.Sub(g.op.Mul(x0, y1, name=name), g.op.Mul(x1, y0, name=name), name=name)

    res = g.op.Concat(r0, r1, r2, axis=dim, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_linalg_det(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "linalg_det",
) -> T:
    """Computes the determinant of a square matrix or batch of square matrices."""
    res = g.op.Det(x, outputs=outputs, name=name)
    if not sts:
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = g.get_shape(x)
            g.set_shape(res, shape[:-2])
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x) - 2)
    return res


def aten_linalg_slogdet(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "linalg_slogdet",
) -> Tuple[T, T]:
    """Computes the sign and the natural log of the absolute value of the determinant."""
    if len(outputs) == 1:
        outputs = [f"{outputs[0]}#0", f"{outputs[0]}#1"]
    assert (
        len(outputs) == 2
    ), f"linalg_slogdet expects 2 outputs, got {len(outputs)}{g.get_debug_msg()}"
    det = g.op.Det(x, name=name)
    sign = g.op.Sign(det, name=name, outputs=outputs[:1])
    logabsdet = g.op.Log(g.op.Abs(det, name=name), name=name, outputs=outputs[1:])
    if not sts:
        if g.has_type(x):
            g.set_type(sign, g.get_type(x))
            g.set_type(logabsdet, g.get_type(x))
        if g.has_shape(x):
            shape = g.get_shape(x)
            g.set_shape(sign, shape[:-2])
            g.set_shape(logabsdet, shape[:-2])
        elif g.has_rank(x):
            g.set_rank(sign, g.get_rank(x) - 2)
            g.set_rank(logabsdet, g.get_rank(x) - 2)
    return sign, logabsdet


def aten_linalg_vecdot(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    dim: int = -1,
    name: str = "linalg_vecdot",
) -> T:
    """Computes the dot product of two batches of vectors along *dim*."""
    assert g.has_rank(x), f"linalg_vecdot: rank of {x!r} must be known{g.get_debug_msg()}"
    rank = g.get_rank(x)
    dim = dim if dim >= 0 else dim + rank
    axes = np.array([dim], dtype=np.int64)
    product = g.op.Mul(x, y, name=name)
    res = g.op.ReduceSumAnyOpset(product, axes, keepdims=0, name=name, outputs=outputs)
    if not sts:
        set_type_shape_reduce_op(g, res, x, keepdim=0, axes=(dim,))
    return res


def aten_linalg_vector_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    ord: float = 2.0,
    dim: Optional[int] = None,
    keepdim: bool = False,
    dtype: Optional[int] = None,
    name: str = "linagl_vector_norm",
) -> T:
    """reduce *"""
    assert (
        dtype is None
    ), f"aten_linalg_vector_norm not implemented when dtype={dtype}{g.get_debug_msg()}"
    assert (
        g.has_rank(x) and g.get_rank(x) > 0
    ), f"Rank of {x!r} is unknown or null{g.get_debug_msg()}"
    assert isinstance(dim, list) and all_int(
        dim
    ), f"Unsupported value for dim={dim} (type is {type(dim)}){g.get_debug_msg()}"
    assert isinstance(ord, (float, int)), (
        f"aten_linalg_vector_norm not implemented for ord={ord} "
        f"(type is {type(ord)}{g.get_debug_msg()}"
    )

    adim = np.array(dim, dtype=np.int64)
    kd = 1 if keepdim else 0

    # ord = op.Cast(ord, to=FLOAT.dtype)  # Must be FLOAT, due to op.IsInf() needs FLOAT

    if np.isinf(ord) and ord > 0:
        res = g.op.ReduceMax(
            g.op.Abs(x, name=name), adim, keepdims=kd, name=name, outputs=outputs
        )
    elif np.isinf(ord) and ord < 0:
        res = g.op.ReduceMin(
            g.op.Abs(x, name=name), adim, keepdims=kd, name=name, outputs=outputs
        )
    elif ord == 0.0:
        raise AssertionError(
            f"aten_linalg_vector_norm not yet implemented for ord={ord}{g.get_debug_msg()}"
        )
        # self_bool = g.op.Cast(self, to=TensorProto.BOOL)
        # self_0_1 = op.CastLike(self_bool, self)
        # result = op.ReduceSum(self_0_1, dim, keepdims=keepdim)
    elif ord == 1.0:
        res = g.op.ReduceL1(x, adim, keepdims=kd, name=name, outputs=outputs)
    elif ord == 2.0:
        res = g.op.ReduceL2(x, adim, keepdims=kd, name=name, outputs=outputs)
    else:
        raise AssertionError(
            f"aten_linalg_vector_norm not yet implemented for ord={ord}{g.get_debug_msg()}"
        )
        # ord_float = op.CastLike(ord, self)
        # self_pow = op.Pow(self, ord_float)
        # result = op.Pow(op.ReduceSum(self_pow, dim,
        # keepdims=keepdim), op.Div(1.0, ord_float))

    return res


def aten_linear(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: T = None,
) -> T:
    "linear"
    weight_transposed = g.op.Transpose(weight, perm=[1, 0], name="linear")
    # For 1-D input (in_features,), temporarily promote to (1, in_features),
    # compute the matmul → (1, out_features), then squeeze back to (out_features,).
    squeeze_output = False
    if g.has_rank(x) and g.get_rank(x) == 1:
        x = g.op.UnsqueezeAnyOpset(x, np.array([0], dtype=np.int64), name="linear")
        squeeze_output = True
    if bias:
        res = g.op.MatMul(x, weight_transposed, name="linear")
        set_type_shape_matmul(g, res, x, weight_transposed)
        res = g.op.Add(res, bias, name="linear")
    else:
        res = g.op.MatMul(x, weight_transposed, name="linear")
    if squeeze_output:
        res = g.op.SqueezeAnyOpset(
            res, np.array([0], dtype=np.int64), name="linear", outputs=outputs
        )
    else:
        res = g.op.Identity(res, name="linear", outputs=outputs)
    if not sts:
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        elif g.has_type(weight):
            g.set_type(res, g.get_type(weight))
        if g.has_shape(weight):
            shape_w = g.get_shape(weight)
            out_features = shape_w[0]
            if squeeze_output:
                # 1-D input → (out_features,)
                g.set_shape(res, (out_features,))
            elif g.has_shape(x):
                shape_x = g.get_shape(x)
                g.set_shape(res, (*shape_x[:-1], out_features))
            elif g.has_rank(x):
                g.set_rank(res, g.get_rank(x))
        elif g.has_rank(x):
            g.set_rank(res, 1 if squeeze_output else g.get_rank(x))
    return res


def aten_linspace(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    start: T,
    end: T,
    steps: int,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout: str = "",
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    name: str = "linspace",
) -> T:
    """linspace"""
    assert layout in (
        None,
        g.torch.strided,
    ), f"not implemented for layout={layout!r}{g.get_debug_msg()}"
    assert pin_memory in (
        None,
        False,
    ), f"not implemented for pin_memory={pin_memory!r} {g.get_debug_msg()}"

    if isinstance(start, float) and isinstance(end, float):
        # A constant will do.

        np_dtype = (
            np.float32
            if dtype is None
            else tensor_dtype_to_np_dtype(torch_dtype_to_onnx_dtype(dtype))
        )
        cst = np.linspace(start, end, steps).astype(np_dtype)
        return g.op.Identity(cst, outputs=outputs, name=name)

    raise NotImplementedError(
        f"linspace not implemented when start={start!r} and end={end!r}{g.get_debug_msg()}"
    )


def aten_log(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "log"
) -> T:
    """log"""
    res = g.op.Log(x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_log10(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "log10"
) -> T:
    """log10 — Computes log base 10 as ``log(x) * log10(e)``."""
    assert g.has_type(x), f"log10: type of {x!r} must be known{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    log10_e = np.array(math.log10(math.e), dtype=dtype)
    log_x = g.op.Log(x, name=name)
    set_type_shape_unary_op(g, log_x, x)
    res = g.op.Mul(log_x, log10_e, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_log1p(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "log1p"
) -> T:
    """log1p — Computes ``log(1 + x)``."""
    assert g.has_type(x), f"log1p: type of {x!r} must be known{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    one = np.array(1, dtype=dtype)
    xp1 = g.op.Add(x, one, name=name)
    set_type_shape_unary_op(g, xp1, x)
    res = g.op.Log(xp1, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_log2(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "log2"
) -> T:
    """log2 — Computes log base 2 as ``log(x) * log2(e)``."""
    assert g.has_type(x), f"log2: type of {x!r} must be known{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    log2_e = np.array(math.log2(math.e), dtype=dtype)
    log_x = g.op.Log(x, name=name)
    set_type_shape_unary_op(g, log_x, x)
    res = g.op.Mul(log_x, log2_e, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_logaddexp(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "logaddexp",
) -> T:
    """logaddexp — Computes ``log(exp(x) + exp(y))`` in a numerically stable way."""
    m = g.op.Max(x, y, name=name)
    set_type_shape_binary_op(g, m, x, y)
    diff_x = g.op.Sub(x, m, name=name)
    set_type_shape_unary_op(g, diff_x, x)
    diff_y = g.op.Sub(y, m, name=name)
    set_type_shape_unary_op(g, diff_y, y)
    exp_dx = g.op.Exp(diff_x, name=name)
    set_type_shape_unary_op(g, exp_dx, x)
    exp_dy = g.op.Exp(diff_y, name=name)
    set_type_shape_unary_op(g, exp_dy, y)
    sum_exp = g.op.Add(exp_dx, exp_dy, name=name)
    set_type_shape_binary_op(g, sum_exp, exp_dx, exp_dy)
    log_sum = g.op.Log(sum_exp, name=name)
    set_type_shape_unary_op(g, log_sum, sum_exp)
    res = g.op.Add(m, log_sum, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_logaddexp2(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "logaddexp2",
) -> T:
    """logaddexp2 — Computes ``log2(2**x + 2**y)`` in a numerically stable way."""
    assert g.has_type(x), f"logaddexp2: type of {x!r} must be known{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    log2_e = np.array(math.log2(math.e), dtype=dtype)
    m = g.op.Max(x, y, name=name)
    set_type_shape_binary_op(g, m, x, y)
    diff_x = g.op.Sub(x, m, name=name)
    set_type_shape_unary_op(g, diff_x, x)
    diff_y = g.op.Sub(y, m, name=name)
    set_type_shape_unary_op(g, diff_y, y)
    # 2^(x-m) = exp((x-m) * ln(2)) = exp((x-m) / log2(e))
    ln2 = np.array(math.log(2), dtype=dtype)
    pow_x = g.op.Exp(g.op.Mul(diff_x, ln2, name=name), name=name)
    set_type_shape_unary_op(g, pow_x, x)
    pow_y = g.op.Exp(g.op.Mul(diff_y, ln2, name=name), name=name)
    set_type_shape_unary_op(g, pow_y, y)
    sum_pow = g.op.Add(pow_x, pow_y, name=name)
    set_type_shape_binary_op(g, sum_pow, pow_x, pow_y)
    log_sum = g.op.Log(sum_pow, name=name)
    set_type_shape_unary_op(g, log_sum, sum_pow)
    log2_sum = g.op.Mul(log_sum, log2_e, name=name)
    set_type_shape_unary_op(g, log2_sum, log_sum)
    res = g.op.Add(m, log2_sum, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_logit(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    eps: Optional[float] = None,
    name: str = "logit",
) -> T:
    """Computes the logit of each element: log(x / (1 - x)), with optional eps clamping."""
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    x_in = x
    if eps is not None:
        x = g.op.Clip(
            x, np.array([eps], dtype=dtype), np.array([1.0 - eps], dtype=dtype), name=name
        )
        set_type_shape_unary_op(g, x, x_in)
    one = np.array([1], dtype=dtype)
    one_minus_x = g.op.Sub(one, x, name=name)
    set_type_shape_unary_op(g, one_minus_x, x_in)
    log_x = g.op.Log(x, name=name)
    set_type_shape_unary_op(g, log_x, x_in)
    log_one_minus_x = g.op.Log(one_minus_x, name=name)
    set_type_shape_unary_op(g, log_one_minus_x, x_in)
    res = g.op.Sub(log_x, log_one_minus_x, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x_in)
    return res


def aten_logsumexp(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    keepdim: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name="sum",
) -> T:
    "reducesumlogexp"
    assert g.has_type(x), f"sum: type of {x!r} must be known{g.get_debug_msg()}"
    if dtype is None and g.get_type(x) == TensorProto.BOOL:
        dtype = g.torch.int64
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        xc = g.op.Cast(x, to=itype)
    else:
        xc = x

    if dim is None:
        result = g.op.ReduceLogSumExpAnyOpset(xc, keepdims=keepdim, outputs=outputs, name=name)
    else:
        adim = np.array([dim] if isinstance(dim, int) else dim, dtype=np.int64)
        result = g.op.ReduceLogSumExpAnyOpset(
            xc, adim, keepdims=keepdim, outputs=outputs, name=name
        )
    if not sts:
        set_type_shape_reduce_op(g, outputs[0], x, keepdim=keepdim)
    return result


def aten_log_sigmoid(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "log_sigmoid",
) -> T:
    """log_sigmoid

    Computes ``log(sigmoid(x)) = log(1 / (1 + exp(-x)))``, which equals
    ``-softplus(-x)``.
    """
    sig = g.op.Sigmoid(x, name=name)
    res = g.op.Log(sig, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_log_sigmoid_forward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "log_sigmoid_forward",
) -> Tuple[T, T]:
    """log_sigmoid_forward — returns (log_sigmoid(x), buffer).

    The second return value (*buffer*) is an implementation detail used by the
    backward pass (it stores ``min(x, 0)``).  During forward-only export we
    return a scalar zero placeholder for it.
    """
    sig = g.op.Sigmoid(x, name=name)
    out = g.op.Log(sig, name=name, outputs=[outputs[0]])
    if not sts:
        set_type_shape_unary_op(g, out, x)
    if len(outputs) > 1:
        dtype = tensor_dtype_to_np_dtype(g.get_type(x))
        buf = g.op.Identity(np.array([0], dtype=dtype), outputs=[outputs[1]], name=name)
        if not sts:
            g.set_type(buf, g.get_type(x))
            g.set_shape(buf, (0,))
        return out, buf
    return out


def aten__log_softmax(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    unnamed: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "_log_softmax",
) -> T:
    "logsoftmax"
    assert not unnamed, "Not implemented when the third parameter is False"
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        xc = g.op.Cast(x, to=itype, name=name)
    else:
        itype = None
        xc = x
    res = g.op.LogSoftmax(xc, axis=dim, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, xc, itype=itype)
    return res


def aten_log_softmax_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    unnamed: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "log_softmax_int",
) -> T:
    "logsoftmax"
    return aten__log_softmax(g, sts, outputs, x, dim=dim, unnamed=unnamed, dtype=dtype, name=name)


def aten__log_softmax_backward_data(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    output: T,
    dim: int,
    input_dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "_log_softmax_backward_data",
):
    "logsoftmax backward"
    itype = None
    grad_outputc = grad_output

    vexp = g.op.Exp(output, name=name)
    red = g.op.ReduceSum(grad_outputc, np.array([dim], dtype=np.int64), keepdims=True, name=name)
    vmul = g.op.Mul(vexp, red, name=name)

    if input_dtype is not None:
        itype = torch_dtype_to_onnx_dtype(input_dtype)
        sub = g.op.Sub(grad_outputc, vmul, name=name)
        res = g.op.Cast(sub, to=itype, name=name, outputs=outputs)
    else:
        res = g.op.Sub(grad_outputc, vmul, outputs=outputs, name=name)

    set_type_shape_unary_op(g, vexp, output)
    set_type_shape_unary_op(g, vmul, vexp)
    set_type_shape_reduce_op(g, red, grad_outputc, keepdim=1, axes=(dim,))
    if not sts:
        set_type_shape_unary_op(g, res, grad_outputc, itype=itype)
    return res


def aten_lt(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="lt"
) -> T:
    "less"
    x, y = prepare_inputs_homogeneous_operator(g, x, y, name=name, op_type="Less")
    res = g.op.Less(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, cmp_op=True)
    return res


def aten_lt_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "lt_Scalar",
) -> T:
    "less"
    return aten_lt(g, sts, outputs, x, y, name=name)


def aten_lt_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "lt_Tensor",
) -> T:
    "less"
    return aten_lt(g, sts, outputs, x, y, name=name)


def aten_matmul(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "matmul",
) -> T:
    "matmul"
    res = g.op.MatMul(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_matmul(g, res, x, y)
    return res


def aten_masked_fill_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    mask: T,
    value: T,
    name="masked_fill_Scalar",
) -> T:
    "masked"
    dt = g.get_type(mask)
    if dt != TensorProto.BOOL:
        cmask = g.op.Cast(mask, to=TensorProto.BOOL, name=name)
    else:
        cmask = mask
    dtx = g.get_type(x)
    if isinstance(value, T):
        # A tensor then
        if g.get_type(value) != g.get_type(x):
            # We need to cast the constant into the same type as X
            # assuming x has the expected type.
            avalue = g.op.Cast(value, to=g.get_type(x), name=name)
        else:
            avalue = value
    else:
        avalue = np.array([value], dtype=tensor_dtype_to_np_dtype(dtx))
    res = g.op.Where(cmask, avalue, x, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, dtx)
        if g.has_shape(mask):
            g.set_shape(res, g.get_shape(mask))
        else:
            g.set_rank(res, g.get_rank(mask))
    return res


def aten_masked_fill__Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    mask: T,
    value: T,
    name="masked_fill__Scalar",
) -> T:
    "masked, inplace modifications but we assumes they are removed."
    return aten_masked_fill_Scalar(g, sts, outputs, x, mask, value, name=name)


def aten_masked_fill_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    mask: T,
    value,
    name="masked_fill_Tensor",
) -> T:
    "masked"
    return aten_masked_fill_Scalar(g, sts, outputs, x, mask, value, name=name)


def aten_max(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "max"
) -> T:
    """max"""

    res = g.op.ReduceMax(x, keepdims=0, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_shape(res, tuple())
    return res


def aten_maximum(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: float,
    name: str = "maximum",
) -> T:
    """maximum"""
    if g.has_type(x) and g.has_type(y) and g.get_type(x) != g.get_type(y) and g.get_rank(y) == 0:
        # unexpected case: Max(x, y=a float)
        y = g.op.Cast(y, to=g.get_type(x), name=name)
    assert (
        not g.has_type(x) or not g.has_type(y) or g.get_type(x) == g.get_type(y)
    ), f"Type mismatch for {x!r} and {y!r}{g.get_debug_msg()}"
    res = g.op.Max(x, y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_max_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    keepdim: bool = False,
    name: str = "max_dim",
) -> T:
    """maximum along a dimension, returning ``(values, indices)``.

    When both outputs are requested this lowers to a single ``TopK`` (k=1)
    rather than a ``ReduceMax`` + ``ArgMax`` pair.
    """
    if len(outputs) == 2:
        return _aten_topk_dim(
            g, sts, outputs, x, k=1, dim=dim, keepdim=keepdim, largest=True, name=name
        )

    axes = np.array([dim], dtype=np.int64)
    res = g.op.ReduceMax(x, axes, name=name, outputs=outputs[:1], keepdims=1 if keepdim else 0)
    if not sts:
        set_type_shape_reduce_op(g, res, x, keepdim=1 if keepdim else 0, axes=(dim,))
    return res


def _aten_topk_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    k: int,
    dim: int,
    keepdim: bool,
    largest: bool,
    name: str,
) -> Tuple[T, T]:
    """Helper emitting a single ``TopK`` op for ``max(dim)``/``min(dim)``/``topk``.

    When ``keepdim`` is False, the ``k``-sized axis is squeezed away to match
    the expected output rank of ``aten.max.dim``/``aten.min.dim``.
    """
    assert (
        len(outputs) == 2
    ), f"_aten_topk_dim expects 2 outputs, got {outputs}{g.get_debug_msg()}"
    k_const = np.array([k], dtype=np.int64)
    if keepdim or k != 1:
        values, indices = g.op.TopK(
            x,
            k_const,
            axis=dim,
            largest=1 if largest else 0,
            sorted=1,
            name=name,
            outputs=outputs,
        )
    else:
        tmp_v = g.unique_name(f"{outputs[0]}_tk")
        tmp_i = g.unique_name(f"{outputs[1]}_tk")
        g.op.TopK(
            x,
            k_const,
            axis=dim,
            largest=1 if largest else 0,
            sorted=1,
            name=name,
            outputs=[tmp_v, tmp_i],
        )
        axes_sq = np.array([dim], dtype=np.int64)
        values = g.op.Squeeze(tmp_v, axes_sq, name=name, outputs=outputs[:1])
        indices = g.op.Squeeze(tmp_i, axes_sq, name=name, outputs=outputs[1:])
    if not sts:
        set_type_shape_reduce_op(
            g, values, x, keepdim=1 if (keepdim or k != 1) else 0, axes=(dim,)
        )
        # Indices share the same shape as values but TopK already fixes their
        # ONNX type to INT64; avoid overriding that with x's float type.
        if g.has_shape(values):
            g.set_shape(indices, g.get_shape(values), allow_zero=True)
        elif g.has_rank(values):
            g.set_rank(indices, g.get_rank(values))
        if not g.has_type(indices):
            g.set_type(indices, TensorProto.INT64)
    return values, indices


def aten_min_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    keepdim: bool = False,
    name: str = "min_dim",
) -> T:
    """minimum along a dimension, returning ``(values, indices)``.

    Same lowering strategy as :func:`aten_max_dim`: a single ``TopK`` op
    (with ``largest=0``) when both outputs are needed.
    """
    if len(outputs) == 2:
        return _aten_topk_dim(
            g, sts, outputs, x, k=1, dim=dim, keepdim=keepdim, largest=False, name=name
        )

    axes = np.array([dim], dtype=np.int64)
    res = g.op.ReduceMin(x, axes, name=name, outputs=outputs[:1], keepdims=1 if keepdim else 0)
    if not sts:
        set_type_shape_reduce_op(g, res, x, keepdim=1 if keepdim else 0, axes=(dim,))
    return res


def aten_max_other(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "max_other",
) -> T:
    """maximum"""

    if g.has_type(x) and g.has_type(y) and g.get_type(x) == g.get_type(y):
        res = g.op.Max(x, y, name=name, outputs=outputs)
        if not sts:
            set_type_shape_binary_op(g, res, x, y)
        return res

    if g.has_type(x) and g.has_type(y):
        # Type conflicts: we use the output type
        assert g.get_type_known(outputs[0]), (
            f"Type mismatch for {x!r} ({g.get_type(x)}) and {y!r} ({g.get_type(y)}), "
            f"output {outputs[0]!r} has no type{g.get_debug_msg()}"
        )
        itype = g.get_type_known(outputs[0])
        if itype == g.get_type(x):
            res = g.op.Max(x, g.op.Cast(y, to=itype, name=name), name=name, outputs=outputs)
        elif itype == g.get_type(y):
            res = g.op.Max(g.op.Cast(x, to=itype, name=name), y, name=name, outputs=outputs)
        else:
            res = g.op.Max(
                g.op.Cast(x, to=itype, name=name),
                g.op.Cast(y, to=itype, name=name),
                name=name,
                outputs=outputs,
            )
        if not sts:
            set_type_shape_binary_op(g, res, x, y, itype=itype)
        return res

    raise AssertionError(
        f"Unable to guess the output type for {x!r} (type={g.get_type(x)}) "
        f"and {y!r} (type={g.get_type(y)})"
    )


def _aten_max_pool_onnx(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_shape: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    dilations: Sequence[int],
    ceil_mode: bool,
    unbatched_rank: int,
    name: str,
) -> T:
    "maxpool"
    # self_rank_is_unbatched_rank = Rank(self) == unbatched_rank
    # if self_rank_is_unbatched_rank:  # C,H,W -> N,C,H,W and N=1
    #     self = op.UnsqueezeAnyOpset(self, op.Constant(value_ints=[0]))

    g.op.MaxPool(
        x,
        ceil_mode=ceil_mode,
        dilations=dilations,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
        name=name,
        outputs=outputs,
    )

    # if self_rank_is_unbatched_rank:
    #    pool_result = op.SqueezeAnyOpset(pool_result, op.Constant(value_ints=[0]))

    return outputs[0]


def aten_max_pool1d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    ceil_mode: bool = False,
    name: str = "max_pool1d",
) -> T:
    """max_pool1d"""

    expand_size = 1

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_onnx(
        g, sts, outputs, x, kernel_shape, strides, pads, dilations, ceil_mode, 2, name=name
    )


def aten_max_pool2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    ceil_mode: bool = False,
    name: str = "max_pool2d",
) -> T:
    "max_pool2d"
    expand_size = 2

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_onnx(
        g, sts, outputs, x, kernel_shape, strides, pads, dilations, ceil_mode, 3, name=name
    )


def aten_max_pool3d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0, 0),
    dilation: Sequence[int] = (1, 1, 1),
    ceil_mode: bool = False,
    name: str = "max_pool3d",
) -> T:
    """max_pool3d"""

    expand_size = 3

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_onnx(
        g, sts, outputs, x, kernel_shape, strides, pads, dilations, ceil_mode, 4, name=name
    )


def _aten_max_pool_with_indices_onnx(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    ceil_mode: bool,
    unbatched_rank: int,
    n_dims_one: Sequence[int],
    n_dims_zero: Sequence[int],
    n_dims_axes: Sequence[int],
    name: str,
) -> Tuple[T, T]:
    "maxpool"
    if isinstance(ceil_mode, str):
        raise TypeError(f"Unexpected ceil_mode={ceil_mode}")
    is_unbatched_rank = g.rank(x) == unbatched_rank
    if is_unbatched_rank:
        x = g.op.UnsqueezeAnyOpset(x, axes=0)

    pool_result, indices = g.op.MaxPool(
        x,
        ceil_mode=ceil_mode,
        dilations=dilation,
        kernel_shape=kernel_size,
        pads=padding,
        strides=stride,
        name=name,
    )
    _, flatten_indices = g.op.MaxPool(
        x, dilations=dilation, kernel_shape=n_dims_one, strides=n_dims_one
    )

    ends = g.make_initializer(
        "", np.array(n_dims_one, dtype=np.int64), source="_aten_max_pool_with_indices_onnx.ends"
    )
    starts = g.make_initializer(
        "",
        np.array(n_dims_zero, dtype=np.int64),
        source="_aten_max_pool_with_indices_onnx.starts",
    )
    axes = g.make_initializer(
        "", np.array(n_dims_axes, dtype=np.int64), source="_aten_max_pool_with_indices_onnx.axes"
    )

    delta = g.op.Slice(flatten_indices, starts, ends, axes, name=name)
    indices = g.op.Sub(indices, delta, name=name)

    if is_unbatched_rank:
        pool_result = g.op.SqueezeAnyOpset(pool_result, g.ZERO, name=name)
        indices = g.op.SqueezeAnyOpset(indices, g.ZERO, name=name)

    g.set_type(delta, g.get_type(flatten_indices))

    if outputs:
        if not isinstance(outputs, (tuple, list)):
            raise TypeError(
                f"Multiple outputs are expected but type(outputs) is {type(outputs)}."
            )
        if len(outputs) != 2:
            raise ValueError(f"Multiple outputs are expected but outputs is {outputs}.")
        return (
            g.op.Identity(pool_result, outputs=outputs[0], name=name),
            g.op.Identity(indices, outputs=outputs[1], name=name),
        )
    return pool_result, indices


def aten_max_pool2d_with_indices(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0),
    dilation: Sequence[int] = (1, 1),
    ceil_mode: bool = False,
) -> Tuple[T, T]:
    "maxpool"
    assert isinstance(padding, (tuple, list))
    assert isinstance(ceil_mode, (bool, int))
    expand_size = 2

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_with_indices_onnx(
        g,
        sts,
        outputs,
        x,
        kernel_shape,
        strides,
        pads,
        dilations,
        ceil_mode,
        3,
        ([1] * expand_size),
        ([0] * expand_size),
        ([2 + i for i in range(expand_size)]),
        name="max_pool2d_with_indices",
    )


def aten_max_pool3d_with_indices(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    kernel_size: Sequence[int],
    stride: Sequence[int] = (),
    padding: Sequence[int] = (0, 0, 0),
    dilation: Sequence[int] = (1, 1, 1),
    ceil_mode: bool = False,
) -> Tuple[T, T]:
    "maxpool"
    assert isinstance(padding, (tuple, list))
    assert isinstance(ceil_mode, (bool, int))
    expand_size = 3

    kernel_shape, strides, pads, dilations = _adjust_attributes_of_max_pool(
        expand_size, kernel_size, stride, padding, dilation
    )

    return _aten_max_pool_with_indices_onnx(
        g,
        sts,
        outputs,
        x,
        kernel_shape,
        strides,
        pads,
        dilations,
        ceil_mode,
        4,
        ([1] * expand_size),
        ([0] * expand_size),
        ([2 + i for i in range(expand_size)]),
        name="max_pool3d_with_indices",
    )


def aten_mean_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    keepdim: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
) -> T:
    "reducemean"
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        xc = g.op.Cast(x, to=itype)
    else:
        xc = x
    if dim is None:
        result = g.op.ReduceMeanAnyOpset(xc, keepdims=keepdim, outputs=outputs, name="mean_dim")
    else:
        adim = np.array([dim] if isinstance(dim, int) else dim, dtype=np.int64)
        result = g.op.ReduceMeanAnyOpset(
            xc, adim, keepdims=keepdim, outputs=outputs, name="mean_dim"
        )
    if not sts:
        set_type_shape_reduce_op(g, outputs[0], x, keepdim=keepdim)
    return result


def aten_mean(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "mean",
) -> T:
    """mean"""
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        x = g.op.Cast(x, to=itype, name=name)
    res = g.op.ReduceMean(x, keepdims=0, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, g.get_type(x) if dtype is None else itype)
        g.set_shape(res, tuple())
    return res


def aten_meshgrid(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    tensors,
    indexing: Optional[str] = None,
    name: str = "meshgrid",
):
    "meshgrid"
    assert indexing in (
        None,
        "",
        "ij",
    ), f"meshgrid not implemented for indexing={indexing!r}{g.get_debug_msg()}"
    rk = len(tensors)

    # reshape
    reshaped = []
    shapes = []
    for i, t in enumerate(tensors):
        new_shape = np.ones(rk, dtype=np.int64)
        new_shape[i] = -1
        reshaped.append(g.op.Reshape(t, new_shape, name=name))
        shapes.append(g.op.Shape(t, name=name))
    shape = g.op.Concat(*shapes, axis=0, name=name)

    # expanded
    if len(outputs) == 1 and rk > 1:
        outputs = [f"{outputs[0]}#{i}" for i in range(rk)]

    expanded = [
        g.op.Expand(r, shape, name=name, outputs=[out]) for out, r in zip(outputs, reshaped)
    ]
    if not sts:
        shape = []
        for o, t in zip(outputs, tensors):
            g.set_type(o, g.get_type(t))
            g.get_rank(o, rk)
            shape.append(g.get_shape(t) if g.has_shape(t) else None)
        if None not in shape:
            shape = tuple(shape)
            for o in outputs:
                g.get_shape(o, shape)
    if len(expanded) == 1:
        return expanded[0]
    return tuple(expanded)


def aten_meshgrid_indexing(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    tensors,
    indexing: Optional[str] = None,
    name: str = "meshgrid_indexing",
):
    "meshgrid"
    return aten_meshgrid(g, sts, outputs, tensors, indexing=indexing, name=name)


def aten_min(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "min"
) -> T:
    """min"""

    res = g.op.ReduceMin(x, keepdims=0, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_shape(res, tuple())
    return res


def aten_minimum(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "minimum",
) -> T:
    """minimum"""
    if g.has_type(x) and g.has_type(y) and g.get_type(x) != g.get_type(y) and g.get_rank(y) == 0:
        # unexpected case: Min(x, y=a float)
        y = g.op.Cast(y, to=g.get_type(x), name=name)
    res = g.op.Min(x, y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_min_other(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "min_other",
) -> T:
    """minimum"""

    res = g.op.Min(x, y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_mH(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "mH"
) -> T:
    "Computes the conjugate transpose of the last two dimensions."
    assert g.has_rank(x), f"{x!r} must have a rank{g.get_debug_msg()}"
    assert g.has_type(x), f"missing type for {x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    assert itype not in {TensorProto.COMPLEX64, TensorProto.COMPLEX128}, (
        f"aten_mH: complex tensors are not supported (type={itype}), "
        f"only real tensors are supported for {x!r}{g.get_debug_msg()}"
    )
    rank = g.get_rank(x)
    assert rank >= 2, f"aten_mH: rank must be >= 2, got {rank} for {x!r}{g.get_debug_msg()}"
    perm = list(range(rank))
    perm[-2], perm[-1] = perm[-1], perm[-2]
    res = g.op.Transpose(x, perm=perm, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, itype)
        if g.has_shape(x):
            shape = list(g.get_shape(x))
            shape[-2], shape[-1] = shape[-1], shape[-2]
            g.set_shape(res, tuple(shape))
        else:
            g.set_rank(res, rank)
    return res


def aten_mT(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "mT"
) -> T:
    "Transposes the last two dimensions."
    assert g.has_rank(x), f"{x!r} must have a rank{g.get_debug_msg()}"
    rank = g.get_rank(x)
    assert rank >= 2, f"aten_mT: rank must be >= 2, got {rank} for {x!r}{g.get_debug_msg()}"
    perm = list(range(rank))
    perm[-2], perm[-1] = perm[-1], perm[-2]
    res = g.op.Transpose(x, perm=perm, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = list(g.get_shape(x))
            shape[-2], shape[-1] = shape[-1], shape[-2]
            g.set_shape(res, tuple(shape))
        else:
            g.set_rank(res, rank)
    return res


def aten_mm(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T) -> T:
    "matmul"
    res = g.op.MatMul(x, y, outputs=outputs, name="mm")
    if not sts:
        set_type_shape_matmul(g, res, x, y)
    return res


def aten_mod(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="mod"
) -> T:
    "mod"
    res, x, y = prepare_inputs_homogeneous_operator(
        g, x, y, f=g.op.Mod, name=name, outputs=outputs, sts=sts
    )
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_fmax(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "fmax",
) -> T:
    """Implements fmax.default."""
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    if itype in {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
    }:
        # For floating-point types fmax ignores NaN: if one input is NaN return the other.
        if g.main_opset >= 20 or itype in {TensorProto.FLOAT, TensorProto.DOUBLE}:
            nan_x = g.op.IsNaN(x, name=name)
            nan_y = g.op.IsNaN(y, name=name)
        else:
            fx = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
            fy = g.op.Cast(y, to=TensorProto.FLOAT, name=name)
            nan_x = g.op.IsNaN(fx, name=name)
            nan_y = g.op.IsNaN(fy, name=name)
        max_xy = g.op.Max(x, y, name=name)
        inner = g.op.Where(nan_y, x, max_xy, name=name)
        res = g.op.Where(nan_x, y, inner, name=name, outputs=outputs)
    else:
        # For integer types NaN does not exist; use element-wise Max.
        res = g.op.Max(x, y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_fmin(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "fmin",
) -> T:
    """Implements fmin.default."""
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    if itype in {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
    }:
        # For floating-point types fmin ignores NaN: if one input is NaN return the other.
        if g.main_opset >= 20 or itype in {TensorProto.FLOAT, TensorProto.DOUBLE}:
            nan_x = g.op.IsNaN(x, name=name)
            nan_y = g.op.IsNaN(y, name=name)
        else:
            fx = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
            fy = g.op.Cast(y, to=TensorProto.FLOAT, name=name)
            nan_x = g.op.IsNaN(fx, name=name)
            nan_y = g.op.IsNaN(fy, name=name)
        min_xy = g.op.Min(x, y, name=name)
        inner = g.op.Where(nan_y, x, min_xy, name=name)
        res = g.op.Where(nan_x, y, inner, name=name, outputs=outputs)
    else:
        # For integer types NaN does not exist; use element-wise Min.
        res = g.op.Min(x, y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_fmod(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "fmod",
) -> T:
    """Implements fmod for both scalar and tensor second arguments."""
    if isinstance(y, str):
        return aten_fmod_Tensor(g, sts, outputs, x, y, name=name)
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    res = g.op.Mod(x, np.array([y], dtype=dtype), fmod=1, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_fmod_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    scalar: float,
    name="fmod_Scalar",
) -> T:
    """fmod.Scalar"""
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    res = g.op.Mod(x, np.array([scalar], dtype=dtype), fmod=1)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_fmod_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "fmod_Tensor",
) -> T:
    """Implements fmod.Tensor."""
    res = g.op.Mod(x, y, fmod=1, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_movedim_intlist(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    source: Tuple[int, ...],
    destination: Tuple[int, ...],
    name="movedim",
) -> T:
    "movedim_intlist"
    assert g.has_rank(x), f"Missing rank for x={x!r}{g.get_debug_msg()}"
    perm = list(range(g.get_rank(x)))
    for s, d in zip(reversed(source), reversed(destination)):
        if d == s:
            continue
        if d > s:
            perm.insert(d + 1, perm[s])
            del perm[s]
        else:
            v = perm[s]
            perm.insert(d, v)
            del perm[s + 1]
    res = g.op.Transpose(x, perm=perm, outputs=outputs, name=name)
    if not sts:
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        g.set_rank(res, g.get_rank(x))
    return res


def aten_movedim_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    source: int,
    destination: int,
    name="movedim_int",
) -> T:
    "movedim_int"
    return aten_movedim_intlist(g, sts, outputs, x, (source,), (destination,), name=name)


def aten_mse_loss(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    reduction: Union[int, str] = 1,
    weight: Optional[T] = None,
    size_average: Optional[bool] = None,
    reduce: Optional[bool] = None,
    name: str = "mse_loss",
) -> T:
    "mse_loss"

    # Handle deprecated size_average / reduce kwargs.
    if size_average is not None or reduce is not None:
        _size_average = True if size_average is None else size_average
        _reduce = True if reduce is None else reduce
        if not _reduce:
            reduction = Reduction.NONE.value
        elif _size_average:
            reduction = Reduction.MEAN.value
        else:
            reduction = Reduction.SUM.value
    diff = g.op.Sub(x, target, name=name)
    diff_mul = g.op.Mul(diff, diff, name=name)
    if reduction in (1, "mean"):
        res = g.op.ReduceMeanAnyOpset(diff_mul, name=name, outputs=outputs, keepdims=0)
    elif reduction in (2, "sum"):
        res = g.op.ReduceSumAnyOpset(diff_mul, name=name, outputs=outputs, keepdims=0)
    elif reduction in (0, "none"):
        res = g.op.Identity(diff_mul, name=name, outputs=outputs)
    else:
        raise NotImplementedError(
            f"mse_loss with reduction={reduction!r} is not implemented{g.get_debug_msg()}"
        )
    if not sts:
        if reduction in (0, "none"):
            set_type_shape_unary_op(g, res, x)
        else:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, tuple())
    return res


def aten_mish(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "mish",
) -> T:
    """mish

    Computes ``x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))``.
    Uses the ONNX ``Mish`` operator (opset ≥ 18).
    """
    assert not inplace, f"inplace computation is not allowed with onnx{g.get_debug_msg()}"
    res = g.op.Mish(x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_mul(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="mul"
) -> T:
    "mul"
    if (
        isinstance(x, str)
        and isinstance(y, str)
        and g.get_type(x) == TensorProto.BOOL
        and g.get_type(y) == TensorProto.BOOL
    ):
        res = g.op.And(x, y, name=f"{name}_and", outputs=outputs)
    else:
        res, x, y = prepare_inputs_homogeneous_operator(
            g, x, y, f=g.op.Mul, name=name, outputs=outputs, sts=sts, op_type="Mul"
        )
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_imul(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="imul"
) -> T:
    "imul"
    return aten_mul(g, sts, outputs, x, g.op.CastLike(y, x, name=name), name=name)


def aten_mul_Scalar(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T
) -> T:
    "mul"
    return aten_mul(g, sts, outputs, x, y, name="mul_Scalar")


def aten_mul_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "mul_Tensor",
) -> T:
    "mul"
    return aten_mul(g, sts, outputs, x, y, name=name)


def aten_mul__Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "mul__Tensor",
) -> T:
    "mul"
    # The inline modification seems to be using the right output.
    return aten_mul_Tensor(g, sts, outputs, x, y, name=name)


def aten_multiply_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name="multiply_Tensor",
) -> T:
    "mul"
    return aten_mul(g, sts, outputs, x, y, name=name)


def aten_multinomial(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    num_samples: int,
    replacement: bool = False,
    generator: Optional[Any] = None,
    name: str = "multinomial",
) -> T:
    "multinomial"
    assert not replacement, f"multinomial not implemented with replacement{g.get_debug_msg()}"
    assert (
        not generator
    ), f"multinomial not implemented with generator={generator}{g.get_debug_msg()}"
    assert g.has_rank(x), f"Missing rank for {x!r}{g.get_debug_msg()}"
    rk = g.get_rank(x)
    if rk == 1:
        res = g.op.SqueezeAnyOpset(
            g.op.Multinomial(
                g.op.UnsqueezeAnyOpset(x, g.ZERO, name=name),
                sample_size=num_samples,
                name=name,
                dtype=TensorProto.INT64,
            ),
            g.ZERO,
            name=name,
            outputs=outputs,
        )
    else:
        res = g.op.Multinomial(
            x, sample_size=num_samples, name=name, outputs=outputs, dtype=TensorProto.INT64
        )
    if not sts:
        g.set_type(res, TensorProto.INT64)
    return res


def aten_nan_to_num(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    value: float = 0.0,
    posinf=None,
    neginf=None,
    name: str = "nan_to_num",
):
    "nan_to_num"
    res = g.op.Where(
        g.op.IsNaN(x, name=name),
        np.array([float(value)], dtype=tensor_dtype_to_np_dtype(g.get_type(x))),
        x,
        name=name,
        outputs=outputs,
    )
    assert (
        not posinf and not neginf
    ), f"nan_to_num not implemented with posinf={posinf} or neginf={neginf}{g.get_debug_msg()}"
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_nansum(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    keepdim: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "nansum",
) -> T:
    """Reduces sum while treating NaN values as zero."""
    zero = np.array([0], dtype=tensor_dtype_to_np_dtype(g.get_type(x)))
    x_no_nan = g.op.Where(g.op.IsNaN(x, name=name), zero, x, name=name)
    return aten_sum(g, sts, outputs, x_no_nan, dim=dim, keepdim=keepdim, dtype=dtype, name=name)


def aten_nansum_dim_IntList(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]],
    keepdim: bool,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "nansum_dim_IntList",
) -> T:
    """Reduces sum with explicit dim list while treating NaN values as zero."""
    zero = np.array([0], dtype=tensor_dtype_to_np_dtype(g.get_type(x)))
    x_no_nan = g.op.Where(g.op.IsNaN(x, name=name), zero, x, name=name)
    return aten_sum_dim_IntList(g, sts, outputs, x_no_nan, dim=dim, keepdim=keepdim, dtype=dtype)


def aten_nanmean(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    keepdim: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "nanmean",
) -> T:
    """Reduces mean while treating NaN values as absent (excluded from count)."""
    xtype = g.get_type(x)
    np_dtype = tensor_dtype_to_np_dtype(xtype)
    zero = np.array([0], dtype=np_dtype)
    nan_mask = g.op.IsNaN(x, name=name)
    x_no_nan = g.op.Where(nan_mask, zero, x, name=name)
    not_nan_float = g.op.Cast(g.op.Not(nan_mask, name=name), to=xtype, name=name)
    if dim is None:
        total = g.op.ReduceSumAnyOpset(x_no_nan, keepdims=1 if keepdim else 0, name=name)
        count = g.op.ReduceSumAnyOpset(not_nan_float, keepdims=1 if keepdim else 0, name=name)
    else:
        adim = np.array([dim] if isinstance(dim, int) else dim, dtype=np.int64)
        total = g.op.ReduceSumAnyOpset(x_no_nan, adim, keepdims=1 if keepdim else 0, name=name)
        count = g.op.ReduceSumAnyOpset(
            not_nan_float, adim, keepdims=1 if keepdim else 0, name=name
        )
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        total = g.op.Cast(total, to=itype, name=name)
        count = g.op.Cast(count, to=itype, name=name)
    result = g.op.Div(total, count, name=name, outputs=outputs)
    if not sts:
        set_type_shape_reduce_op(g, outputs[0], x, keepdim=keepdim)
    return result


def aten_narrow(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    start: int,
    length: int,
    name: str = "narrow",
):
    "narrow"
    assert (
        isinstance(length, int) and length >= 0
    ), f"Unexpected value for length={length}{g.get_debug_msg()}"
    res = g.op.Slice(
        x,
        np.array([start], dtype=np.int64),
        np.array([start + length], dtype=np.int64),
        np.array([dim], dtype=np.int64),
        name=name,
        outputs=outputs,
    )
    if not sts:
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        if g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
        if g.has_device(x):
            g.set_device(res, g.get_device(x))
    return res


def aten_native_dropout(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    p: float,
    train: bool = False,
    name: str = "native_dropout",
):
    "dropout"
    if not train:
        assert len(outputs) == 1, f"train is False and outputs is {outputs}{g.get_debug_msg()}"
        return g.op.Identity(x, outputs=outputs, name=name)
    assert len(outputs) == 2, f"train is True and outputs is {outputs}{g.get_debug_msg()}"
    tp = g.make_initializer(
        "",
        np.array(p, dtype=tensor_dtype_to_np_dtype(g.get_type(x))),
        source="aten_native_dropout.tp",
    )
    tt = g.make_initializer("", np.array(train, dtype=np.bool_), source="aten_native_dropout.tt")
    g.make_node("Dropout", [x, tp, tt], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
        g.set_type(outputs[1], TensorProto.BOOL)
        if g.has_shape(x):
            g.set_shape(outputs[1], g.get_shape(x))
        else:
            g.set_rank(outputs[1], g.get_rank(x))
    return tuple(outputs)


def aten_native_group_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: Optional[T],
    bias: Optional[T],
    N: Optional[int] = None,
    C: Optional[int] = None,
    HxW: Optional[int] = None,
    group: int = 1,
    eps: float = 1e-5,
    name: str = "native_group_norm",
) -> Tuple[T, T, T]:
    "aten_native_group_norm"
    # assert N,C,HxW value with the input tensor shape
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    assert g.has_rank(x), f"Missing rank for {x!r}{g.get_debug_msg()}"

    input_type = g.get_type(x)
    affine = weight if weight is not None else bias
    # In mixed precision, PyTorch keeps the statistics in FP32 and only casts back Y.
    stats_type = (
        TensorProto.FLOAT
        if input_type in {TensorProto.FLOAT16, TensorProto.BFLOAT16}
        and affine is not None
        and g.get_type(affine) == TensorProto.FLOAT
        else input_type
    )
    dtype = tensor_dtype_to_np_dtype(stats_type)
    if N == 0:
        # A zero batch makes the inferred dimension in [0, group, -1] ambiguous.
        empty_stats = g.make_initializer(
            "", np.empty((0, group), dtype=dtype), source=f"{name}.empty_stats"
        )
        values = [x, empty_stats, empty_stats]
        for i, output in enumerate(outputs[:3]):
            values[i] = g.op.Identity(values[i], name=name, outputs=[output])
        return values[0], values[1], values[2]

    # Because onnx.GroupNorm() need size=group for weight and bias
    # But the torch's aten function's input need size=channel, the size mismatched
    # So we have to use onnx.InstanceNorm() to simulate
    # neg_1 = op.Constant(value_ints=[-1])
    # Create weight_instance_norm and bias_instance_norm, copied from Torch ONNX converter
    # 0 in the shape list keeps dimension value unchanged, for InstanceNorm need [0,group,-1]
    x_compute = g.op.Cast(x, to=stats_type, name=name) if stats_type != input_type else x
    shape_input = np.array([0, group, -1], dtype=np.int64)
    input_reshaped = g.op.Reshape(x_compute, shape_input, name=name)

    weight_inst_norm = np.array([1 for g in range(group)], dtype=dtype)
    bias_inst_norm = np.array([0 for g in range(group)], dtype=dtype)
    norm = g.op.InstanceNormalization(
        input_reshaped, weight_inst_norm, bias_inst_norm, epsilon=float(eps), name=name
    )
    # Reshape back to input's shape
    norm = g.op.Reshape(norm, g.op.Shape(x, name=name), name=name)
    # Broadcast each supplied per-channel affine parameter over the spatial axes.
    axes_unsqueeze = np.arange(1, g.get_rank(x) - 1, dtype=np.int64)
    norm_result = norm
    if weight is not None:
        weight_full_shape = g.op.UnsqueezeAnyOpset(weight, axes_unsqueeze)
        norm_result = g.op.Mul(norm_result, weight_full_shape, name=name)
    if bias is not None:
        bias_full_shape = g.op.UnsqueezeAnyOpset(bias, axes_unsqueeze)
        norm_result = g.op.Add(norm_result, bias_full_shape, name=name)
    if stats_type != input_type:
        norm_result = g.op.Cast(norm_result, to=input_type, name=name)
    # Compute mean and rstd, but using Torch algorithm
    # The returned shape for mean and vstd should be [N, group, -1]
    N = g.op.Shape(x, start=0, end=1)
    shape_N_group_neg1 = g.op.Concat(N, np.array([group, -1], dtype=np.int64), axis=0, name=name)
    input_N_group_neg1 = g.op.Reshape(x_compute, shape_N_group_neg1, name=name)
    # The output size is [N, group], so dims = [2]
    # axes = op.Constant(value_ints=[2])
    # Get mean which size is [N, group, 1], for broadcasting
    mean = g.op.ReduceMeanAnyOpset(input_N_group_neg1, np.array([2], dtype=np.int64), name=name)
    input_sub_mean = g.op.Sub(input_N_group_neg1, mean, name=name)
    sqr_input_sub_mean = g.op.Mul(input_sub_mean, input_sub_mean, name=name)
    # In Pytorch, vstd = 1/(sqrt(var + eps))
    var = g.op.ReduceMeanAnyOpset(
        sqr_input_sub_mean, np.array([2], dtype=np.int64), keepdims=0, name=name
    )
    rstd = g.op.Reciprocal(
        g.op.Sqrt(g.op.Add(var, np.array([eps], dtype=dtype), name=name), name=name), name=name
    )
    # Get the correct shape [N, group] for mean again
    mean = g.op.ReduceMeanAnyOpset(
        input_N_group_neg1, np.array([2], dtype=np.int64), keepdims=0, name=name
    )
    if not sts:
        g.set_type(norm_result, input_type)
        g.set_type(mean, stats_type)
        g.set_type(rstd, stats_type)
        if g.has_shape(x):
            g.set_shape(x, g.get_shape(x))
        else:
            g.set_rank(x, g.get_rank(x))

    res = []
    if len(outputs) >= 1:
        res.append(g.op.Identity(norm_result, name=name, outputs=outputs[:1]))
        norm_result = outputs[0]
    if len(outputs) >= 2:
        res.append(g.op.Identity(mean, name=name, outputs=outputs[1:2]))
        mean = outputs[1]
    if len(outputs) >= 3:
        res.append(g.op.Identity(rstd, name=name, outputs=outputs[2:3]))
        rstd = outputs[2]
    return norm_result, mean, rstd


def aten_native_layer_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    normalized_shape: Tuple[int, ...],  # int64
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    eps: float = 1e-05,
    name: str = "native_layer_norm",
) -> Tuple[T, T, T]:
    "native_layer_norm"
    assert isinstance(normalized_shape, list) and all_int(normalized_shape), (
        f"aten_native_layer_norm not implemented for normalized_shape={normalized_shape}"
        f"{g.get_debug_msg()}"
    )
    start_axis = -len(normalized_shape)

    if weight is None:
        dtype = tensor_dtype_to_np_dtype(g.get_type(x))
        weight = g.op.ConstantOfShape(
            g.op.Shape(x, start=start_axis, name=name),
            value=onh.from_array([1], dtype=dtype),
            name=name,
        )

    g.make_node(
        "LayerNormalization",
        [x, weight, bias or ""],
        outputs,
        axis=start_axis,
        epsilon=eps,
        name=name,
    )
    if not sts:
        g.set_type(outputs[0], g.get_type(x))
        g.get_type(outputs[1], TensorProto.FLOAT)
        g.get_type(outputs[2], TensorProto.FLOAT)
        if g.has_shape(x):
            g.set_shape(outputs[0], g.get_shape(x))
        else:
            g.set_rank(outputs[0], g.get_rank(x))
        g.set_shape(outputs[1], (1,))
        g.set_shape(outputs[2], (1,))

    return tuple(outputs)


def aten__native_batch_norm_legit_no_stats(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    training: bool = False,
    momentum: float = 0.9,
    eps: float = 1e-05,
    name: str = "_native_batch_norm_legit_no_stats",
) -> Tuple[T, T, T]:
    """batch normalization = aten__native_batch_norm"""
    return aten__native_batch_norm(
        g,
        sts,
        outputs,
        x,
        weight=weight,
        bias=bias,
        training=training,
        momentum=momentum,
        eps=eps,
        name=name,
    )


def aten__native_batch_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    running_mean: Optional[T] = None,
    running_var: Optional[T] = None,
    training: bool = False,
    momentum: float = 0.9,
    eps: float = 1e-05,
    name: str = "_native_batch_norm",
    empty_mean_std: bool = False,
) -> Tuple[T, T, T]:
    """batch normalization"""
    assert g.has_rank(x), f"{x!r} must have a known rank{g.get_debug_msg()}"
    assert g.has_type(x), f"{x!r} must have a known type{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))

    if weight is None:
        # default is 1
        cst = np.array([1], dtype=dtype)
        weight = g.op.Expand(cst, g.op.Shape(x, start=1, end=2, name=name), name=name)

    if bias is None:
        # default is 0
        cst = np.array([0], dtype=dtype)
        bias = g.op.Expand(cst, g.op.Shape(x, start=1, end=2, name=name), name=name)

    axes_py = list(range(g.get_rank(x)))
    axes_py.pop(1)
    axes_np = np.array(axes_py, dtype=np.int64)

    if running_mean is None:
        # default is mean
        running_mean = g.op.ReduceMeanAnyOpset(x, axes_np, name=name, keepdims=0)

    if running_var is None:
        # default is var
        mean = g.op.ReduceMeanAnyOpset(x, axes_np, name=name, keepdims=1)
        input_sub_mean = g.op.Sub(x, mean, name=name)
        sqr_input_sub_mean = g.op.Pow(input_sub_mean, np.array([2], dtype=np.int64), name=name)
        running_var = g.op.ReduceMeanAnyOpset(sqr_input_sub_mean, axes_np, name=name, keepdims=0)

    assert len(outputs) == 3, (
        f"Unexpected number of outputs {outputs!r}, "
        f"training_mode={training}{g.get_debug_msg()}"
    )
    outs = (
        [outputs[0], g.unique_name(f"{name}_mean"), g.unique_name(f"{name}_var")]
        if training
        else outputs[:1]
    )
    batch_out = g.op.BatchNormalization(
        x,
        weight,
        bias,
        running_mean,
        running_var,
        epsilon=eps,
        momentum=1 - momentum,
        # training_mode=1 is not supported by onnxruntime
        # Training mode does not support BN opset 14 (or higher) yet.
        # An optimizer should probably take care of that.
        training_mode=0 if not training else 1,
        name=name,
        outputs=outs,
    )
    if training:
        norm, bmean, bvar = batch_out
    else:
        assert isinstance(
            batch_out, str
        ), f"Unexpected output for batch normalisation{g.get_debug_msg()}"
        norm = batch_out

    if empty_mean_std:
        assert g.has_shape(
            x
        ), f"Not implemented when shape for {x!r} is not known{g.get_debug_msg()}"
        shape = g.get_shape(x)
        assert (
            len(shape) >= 2
        ), f"Not implemented when shape of {x!r} is {shape}{g.get_debug_msg()}"
        assert is_static_dimension(
            shape[1]
        ), f"Not implemented when shape of {x!r} is {shape}{g.get_debug_msg()}"
        size = shape[1]
        running_mean_fp32 = g.op.ConstantOfShape(np.array([size], dtype=np.int64), name=name)
        invstd = g.op.Identity(running_mean_fp32, name=name)
    elif not training:
        # CUDA and CPU gives different shapes:
        # https://github.com/pytorch/pytorch/blob/a44f8894fa6d973693aab44a3dda079a168b05c1/torch/_decomp/decompositions.py#L1451-L1457
        # We use CUDA's output here
        invstd = g.op.Reciprocal(
            g.op.Sqrt(g.op.Add(running_var, np.array([eps], dtype=dtype), name=name), name=name),
            name=name,
        )
        # https://github.com/pytorch/pytorch/blob/a44f8894fa6d973693aab44a3dda079a168b05c1/torch/_decomp/decompositions.py#L1475
        running_mean_fp32 = g.op.Cast(running_mean, to=TensorProto.FLOAT, name=name)
        invstd = g.op.Cast(invstd, to=TensorProto.FLOAT, name=name)
    else:
        running_mean_fp32, invstd = bmean, bvar

    if not sts:
        set_type_shape_unary_op(g, norm, x)

    itype = g.get_type(x)
    m = g.op.Cast(running_mean_fp32, to=itype, name=name, outputs=outputs[1:2])
    s = g.op.Cast(invstd, to=itype, name=name, outputs=outputs[2:3])
    return norm, m, s


def aten__native_batch_norm_legit_no_training(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    running_mean: Optional[T] = None,
    running_var: Optional[T] = None,
    momentum: float = 0.9,
    eps: float = 1e-05,
    name: str = "_native_batch_norm_legit_no_training",
) -> Tuple[T, T, T]:
    """batch normalization = aten__native_batch_norm with training=False"""
    return aten__native_batch_norm(
        g,
        sts,
        outputs,
        x,
        weight=weight,
        bias=bias,
        running_mean=running_mean,
        running_var=running_var,
        training=False,
        momentum=momentum,
        eps=eps,
        name=name,
        empty_mean_std=True,
    )


def aten_batch_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: Optional[T] = None,
    bias: Optional[T] = None,
    running_mean: Optional[T] = None,
    running_var: Optional[T] = None,
    training: bool = False,
    momentum: float = 0.9,
    eps: float = 1e-05,
    cudnn_enabled: bool = False,
    name: str = "batch_norm",
) -> T:
    """batch normalization"""
    assert isinstance(
        cudnn_enabled, bool
    ), f"unexpected type for cudnn_enabled={cudnn_enabled!r}{g.get_debug_msg()}"
    assert (
        len(outputs) == 1
    ), f"aten_batch_norm not implemented for outputs={outputs}{g.get_debug_msg()}"
    assert isinstance(name, str), (
        f"unexpected value for name={name!r}, eps={eps!r}, "
        f"momentum={momentum!r}, training={training!r}{g.get_debug_msg()}"
    )
    new_outputs = [
        outputs[0],
        g.unique_name(f"_unused_{name}_1"),
        g.unique_name(f"_unused_{name}_2"),
    ]
    if not training:
        res = aten__native_batch_norm_legit_no_training(
            g,
            sts,
            new_outputs,
            x,
            weight,
            bias,
            running_mean,
            running_var,
            momentum=momentum,
            eps=eps,
            name=name,
        )
        return res[0]

    # training
    res = aten__native_batch_norm(
        g,
        sts,
        new_outputs,
        x,
        weight,
        bias,
        running_mean=running_mean,
        running_var=running_var,
        training=True,
        momentum=momentum,
        eps=eps,
        name=name,
    )
    return res[0]


def aten_cudnn_batch_norm(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    weight: T,
    bias: Optional[T],
    running_mean: Optional[T],
    running_var: Optional[T],
    training: bool = False,
    momentum: float = 0.9,
    eps: float = 1e-05,
    name: str = "cudnn_batch_norm",
) -> Tuple[T, T, T]:
    """cudnn_batch_norm"""
    a, b, c = aten__native_batch_norm(
        g,
        sts,
        outputs[:3],
        x,
        weight,
        bias,
        running_mean=running_mean,
        running_var=running_var,
        training=training,
        momentum=momentum,
        eps=eps,
        name=name,
    )

    d = g.op.ConstantOfShape(
        g.ZERO,
        value=onh.from_array(np.array([0], dtype=tensor_dtype_to_np_dtype(TensorProto.UINT8))),
        outputs=outputs[3:],
        name=name,
    )
    if training:
        # Cudnn return running mean and variance when training is True
        return a, b, c, d

    return a, b, c, d


def aten_col2im(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: List[int],
    kernel_size: List[int],
    dilation: Sequence[int] = (1, 1),
    padding: Sequence[int] = (0, 0),
    stride: Sequence[int] = (1, 1),
    name: str = "col2im",
) -> T:
    """col2im"""

    assert (
        isinstance(output_size, list) and len(output_size) == 2
    ), f"not supported for output_size={output_size}{g.get_debug_msg()}"
    assert (
        isinstance(kernel_size, list) and len(kernel_size) == 2
    ), f"not supported for kernel_size={kernel_size}{g.get_debug_msg()}"
    assert isinstance(dilation, (tuple, list)) and (
        len(dilation) == 2
    ), f"not supported for dilation={dilation}{g.get_debug_msg()}"
    assert isinstance(stride, (tuple, list)) and (
        len(stride) == 2
    ), f"not supported for stride={stride}{g.get_debug_msg()}"

    # The pads should be [w, x, y, z] for ONNX
    if len(padding) == 1:  # [w] -> [w, w, w, w]
        pads = padding * 4
    elif len(padding) == 2:  # [w, x] -> [w, x, w, x]
        pads = padding * 2
    else:  # assert len(padding) == 4, already [w, x, y, z]
        pads = padding

    # Only one ONNX op here so didn't write a private function
    return g.op.Col2Im(
        x,
        np.array(output_size, dtype=np.int64),
        np.array(kernel_size, dtype=np.int64),
        dilations=list(dilation),
        pads=list(pads),
        strides=list(stride),
        name=name,
        outputs=outputs,
    )


def aten_ne(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="ne"
) -> T:
    "not equal"
    x, y = prepare_inputs_homogeneous_operator(g, x, y)
    eq = g.op.Equal(x, y, name=name)
    res = g.op.Not(eq, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, eq, x, y, cmp_op=True)
        set_type_shape_unary_op(g, res, eq)
    return res


def aten_ne_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name="ne_Scalar",
) -> T:
    "not equal"
    res = aten_ne(g, sts, outputs, x, y, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, cmp_op=True)
    return res


def aten_ne_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name="ne_Tensor",
) -> T:
    "not equal"
    res = aten_ne(g, sts, outputs, x, y, name=name)
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y, cmp_op=True)
    return res


def aten_neg(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name="neg"
) -> T:
    "neg"
    res = g.make_node("Neg", [x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_new_zeros(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    size: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    name: str = "seros",
) -> T:
    "constantofshape"
    if dtype is None:
        dtype = onnx_dtype_to_torch_dtype(g.get_type(x))
    return aten_full(
        g,
        sts,
        outputs,
        size,
        fill_value=None,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        name=name,
    )


def aten_nll_loss_forward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    self: T,
    target: T,
    weight: Optional[T] = None,
    reduction: int = 0,
    ignore_index: int = -1,
    name: str = "nll_loss_forward",
) -> Tuple[T, T]:
    """nll_loss_forward"""
    n_dims = g.get_rank(self)
    channel_dim = 1
    if n_dims < 2:
        channel_dim = 0

    if weight is not None:
        weight_shape = g.get_shape(weight)
        if n_dims > 1:
            shape = [1] * n_dims
            shape[channel_dim] = weight_shape[0]
            w = g.op.Reshape(weight, np.array(shape, dtype=np.int64), name=name)
        else:
            w = weight
        self = g.op.Mul(self, w, name=name)

    target_not = g.op.Not(
        g.op.Equal(target, np.array([ignore_index], dtype=np.int64), name=name), name=name
    )
    safe_target = g.op.Where(
        target_not,
        target,
        np.array([0], dtype=tensor_dtype_to_np_dtype(g.get_type(target))),
        name=name,
    )
    g.set_type_shape_or_rank(safe_target, like=target)
    safe_target_ = g.op.UnsqueezeAnyOpset(
        safe_target, np.array([channel_dim], dtype=np.int64), name=name
    )

    # result = -torch.gather(self, channel_dim, safe_target_).squeeze(channel_dim)
    result_ = g.op.Neg(
        g.op.SqueezeAnyOpset(
            g.op.GatherElements(self, safe_target_, axis=channel_dim, name=name),
            np.array([channel_dim], dtype=np.int64),
            name=name,
        ),
        name=name,
    )

    # result = torch.where(target != ignore_index, result, 0)
    result = g.op.Where(
        target_not,
        result_,
        np.array([0], dtype=tensor_dtype_to_np_dtype(g.get_type(self))),
        name=name,
    )
    g.set_type_shape_or_rank(result, like=result_)

    if reduction is None and n_dims > 1:
        return g.op.Identity(result, name=name, outputs=outputs[:1]), g.op.Identity(
            np.array([0], dtype=tensor_dtype_to_np_dtype(g.get_type(result))),
            name=name,
            outputs=outputs[1:],
        )

    if weight is not None:
        # w = w.expand(self.shape)
        self_shape = g.op.Shape(self, name=name)
        w_ = g.op.Expand(w, self_shape, name=name)

        # wsum = torch.gather(w, channel_dim, safe_target_).squeeze(channel_dim)
        gathered = g.op.GatherElements(w_, safe_target_, axis=channel_dim, name=name)
        wsum = g.op.SqueezeAnyOpset(gathered, np.array([channel_dim], dtype=np.int64), name=name)

        # wsum = torch.where(target != ignore_index, wsum, 0)
        wsum_ = g.op.Where(
            target_not,
            wsum,
            np.array([0], dtype=tensor_dtype_to_np_dtype(g.get_type(wsum))),
            name=name,
        )
        g.set_type_shape_or_rank(wsum_, like=wsum)
        total_weight = g.op.ReduceSumAnyOpset(wsum_, name=name, outputs=outputs[1:], keepdims=0)
    else:
        # total_weight = (target != ignore_index).sum().to(self)
        total_weight = g.op.ReduceSumAnyOpset(
            g.op.Cast(target_not, to=g.get_type(self), name=name),
            name=name,
            outputs=outputs[1:],
            keepdims=0,
        )

    if reduction == Reduction.SUM.value:
        final_result = g.op.ReduceSumAnyOpset(result, name=name, outputs=outputs[:1], keepdims=0)
    elif reduction == Reduction.MEAN.value:
        final_result = g.op.Div(
            g.op.ReduceSumAnyOpset(result, name=name, keepdims=0),
            total_weight,
            outputs=outputs[:1],
            name=name,
        )
    else:
        final_result = g.op.Identity(result, name=name, outputs=outputs[:1])

    return final_result, total_weight


def aten_nonzero(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "nonzero",
    as_tuple: bool = False,
) -> T:
    """nonzero"""
    if as_tuple:
        return aten_nonzero_numpy(g, sts, outputs, x, name=f"{name}_astuple")
    y = g.op.NonZero(x, name=name)
    g.set_type(y, TensorProto.INT64)
    g.set_rank(y, 2)
    res = g.op.Transpose(y, perm=[1, 0], name=name, outputs=outputs)
    if not sts:
        g.set_type(res, TensorProto.INT64)
        g.set_rank(res, 2)
    return res


def aten_nonzero_numpy(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "nonzero_numpy",
) -> T:
    """nonzero numpy"""
    if len(outputs) > 1:
        res = g.op.NonZero(x, name=name, outputs=outputs)
        if not sts:
            g.set_type(res, TensorProto.INT64)
        return res
    assert g.has_rank(x), f"Rank of {x!r} must known for nonzero{g.get_debug_msg()}"
    rk = g.get_rank(x)
    nz = g.op.NonZero(x, name=name)
    g.set_type(nz, TensorProto.INT64)
    if rk > 1:
        split_names = g.op.Split(nz, num_outputs=rk, name=name)
        new_names = [f"{outputs[0]}#{i}" for i in range(rk)]
        for spl, out in zip(split_names, new_names):
            g.set_type(spl, TensorProto.INT64)
            g.op.Reshape(spl, g.MINUS_ONE, name=name, outputs=[out])
            g.set_type(out, TensorProto.INT64)
        return tuple(new_names)

    new_names = [f"{outputs[0]}#0"]
    res = g.op.Reshape(nz, g.MINUS_ONE, name=name, outputs=new_names)
    g.set_type(res, TensorProto.INT64)
    return res


def aten_not(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "not"
) -> T:
    "not"
    res = g.make_node("Not", [x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_logical_not(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name="logical_not"
) -> T:
    "logical not"
    return aten_not(g, sts, outputs, x, name=name)


def aten_not_(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "not"
) -> T:
    "not"
    raise RuntimeError(
        "These calls should be removed from the fx graph as it is inplace modification "
        "(aten_not_)."
    )


def aten_norm_ScalarOpt_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    p: Optional[float] = 2.0,
    dim: Optional[List[int]] = None,
    keepdim: bool = False,
    name: str = "norm_ScalarOpt_dim",
) -> T:
    """norm.ScalarOpt_dim — computes the p-norm along *dim*.

    This is a general vector norm along specified dimensions, equivalent to
    ``torch.norm(x, p=p, dim=dim, keepdim=keepdim)``.
    """
    if p is None:
        p = 2.0
    adim = np.array(dim if dim is not None else list(range(g.get_rank(x))), dtype=np.int64)
    kd = 1 if keepdim else 0
    if np.isinf(p) and p > 0:
        res = g.op.ReduceMax(
            g.op.Abs(x, name=name), adim, keepdims=kd, name=name, outputs=outputs
        )
    elif np.isinf(p) and p < 0:
        res = g.op.ReduceMin(
            g.op.Abs(x, name=name), adim, keepdims=kd, name=name, outputs=outputs
        )
    elif p == 1.0:
        res = g.op.ReduceL1(x, adim, keepdims=kd, name=name, outputs=outputs)
    elif p == 2.0:
        res = g.op.ReduceL2(x, adim, keepdims=kd, name=name, outputs=outputs)
    else:
        dtype = tensor_dtype_to_np_dtype(g.get_type(x))
        p_arr = np.array([p], dtype=dtype)
        inv_p = np.array([1.0 / p], dtype=dtype)
        powered = g.op.Pow(g.op.Abs(x, name=name), p_arr, name=name)
        red = g.op.ReduceSumAnyOpset(powered, adim, keepdims=kd, name=name)
        res = g.op.Pow(red, inv_p, name=name, outputs=outputs)
    if not sts:
        if g.has_type(x):
            # p-norm always produces a floating-point result.
            g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            sh = g.get_shape(x)
            if dim is not None:
                norm_dims = set(d % len(sh) for d in dim)
                if keepdim:
                    out_sh = tuple(1 if i in norm_dims else s for i, s in enumerate(sh))
                else:
                    out_sh = tuple(s for i, s in enumerate(sh) if i not in norm_dims)
            else:
                out_sh = () if not keepdim else tuple(1 for _ in sh)
            g.set_shape(res, out_sh)
        elif g.has_rank(x):
            rk = g.get_rank(x)
            n = len(dim) if dim is not None else rk
            g.set_rank(res, rk if keepdim else rk - n)
    return res


def aten_ones(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    size: T,
    dtype: Optional[int] = None,
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    name: str = "ones",
) -> T:
    "constantofshape"
    import torch

    assert layout in (
        None,
        g.torch.strided,
    ), f"not implemented for layout={layout!r}{g.get_debug_msg()}"
    assert not pin_memory, "ones not implemented for pin_memory=True"
    new_shape = None
    if isinstance(size, (tuple, list)):
        if all_int(size) and (len(size) == 0 or min(size) > 0):
            isize = np.array(size, dtype=np.int64)
            new_shape = tuple(size)
        else:
            isize = g.make_shape_from_results(list(size), name=f"{name}_dyn")
            new_shape = tuple(size)
    elif isinstance(size, int):
        isize = np.array([size], dtype=np.int64)
        new_shape = (size,)
    elif isinstance(size, torch.Tensor):
        isize = size.detach().numpy().astype(np.int64)
        new_shape = tuple(isize)
    else:
        isize = g.op.Cast(size, to=TensorProto.INT64)
        new_shape = None

    if dtype is None:
        dtype = np.float32
        itype = TensorProto.FLOAT
    elif isinstance(dtype, str):
        # It is a constant. It happens when tracing the model.
        assert g.is_constant(dtype), f"{dtype!r} is not constant{g.get_debug_msg()}"
        itype = int(g.get_constant(dtype, computed_value=True))
        dtype = tensor_dtype_to_np_dtype(itype)
    else:
        itype = torch_dtype_to_onnx_dtype(dtype)
        dtype = tensor_dtype_to_np_dtype(itype)

    if isinstance(device, str):
        # It is a constant. It happens when tracing the model.
        assert g.is_constant(device), f"{device!r} is not constant{g.get_debug_msg()}"
        device = int(g.get_constant(device, computed_value=True))

    res = g.op.ConstantOfShape(
        isize, value=onh.from_array(np.array([1], dtype=dtype)), outputs=outputs, name=name
    )
    if not sts:
        g.set_type(res, itype)
        if new_shape:
            g.set_shape(res, new_shape)
        if device is not None:
            g.set_device(res, device)
    return res


def aten_new_ones(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    size: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    name: str = "new_ones",
) -> T:
    """new_ones"""
    if dtype is None:
        dtype = onnx_dtype_to_torch_dtype(g.get_type(x))
    return aten_ones(
        g,
        sts,
        outputs,
        size,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        name=name,
    )


def aten_ones_like(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    memory_format=None,
) -> T:
    "constantofshape"
    return aten_full_like(
        g, sts, outputs, x, 1, dtype=dtype or g.get_type(x), name="ones_like", device=device
    )


def aten_pad(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    pad: Union[T, Tuple[int, ...]],
    mode: str = "constant",
    value: Optional[float] = None,
    name: str = "pad",
    pad_is_right: bool = False,
) -> T:
    """pad"""
    assert mode in {
        "constant",
        "reflect",
        "replicate",
    }, f"aten_pad not implemented for mode={mode!r}{g.get_debug_msg()}"
    assert g.has_rank(
        x
    ), f"aten_pad not implemented when rank of {x!r} is missing{g.get_debug_msg()}"
    value = float(value or 0)

    rk = g.get_rank(x)
    if isinstance(pad, list):
        if len(pad) < rk * 2:
            pad = list(pad) + list((0,) * (rk * 2 - len(pad)))
        new_pad = pad[::2][::-1] + pad[1::2][::-1]
        if all(isinstance(p, int) for p in new_pad):
            new_pad = np.array(new_pad, dtype=np.int64)
        else:
            new_pad = g.op.Concat(
                *[
                    (
                        np.array([p], dtype=np.int64)
                        if isinstance(p, int)
                        else g.op.UnsqueezeAnyOpset(p, g.ZERO, name=name)
                    )
                    for p in new_pad
                ],
                axis=0,
                name=name,
            )
    else:
        assert (
            pad_is_right
        ), f"not implemented if pad={pad!r} is coming from pytorch{g.get_debug_msg()}"
        new_pad = pad

    if mode == "replicate":
        mode = "edge"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    cst = np.array(value, dtype=dtype)
    res = g.op.Pad(x, new_pad, cst, name=name, outputs=outputs, mode=mode)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_constant_pad_nd(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    pad: Any,
    value: float = 0.0,
    name: str = "constant_pad_nd",
) -> T:
    """pad"""
    if all(isinstance(i, (int, str)) for i in pad):
        # We need to concatenate first.
        assert g.has_rank(x), f"Not implemented when rank of {x!r} is missing{g.get_debug_msg()}"
        rk = g.get_rank(x)
        if len(pad) < rk * 2:
            pad = list(pad) + list((0,) * (rk * 2 - len(pad)))
        onnx_pad = pad[::2][::-1] + pad[1::2][::-1]
        new_pad = g.make_shape_from_results(onnx_pad, name=name)
        name = f"{name}_dyn"
        pad_is_right = True
    elif all_int(pad) and isinstance(value, (int, float)):
        new_pad = pad
        pad_is_right = False
    else:
        raise AssertionError(
            f"Not implemented for pad={pad!r}, value={value!r}{g.get_debug_msg()}"
        )
    if value == 0:
        return aten_pad(
            g, sts, outputs, x, new_pad, mode="constant", name=name, pad_is_right=pad_is_right
        )
    return aten_pad(
        g,
        sts,
        outputs,
        x,
        new_pad,
        mode="constant",
        name=name,
        value=value,
        pad_is_right=pad_is_right,
    )


def aten_pairwise_distance(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x1: T,
    x2: T,
    p: float = 2.0,
    eps: float = 1e-6,
    keepdim: bool = False,
    name: str = "pairwise_distance",
) -> T:
    """pairwise_distance

    Computes ``||x1 - x2 + eps||_p`` along the last dimension.
    Integer inputs are promoted to float32 (matching PyTorch behaviour).
    """
    itype = g.get_type(x1)
    is_integer = itype in (
        TensorProto.INT32,
        TensorProto.INT64,
        TensorProto.INT16,
        TensorProto.INT8,
        TensorProto.UINT8,
        TensorProto.UINT16,
        TensorProto.UINT32,
        TensorProto.UINT64,
    )
    if is_integer:
        x1 = g.op.Cast(x1, to=TensorProto.FLOAT, name=name)
        x2 = g.op.Cast(x2, to=TensorProto.FLOAT, name=name)
        out_itype = TensorProto.FLOAT
    else:
        out_itype = itype
    dtype = tensor_dtype_to_np_dtype(out_itype)
    eps_arr = np.array([eps], dtype=dtype)
    diff = g.op.Add(g.op.Sub(x1, x2, name=name), eps_arr, name=name)
    if p == 2.0:
        sq = g.op.Mul(diff, diff, name=name)
        red = g.op.ReduceSumAnyOpset(
            sq, np.array([-1], dtype=np.int64), keepdims=int(keepdim), name=name
        )
        res = g.op.Sqrt(red, name=name, outputs=outputs)
    elif p == 1.0:
        abs_diff = g.op.Abs(diff, name=name)
        res = g.op.ReduceSumAnyOpset(
            abs_diff,
            np.array([-1], dtype=np.int64),
            keepdims=int(keepdim),
            name=name,
            outputs=outputs,
        )
    else:
        p_arr = np.array([p], dtype=dtype)
        inv_p = np.array([1.0 / p], dtype=dtype)
        powered = g.op.Pow(g.op.Abs(diff, name=name), p_arr, name=name)
        red = g.op.ReduceSumAnyOpset(
            powered, np.array([-1], dtype=np.int64), keepdims=int(keepdim), name=name
        )
        res = g.op.Pow(red, inv_p, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, out_itype)
        if g.has_shape(x1):
            shape_x1 = g.get_shape(x1)
            if keepdim:
                out_shape = (*shape_x1[:-1], 1)
            else:
                out_shape = shape_x1[:-1]
            g.set_shape(res, out_shape)
        elif g.has_rank(x1):
            rk = g.get_rank(x1)
            g.set_rank(res, rk if keepdim else rk - 1)
    return res


def aten_randn(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    size: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout: str = "",
    device: str = "",
    pin_memory: bool = False,
    name: str = "randn",
) -> T:
    """randn"""
    assert layout in (None, g.torch.strided), (
        f"scalar_tensor: not implemented for layout={layout!r}, size={size}, "
        f"dtype={dtype}{g.get_debug_msg()}"
    )
    assert pin_memory in (None, False), (
        f"scalar_tensor: not implemented for pin_memory={pin_memory!r}, size={size}"
        f"{g.get_debug_msg()}"
    )
    itype = TensorProto.FLOAT if dtype is None else torch_dtype_to_onnx_dtype(dtype)
    if isinstance(size, str):
        shape = g.op.ConstantOfShape(size, name=name)
        res = g.op.RandomNormalLike(shape, dtype=itype, outputs=outputs, name=name)
        if not sts:
            g.set_dtype(res, itype)
            if g.has_shape(size):
                shape = g.get_shape(size)
                g.set_rank(res, len(shape))
        return res

    assert is_static_shape(size), f"size={size} not a static shape{g.get_debug_msg()}"
    res = g.op.RandomNormal(dtype=itype, outputs=outputs, name=name, shape=list(size))
    if not sts:
        g.set_dtype(res, itype)
        g.set_shape(res, tuple(size))
    return res


def aten_reflection_pad2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    pad: Any,
    value: float = 0.0,
    name: str = "reflection_pad2d",
) -> T:
    """pad"""
    if all_int(pad) and isinstance(value, (int, float)):
        if value == 0:
            return aten_pad(g, sts, outputs, x, pad, mode="reflect", name=name)
        return aten_pad(g, sts, outputs, x, pad, mode="reflect", name=name, value=value)

    raise AssertionError(f"Not implemented for pad={pad!r}, value={value!r}{g.get_debug_msg()}")


def aten_permute(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, dims: Sequence[int]
) -> T:
    "transpose"
    if not dims:
        return g.op.Transpose(x, outputs=outputs, name="permute")

    dims = [axis + len(dims) if axis < 0 else axis for axis in dims]
    return g.op.Transpose(x, perm=dims, outputs=outputs, name="permute")


def aten_pixel_shuffle(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    upscale_factor: int,
    name: str = "pixel_shuffle",
) -> T:
    """pixel_shuffle

    Rearranges elements in a tensor of shape ``(N, C*r^2, H, W)`` to a tensor
    of shape ``(N, C, H*r, W*r)`` where *r* is ``upscale_factor``.
    Maps to the ONNX ``DepthToSpace`` operator with ``mode="CRD"``.
    """
    res = g.op.DepthToSpace(x, blocksize=upscale_factor, mode="CRD", outputs=outputs, name=name)
    if not sts:
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = g.get_shape(x)
            r = upscale_factor
            n, c = shape[0], shape[1]
            new_c = c // (r * r) if isinstance(c, int) else f"({c})//{r * r}"
            new_spatial = tuple(s * r if isinstance(s, int) else f"({s})*{r}" for s in shape[2:])
            g.set_shape(res, (n, new_c, *new_spatial))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_pixel_unshuffle(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    downscale_factor: int,
    name: str = "pixel_unshuffle",
) -> T:
    """pixel_unshuffle

    Rearranges elements in a tensor of shape ``(N, C, H*r, W*r)`` to a tensor
    of shape ``(N, C*r^2, H, W)`` where *r* is ``downscale_factor``.

    Implemented as ``Reshape → Transpose → Reshape`` to match PyTorch's channel
    ordering (original channel varies slowest, block position fastest).  ONNX
    ``SpaceToDepth`` interleaves channels differently when ``C > 1`` and cannot
    be used as a direct replacement.
    """
    r = downscale_factor
    r2 = r * r
    # Step 1: reshape (N, C, H*r, W*r) → (N, C, H, r, W, r)
    n_dim = g.op.Shape(x, start=0, end=1, name=name)
    c_dim = g.op.Shape(x, start=1, end=2, name=name)
    h_dim = g.op.Div(
        g.op.Shape(x, start=2, end=3, name=name), np.array([r], dtype=np.int64), name=name
    )
    w_dim = g.op.Div(
        g.op.Shape(x, start=3, end=4, name=name), np.array([r], dtype=np.int64), name=name
    )
    r_cst = np.array([r], dtype=np.int64)
    shape6 = g.op.Concat(n_dim, c_dim, h_dim, r_cst, w_dim, r_cst, axis=0, name=name)
    x6 = g.op.Reshape(x, shape6, name=name)
    # Step 2: transpose (N, C, H, r1, W, r2) → (N, C, r1, r2, H, W)
    # Original axes: 0=N, 1=C, 2=H, 3=r1, 4=W, 5=r2 → perm=[0, 1, 3, 5, 2, 4]
    x6t = g.op.Transpose(x6, perm=[0, 1, 3, 5, 2, 4], name=name)
    # Step 3: reshape (N, C, r1, r2, H, W) → (N, C*r^2, H, W)
    cr2_dim = g.op.Mul(c_dim, np.array([r2], dtype=np.int64), name=name)
    shape4 = g.op.Concat(n_dim, cr2_dim, h_dim, w_dim, axis=0, name=name)
    res = g.op.Reshape(x6t, shape4, outputs=outputs, name=name)
    if not sts:
        if g.has_type(x):
            g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = g.get_shape(x)
            n, c = shape[0], shape[1]
            new_c = c * r2 if isinstance(c, int) else f"({c})*{r2}"
            new_spatial = tuple(
                s // r if isinstance(s, int) else f"({s})//{r}" for s in shape[2:]
            )
            g.set_shape(res, (n, new_c, *new_spatial))
        elif g.has_rank(x):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_polar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    angle: T,
    name: str = "polar",
) -> T:
    """polar"""
    itype = g.get_type(x)
    ctype = TensorProto.COMPLEX128 if itype == TensorProto.DOUBLE else TensorProto.COMPLEX64
    j = np.array([1j], dtype=np.complex128 if itype == TensorProto.DOUBLE else np.complex64)
    real = g.op.Cast(g.op.Cos(angle, name=name), to=ctype, name=name)
    imag = g.op.Mul(g.op.Cast(g.op.Sin(angle, name=name), to=ctype, name=name), j, name=name)
    res = g.op.Mul(
        g.op.Cast(x, to=ctype, name=name),
        g.op.Add(real, imag, name=name),
        name=name,
        outputs=outputs,
    )
    if not sts:
        set_type_shape_binary_op(g, res, x, angle, itype=ctype)
    return res


def aten_pow(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "pow",
) -> T:
    "pow"
    return aten_pow_Tensor_Tensor(g, sts, outputs, x, exponent, name=name)


def aten_pow_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "pow_Scalar",
) -> T:
    "pow"
    return aten_pow_Tensor_Tensor(g, sts, outputs, x, exponent, name=name)


def aten_pow__Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "pow__Scalar",
) -> T:
    "pow"
    return aten_pow_Tensor_Tensor(g, sts, outputs, x, exponent, name=name)


def aten_pow_Tensor_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "pow_Tensor_Scalar",
) -> T:
    "pow"
    if isinstance(exponent, (int, float)):
        assert g.has_type(x), f"Not implemented if type({x!r}) is missing"
        exponent = np.array(exponent, dtype=tensor_dtype_to_np_dtype(g.get_type(x)))
    return aten_pow_Tensor_Tensor(g, sts, outputs, x, exponent, name=name)


def aten_pow_Tensor_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "pow_Tensor_Tensor",
) -> T:
    "pow"
    if isinstance(exponent, (int, float)):
        if exponent == 1:
            # The node is removed.
            return g.op.Identity(x, outputs=outputs, name=name)
        assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
        if g.get_type(x) in {
            TensorProto.FLOAT,
            TensorProto.FLOAT16,
            TensorProto.DOUBLE,
            TensorProto.BFLOAT16,
        }:
            if exponent == 0.5:
                return g.op.Sqrt(x, outputs=outputs, name=name)
            if exponent == -0.5:
                return g.op.Reciprocal(g.op.Sqrt(x, name=name), outputs=outputs, name=name)
        elif g.get_type(x) in {TensorProto.INT64, TensorProto.INT32}:
            if isinstance(exponent, int) or int(exponent) == exponent:
                assert g.has_rank(x), f"Missing rank({x!r}){g.get_debug_msg()}"
                exponent = np.array(
                    ([exponent] if g.get_rank(x) > 0 else exponent), dtype=np.int64
                )
            else:
                # Type conflicts: we use the output type
                output_type = g.get_type_known(outputs[0], exc=False)
                if output_type is None:
                    # We assume it has to be float.
                    g._implicit_decisions.append(
                        (aten_pow_Tensor_Tensor, x, exponent, outputs, name)
                    )
                    dtype = np.float32
                    itype = TensorProto.FLOAT
                else:
                    dtype = tensor_dtype_to_np_dtype(output_type)
                    itype = output_type
                x = g.op.Cast(x, to=itype, name=name)
                assert g.has_rank(x), f"Missing rank({x!r}){g.get_debug_msg()}"
                exponent = np.array(([exponent] if g.get_rank(x) > 0 else exponent), dtype=dtype)
        if not isinstance(exponent, np.ndarray):
            assert g.has_rank(x), f"Missing rank({x!r}){g.get_debug_msg()}"
            _dtype = tensor_dtype_to_np_dtype(g.get_type(x)) if g.has_type(x) else np.float32
            exponent = np.array(([exponent] if g.get_rank(x) > 0 else exponent), dtype=_dtype)
    if isinstance(x, (int, float)):
        assert isinstance(exponent, str), (
            f"Unexpected type for exponent, type(x)={type(x)}, "
            f"type(exponent)={type(exponent)}{g.get_debug_msg()}"
        )
        itype = g.get_type(exponent)
        assert g.has_rank(exponent), f"Missing rank({x!r}){g.get_debug_msg()}"
        x = np.array(
            ([x] if g.get_rank(exponent) > 0 else x), dtype=tensor_dtype_to_np_dtype(itype)
        )
        res = g.op.Pow(x, exponent, outputs=outputs, name=name)
        if not sts:
            set_type_shape_unary_op(g, res, exponent)
        return res

    if isinstance(exponent, np.ndarray):
        exponent = (
            exponent.astype(tensor_dtype_to_np_dtype(g.get_type(x)))
            if g.has_type(x)
            else g.op.CastLike(exponent, x, name=name)
        )
    else:
        assert isinstance(
            exponent, str
        ), f"unexpected type {type(exponent)} for exponent{g.get_debug_msg()}"
        assert g.get_type(x) == g.get_type(exponent), (
            f"type mismatch between {x!r} and {exponent!r}, "
            f"{g.get_type(x)} != {g.get_type(exponent)}{g.get_debug_msg()}"
        )
    res = g.op.Pow(x, exponent, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_float_power(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "float_power",
) -> T:
    """Delegates float_power to the Tensor_Tensor implementation."""
    return aten_float_power_Tensor_Tensor(g, sts, outputs, x, exponent, name=name)


def aten_float_power_Tensor_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "float_power_Tensor_Tensor",
) -> T:
    "float_power"
    x = g.op.Cast(x, to=TensorProto.DOUBLE, name=name)
    exponent = g.op.Cast(exponent, to=TensorProto.DOUBLE, name=name)
    res = g.op.Pow(x, exponent, outputs=outputs, name=name)
    if not sts:
        g.set_type(outputs[0], TensorProto.DOUBLE)
        if g.has_shape(x):
            g.set_shape(outputs[0], g.get_shape(x))
        elif g.has_rank(x):
            g.set_rank(outputs[0], g.get_rank(x))
    return res


def aten_float_power_Tensor_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "float_power_Tensor_Scalar",
) -> T:
    "float_power"
    x = g.op.Cast(x, to=TensorProto.DOUBLE, name=name)
    exp_cst = np.array(exponent, dtype=np.float64)
    res = g.op.Pow(x, exp_cst, outputs=outputs, name=name)
    if not sts:
        g.set_type(outputs[0], TensorProto.DOUBLE)
        if g.has_shape(x):
            g.set_shape(outputs[0], g.get_shape(x))
        elif g.has_rank(x):
            g.set_rank(outputs[0], g.get_rank(x))
    return res


def aten_float_power_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    exponent: T,
    name: str = "float_power_Scalar",
) -> T:
    "float_power"
    assert isinstance(
        exponent, str
    ), f"Unexpected type for exponent {type(exponent)}{g.get_debug_msg()}"
    base_cst = np.array(x, dtype=np.float64)
    exponent = g.op.Cast(exponent, to=TensorProto.DOUBLE, name=name)
    res = g.op.Pow(base_cst, exponent, outputs=outputs, name=name)
    if not sts:
        g.set_type(outputs[0], TensorProto.DOUBLE)
        if g.has_shape(exponent):
            g.set_shape(outputs[0], g.get_shape(exponent))
        elif g.has_rank(exponent):
            g.set_rank(outputs[0], g.get_rank(exponent))
    return res


def aten_prelu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    a: T,
    slope: T,
    name: str = "prelu",
) -> T:
    "prelu"
    if g.has_rank(a) and g.is_constant(slope):
        cst = g.get_constant(slope, computed_value=True)
        if cst.size == 1:
            rc = g.get_rank(slope)
            r = g.get_rank(a)
            if r != rc:
                # onnxruntime is faster when the rank of the slope is the same
                # as the rank of the input even if it contains only one element
                slope = g.op.Reshape(slope, np.array((1,) * r, dtype=np.int64), name=name)
    res = g.op.PRelu(a, slope, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, a)
    return res


def aten__prelu_kernel(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, weight: T
) -> T:
    "prelu"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    ge = g.op.Greater(x, np.array([0], dtype=dtype), name="_prelu_kernel")
    mu = g.op.Mul(x, weight, name="_prelu_kernel")
    res = g.op.Where(ge, x, mu, outputs=outputs, name="_prelu_kernel")
    set_type_shape_unary_op(g, ge, x, TensorProto.BOOL)
    set_type_shape_unary_op(g, mu, weight)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten__prelu_kernel_backward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    x: T,
    weight: T,
    name: str = "_prelu_kernel_backward",
) -> Tuple[T, T]:
    "prelu backward"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    zero = g.make_initializer(
        "zero", np.array([0], dtype=dtype), source="aten__prelu_kernel_backward.zero"
    )
    xg0 = g.op.Greater(x, zero, name=name)
    mu1 = g.op.Mul(weight, grad_output, name=name)
    input_grad = g.op.Where(
        xg0, grad_output, mu1, name="_prelu_kernel_backward", outputs=outputs[:1]
    )
    mu2 = g.op.Mul(x, grad_output, name=name)
    weight_grad = g.op.Where(xg0, zero, mu2, name=name, outputs=outputs[1:])
    set_type_shape_unary_op(g, xg0, x, TensorProto.BOOL)
    set_type_shape_unary_op(g, mu1, weight)
    set_type_shape_unary_op(g, mu2, x)
    if not sts:
        set_type_shape_unary_op(g, input_grad, x)
        set_type_shape_unary_op(g, weight_grad, weight)
    return input_grad, weight_grad


def aten_prod(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "prod",
) -> T:
    """min"""
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        x = g.op.Cast(x, to=itype, name=name)
    res = g.op.ReduceProd(x, keepdims=0, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, g.get_type(x) if dtype is None else itype)
        g.set_shape(res, tuple())
    return res


def aten_prod_dim_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    keepdim: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name="prod_dim_int",
) -> T:
    """reduce_prod"""

    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        x = g.op.Cast(x, to=itype, name=name)

    return g.op.ReduceProd(
        x,
        np.array([dim], dtype=np.int64),
        keepdims=1 if keepdim else 0,
        outputs=outputs,
        name=name,
    )


def aten_ravel(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "ravel"
) -> T:
    """Reshapes the input tensor to 1D."""
    return aten_flatten_using_ints(g, sts, outputs, x, start_dim=0, end_dim=-1, name=name)


def aten_reciprocal(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "reciprocal",
) -> T:
    """reciprocal"""
    res = g.op.Reciprocal(x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_reshape(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    shape: List[int],
    name: str = "reshape",
) -> T:
    "reshape"
    from ._aten_methods import aten_meth_reshape

    return aten_meth_reshape(g, sts, outputs, input_name, *shape, name=name)


def aten_reshape_as(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    self: T,
    other: T,
    name="reshape_as",
) -> T:
    """reshape_as"""
    shape = g.op.Shape(other, name=name)
    res = g.op.Reshape(self, shape, name=name)
    if not sts:
        if g.has_type(self):
            g.set_type(res, g.get_type(self))
    return res


def aten_scan(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    scan_graph: str,
    scan_inits: List[str],
    scan_inputs: List[str],
    additional_inputs: Optional[List[str]] = None,
    dim: int = 0,
    reverse: bool = False,
    name="scan",
) -> T:
    "scan"
    assert dim == 0, f"dim=={dim}!=0, impossible starting torch >= 2.7 for scan"
    assert not reverse, f"reverse=={reverse}, impossible starting torch >= 2.7 for scan"
    assert g.has_local_function(
        scan_graph, g.local_domain
    ), f"Unable to find local function {scan_graph!r}{g.get_debug_msg()}"

    def mkv(name):
        value_info_proto = ValueInfoProto()
        value_info_proto.name = name
        return value_info_proto

    def mkv_typed(vname, elem_type):
        """Create a ValueInfoProto with type info if available, otherwise untyped."""
        if elem_type:
            return make_tensor_value_info(vname, elem_type, None)
        return mkv(vname)

    loc = g.get_local_function(scan_graph, g.local_domain)
    # When the tracing-based exporter is used, _get_output_names produces a
    # single output name because node.meta["val"] is not set.  Expand it to
    # match the number of outputs in the body function, using the same "#i"
    # suffix convention as aten_cond.
    if len(outputs) == 1 and len(loc.output) != 1:
        outputs = [f"{outputs[0]}#{i}" for i in range(len(loc.output))]
    assert len(loc.output) == len(outputs), (
        f"Mismatched number of outputs loc.output={loc.output}, "
        f"outputs={outputs}{g.get_debug_msg()}"
    )
    # loc.input is [*scan_inits, *scan_inputs, *additional_inputs]
    # loc.output is [*scan_inits, *scan_outputs]

    # An issue may occurs if one of the scan input is used by operator Scan
    # as additional input as well. The algorithm removing identity node
    # must not remove such node so we add identity node which cannot be remove.
    if additional_inputs:
        additional_inputs = [
            g.op.Identity(
                a,
                name=f"_DONOTREMOVE_Scan_hidden_input_{i}",
                outputs=[g.unique_name(f"hidden_input_scan_{i}_{a}")],
            )
            for i, a in enumerate(additional_inputs)
        ]
    else:
        additional_inputs = []

    full_inputs = [*scan_inits, *scan_inputs]
    full_inputs_graph = []
    for i, s in enumerate(scan_inits):
        full_inputs_graph.append(f"init_{i}_{s}")
    for i, s in enumerate(scan_inputs):
        full_inputs_graph.append(f"scan_{i}_{s}")

    # Collect element types for body graph inputs and outputs so that the
    # Scan body subgraph carries type annotations. This is needed by ORT and
    # ONNX checker which require typed subgraph inputs/outputs.
    # Body inputs: carry states keep the init-state element type; scan inputs
    # keep the corresponding scan-input element type.
    # elem_type 0 means unknown/untyped; mkv_typed falls back to untyped mkv in that case.
    body_input_elem_types = [g.get_type(s) if g.has_type(s) else 0 for s in scan_inits] + [
        g.get_type(s) if g.has_type(s) else 0 for s in scan_inputs
    ]

    # Body outputs: try to read from the local function builder's output types.
    loc_builder = (
        g.get_local_function(scan_graph, g.local_domain, builder=True)
        if g.has_local_function(scan_graph, g.local_domain, builder=True)
        else None
    )
    body_output_elem_types: List[int] = []
    for oname in loc.output:
        if loc_builder is not None and loc_builder.has_type(oname):
            body_output_elem_types.append(loc_builder.get_type(oname))
        else:
            body_output_elem_types.append(0)

    if g._debug_node_type and g._debug_node_type == scan_graph:
        raise AssertionError(
            f"Stop requested as {g._debug_node_type!r} appears in "
            f"{scan_graph}({', '.join([*full_inputs_graph, *additional_inputs])}) "
            f"-> {', '.join(loc.output)}{g.get_debug_msg()}"
        )

    body = make_graph(
        [
            make_node(
                scan_graph,
                [*full_inputs_graph, *additional_inputs],
                [*loc.output],
                domain=g.local_domain,
            )
        ],
        scan_graph,
        [mkv_typed(o, t) for o, t in zip(full_inputs_graph, body_input_elem_types)],
        [mkv_typed(o, t) for o, t in zip(loc.output, body_output_elem_types)],
    )
    n_outputs = len(loc.output) - (len(full_inputs) - len(scan_inputs))
    g.make_node(
        "Scan",
        full_inputs,
        outputs,
        name=name,
        body=body,
        num_scan_inputs=len(scan_inputs),
        scan_input_directions=[(1 if reverse else 0) for _ in scan_inputs],
        scan_output_axes=[dim for _ in range(n_outputs)],
        scan_output_directions=[(1 if reverse else 0) for _ in range(n_outputs)],
    )
    # Propagate element types and ranks from body outputs to the Scan node
    # outputs in the outer graph.  This is needed when meta["val"] is not set
    # (tracing path) so that downstream nodes (getitem, graph output) can
    # determine shape/rank.
    #
    # Rank rules (ONNX Scan spec):
    #   carry outputs (0..n_carry-1): same rank as the corresponding init state
    #   scan accumulation outputs (n_carry..n_total-1): body output rank + 1
    #     (the scan dimension is prepended)
    n_carry = len(scan_inits)
    # Collect body output ranks from the local function builder.
    body_output_ranks: List[Optional[int]] = []
    for oname in loc.output:
        if loc_builder is not None:
            if loc_builder.has_shape(oname):
                body_output_ranks.append(len(loc_builder.get_shape(oname)))
            elif loc_builder.has_rank(oname):
                body_output_ranks.append(loc_builder.get_rank(oname))
            else:
                body_output_ranks.append(None)
        else:
            body_output_ranks.append(None)

    for i, out_name in enumerate(outputs):
        body_out_type = body_output_elem_types[i]
        if body_out_type and not g.has_type(out_name):
            g.set_type(out_name, body_out_type)
        if not g.has_rank(out_name) and not g.has_shape(out_name):
            if i < n_carry:
                # Carry outputs: same rank as the corresponding init state.
                init_name = scan_inits[i]
                if g.has_shape(init_name):
                    g.set_shape(out_name, g.get_shape(init_name))
                elif g.has_rank(init_name):
                    g.set_rank(out_name, g.get_rank(init_name))
            else:
                # Scan accumulation outputs: prepend the scan dimension.
                body_rank = body_output_ranks[i]
                if body_rank is not None:
                    g.set_rank(out_name, body_rank + 1)
    return tuple(outputs) if len(outputs) > 1 else outputs


def aten_while_loop(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    cond_graph: str,
    body_graph: str,
    loop_vars: List[str],
    additional_inputs: Optional[List[str]] = None,
    name: str = "while_loop",
) -> T:
    "while_loop"
    assert g.has_local_function(
        cond_graph, g.local_domain
    ), f"Unable to find local function for condition {cond_graph!r}{g.get_debug_msg()}"
    assert g.has_local_function(
        body_graph, g.local_domain
    ), f"Unable to find local function for body {body_graph!r}{g.get_debug_msg()}"

    def mkv(vname):
        value_info_proto = ValueInfoProto()
        value_info_proto.name = vname
        return value_info_proto

    def mkv_typed(vname, elem_type, shape=None):
        """Creates a typed ValueInfoProto for use as Loop body subgraph I/O."""
        return make_tensor_value_info(vname, elem_type, shape)

    body_loc = g.get_local_function(body_graph, g.local_domain)
    n_vars = len(loop_vars)
    assert len(body_loc.output) == n_vars, (
        f"Body function {body_graph!r} should have {n_vars} outputs "
        f"(one per loop variable) but has {len(body_loc.output)}"
        f"{g.get_debug_msg()}"
    )
    assert (
        len(outputs) == n_vars
    ), f"Expected {n_vars} outputs but got {len(outputs)}{g.get_debug_msg()}"

    # Protect additional_inputs from identity-removal optimisation.
    if additional_inputs:
        additional_inputs = [
            g.op.Identity(
                a,
                name=f"_DONOTREMOVE_WhileLoop_hidden_input_{i}",
                outputs=[g.unique_name(f"hidden_input_while_{i}_{a}")],
            )
            for i, a in enumerate(additional_inputs)
        ]
    else:
        additional_inputs = []

    # Names for loop variables *inside* the Loop body subgraph.
    loop_var_names_in = [f"loop_in_{i}_{v}" for i, v in enumerate(loop_vars)]
    loop_var_names_out = [f"loop_out_{i}" for i in range(n_vars)]
    cond_out_name = "while_cond_out"
    iter_name = "iter"
    cond_in_name = "cond_in"

    # Build Loop body subgraph:
    #   1. call body_fn(*loop_vars_in, *additional_inputs) → *loop_vars_out
    #   2. call cond_fn(*loop_vars_out, *additional_inputs) → cond_out
    body_call_node = make_node(
        body_graph,
        [*loop_var_names_in, *additional_inputs],
        loop_var_names_out,
        domain=g.local_domain,
    )
    cond_call_node = make_node(
        cond_graph,
        [*loop_var_names_out, *additional_inputs],
        [cond_out_name],
        domain=g.local_domain,
    )
    body = make_graph(
        [body_call_node, cond_call_node],
        f"{name}_body",
        [
            mkv_typed(iter_name, TensorProto.INT64, []),
            mkv_typed(cond_in_name, TensorProto.BOOL, []),
            *[mkv(v) for v in loop_var_names_in],
        ],
        [mkv(cond_out_name), *[mkv(v) for v in loop_var_names_out]],
    )

    # Compute initial loop condition in the outer graph.
    init_cond_name = g.unique_name(f"{name}_init_cond")
    g.make_node(
        cond_graph,
        [*loop_vars, *additional_inputs],
        [init_cond_name],
        domain=g.local_domain,
        name=f"{name}_init_cond",
    )
    g.set_type(init_cond_name, TensorProto.BOOL)
    g.set_shape(init_cond_name, tuple())

    # Use INT64_MAX as the trip count (effectively unbounded).
    int64_max_name = g.unique_name(f"{name}_int64_max")
    g.make_node(
        "Constant",
        [],
        [int64_max_name],
        value_int=int(np.iinfo(np.int64).max),
        name=f"{name}_int64_max",
    )
    g.set_type(int64_max_name, TensorProto.INT64)
    g.set_shape(int64_max_name, tuple())

    g.make_node(
        "Loop", [int64_max_name, init_cond_name, *loop_vars], outputs, name=name, body=body
    )
    return outputs


def aten_masked_scatter(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    mask: T,
    updates: T,
    name: str = "masked_scatter",
) -> T:
    """Scatters updates into the broadcasted input at true mask positions."""
    assert g.has_rank(x), f"missing rank for {x!r}{g.get_debug_msg()}"
    assert g.has_rank(mask), f"missing rank for {mask!r}{g.get_debug_msg()}"

    rkx = g.get_rank(x)
    rkm = g.get_rank(mask)
    if rkx < rkm:
        x = g.op.UnsqueezeAnyOpset(x, np.arange(rkm - rkx, dtype=np.int64), name=name)
    elif rkm < rkx:
        mask = g.op.UnsqueezeAnyOpset(mask, np.arange(rkx - rkm, dtype=np.int64), name=name)

    shape_x = g.op.Shape(x, name=name)
    shape_mask = g.op.Shape(mask, name=name)
    # A singleton dimension can also broadcast to zero, so Max would be incorrect.
    new_shape = g.op.Where(g.op.Equal(shape_x, g.ONE, name=name), shape_mask, shape_x, name=name)
    x = g.op.Expand(x, new_shape, name=name)
    mask = g.op.Expand(mask, new_shape, name=name)
    flat_x = g.op.Reshape(x, g.MINUS_ONE, name=name)
    flat_mask = g.op.Reshape(mask, g.MINUS_ONE, name=name)

    non_zero = g.op.SqueezeAnyOpset(g.op.NonZero(flat_mask, name=name), g.ZERO, name=name)

    flat_updates = g.op.Slice(
        g.op.Reshape(updates, g.MINUS_ONE, name=name),
        g.ZERO,
        g.op.UnsqueezeAnyOpset(g.op.Size(non_zero, name=name), g.ZERO, name=name),
        g.ZERO,
        name=name,
    )
    flat_x_scat = g.op.ScatterElements(flat_x, non_zero, flat_updates, name=name)
    reshape_attrs = {"allowzero": 1} if g.main_opset >= 14 else {}
    res = g.op.Reshape(
        flat_x_scat, g.op.Shape(x, name=name), name=name, outputs=outputs, **reshape_attrs
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_scatter_add(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    src: T,
    name: str = "scatter_add",
) -> T:
    """scatter_add"""
    assert isinstance(
        dim, int
    ), f"scatter_add not implemented if type(dim)={type(dim)}{g.get_debug_msg()}"
    if g.main_opset < 13:
        # reduction is not available for opset < 13
        raise FunctionNotFoundError(
            f"reduction='add' not available in opset {g.main_opset}{g.get_debug_msg()}"
        )
    res = g.op.ScatterElements(
        x, index, src, axis=dim, reduction="add", name=name, outputs=outputs
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_scatter_add_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    src: T,
    name: str = "scatter_add_",
) -> T:
    """``scatter_add_``"""
    return aten_scatter_add(g, sts, outputs, x, dim, index, src=src, name=name)


def aten_scatter_reduce_two(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    src: T,
    reduce: str,
    include_self: bool = True,
    name: str = "scatter_reduce_two",
):
    """scatter_reduce.two"""
    assert (
        reduce != "mean"
    ), f"scatter_reduce_two not implemented for reduce={reduce!r}{g.get_debug_msg()}"
    assert g.has_rank(x), f"rank of {x!r} is expected{g.get_debug_msg()}"
    reduce_mode = {"sum": "add", "prod": "mul", "amin": "min", "amax": "max"}
    onnx_reduce = reduce_mode[reduce]
    is_scalar = g.get_rank(x) == 0
    original_type = g.get_type(x)
    cast_reduction = original_type in {TensorProto.FLOAT16, TensorProto.BFLOAT16}
    outputs_scatter = None if is_scalar or cast_reduction else outputs

    if is_scalar:
        x = g.op.Reshape(x, g.MINUS_ONE, name=name)
        index = g.op.Reshape(index, g.MINUS_ONE, name=name)
        src = g.op.Reshape(src, g.MINUS_ONE, name=name)

    if cast_reduction:
        x = g.op.Cast(x, to=TensorProto.FLOAT, name=name)
        src = g.op.Cast(src, to=TensorProto.FLOAT, name=name)

    if not include_self:
        # onnx does not support this case so we need to modify x first.
        assert g.has_type(src), f"Missing type for {src!r}{g.get_debug_msg()}"
        itype = g.get_type(src)
        dtype = tensor_dtype_to_np_dtype(itype)
        if onnx_reduce == "max":
            value = onh.from_array(np.array([type_info(itype, "min")], dtype=dtype))
            reduction_init = "min"
        elif onnx_reduce == "min":
            value = onh.from_array(np.array([type_info(itype, "max")], dtype=dtype))
            reduction_init = "max"
        elif onnx_reduce == "add":
            value = onh.from_array(np.array([0], dtype=dtype))
            reduction_init = "none"
        elif onnx_reduce == "mul":
            value = onh.from_array(np.array([1], dtype=dtype))
            reduction_init = "none"
        else:
            raise AssertionError(
                f"onnx_reduce={onnx_reduce!r} not implemented yet{g.get_debug_msg()}"
            )

        cst = g.op.ConstantOfShape(g.op.Shape(src, name=name), value=value, name=name)
        x = g.op.ScatterElements(x, index, cst, axis=dim, reduction=reduction_init, name=name)

    result = g.op.ScatterElements(
        x, index, src, axis=dim, reduction=onnx_reduce, name=name, outputs=outputs_scatter
    )

    if is_scalar:
        result = g.op.Squeeze(result, name=name, outputs=None if cast_reduction else outputs)
    if cast_reduction:
        result = g.op.Cast(result, to=original_type, name=name, outputs=outputs)
    if not sts:
        if not is_scalar:
            set_type_shape_unary_op(g, result, x)
    return result


def aten_scatter_reduce__two(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    src: T,
    reduce: str,
    include_self: bool = True,
    name: str = "scatter_reduce__two",
):
    """``scatter_reduce_.two``"""
    return aten_scatter_reduce_two(
        g,
        sts,
        outputs,
        x,
        dim,
        index,
        src=src,
        reduce=reduce,
        include_self=include_self,
        name=name,
    )


def aten_scatter_src(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    src: T,
    name: str = "scatter_src",
) -> T:
    """scatter_src"""
    assert isinstance(
        dim, int
    ), f"scatter_src not implemented if type(dim)={type(dim)}{g.get_debug_msg()}"
    if g.main_opset < 13:
        # reduction is not available for opset < 13
        raise FunctionNotFoundError(
            f"reduction='add' not available in opset {g.main_opset}{g.get_debug_msg()}"
        )
    res = g.op.ScatterElements(
        x, index, src, axis=dim, reduction="none", name=name, outputs=outputs
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_scatter__src(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: T,
    src: T,
    name: str = "scatter__src",
) -> T:
    """``scatter__src``"""
    return aten_scatter_src(g, sts, outputs, x, dim, index, src=src, name=name)


def aten_relu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "relu",
) -> T:
    "relu"
    assert not inplace, f"inplace computation is not allowed with onnx{g.get_debug_msg()}"
    res = g.op.Relu(x, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_relu_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "relu_",
) -> T:
    "`relu_`, inplace modifications are not allowed, we assume they were removed"
    assert isinstance(inplace, bool), f"wrong type for inplace{g.get_debug_msg()}"
    return aten_relu(g, sts, outputs, x, inplace, name=name)


def aten_relu6(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "relu6",
) -> T:
    "relu6 — clamps inputs to [0, 6]"
    assert not inplace, f"inplace computation is not allowed with onnx{g.get_debug_msg()}"
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    res = g.op.Clip(
        x, np.array([0.0], dtype=dtype), np.array([6.0], dtype=dtype), name=name, outputs=outputs
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_rrelu_with_noise_backward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    x: T,
    noise: T,
    lower: float,
    upper: float,
    training: bool,
    self_is_result: bool,
    name: str = "rrelu_with_noise_backward",
) -> T:
    "rrelu"
    assert not training, f"Not implemented if training is True{g.get_debug_msg()}"

    # if training and upper - lower > 1e-6:
    #     return grad_output.mul(noise)
    negative_slope = (lower + upper) / 2
    return aten_leaky_relu_backward(
        g, sts, outputs, grad_output, x, negative_slope, self_is_result, name=name
    )


def aten_remainder(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    other: T,
    name="remainder",
) -> T:
    """mod"""

    # a - a.div(b, rounding_mode="floor") * b
    if isinstance(other, (int, float)):
        itype = _get_input_type(g, x, python_default=True)
        assert itype is not None, f"Unable to guess type for {x!r}{g.get_debug_msg()}"
        x, other = prepare_inputs_homogeneous_operator(g, x, other, force_type=itype)
        res = g.op.Mod(x, other, name=name, outputs=outputs)
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    # rounded_quotient = g.op.Floor(g.op.Div(self, other))
    # return op.Sub(self, op.Mul(rounded_quotient, other))
    x, other = prepare_inputs_homogeneous_operator(g, x, other)
    itype = g.get_type(x)
    if itype in {
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
    }:
        # This does not work for negative values.
        # res = g.op.Mod(x, other, name=name, outputs=outputs, fmod=1)

        rounded_quotient = g.op.Floor(g.op.Div(x, other, name=name), name=name)
        res = g.op.Sub(
            x, g.op.Mul(rounded_quotient, other, name=name), outputs=outputs, name=name
        )
    else:
        res = g.op.Mod(x, other, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_remainder_Scalar(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, other: T
) -> T:
    """mod"""
    return aten_remainder(g, sts, outputs, x, other, name="remainder_Scalar")


def aten_remainder_Tensor(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, other: T
) -> T:
    """mod"""
    return aten_remainder(g, sts, outputs, x, other, name="remainder_Tensor")


def aten_remainder_Scalar_Tensor(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, other: T
) -> T:
    """mod"""
    return aten_remainder(g, sts, outputs, x, other, name="remainder_Scalar_Tensor")


def aten_repeat(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    repeats: T,
    name: str = "repeat",
) -> T:
    "repeat"
    assert isinstance(repeats, (tuple, list))
    if all_int(repeats) and g.has_rank(x):
        if set(repeats) == {1}:
            rk = g.get_rank(x)
            if rk == len(repeats):
                # identity
                return g.op.Identity(x, name=name, outputs=outputs)
            assert rk < len(repeats), (
                f"inconsistencies between rank and repeats, "
                f"rank({x!r})={rk} and repeats={repeats}{g.get_debug_msg()}"
            )
            return g.op.UnsqueezeAnyOpset(
                x, np.arange(len(repeats) - rk).astype(np.int64), name=name, outputs=outputs
            )
        irep = np.array(repeats, dtype=np.int64)
    elif g.is_dynamic_shape(repeats):
        # repeats is like a shape
        irep = g.make_shape_from_results(repeats)
    else:
        raise RuntimeError(f"repeat not implemented for repeats={repeats}{g.get_debug_msg()}")
    if g.get_rank(x) != len(repeats):
        assert g.get_rank(x) < len(repeats), (
            f"Unexpected rank {g.get_rank(x)} for x={x!r}, repeats={repeats}"
            f"{g.get_debug_msg()}"
        )
        expanded = g.op.UnsqueezeAnyOpset(
            x, np.arange(len(repeats) - g.get_rank(x)).astype(np.int64), name=name
        )
    else:
        expanded = x
    res = g.op.Tile(expanded, irep, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x) and all_int(repeats):
            shape = g.get_shape(x)
            if len(shape) == len(repeats):
                new_shape = np.array(shape) * irep
                g.set_shape(res, tuple(map(int, new_shape)))
            else:
                g.set_rank(res, len(repeats))
        else:
            g.set_rank(res, len(repeats))
    return res


def aten_repeat_interleave(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    repeats: Optional[Union[T, List[int]]] = None,
    dim: Optional[int] = None,
    output_size: Optional[Tuple[int, ...]] = None,
    name: str = "repeat_interleave",
) -> T:
    """
    repeat_interleave

    if `repeats` is an integer, then repeat_interleave
    is just a repeat in the other dimension and a reshape.

    .. runpython::
        :showcode:

        import torch

        x = torch.tensor([[0, 1, 2], [3, 4, 5]])
        x.repeat_interleave(2, dim=0)

    is equivalent to:

    .. runpython::
        :showcode:

        import torch

        x = torch.tensor([[0, 1, 2], [3, 4, 5]])
        x.repeat((1, 2)).reshape((-1, x.shape[1]))

    When `repeats` is a tensor, each line is multiplied
    by a different number and this strategy no longer works.
    There are multiple strategies. Here is one.

    .. runpython::
        :showcode:

        import torch

        x = torch.tensor([[0, 1, 2], [3, 4, 5]])
        times = torch.tensor([2, 3], dtype=torch.int64)
        y = x.repeat_interleave(times, dim=0)
        print("repeat_interleave")
        print(y)

        ci = times.cumsum(dim=0)
        rows = torch.arange(ci[-1], dtype=torch.int64) < ci.reshape((-1, 1))
        srows = times.shape[0] - rows.to(torch.int64).sum(axis=0)
        indices = srows.reshape((-1, ))
        print("decomposed")
        print(x[indices, :])
    """
    assert dim is None or isinstance(dim, int), f"dim={dim} is not an integer{g.get_debug_msg()}"
    assert (
        output_size is None
    ), f"Not implemented when output_size={output_size} is not None{g.get_debug_msg()}"
    assert g.has_rank(x), f"Rank for x={x!r} is needed{g.get_debug_msg()}"
    rkx = g.get_rank(x)

    if isinstance(dim, int) and isinstance(repeats, int) and repeats is not None:
        name = f"{name}_int"
        pos_dim = (dim + rkx) % rkx
        unsqueezed = g.op.UnsqueezeAnyOpset(x, np.array([pos_dim + 1], dtype=np.int64), name=name)
        onehot = np.ones((rkx + 1,), dtype=np.int64)
        onehot[pos_dim + 1] = repeats
        tiled = g.op.Expand(unsqueezed, onehot, name=name)

        if dim < -1:
            dim += rkx
        res = aten_flatten(
            g,
            sts,
            outputs,
            tiled,
            -2 if dim == -1 else dim,
            -1 if dim == -1 else (dim + 1),
            name=name,
        )
        if not sts:
            g.set_type(res, g.get_type(x))
            g.set_rank(res, rkx)
        return res

    if repeats is None:
        repeats = x
        x = g.op.Range(
            g.ZERO_NO_DIM,
            g.op.SqueezeAnyOpset(g.op.Shape(x, start=-1, name=name), g.ZERO, name=name),
            g.ONE_NO_DIM,
            name=name,
        )

    if (dim is None or isinstance(dim, int)) and dim in (0, None):
        assert g.has_rank(x), f"x={x!r} must have a known rank{g.get_debug_msg()}"
        rkx = g.get_rank(x)
        assert g.has_rank(
            repeats
        ), f"repeats {repeats!r} has not rank, it must be a 1D tensor{g.get_debug_msg()}"
        rkr = g.get_rank(repeats)
        if rkr == 0:
            # This is an integer. This is equivalent to the first case.
            name = f"{name}_intsym"
            pos_dim = (dim + rkx) % rkx
            unsqueezed = g.op.UnsqueezeAnyOpset(
                x, np.array([pos_dim + 1], dtype=np.int64), name=name
            )
            onehot = g.op.Concat(
                np.ones((pos_dim + 1,), dtype=np.int64),
                g.op.UnsqueezeAnyOpset(repeats, g.ZERO, name=name),
                np.ones((rkx - pos_dim - 1), dtype=np.int64),
                axis=0,
                name=name,
            )
            tiled = g.op.Expand(unsqueezed, onehot, name=name)

            if dim < -1:
                dim += rkx
            res = aten_flatten(
                g,
                sts,
                outputs,
                tiled,
                -2 if dim == -1 else dim,
                -1 if dim == -1 else (dim + 1),
                name=name,
            )
            if not sts:
                g.set_type(res, g.get_type(x))
                g.set_rank(res, rkx)
            return res

        assert rkr == 1, f"rank(repeats)={rkr}, repeats must be a 1D tensor{g.get_debug_msg()}"
        name = f"{name}_T"

        if dim is None:
            # flatten
            x = g.op.Reshape(x, g.MINUS_ONE, name=name)
            rk = 1
        else:
            rk = rkx

        if rk > 2:
            shape_x0 = g.op.Shape(x, start=0, end=1, name=name)
            shape_x = g.op.Shape(x, start=1, name=name)
            x = g.op.Reshape(x, g.op.Concat(shape_x0, g.MINUS_ONE, axis=0, name=name), name=name)
        elif rk == 1:
            shape_x0 = None
            shape_x = None
            x = g.op.Reshape(x, np.array([-1, 1], dtype=np.int64), name=name)
        else:
            assert rk == 2, f"rank({x!r})={rk} not implemented for repeat_interleave"

        # ci = times.cumsum(dim=0)
        # rows = torch.arange(ci[-1], dtype=torch.int64) < ci.reshape((-1, 1))
        # srows = times.shape[0] - rows.to(torch.int64).sum(axis=0)
        # indices = srows.reshape((-1, ))
        # print(x[indices, :])
        ci = g.op.CumSum(repeats, g.ZERO, name=name)
        last_ci = g.op.Gather(ci, g.MINUS_ONE, name=name)
        trange = g.op.Range(
            g.ZERO_NO_DIM,
            g.op.SqueezeAnyOpset(last_ci, g.ZERO, name=name),
            g.ONE_NO_DIM,
            name=name,
        )
        rows = g.op.Less(trange, g.op.UnsqueezeAnyOpset(ci, g.MINUS_ONE, name=name), name=name)
        g.set_rank(rows, 2)
        srows = g.op.Sub(
            g.op.Shape(x, start=0, end=1, name=name),
            g.op.ReduceSumAnyOpset(
                g.op.Cast(rows, to=TensorProto.INT64, name=name), g.ZERO, name=name
            ),
            name=name,
        )
        indices = g.op.Reshape(srows, g.MINUS_ONE, name=name)
        if rk == 2:
            res = g.op.GatherND(
                x,
                g.op.UnsqueezeAnyOpset(indices, g.MINUS_ONE, name=name),
                name=name,
                outputs=outputs,
            )
        else:
            temp = g.op.GatherND(
                x, g.op.UnsqueezeAnyOpset(indices, g.MINUS_ONE, name=name), name=name
            )
            res = g.op.Reshape(
                temp,
                (
                    g.op.Concat(g.MINUS_ONE, shape_x, name=name, axis=0)
                    if shape_x
                    else g.MINUS_ONE
                ),
                name=name,
                outputs=outputs,
            )

        if not sts:
            g.set_type(res, g.get_type(x))
            g.set_rank(res, g.get_rank(x))
            if g.has_shape(x):
                ishape = g.get_shape(x)
                u = g.unique_dimension_name(f"repeat_interleave_{repeats}")
                g.set_shape(res, (u, *ishape[1:]))
        return res

    raise NotImplementedError(
        f"Not Implemented for x={x!r}, repeats={repeats!r}, dim={dim!r}, "
        f"output_size={output_size!r}{g.get_debug_msg()}"
    )


def aten_repeat_interleave_self_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    repeats: List[int],
    dim: Optional[int] = None,
    output_size: Optional[Tuple[int, ...]] = None,
    name: str = "repeat_interleave_self_int",
) -> T:
    "repeat_interleave_self_int"
    return aten_repeat_interleave(g, sts, outputs, x, repeats, dim, output_size, name=name)


def aten_repeat_interleave_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    repeats: Optional[T] = None,
    dim: Optional[int] = None,
    output_size: Optional[Tuple[int, ...]] = None,
    name: str = "repeat_interleave_Tensor",
) -> T:
    "repeat_interleave_Tensor"
    return aten_repeat_interleave(g, sts, outputs, x, repeats, dim, output_size, name=name)


def aten_repeat_interleave_self_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    repeats: Optional[T] = None,
    dim: Optional[int] = None,
    output_size: Optional[Tuple[int, ...]] = None,
    name: str = "repeat_interleave_self_Tensor",
) -> T:
    "repeat_interleave_self_Tensor"
    return aten_repeat_interleave(g, sts, outputs, x, repeats, dim, output_size, name=name)


def aten_roll(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    shifts: List[int],
    dims: List[int],
    name: str = "roll",
) -> T:
    "roll"
    if isinstance(dims, int):
        dims = [dims]
    if isinstance(shifts, int):
        shifts = [shifts]
    assert isinstance(shifts, list) and isinstance(
        dims, list
    ), f"Unexpected values for shifts={shifts} and dims={dims}{g.get_debug_msg()}"
    assert len(shifts) == len(
        dims
    ), f"Unexpected values for shifts={shifts} and dims={dims}{g.get_debug_msg()}"

    shape_x = g.get_shape(x) if g.has_shape(x) else None
    shape_xx = None

    result = x
    for i in range(len(shifts)):
        if shifts[i] == 0:
            continue

        shapes = []
        if shape_x is not None and is_static_dimension(shape_x[dims[i]]):
            end = np.array([shape_x[dims[i]]], dtype=np.int64)
        else:
            if shape_xx is None:
                shape_xx = g.op.Shape(x, name=name)
            end = g.op.Gather(shape_xx, np.array([dims[i]], dtype=np.int64), name=name)

        axis = np.array([dims[i]], dtype=np.int64)

        # first part
        shape = g.op.Slice(result, np.array([-shifts[i]], dtype=np.int64), end, axis, name=name)
        shapes.append(shape)
        # second part
        shape = g.op.Slice(
            result, g.ZERO, np.array([-shifts[i]], dtype=np.int64), axis, name=name
        )
        shapes.append(shape)

        result = g.op.Concat(*shapes, axis=dims[i], name=name)
        g.set_type(result, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(result, g.get_shape(x))

    return g.op.Identity(result, name=name, outputs=outputs)


def aten_rot90(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    k: int = 1,
    dims: Optional[List[int]] = None,
    name: str = "rot90",
) -> T:
    """Rotates a tensor by 90 degrees in the plane defined by dims."""
    if dims is None:
        dims = [0, 1]
    k = k % 4
    if k == 0:
        res = g.op.Identity(x, outputs=outputs, name=name)
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    dim0, dim1 = dims[0], dims[1]
    rank = g.rank(x)
    # Normalize negative dimension indices.
    if dim0 < 0:
        dim0 = dim0 + rank
    if dim1 < 0:
        dim1 = dim1 + rank

    cst_neg1 = np.array([-1], dtype=np.int64)
    cst_int64_min = np.array([_INT64_MIN], dtype=np.int64)

    if k == 2:
        # flip along dim0 then flip along dim1
        flipped0 = g.op.Slice(
            x, cst_neg1, cst_int64_min, np.array([dim0], dtype=np.int64), cst_neg1, name=name
        )
        g.set_type(flipped0, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(flipped0, g.get_shape(x))
        elif g.has_rank(x):
            g.set_rank(flipped0, rank)
        res = g.op.Slice(
            flipped0,
            cst_neg1,
            cst_int64_min,
            np.array([dim1], dtype=np.int64),
            cst_neg1,
            outputs=outputs,
            name=name,
        )
        if not sts:
            set_type_shape_unary_op(g, res, x)
        return res

    if k == 1:
        # flip along dim1, then transpose dim0 <-> dim1
        flipped = g.op.Slice(
            x, cst_neg1, cst_int64_min, np.array([dim1], dtype=np.int64), cst_neg1, name=name
        )
        g.set_type(flipped, g.get_type(x))
        if g.has_shape(x):
            g.set_shape(flipped, g.get_shape(x))
        elif g.has_rank(x):
            g.set_rank(flipped, rank)
        perm = list(range(rank))
        perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
        res = g.op.Transpose(flipped, perm=perm, outputs=outputs, name=name)
    else:
        # k == 3: transpose dim0 <-> dim1, then flip along dim1
        perm = list(range(rank))
        perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
        transposed = g.op.Transpose(x, perm=perm, name=name)
        g.set_type(transposed, g.get_type(x))
        if g.has_shape(x):
            shape = list(g.get_shape(x))
            shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
            g.set_shape(transposed, tuple(shape))
        elif g.has_rank(x):
            g.set_rank(transposed, rank)
        res = g.op.Slice(
            transposed,
            cst_neg1,
            cst_int64_min,
            np.array([dim1], dtype=np.int64),
            cst_neg1,
            outputs=outputs,
            name=name,
        )

    if not sts:
        g.set_type(outputs[0], g.get_type(x))
        if g.has_shape(x):
            shape = list(g.get_shape(x))
            shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
            g.set_shape(outputs[0], tuple(shape))
        elif g.has_rank(x):
            g.set_rank(outputs[0], rank)
    return res


def aten_round(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "round"
    res = g.make_node("Round", [x], outputs, name="round")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_rsqrt(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "rqsrt"
    ext = g.make_node("Sqrt", [x], name="rsqrt")
    res = g.op.Reciprocal(ext, outputs=outputs, name="rsqrt")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_rsub(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: float = 1,
) -> T:
    "rsub"
    assert alpha == 1, f"Not implemented with alpha={alpha}"
    return aten_sub(g, sts, outputs, y, x, name="rsub")


def aten_rsub_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: float = 1,
) -> T:
    "rsub"
    assert alpha == 1, f"Not implemented with alpha={alpha}"
    return aten_sub(g, sts, outputs, y, x, name="rsub_Scalar")


def aten_scalar_tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    s: float,
    dtype: Optional[int] = None,
    layout: str = "",
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    name: str = "scalar_tensor",
) -> T:
    """constant"""
    assert layout in (None, g.torch.strided), (
        f"scalar_tensor: not implemented for layout={layout!r}, s={s}, "
        f"dtype={dtype}{g.get_debug_msg()}"
    )
    assert pin_memory in (None, False), (
        f"scalar_tensor: not implemented for pin_memory={pin_memory!r}, s={s}"
        f"{g.get_debug_msg()}"
    )

    if isinstance(s, str):
        # a scalar is turned into a tensor which should already be the case.
        if dtype is None:
            return g.op.Identity(s, outputs=outputs, name=name)
        # We need to cast.
        itype = torch_dtype_to_onnx_dtype(dtype)
        return g.op.Cast(s, to=itype, outputs=outputs, name=name)

    assert isinstance(s, (float, int)), (
        f"scalar_tensor: not implemented for type(s)={type(s)!r}, s={s!r}, "
        f"type(s)={type(s)}{g.get_debug_msg()}"
    )
    if dtype is None:
        if g.has_type(outputs[0]):
            dtype = tensor_dtype_to_np_dtype(g.get_type(outputs[0]))
        else:
            np_dtype = np.float32  # if isinstance(s, float) else np.int64
    else:
        np_dtype = tensor_dtype_to_np_dtype(torch_dtype_to_onnx_dtype(dtype))
    return g.op.Identity(np.array(s, dtype=np_dtype), outputs=outputs, name=name)


def aten_select_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: int,
    name: str = "select_int",
) -> T:
    "gather"
    return aten_select_copy_int(g, sts, outputs, x, dim=dim, index=index, name=name)


def aten_select_copy_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    index: int,
    name: str = "select_copy_int",
) -> T:
    "gather"
    assert isinstance(dim, int), f"Unexpected type {type(dim)} for dim{g.get_debug_msg()}"
    assert isinstance(index, int), f"Unexpected type {type(index)} for dim{g.get_debug_msg()}"
    res = g.op.Gather(x, np.array(index, dtype=np.int64), axis=dim, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = g.get_shape(x)
            if dim < 0:
                dim += len(shape)
            assert dim < len(shape), f"shape is {shape}, dim is {dim}{g.get_debug_msg()}"
            new_shape = [s for i, s in enumerate(shape) if i != dim]
            g.set_shape(res, tuple(new_shape))
        else:
            g.get_rank(res, g.get_rank(x) - 1)
    return res


def aten_select_scatter(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    src: T,
    dim: int,
    index: int,
    name: str = "select_scatter",
) -> T:
    """scatter elements"""
    assert isinstance(
        index, int
    ), f"select_scatter not implemented for index={index!r}{g.get_debug_msg()}"
    assert isinstance(
        dim, int
    ), f"Unexpected value for dim={dim!r} type is {type(dim)}{g.get_debug_msg()}"
    dima = np.array([dim], dtype=np.int64)
    update = g.op.Unsqueeze(src, axes=dima, name=name)
    # Change index rank to the same as 'update' [2,1,4]
    indices = g.op.Expand(
        np.array([index], dtype=np.int64), g.op.Shape(update, name=name), name=name
    )
    res = g.op.ScatterElements(
        x, indices, update, axis=dim, reduction="none", name=name, outputs=outputs
    )
    if not sts:
        g.set_type(res, g.get_type(x))
    return res


def aten_selu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
) -> T:
    "relu"
    assert not inplace, f"inplace computation is not allowed with onnx{g.get_debug_msg()}"
    res = g.op.Selu(x, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten__set_grad_enabled(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], enable: bool
) -> T:
    """
    Returns the function returns a dummy which will be removed
    after the graph is created.
    """
    assert isinstance(enable, bool), f"Unexpected type for enable={enable!r}{g.get_debug_msg()}"
    return g.make_node("Constant", [], value_ints=[1], name="_set_grad_enabled")


def aten_setitem(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: Tuple[Any, ...],
    values: T,
    name: str = "setitem",
) -> T:
    "setitem"

    # Handle mask (boolean tensor) indexing: x[mask] = values
    if (
        isinstance(indices, str)
        and g.has_type(indices)
        and g.get_type(indices) == TensorProto.BOOL
    ):
        name = f"{name}_mask"
        assert g.has_type(x), f"Missing type for x={x!r}{g.get_debug_msg()}"
        itype = g.get_type(x)
        assert g.has_rank(x) and g.has_rank(
            indices
        ), f"Missing rank for x={x!r} or mask={indices!r}{g.get_debug_msg()}"
        rkx, rki = g.get_rank(x), g.get_rank(indices)
        assert rki <= rkx, f"Unexpected ranks rk(x)={rkx}, rk(mask)={rki}{g.get_debug_msg()}"
        scalar = isinstance(values, (int, float, bool))
        if scalar or rki == 0 or (g.has_rank(values) and g.get_rank(values) == 0):
            mask = indices
            if rki < rkx:
                mask = g.op.UnsqueezeAnyOpset(
                    mask, np.arange(rki, rkx, dtype=np.int64), name=name
                )
            updates = (
                np.array(values, dtype=tensor_dtype_to_np_dtype(itype)) if scalar else values
            )
            res = g.op.Where(mask, updates, x, outputs=outputs, name=name)
        else:
            # Each mask coordinate selects a slice with shape x.shape[rki:].
            coordinates = g.op.Transpose(g.op.NonZero(indices, name=name), perm=[1, 0], name=name)
            selection_shape = g.op.Gather(g.op.Shape(coordinates, name=name), g.ZERO, name=name)
            if rki < rkx:
                suffix = g.op.Gather(
                    g.op.Shape(x, name=name), np.arange(rki, rkx, dtype=np.int64), name=name
                )
                selection_shape = g.op.Concat(selection_shape, suffix, axis=0, name=name)
            # PyTorch assignment discards extra leading singleton dimensions.
            selection_rank = 1 + rkx - rki
            if g.has_rank(values) and g.get_rank(values) > selection_rank:
                values = g.op.SqueezeAnyOpset(
                    values,
                    np.arange(g.get_rank(values) - selection_rank, dtype=np.int64),
                    name=name,
                )
            res = g.op.ScatterND(
                x,
                coordinates,
                g.op.Expand(values, selection_shape, name=name),
                outputs=outputs,
                name=name,
            )
        if not sts:
            g.set_type(res, itype)
            if g.has_shape(x):
                g.set_shape(res, g.get_shape(x))
            elif g.has_rank(x):
                g.set_rank(res, g.get_rank(x))
        return res

    # dealing with ellipsis
    if (
        isinstance(indices, tuple)
        and len(indices) == 2
        and indices[0] is Ellipsis
        and isinstance(indices[1], (slice, int, str))
    ):
        assert g.has_rank(x), f"Missing rank for x{g.get_debug_msg()}"
        indices = [*([None] * (g.get_rank(x) - 1)), indices[1]]
    elif (
        isinstance(indices, tuple)
        and len(indices) == 2
        and indices[1] is Ellipsis
        and isinstance(indices[0], (int, str, slice))
    ):
        assert g.has_rank(x), f"Missing rank for x{g.get_debug_msg()}"
        indices = [indices[0], *([None] * (g.get_rank(x) - 1))]

    # Convert scalar values to a 0-dim constant tensor so they can be broadcast.
    if isinstance(values, (int, float, bool)):
        assert g.has_type(x), f"Missing type for x={x!r}{g.get_debug_msg()}"
        itype = g.get_type(x)
        np_val = np.array(values, dtype=tensor_dtype_to_np_dtype(itype))
        values = g.make_initializer(
            g.unique_name(f"{outputs[0]}_val"), np_val, source="aten_setitem"
        )
        g.set_type(values, itype)
        g.set_shape(values, tuple())

    # Normalize a bare slice into a list so the len() check below works.
    if isinstance(indices, slice):
        indices = [indices]

    # A full slice replaces every element, with the destination shape and dtype.
    if (
        isinstance(indices, (list, tuple))
        and indices
        and all(
            isinstance(index, slice)
            and index.start in (None, 0)
            and index.stop is None
            and index.step in (None, 1)
            for index in indices
        )
    ):
        itype = g.get_type(x)
        if g.get_type(values) != itype:
            values = g.op.Cast(values, to=itype, name=name)
        if g.has_rank(x) and g.has_rank(values) and g.get_rank(values) > g.get_rank(x):
            values = g.op.SqueezeAnyOpset(
                values, np.arange(g.get_rank(values) - g.get_rank(x), dtype=np.int64), name=name
            )
        return aten_expand_as(g, sts, outputs, values, x, name=name)

    if g.has_rank(x) and g.get_rank(x) == 1 and g.has_rank(values) and g.get_rank(values) == 1:
        # Uses concat, it might be applicable to other cases. To be improved.
        assert len(indices) == 1 and isinstance(indices[0], slice), (
            f"Unexpected type for indices {type(indices)}, value is {indices}"
            f"{g.get_debug_msg()}"
        )
        # When the slice endpoint is dynamic (e.g. p.item()), _getitem_slice
        # only records rank, not shape. Allow that case; if shape IS known, it
        # must not be (1,) unless x has the same shape (to avoid confusing a
        # single-element assignment with a range assignment).
        assert not g.has_shape(values) or (
            g.get_shape(values) != (1,)
            or (g.has_shape(x) and g.get_shape(x) == g.get_shape(values))
        ), (
            f"Not yet implemented when "
            f"shape(x)={g.get_shape(x) if g.has_shape(x) else '?'}, "
            f"shape(values)={g.get_shape(values) if g.has_shape(values) else '?'}"
            f"{g.get_debug_msg()}"
        )
        name = f"{name}_rk0"
        index = indices[0]
        assert index.step in (None, 1), (
            f"Not implemented when step != 1 (index={index}), step={index.step!r}"
            f"{g.get_debug_msg()}"
        )

        if isinstance(index.stop, int):
            stop = np.array([index.stop], dtype=np.int64)
        else:
            assert isinstance(index.stop, str), (
                f"unexpected type for index.stop {type(index.stop)}, index={index}"
                f"{g.get_debug_msg()}"
            )
            assert g.has_rank(index.stop) and g.get_rank(index.stop) == 0, (
                f"Unexpected rank for index.stop={index.stop!r}, "
                f"{g.get_rank(index.stop) if g.get_has_rank(index.stop) else '?'}"
                f"{g.get_debug_msg()}"
            )
            stop = g.op.UnsqueezeAnyOpset(index.stop, g.ZERO, name=name)
        if index.start in (0, None):
            res = g.op.Concat(
                values,
                g.op.Slice(x, stop, g.op.Shape(x, name=name), g.ZERO, name=name),
                axis=0,
                name=name,
                outputs=outputs,
            )
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res
        raise NotImplementedError(f"Not implemented yet when index={index}{g.get_debug_msg()}")

    # Handle x[..., index_1d] = values or x[index_1d, ...] = values using ScatterElements.
    # After ellipsis expansion, indices is a list where exactly one entry is a 1-D tensor
    # name (str) and all others are None.  Use ScatterElements along that axis.
    if isinstance(indices, (list, tuple)) and g.has_rank(x):
        non_none = [(i, idx) for i, idx in enumerate(indices) if idx is not None]
        if (
            len(non_none) == 1
            and isinstance(non_none[0][1], str)
            and g.has_rank(non_none[0][1])
            and g.get_rank(non_none[0][1]) == 1
            and len(indices) == g.get_rank(x)
        ):
            axis = non_none[0][0]
            tensor_idx = non_none[0][1]
            rank = g.get_rank(x)
            name = f"{name}_se"
            # target_shape = shape(x)[0:axis] + shape(tensor_idx) + shape(x)[axis+1:]
            # i.e. (D0, ..., D_{axis-1}, k, D_{axis+1}, ...) where k = len(tensor_idx)
            shape_parts = []
            if axis > 0:
                shape_parts.append(g.op.Shape(x, start=0, end=axis, name=name))
            shape_parts.append(g.op.Shape(tensor_idx, name=name))
            if axis < rank - 1:
                shape_parts.append(g.op.Shape(x, start=axis + 1, name=name))
            if len(shape_parts) == 1:
                target_shape = shape_parts[0]
            else:
                target_shape = g.op.Concat(*shape_parts, axis=0, name=name)
            # Reshape tensor_idx from (k,) to shape (1,...,1,k,1,...,1) for broadcasting
            # where -1 is at position `axis`
            new_shape_idx = np.array(
                [1 if j != axis else -1 for j in range(rank)], dtype=np.int64
            )
            idx_reshaped = g.op.Reshape(tensor_idx, new_shape_idx, name=name)
            idx_broadcast = g.op.Expand(idx_reshaped, target_shape, name=name)
            val_broadcast = g.op.Expand(values, target_shape, name=name)
            res = g.op.ScatterElements(
                x, idx_broadcast, val_broadcast, axis=axis, name=name, outputs=outputs
            )
            if not sts:
                set_type_shape_unary_op(g, res, x)
            return res

    # We use padding to implement this.
    name = f"{name}_pad"
    assert g.has_shape(values), (
        f"setitem is not implemented when shape is unknown for the values {values!r}"
        f"{g.get_debug_msg()}"
    )
    assert (
        g.has_rank(x) and isinstance(indices, (tuple, list)) and len(indices) == g.get_rank(x)
    ), (
        f"setitem is not implemented when indices={indices} and rank is unknown or not "
        f"equal to the number of indices{g.get_debug_msg()}"
    )

    # padding and broadcasting...
    padding_x_start = []
    padding_x_stop = []
    for axis, index in enumerate(indices):
        if index is None:
            padding_x_start.append(0)
            padding_x_stop.append(0)
            continue
        if isinstance(index, int):
            index = slice(index, None if index == -1 else index + 1)
        if isinstance(index, str):
            index = slice(index, g.op.Add(index, g.ONE_NO_DIM, name=name))
        assert isinstance(index, slice), (
            f"setitem is not implemented when index is not a slice "
            f"({type(index)}), indices={indices}{g.get_debug_msg()}"
        )
        assert index.step in {None, 0, 1}, (
            f"unsupported step={index.step}, setitem is not implemented "
            f"when index={index}{g.get_debug_msg()}"
        )

        def _d(name, axis=axis):
            return g.op.SqueezeAnyOpset(
                g.op.Shape(name, start=axis, end=axis + 1, name=name), g.ZERO, name=name
            )

        start = (
            0
            if index.start is None
            else (
                (
                    index.start
                    if index.start >= 0
                    else g.op.Add(_d(x), np.array(index.start, dtype=np.int64), name=name)
                )
                if isinstance(index.start, int)
                else g.op.Where(
                    g.op.GreaterOrEqual(index.start, g.ZERO_NO_DIM, name=name),
                    index.start,
                    g.op.Add(_d(x), index.start, name=name),
                )
            )
        )
        stop = (
            0
            if index.stop is None
            else (
                (
                    -index.stop
                    if index.stop < 0
                    else g.op.Sub(_d(x), np.array(index.stop, dtype=np.int64), name=name)
                )
                if isinstance(index.stop, int)
                else g.op.Where(
                    g.op.GreaterOrEqual(index.stop, g.ZERO_NO_DIM, name=name),
                    g.op.Sub(_d(x), index.stop, name=name),
                    g.op.Neg(index.stop, name=name),
                )
            )
        )
        padding_x_start.append(start)
        padding_x_stop.append(stop)

    rk_x = g.get_rank(x)
    rk_values = g.get_rank(values)
    if rk_values != rk_x or 1 in g.get_shape(values):
        # We need to expand the values first.
        assert rk_values <= rk_x, (
            f"setitem is not implemented when rank(x)={rk_x} < rank(values)={rk_values}"
            f"{g.get_debug_msg()}"
        )
        # padding values added
        if all(isinstance(i, int) for i in padding_x_start) and all(
            isinstance(i, int) for i in padding_x_stop
        ):
            padding_x_cst_added = (np.array(padding_x_start) + np.array(padding_x_stop)).astype(
                dtype=np.int64
            )
        else:
            padding_x_cst_added = g.op.Add(
                g.op.Concat(
                    *[
                        (
                            np.array([i], dtype=np.int64)
                            if isinstance(i, int)
                            else g.op.UnsqueezeAnyOpset(i, g.ZERO, name=name)
                        )
                        for i in padding_x_start
                    ],
                    axis=0,
                    name=name,
                ),
                g.op.Concat(
                    *[
                        (
                            np.array([i], dtype=np.int64)
                            if isinstance(i, int)
                            else g.op.UnsqueezeAnyOpset(i, g.ZERO, name=name)
                        )
                        for i in padding_x_stop
                    ],
                    axis=0,
                    name=name,
                ),
                name=name,
            )

        shape_values = g.op.Sub(g.op.Shape(x, name=name), padding_x_cst_added, name=name)
        values = g.op.Expand(values, shape_values, name=name)

    # padding values
    if all(isinstance(i, int) for i in padding_x_start) and all(
        isinstance(i, int) for i in padding_x_stop
    ):
        padding_x_cst = np.array(padding_x_start + padding_x_stop, dtype=np.int64)
    else:
        padding_x_cst = g.op.Concat(
            *[
                (
                    np.array([i], dtype=np.int64)
                    if isinstance(i, int)
                    else g.op.UnsqueezeAnyOpset(i, g.ZERO, name=name)
                )
                for i in [*padding_x_start, *padding_x_stop]
            ],
            axis=0,
            name=name,
        )

    padded_values = g.op.Pad(
        values, padding_x_cst, name=name, outputs=[g.unique_name(f"{values}_padded")]
    )
    set_type_shape_unary_op(g, padded_values, x)

    # Select updates directly: multiplying NaN or infinity by zero produces NaN.
    mask = g.op.Pad(
        g.op.ConstantOfShape(
            g.op.Shape(values, name=name),
            value=onh.from_array(np.array([True], dtype=np.bool_)),
            name=name,
        ),
        padding_x_cst,
        np.array(False, dtype=np.bool_),
        name=name,
        outputs=[g.unique_name(f"{x}_mask")],
    )
    g.set_type(mask, TensorProto.BOOL)
    g.set_rank(mask, g.get_rank(x))
    res = g.op.Where(mask, padded_values, x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_setitem_with_transformation(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: Tuple[Any, ...],
    transformations: Tuple[Tuple[str, Any], ...],
    name: str = "setitem_with_transformation",
) -> T:
    "setitem_with_transformation"
    _transformation_to_onnx_op = {"exp": "Exp", "sigmoid": "Sigmoid"}

    assert isinstance(
        indices, tuple
    ), f"Expected tuple for indices, got {type(indices)}{g.get_debug_msg()}"

    # Build starts/ends/axes for the ONNX Slice op from the slice tuple.
    starts: List[Any] = []
    ends: List[Any] = []
    axes: List[int] = []
    for axis, idx in enumerate(indices):
        if idx is None:
            continue
        assert isinstance(idx, slice), (
            f"Only slice indices are supported in setitem_with_transformation, "
            f"got {type(idx)} at axis {axis}{g.get_debug_msg()}"
        )
        s = 0 if idx.start is None else idx.start
        e = _INT64_MAX if idx.stop is None else idx.stop
        starts.append(s)
        ends.append(e)
        axes.append(axis)

    starts_t = np.array(starts, dtype=np.int64)
    ends_t = np.array(ends, dtype=np.int64)
    axes_t = np.array(axes, dtype=np.int64)

    # Extract the slice: sliced = x[indices]
    sliced = g.op.Slice(x, starts_t, ends_t, axes_t, name=name)
    if not sts:
        if g.has_type(x):
            g.set_type(sliced, g.get_type(x))
        if g.has_rank(x):
            g.set_rank(sliced, g.get_rank(x))

    # Apply each transformation in sequence.
    values = sliced
    for transform_name, transform_args in transformations:
        assert (
            not transform_args
        ), f"Arguments not supported for transformation {transform_name!r}{g.get_debug_msg()}"
        assert transform_name in _transformation_to_onnx_op, (
            f"Unsupported transformation {transform_name!r}, "
            f"supported: {sorted(_transformation_to_onnx_op)}{g.get_debug_msg()}"
        )
        onnx_op = _transformation_to_onnx_op[transform_name]
        new_values = getattr(g.op, onnx_op)(values, name=name)
        if not sts:
            if g.has_type(values):
                g.set_type(new_values, g.get_type(values))
            if g.has_rank(values):
                g.set_rank(new_values, g.get_rank(values))
        values = new_values

    # Write the transformed values back using setitem logic.
    return aten_setitem(g, sts, outputs, x, indices, values, name=name)


def aten_slice_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[int] = None,
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: Optional[int] = None,
    name: str = "slice_Tensor",
) -> T:
    "slice"
    assert isinstance(dim, int), f"aten_slice_Tensor not implemented for dim={dim!r}"
    if start is None and end is None and step in (None, 1) and dim in (None, 0):
        # This is unexpected.
        return g.op.Identity(x, outputs=outputs)

    if start in (None, 0) and end == 9223372036854775807 and dim is not None and step == 1:
        # One row or something like that.
        return g.op.Identity(x, outputs=outputs)

    assert start is None or isinstance(start, int) or g.is_dynamic_dimension(start), (
        f"aten_slice_Tensor not implemented for **start**={start!r}, "
        f"end={end!r}, dim={dim!r}, step={step!r} x={x!r}, shape(x)="
        f"{g.get_shape(x) if g.has_shape(x) else '?'}{g.get_debug_msg()}"
    )
    assert end is None or isinstance(end, int) or g.is_dynamic_dimension(end), (
        f"aten_slice_Tensor not implemented for start={start!r}, "
        f"**end**={end!r}, dim={dim!r}, x={x!r}, shape(x)="
        f"{g.get_shape(x) if g.has_shape(x) else '?'}{g.get_debug_msg()}"
    )
    assert step is None or isinstance(step, int), f"Not implemented for step={step!r}"
    # if end is None:
    #     end = start
    #     start = 0
    if start == 0 and end == 9223372036854775807 and step in {1, None}:
        # nothing to do
        return g.op.Identity(x, outputs=outputs)
    inputs = [
        g.get_dynamic_dimension(0 if start is None else start),
        g.get_dynamic_dimension(9223372036854775807 if end is None else end),
        np.array([dim], dtype=np.int64),
    ]
    if step is not None and step != 1:
        inputs.append(np.array([step], dtype=np.int64))
    res = g.op.Slice(x, *inputs, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if not g.has_rank(res):
            g.set_rank(res, g.get_rank(x))
    return res


def aten_slice_backward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    input_sizes: List[int],
    dim: int,
    start: int,
    end: int,
    step: int,
    name: str = "slice_backward",
) -> T:
    "slice backward"
    assert step == 1, f"slice_backward not implemented for step={step}{g.get_debug_msg()}"

    itype = g.get_type(grad_output)
    value = onh.from_array(np.array([0], dtype=tensor_dtype_to_np_dtype(itype)))

    inputs = []

    if g.has_shape(grad_output) and is_static_shape(g.get_shape(grad_output)):
        name_s = f"{name}_static"
        # static version
        shape = g.get_shape(grad_output)

        if isinstance(start, int):
            if start > 0:
                cst_shape = list(shape)
                cst_shape[dim] = start
                cst = g.op.ConstantOfShape(
                    np.array(cst_shape, dtype=np.int64), value=value, name=name_s
                )
                inputs.append(cst)
        else:
            name_s_ = f"{name_s}_2d"
            a_shape = g.op.Shape(grad_output, name=name_s_)
            cst_shape = g.op.ScatterElements(
                a_shape,
                np.array([dim], dtype=np.int64),
                g.op.Cast(start, to=TensorProto.INT64, name=name_s_),
                name=name_s_,
            )
            cst = g.op.ConstantOfShape(cst_shape, value=value, name=name_s_)
            inputs.append(cst)

        inputs.append(grad_output)

        if isinstance(end, int):
            if end is not None and end < 9223372036854775807:
                assert isinstance(input_sizes[dim], int), (
                    f"Not implemented for input_sizes={input_sizes}, "
                    f"end={end}{g.get_debug_msg()}"
                )
                cst_shape = list(shape)
                cst_shape[dim] = input_sizes[dim] - end
                cst = g.op.ConstantOfShape(
                    np.array(cst_shape, dtype=np.int64), value=value, name=name_s
                )
                inputs.append(cst)
        else:
            name_s_ = f"{name_s}_2d"
            a_shape = g.op.Shape(grad_output, name=name_s_)
            cst_shape = g.op.ScatterElements(
                a_shape,
                np.array([dim], dtype=np.int64),
                g.op.Sub(
                    (
                        np.array([input_sizes[dim]], dtype=np.int64)
                        if isinstance(input_sizes[dim], int)
                        else g.op.Cast(input_sizes[dim], to=TensorProto.INT64, name=name_s_)
                    ),
                    g.op.Cast(end, to=TensorProto.INT64, name=name_s_),
                    name=name_s_,
                ),
                name=name_s_,
            )
            cst = g.op.ConstantOfShape(cst_shape, value=value, name=name_s_)
            inputs.append(cst)

    else:
        name_d = f"{name}_dynamic"
        # dynamic version
        shape = g.op.Shape(grad_output, name=name_d)

        if isinstance(start, str) or start > 0:
            the_start = np.array([start], dtype=np.int64) if isinstance(start, int) else start
            cst_shape = g.op.ScatterElements(
                shape, np.array([dim], dtype=np.int64), the_start, axis=0, name=name
            )
            cst = g.op.ConstantOfShape(cst_shape, value=value, name=name_d)
            inputs.append(cst)

        inputs.append(grad_output)

        if isinstance(end, str) or (end is not None and end < 9223372036854775807):
            the_end = np.array([end], dtype=np.int64) if isinstance(end, int) else end
            new_dim = g.op.Sub(
                (
                    g.op.Cast(input_sizes[dim], to=TensorProto.INT64, name=name_d)
                    if isinstance(input_sizes[dim], str)
                    else np.array([input_sizes[dim]], dtype=np.int64)
                ),
                the_end,
                name=name_d,
            )
            cst_shape = g.op.ScatterElements(
                shape, np.array([dim], dtype=np.int64), new_dim, axis=0, name=name_d
            )
            cst = g.op.ConstantOfShape(cst_shape, value=value, name=name_d)
            inputs.append(cst)

    if len(inputs) > 1:
        res = g.op.Concat(*inputs, axis=dim, name=name, outputs=outputs)
    else:
        res = g.op.Identity(*inputs, outputs=outputs, name=name)

    if not sts:
        g.set_type(res, g.get_type(grad_output))
        g.set_shape(res, tuple(input_sizes))
    return res


def _aten_slice_scatter_static(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    src: T,
    dim: int = 0,
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: Optional[int] = None,
    name="slice_scatter_static",
) -> T:
    "slice scatter"
    assert g.has_shape(
        x
    ), f"This implementation only works if shape of {x!r} is known{g.get_debug_msg()}"
    # step 1
    assert (
        start is None or isinstance(start, int) or g.is_dynamic_dimension(start)
    ), f"slice_scatter not implemented for start={start}{g.get_debug_msg()}"
    assert (
        end is None or isinstance(end, int) or g.is_dynamic_dimension(end)
    ), f"slice_scatter not implemented for end={end}{g.get_debug_msg()}"
    assert step is None or is_static_dimension(
        step
    ), f"slice_scatter not implemented for end={step}{g.get_debug_msg()}"
    shape = g.get_shape(x)
    dim_shape = shape[dim]

    assert is_static_dimension(
        dim_shape
    ), f"slice_scatter not implemented when shape={shape}{g.get_debug_msg()}"

    if g.has_shape(src):
        shape_src = g.get_shape(src)
        if shape_src == shape and start == 0 and end == 9223372036854775807:
            # It is identity.
            return g.op.Identity(src, outputs=outputs, name=name)

    index_1 = np.arange(0, dim_shape)
    if (start is None or isinstance(start, int)) and (end is None or isinstance(end, int)):
        if end is None:
            index_2 = index_1[start::step]
        else:
            index_2 = index_1[start or 0 : end : step]
        index_2 = index_2.copy()
    else:
        index_2 = g.op.Slice(
            index_1,
            g.get_dynamic_dimension(start),
            (
                np.array([dim_shape], dtype=np.int64)
                if end is None
                else g.get_dynamic_dimension(end)
            ),
            g.ZERO,
            np.array([step or 1], dtype=np.int64),
            name=name,
        )

    # step 2

    resh = g.op.Reshape(index_2, np.array([-1, 1], dtype=np.int64), name=name)
    if dim == 0:
        res = g.op.ScatterND(x, resh, src, outputs=outputs, name=name)
    else:
        perm = list(range(g.get_rank(x)))
        perm[0], perm[dim] = perm[dim], perm[0]
        res = g.op.Transpose(
            g.op.ScatterND(
                g.op.Transpose(x, perm=perm, name=name),
                resh,
                g.op.Transpose(src, perm=perm, name=name),
                name=name,
            ),
            perm=perm,
            outputs=outputs,
            name=name,
        )

    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_shape(res, shape)
    return res


def _aten_slice_scatter_dynamic(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    src: T,
    dim: int = 0,
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: Optional[int] = None,
    name="slice_scatter_dynamic",
) -> T:
    "slice scatter"
    # step 1
    assert start is None or is_static_dimension(start) or g.is_dynamic_dimension(start), (
        f"slice_scatter not implemented for **start**={start}, end={end}, x={x!r}"
        f"{g.get_debug_msg()}"
    )
    assert end is None or is_static_dimension(end) or g.is_dynamic_dimension(end), (
        f"slice_scatter not implemented for start={start}, **end**={end}, x={x!r}"
        f"{g.get_debug_msg()}"
    )
    assert step is None or is_static_dimension(step), (
        f"slice_scatter not implemented for start={start}, **end**={end}, x={x!r}, "
        f"**step**={step}={step}{g.get_debug_msg()}"
    )

    if (
        not isinstance(start, g.torch.SymInt)
        and ((isinstance(start, int) and start == 0) or start is None)
        and not isinstance(end, g.torch.SymInt)
        and ((isinstance(end, int) and end == 9223372036854775807) or end is None)
        and (isinstance(step, int) and step == 1)
        and not isinstance(step, g.torch.SymInt)
    ):
        # slice scatter on dimension
        if g.has_shape(x) and g.has_shape(src) and g.same_shape(x, src):
            # Identity
            res = g.op.Identity(src, name=name)
            if not sts:
                g.set_type(res, g.get_type(x))
                g.set_shape(res, g.get_shape(src))
            return res
        raise AssertionError(
            f"start={start}, end={end}, step={step} is not implemented yet "
            f"for slice_scatter, x={x!r}, src={src!r}, "
            f"shape(x)={g.get_shape(x) if g.has_shape(x) else '?'}, "
            f"shape(src)={g.get_shape(src) if g.has_shape(src) else '?'}"
            f"{g.get_debug_msg()}"
        )

    if dim < 0:
        dim += g.get_rank(x)
    shape = g.op.Shape(x, name=name, start=dim, end=dim + 1)
    dim_shape = g.op.SqueezeAnyOpset(shape, name=name)

    index_1 = g.op.Range(g.ZERO_NO_DIM, dim_shape, g.ONE_NO_DIM, name=name)
    g.set_type(index_1, TensorProto.INT64)
    g.set_rank(index_1, 1)
    index_2 = g.op.Slice(
        index_1,
        g.ZERO if start is None else g.get_dynamic_dimension(start),
        shape if end is None else g.get_dynamic_dimension(end),
        g.ZERO,
        np.array([step or 1], dtype=np.int64),
        name=name,
    )

    # step 2

    resh = g.op.Reshape(index_2, np.array([-1, 1], dtype=np.int64), name=name)
    if dim == 0:
        res = g.op.ScatterND(x, resh, src, outputs=outputs, name=name)
    else:
        perm = list(range(g.get_rank(x)))
        perm[0], perm[dim] = perm[dim], perm[0]
        res = g.op.Transpose(
            g.op.ScatterND(
                g.op.Transpose(x, perm=perm, name=name),
                resh,
                g.op.Transpose(src, perm=perm, name=name),
                name=name,
            ),
            perm=perm,
            outputs=outputs,
            name=name,
        )

    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_rank(res, g.get_rank(x))
    return res


def aten_slice_scatter(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    src: T,
    dim: int = 0,
    start: Optional[int] = None,
    end: Optional[int] = None,
    step: Optional[int] = None,
    name: Optional[str] = None,
) -> T:
    "slice scatter"
    if g.has_shape(x) and is_static_shape(g.get_shape(x)):
        return _aten_slice_scatter_static(
            g, sts, outputs, x, src, dim, start, end, step, name=name or "slice_scatter_static"
        )
    return _aten_slice_scatter_dynamic(
        g, sts, outputs, x, src, dim, start, end, step, name=name or "slice_scatter_dynamic"
    )


def aten_sigmoid(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "sigmoid"
    res = g.op.Sigmoid(x, outputs=outputs, name="sigmoid")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_sigmoid_(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "`sigmoid_`, inplace modifications are not allowed, we assume they were removed"
    res = g.op.Sigmoid(x, outputs=outputs, name="sigmoid_")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_sigmoid_backward(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], out_grad: T, y: T
) -> T:
    """
    sigmoid backward

    See https://github.com/pytorch/pytorch/blob/main/torch/_decomp/decompositions.py#L108.
    conj_physical = identity for real number.

    ::

        return out_grad * (y * (1 - y)).conj_physical()
    """
    dtype = tensor_dtype_to_np_dtype(g.get_type(y))
    _1y = g.op.Sub(np.array([1], dtype=dtype), y, name="sigmoid_backward")
    y1y = g.op.Mul(y, _1y, name="sigmoid_backward")
    res = g.op.Mul(out_grad, y1y, outputs=outputs, name="sigmoid_backward")

    set_type_shape_unary_op(g, _1y, y)
    set_type_shape_unary_op(g, y1y, y)
    if not sts:
        set_type_shape_unary_op(g, res, y)
    return res


def aten_sign(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "sign"
) -> T:
    """sign"""

    res = g.op.Sign(x, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_signbit(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "signbit",
) -> T:
    """Returns a boolean tensor indicating where the input has a negative sign bit.

    For floating-point types this includes negative zero (``-0.0``), which has
    its IEEE 754 sign bit set even though ``-0.0 < 0`` is ``False``.  The
    implementation reinterprets the float bits as an unsigned integer with
    ``BitCast`` (requires opset >= 21) and extracts the sign bit with
    ``BitwiseAnd``.  For integer types a simple ``x < 0`` comparison suffices.

    Returns:
        A boolean tensor with the same shape as *x*; ``True`` where the sign
        bit is set (i.e. the element is negative or negative zero).
    """
    assert g.has_type(x), f"Type missing for {x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)

    # Float-type → (uint reinterpretation type, sign-bit mask)
    _FLOAT_SIGN = {
        TensorProto.FLOAT: (TensorProto.UINT32, np.uint32(0x80000000)),
        TensorProto.DOUBLE: (TensorProto.UINT64, np.uint64(0x8000000000000000)),
        TensorProto.FLOAT16: (TensorProto.UINT16, np.uint16(0x8000)),
        TensorProto.BFLOAT16: (TensorProto.UINT16, np.uint16(0x8000)),
    }

    if itype in _FLOAT_SIGN and g.main_opset >= 26:
        uint_itype, sign_mask = _FLOAT_SIGN[itype]
        bits = g.op.BitCast(x, to=uint_itype, name=name)
        masked = g.op.BitwiseAnd(bits, np.array(sign_mask), name=name)
        res = g.op.Cast(masked, to=TensorProto.BOOL, outputs=outputs, name=name)
    else:
        # Integer types or opset < 26: sign bit is equivalent to x < 0.
        np_dtype = tensor_dtype_to_np_dtype(itype)
        zero = np.array(0, dtype=np_dtype)
        res = g.op.Less(x, zero, outputs=outputs, name=name)

    if not sts:
        set_type_shape_unary_op(g, res, x, itype=TensorProto.BOOL)
    return res


def aten_silu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "silu",
) -> T:
    "silu"
    assert not inplace, f"inplace computation is not allowed with onnx{g.get_debug_msg()}"
    res = g.op.Mul(x, g.op.Sigmoid(x, name=name), outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_silu_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    inplace: bool = False,
    name: str = "silu_",
) -> T:
    "`silu_`, inplace modifications are not allowed, we assume they were removed"
    assert isinstance(inplace, bool), f"wrong type for inplace{g.get_debug_msg()}"
    return aten_silu(g, sts, outputs, x, inplace=inplace, name=name)


def aten_simple_loop_for(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    n_iter: T,
    body_fn: str,
    operands: Tuple[T, ...],
    concatenation_dims: Sequence[T],
    name="simple_for_loop",
) -> Union[T, Tuple[T, ...]]:
    """
    Converts a custom op ``higher_ops::loop_for_onnx...`` into e sequence of node.

    :param g: GreaphBuilder
    :param sts: if not defined, torch does not know the output shapes
    :param outputs: output names
    :param args: input argument known at export time
    :param body: GraphProto, the loop body
    :param reduction_dim: the dimension to follow when aggregating the
        list of tensors after the loop ran
    :param name: to give the onnx nodes a name
    :return: output names
    """
    assert g.has_local_function(
        body_fn, g.local_domain
    ), f"Unable to find local function {body_fn!r}{g.get_debug_msg()}"

    if g._debug_node_type and g._debug_node_type == body_fn:
        raise AssertionError(
            f"Stop requested as {g._debug_node_type!r} appears in "
            f"{body_fn}({', '.join(operands)}) -> {', '.join(outputs)}"
            f"{g.get_debug_msg()}"
        )

    body_proto = g.get_local_function(body_fn, g.local_domain)

    assert isinstance(body_proto, FunctionProto), (
        f"body is {type(body_proto)} but FunctionProto is needed for "
        f"simple_loop_for{g.get_debug_msg()}"
    )
    assert len(outputs) == 1, f"Only one outputs is expected but outputs={outputs!r}"

    if len(body_proto.output) != 1:
        outputs = [f"{outputs[0]}#{i}" for i in range(len(body_proto.output))]

    # We need to infer shapes, ONNX does not really works.
    # We need to infer shapes ourselves.
    in_types = [
        make_tensor_type_proto(TensorProto.INT64, []),
        *[make_tensor_type_proto(g.get_type(operands[i]), None) for i in range(len(operands))],
    ]
    function_output_types = infer_function_output_types(body_proto, in_types, [])
    itypes = [t.tensor_type.elem_type for t in function_output_types]
    if 0 in itypes:
        from ..xshape.type_inference import infer_types

        itypes = infer_types(body_proto, [i.tensor_type.elem_type for i in in_types], exc=True)
    assert 0 not in itypes, (
        f"Undefined types are not allowed in itype={itypes}, operands={operands}, "
        f"in_types={[i.tensor_type.elem_type for i in in_types]}, "
        f"has_known_types={[g.get_type_known(o) for o in outputs]}, "
        f"outputs={outputs}\n---\n{pretty_onnx(body_proto)}\n---{g.get_debug_msg()}"
    )
    sequences = [g.op.SequenceEmpty(dtype=itype) for itype in itypes]

    # subgraphs
    assert all(isinstance(o, str) for o in operands), (
        f"Unexpected type in operands={operands}, types={[type(o) for o in operands]}"
        f"{g.get_debug_msg()}"
    )
    output_names = [f"f_out_{o}" for o in body_proto.output]
    graph = make_graph(
        [
            make_node("Identity", ["cond_unused"], ["cond_out"]),
            make_node(
                body_proto.name,
                [body_proto.input[0], *operands],
                output_names,
                domain=body_proto.domain,
                name=name,
            ),
            *[
                make_node("SequenceInsert", [f"loop_in{i}", output_names[i]], [f"loop_out{i}"])
                for i in range(len(body_proto.output))
            ],
        ],
        f"loop_over_{body_proto.name}",
        [
            make_tensor_value_info(body_proto.input[0], TensorProto.INT64, []),
            make_tensor_value_info("cond_unused", TensorProto.BOOL, []),
            *[
                make_tensor_sequence_value_info(f"loop_in{i}", g.get_type(operands[i]), None)
                for i in range(len(body_proto.output))
            ],
            # hidden inputs are not added
        ],
        [
            make_tensor_value_info("cond_out", TensorProto.BOOL, []),
            *[
                make_tensor_sequence_value_info(f"loop_out{i}", g.get_type(operands[i]), None)
                for i in range(len(body_proto.output))
            ],
        ],
    )

    outloop = [g.unique_name(f"simple_loop_for{i}") for i in range(len(sequences))]

    for i, s in enumerate(sequences):
        g.set_sequence(s, graph.output[i].type.tensor_type.elem_type)
    cst_bool = g.make_initializer("", np.array(1, dtype=np.bool_), source="simple_loop_for.bool")
    g.make_node("Loop", [n_iter, cst_bool, *sequences], outloop, name=name, body=graph)
    for i, o in enumerate(outloop):
        g.set_sequence(o, graph.output[i].type.tensor_type.elem_type)
    _res = [
        g.op.ConcatFromSequence(
            out,
            outputs=[o],
            name=name,
            axis=(
                0
                if not concatenation_dims or i >= len(concatenation_dims)
                else concatenation_dims[i]
            ),
        )
        for i, (out, o) in enumerate(zip(outloop, outputs))
    ]
    if not sts:
        for i, o in enumerate(outputs):
            g.set_type(o, graph.output[i].type.sequence_type.elem_type.tensor_type.elem_type)
            g.set_rank(
                o, len(graph.output[i].type.sequence_type.elem_type.tensor_type.shape.dims)
            )
    return outputs if len(outputs) > 1 else outputs[0]


def aten_sin(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name="sin"
) -> T:
    "sin"
    res = g.make_node("Sin", [x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_sinh(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "sinh"
    res = g.make_node("Sinh", [x], outputs, name="sinh")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_softmax(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "softmax",
    _stacklevel: Optional[int] = None,
) -> T:
    "softmax"
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        xc = g.op.Cast(x, to=itype, name=name)
    else:
        itype = None
        xc = x
    res = g.op.Softmax(xc, axis=dim, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, xc, itype=itype)
    return res


def aten_softmax_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
) -> T:
    "softmax"
    return aten_softmax(g, sts, outputs, x, dim, dtype, name="softmax_int")


def aten__softmax(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = -1,
    half_to_float: bool = False,
) -> T:
    "softmax"
    cx = g.op.Cast(x, to=TensorProto.FLOAT) if half_to_float else x
    res = g.op.Softmax(cx, axis=dim, outputs=outputs, name="_softmax")
    if not sts:
        if half_to_float:
            set_type_shape_unary_op(g, res, x, itype=TensorProto.FLOAT)
        else:
            set_type_shape_unary_op(g, res, x)
    return res


def aten__softmax_backward_data(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    y: T,
    dim: int,
    input_dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "_softmax_backward_data",
) -> T:
    "softmax backward"
    itype = None
    grad_outputc = grad_output

    new_grad_output = g.op.Mul(grad_outputc, y, name=name)
    set_type_shape_unary_op(g, new_grad_output, grad_outputc)
    sums = g.op.ReduceSum(new_grad_output, np.array([dim], dtype=np.int64), keepdims=1, name=name)
    set_type_shape_reduce_op(g, sums, new_grad_output, keepdim=1, axes=(dim,))
    temp = g.op.Mul(y, sums, name=name)
    set_type_shape_unary_op(g, temp, y)

    if input_dtype is not None:
        itype = torch_dtype_to_onnx_dtype(input_dtype)
        sub = g.op.Sub(new_grad_output, temp, name=name)
        res = g.op.Cast(sub, to=itype, name=name, outputs=outputs)
    else:
        res = g.op.Sub(new_grad_output, temp, outputs=outputs, name=name)

    if not sts:
        set_type_shape_unary_op(g, res, grad_outputc, itype=itype)
    return res


def aten_softplus(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    beta: float = 1.0,
    threshold: float = 20.0,
    name: str = "softplus",
):
    "softplus"
    assert isinstance(
        beta, (int, float)
    ), f"softplus not implemented for beta={beta!a}{g.get_debug_msg()}"
    assert isinstance(
        threshold, (int, float)
    ), f"softplus not implemented for threshold={threshold!a}{g.get_debug_msg()}"

    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    if beta != 1:
        bnp = np.array([beta], dtype=dtype)
        x = g.op.Mul(x, bnp, name=name)
    softplus = g.op.Softplus(x, name=name)
    if beta != 1:
        softplus = g.op.Div(softplus, bnp, name=name)
    res = g.op.Where(
        g.op.Greater(x, np.array([threshold], dtype=dtype), name=name),
        x,
        softplus,
        name=name,
        outputs=outputs,
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_softsign(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "softsign",
) -> T:
    """softsign: ``x / (1 + |x|)``."""
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    one = np.array(1, dtype=dtype) if g.get_rank(x) == 0 else np.array([1], dtype=dtype)
    abs_x = g.op.Abs(x, name=name)
    denom = g.op.Add(one, abs_x, name=name)
    res = g.op.Div(x, denom, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_smooth_l1_loss(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    reduction: int = Reduction.MEAN.value,
    beta: float = 1.0,
    size_average: Optional[bool] = None,
    reduce: Optional[bool] = None,
    name: str = "smooth_l1_loss",
) -> T:
    """smooth_l1_loss (Huber loss)

    For each element ``z = |x - target|``:

    * ``0.5 * z^2 / beta``  when ``z < beta``
    * ``z - 0.5 * beta``    otherwise

    *size_average* and *reduce* are deprecated legacy arguments.  When present
    they are mapped to the *reduction* enum value following PyTorch semantics.
    """
    # Handle deprecated size_average / reduce kwargs.
    if size_average is not None or reduce is not None:
        _size_average = True if size_average is None else size_average
        _reduce = True if reduce is None else reduce
        if not _reduce:
            reduction = Reduction.NONE.value
        elif _size_average:
            reduction = Reduction.MEAN.value
        else:
            reduction = Reduction.SUM.value
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    beta_arr = np.array([beta], dtype=dtype)
    half = np.array([0.5], dtype=dtype)
    diff = g.op.Sub(x, target, name=name)
    abs_diff = g.op.Abs(diff, name=name)
    diff_sq = g.op.Mul(diff, diff, name=name)
    quadratic = g.op.Mul(half, g.op.Div(diff_sq, beta_arr, name=name), name=name)
    linear = g.op.Sub(abs_diff, g.op.Mul(half, beta_arr, name=name), name=name)
    loss_elem = g.op.Where(g.op.Less(abs_diff, beta_arr, name=name), quadratic, linear, name=name)
    if reduction in (Reduction.MEAN.value, "mean"):
        res = g.op.ReduceMeanAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.SUM.value, "sum"):
        res = g.op.ReduceSumAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.NONE.value, "none"):
        res = g.op.Identity(loss_elem, name=name, outputs=outputs)
    else:
        raise NotImplementedError(
            f"smooth_l1_loss with reduction={reduction!r} is not implemented"
            f"{g.get_debug_msg()}"
        )
    if not sts:
        if reduction in (Reduction.NONE.value, "none"):
            set_type_shape_unary_op(g, res, x)
        else:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, ())
    return res


def aten_soft_margin_loss(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    target: T,
    reduction: int = Reduction.MEAN.value,
    size_average: Optional[bool] = None,
    reduce: Optional[bool] = None,
    name: str = "soft_margin_loss",
) -> T:
    """soft_margin_loss

    Computes ``log(1 + exp(-x * target))`` then applies *reduction*.

    *size_average* and *reduce* are deprecated legacy arguments.  When present
    they are mapped to the *reduction* enum value following PyTorch semantics.
    """
    # Handle deprecated size_average / reduce kwargs.
    if size_average is not None or reduce is not None:
        _size_average = True if size_average is None else size_average
        _reduce = True if reduce is None else reduce
        if not _reduce:
            reduction = Reduction.NONE.value
        elif _size_average:
            reduction = Reduction.MEAN.value
        else:
            reduction = Reduction.SUM.value
    dtype = tensor_dtype_to_np_dtype(g.get_type(x))
    one = np.array([1.0], dtype=dtype)
    neg_prod = g.op.Neg(g.op.Mul(x, target, name=name), name=name)
    loss_elem = g.op.Log(g.op.Add(one, g.op.Exp(neg_prod, name=name), name=name), name=name)
    if reduction in (Reduction.MEAN.value, "mean"):
        res = g.op.ReduceMeanAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.SUM.value, "sum"):
        res = g.op.ReduceSumAnyOpset(loss_elem, name=name, outputs=outputs, keepdims=0)
    elif reduction in (Reduction.NONE.value, "none"):
        res = g.op.Identity(loss_elem, name=name, outputs=outputs)
    else:
        raise NotImplementedError(
            f"soft_margin_loss with reduction={reduction!r} is not implemented"
            f"{g.get_debug_msg()}"
        )
    if not sts:
        if reduction in (Reduction.NONE.value, "none"):
            set_type_shape_unary_op(g, res, x)
        else:
            g.set_type(res, g.get_type(x))
            g.set_shape(res, ())
    return res


def aten_split(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    split_sizes: T,
    dim: int = 0,
    name: str = "split",
) -> Tuple[T, ...]:
    "split_to_sequence or split"
    return aten_split_Tensor(g, sts, outputs, x, split_sizes, dim, name=name)


def aten_split_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    split_sizes: T,
    dim: int = 0,
    name: str = "split_Tensor",
) -> Tuple[T, ...]:
    "split_to_sequence or split"
    return aten_split_with_sizes(g, sts, outputs, x, split_sizes, dim, name=name)


def aten_split_with_sizes(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    split_sizes: T,
    dim: int = 0,
    name: str = "split_with_sizes",
    use_sequence: bool = False,
) -> Tuple[T, ...]:
    "split_to_sequence or split"
    if not use_sequence and isinstance(split_sizes, int):
        # Then torch means to split into equal chunk of this size
        name = f"{name}-a"
        assert g.has_shape(x), (
            f"Not implemented when split_sizes={split_sizes} "
            f"and x has not known shape "
            f"{g.get_debug_msg()}"
        )
        shape = g.get_shape(x)
        size = shape[dim]
        assert isinstance(size, int), (
            f"Not implemented when split_sizes={split_sizes} "
            f"and x has dynamic shape {shape} "
            f"{g.get_debug_msg()}"
        )
        n_splits = (size // split_sizes) if size % split_sizes == 0 else (size // split_sizes + 1)
        if len(outputs) == 1:
            o = outputs[0]
            outputs = [f"{o}#{i}" for i in range(n_splits)]
        res = g.make_node("Split", [x], outputs, axis=dim, num_outputs=n_splits, name=name)
        if not sts:
            new_shapes = []
            new_ranks = []
            shape = g.get_shape(x)
            new_shape = list(shape)
            for _ in range(n_splits):
                s = min(size, split_sizes)
                new_shape[dim] = s
                size -= split_sizes
                new_shapes.append(tuple(new_shape))
            t = g.get_type(x)
            for i, o in enumerate(res):
                g.set_type(o, t)
                if new_shapes:
                    g.set_shape(o, new_shapes[i], allow_zero=True)
                else:
                    g.set_rank(o, new_ranks[i])
        return res

    if isinstance(split_sizes, list) and all(isinstance(s, str) for s in split_sizes):
        # Just a regular split.
        name = f"{name}-b"
        unsq = [g.op.UnsqueezeAnyOpset(s, g.ZERO, name=name) for s in split_sizes]
        if len(unsq) > 1:
            splits = g.op.Concat(*unsq, axis=0, name=name)
        elif len(unsq) == 1:
            splits = unsq[0]
        else:
            raise AssertionError(
                f"The model is incorrect, split_sizes is empty, x={x!r}{g.get_debug_msg()}"
            )
        if use_sequence:
            res = g.make_node("SplitToSequence", [x, splits], outputs, axis=dim, name=name)
            if not sts:
                r = g.get_rank(x)
                g.set_sequence(res, g.get_type(x), types=[r for o in split_sizes])
            return res
        if len(outputs) == 1:
            o = outputs[0]
            outputs = [f"{o}#{i}" for i, _ in enumerate(split_sizes)]
        g.make_node("Split", [x, splits], outputs, axis=dim, name=name)
        if not sts:
            if g.has_type(x):
                dt = g.get_type(x)
                for o in outputs:
                    g.set_type(o, dt)
            if g.has_rank(x):
                dt = g.get_rank(x)
                for o in outputs:
                    g.set_type(o, dt)
        return tuple(outputs)

    assert isinstance(split_sizes, list) and all_int(split_sizes), (
        f"Not implemented when split_sizes ({split_sizes}) is a constant, "
        f"dim={dim}, input shape is {g.get_shape(x) if g.has_shape(x) else '?'}"
        f"{g.get_debug_msg()}"
    )
    assert isinstance(dim, int), f"dim={dim} is not an integer{g.get_debug_msg()}"
    assert all(d >= 0 for d in split_sizes), (
        f"split_with_sizes only implemented when all sizes are non-negative "
        f"but split_sizes={split_sizes}{g.get_debug_msg()}"
    )
    assert len(outputs) in (1, len(split_sizes)), (
        f"Number of outputs is unexpected, outputs={outputs}, "
        f"split_sizes={split_sizes}{g.get_debug_msg()}"
    )
    name = f"{name}-c"
    init = g.make_initializer(
        "", np.array(split_sizes, dtype=np.int64), source="aten_split_with_sizes.init"
    )
    if use_sequence:
        res = g.make_node("SplitToSequence", [x, init], outputs, axis=dim, name=name)
        if not sts:
            if g.has_shape(x):
                new_shapes = []
                shape = g.get_shape(x)
                new_shape = list(shape)
                for s in split_sizes:
                    new_shape[dim] = s
                    new_shapes.append(tuple(new_shape))
                g.set_sequence(res, g.get_type(x), shapes=new_shapes)
            else:
                r = g.get_rank(x)
                g.set_sequence(res, g.get_type(x), types=[r for o in split_sizes])
        return res

    # Split directly as tensors.
    if len(outputs) == 1:
        o = outputs[0]
        outputs = [f"{o}#{i}" for i, _ in enumerate(split_sizes)]
    res = g.make_node("Split", [x, init], outputs, axis=dim, name=name)
    if not sts:
        new_shapes = []
        new_ranks = []
        if g.has_shape(x):
            shape = g.get_shape(x)
            new_shape = list(shape)
            for s in split_sizes:
                new_shape[dim] = s
                new_shapes.append(tuple(new_shape))
        else:
            r = g.get_rank(x)
            new_ranks = [r for s in split_sizes]
        t = g.get_type(x)
        for i, o in enumerate(res):
            g.set_type(o, t)
            if new_shapes:
                g.set_shape(o, new_shapes[i], allow_zero=True)
            else:
                g.set_rank(o, new_ranks[i])
    return res


def _tensor_split_slices(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    boundaries: Sequence[Union[int, T]],
    dim: int,
    name: str,
) -> Tuple[T, ...]:
    # Each pair slices the original input, so a descending pair is empty
    # without consuming elements needed by later slices.
    n_outputs = len(boundaries) - 1
    if len(outputs) == 1:
        outputs = [f"{outputs[0]}#{i}" for i in range(n_outputs)]
    assert len(outputs) == n_outputs, f"Unexpected outputs={outputs}{g.get_debug_msg()}"
    axis = np.array([dim], dtype=np.int64)
    for output, (start, end) in zip(outputs, pairwise(boundaries)):
        if isinstance(start, int) and isinstance(end, int):
            # Encode an empty range without a backwards span: the slice-fusion
            # optimizer must not mistake overlapping ranges for a partition.
            end = max(start, end)
        starts = np.array([start], dtype=np.int64) if isinstance(start, int) else start
        ends = np.array([end], dtype=np.int64) if isinstance(end, int) else end
        g.op.Slice(x, starts, ends, axis, outputs=[output], name=name)
        if not sts:
            if g.has_type(x):
                g.set_type(output, g.get_type(x))
            if g.has_rank(x):
                g.set_rank(output, g.get_rank(x))
    return tuple(outputs)


def aten_tensor_split(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices_or_sections: Union[int, List[int], T],
    dim: int = 0,
    name: str = "tensor_split",
) -> Tuple[T, ...]:
    """Dispatches tensor_split to the sections or indices variant.

    Handles the tracing path where *indices_or_sections* may be a graph
    variable name (str) referring to a constant integer tensor.
    """
    if isinstance(indices_or_sections, int):
        return aten_tensor_split_sections(g, sts, outputs, x, indices_or_sections, dim, name=name)
    if isinstance(indices_or_sections, (list, tuple)):
        return aten_tensor_split_indices(g, sts, outputs, x, indices_or_sections, dim, name=name)
    if isinstance(indices_or_sections, str):
        # Tracing path: the argument is a graph variable name referring to a
        # constant tensor.  Retrieve its value to determine the split kind.
        if g.is_constant(indices_or_sections):
            cst = g.get_constant(indices_or_sections, computed_value=True)
            if hasattr(cst, "ndim") and cst.ndim == 0:
                return aten_tensor_split_sections(g, sts, outputs, x, int(cst), dim, name=name)
            # 1-D tensor of split indices.
            indices = [int(v) for v in cst.flatten()]
            return aten_tensor_split_indices(g, sts, outputs, x, indices, dim, name=name)
        # Non-constant 1-D tensor of split indices.
        assert g.has_shape(indices_or_sections), (
            f"aten_tensor_split: shape of {indices_or_sections!r} is unknown; "
            f"cannot determine the number of outputs{g.get_debug_msg()}"
        )
        shape = g.get_shape(indices_or_sections)
        assert isinstance(shape[0], int), (
            f"aten_tensor_split: dynamic number of split indices is not supported; "
            f"shape of indices_or_sections={shape}{g.get_debug_msg()}"
        )
        indices = [
            g.op.Gather(indices_or_sections, np.array([i], dtype=np.int64), axis=0, name=name)
            for i in range(shape[0])
        ]
        # Slice resolves negative indices and clamps bounds at runtime.
        return _tensor_split_slices(
            g, sts, outputs, x, [0, *indices, int(np.iinfo(np.int64).max)], dim, name
        )
    raise AssertionError(
        f"aten_tensor_split: unsupported type for indices_or_sections: "
        f"{type(indices_or_sections)}{g.get_debug_msg()}"
    )


def aten_tensor_split_tensor_indices_or_sections(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices_or_sections: T,
    dim: int = 0,
    name: str = "tensor_split_Tensor_indices_or_sections",
) -> Tuple[T, ...]:
    """Handles the ``aten::tensor_split.Tensor_indices_or_sections`` overload.

    Delegates to :func:`aten_tensor_split`.
    """
    return aten_tensor_split(g, sts, outputs, x, indices_or_sections, dim=dim, name=name)


def aten_tensor_split_sections(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    sections: int,
    dim: int = 0,
    name: str = "tensor_split_sections",
) -> Tuple[T, ...]:
    """Splits x into *sections* chunks along *dim*.

    Unlike :func:`torch.split`, the chunk sizes may differ by at most one
    element so that exactly *sections* chunks are produced.
    """
    assert isinstance(
        sections, int
    ), f"sections must be a Python int, got {type(sections)}{g.get_debug_msg()}"
    assert g.has_shape(
        x
    ), f"aten_tensor_split_sections requires known shape for {x!r}{g.get_debug_msg()}"
    shape = g.get_shape(x)
    size = shape[dim]
    assert isinstance(size, int), (
        f"aten_tensor_split_sections requires a static size along dim={dim}, "
        f"got shape={shape}{g.get_debug_msg()}"
    )
    if sections == 0:
        return ()
    q, r = divmod(size, sections)
    split_sizes = [q + 1] * r + [q] * (sections - r)
    return aten_split_with_sizes(g, sts, outputs, x, split_sizes, dim, name=name)


def aten_tensor_split_Tensor_sections(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    sections: int,
    dim: int = 0,
    name: str = "tensor_split_Tensor_sections",
) -> Tuple[T, ...]:
    """Handles the ``aten::tensor_split.Tensor_sections`` overload.

    Delegates to :func:`aten_tensor_split_sections`.
    """
    return aten_tensor_split_sections(g, sts, outputs, x, sections, dim, name=name)


def aten_tensor_split_indices(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: List[int],
    dim: int = 0,
    name: str = "tensor_split_indices",
) -> Tuple[T, ...]:
    """Splits x at the given index positions along *dim*.

    The indices are slice boundaries, not lengths. Negative indices are
    relative to the end of the axis, and out-of-range boundaries are clamped.
    """
    assert isinstance(
        indices, (list, tuple)
    ), f"indices must be a list or tuple, got {type(indices)}{g.get_debug_msg()}"
    assert g.has_shape(
        x
    ), f"aten_tensor_split_indices requires known shape for {x!r}{g.get_debug_msg()}"
    shape = g.get_shape(x)
    size = shape[dim]
    assert isinstance(size, int), (
        f"aten_tensor_split_indices requires a static size along dim={dim}, "
        f"got shape={shape}{g.get_debug_msg()}"
    )
    boundaries = [0, *(slice(None, idx).indices(size)[1] for idx in indices), size]
    split_sizes = [end - start for start, end in pairwise(boundaries)]
    if any(length < 0 for length in split_sizes):
        return _tensor_split_slices(g, sts, outputs, x, boundaries, dim, name)
    return aten_split_with_sizes(g, sts, outputs, x, split_sizes, dim, name=name)


def aten_square(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "square"
) -> T:
    "square"
    res = g.make_node("Mul", [x, x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_sqrt(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "sqrt"
) -> T:
    "sqrt"
    res = g.make_node("Sqrt", [x], outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten__sym_sqrt(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "_sym_sqrt",
) -> T:
    "symbolic sqrt"
    assert g.has_type(x), f"Missing type for {x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    if itype == TensorProto.INT64:
        res = g.op.Sqrt(g.op.Cast(x, to=TensorProto.FLOAT, name=name), name=name, outputs=outputs)
        if not sts:
            set_type_shape_unary_op(g, res, x, itype=TensorProto.FLOAT)
    else:
        assert itype == TensorProto.FLOAT, f"Unexpected type {itype} for {x!r}{g.get_debug_msg()}"
        res = g.op.Sqrt(x, name=name, outputs=outputs)
        if not sts:
            set_type_shape_unary_op(g, res, x)
    return res


def aten_squeeze(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name="squeeze"
) -> T:
    "squeeze"
    result = g.make_node("Squeeze", [x], outputs=outputs, name=name, _infer_shapes=False)
    if g.has_type(x):
        g.set_type(result, g.get_type(x))
    if g.has_shape(x):
        shape = g.get_shape(x)
        if all(isinstance(dimension, int) for dimension in shape):
            g.set_shape(result, tuple(dimension for dimension in shape if dimension != 1))
    return result


def aten_squeeze_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    name="squeeze",
) -> T:
    "squeeze_dim"
    return g.op.SqueezeAnyOpset(x, np.array([dim], dtype=np.int64), name=name)


def aten_squeeze_dims(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dims: List[int],
    name="squeeze",
) -> T:
    "squeeze_dims"
    return g.op.SqueezeAnyOpset(x, np.array(dims, dtype=np.int64), name=name)


def aten_stack(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    tensors: Sequence[T],
    dim: int = 0,
    name: str = "stack",
) -> T:
    """concat"""
    new_tensors = []
    adim = g.make_initializer("", np.array([dim], dtype=np.int64), source="aten_stack.adim")
    for t in tensors:
        r = g.op.UnsqueezeAnyOpset(t, adim, name=name)
        new_tensors.append(r)
    if len(new_tensors) == 1:
        res = g.op.Identity(new_tensors[0], outputs=outputs, name=name)
    else:
        res = g.op.Concat(*new_tensors, axis=dim, outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(tensors[0]))
    return res


def aten_std_dim(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dims: Sequence[int],
    correction: Optional[float],
    keepdim: bool = False,
    name: str = "std_dim",
) -> T:
    "std_dim"
    assert isinstance(dims, list) and all_int(
        dims
    ), f"Unexpected value for dims={dims!r}{g.get_debug_msg()}"
    cdims = np.array(dims, dtype=np.int64)

    mean = g.op.ReduceMeanAnyOpset(x, cdims, name=name)
    sub_mean = g.op.Sub(x, mean, name=name)
    sqr_mean = g.op.Mul(sub_mean, sub_mean, name=name)
    var = g.op.ReduceMeanAnyOpset(sqr_mean, cdims, keepdims=1 if keepdim else 0, name=name)

    # correction=None means no Bessel correction (same as correction=0)
    if correction is not None and correction > 0:
        assert g.has_shape(
            x
        ), f"not implemented if shape of x={x!r} is missing{g.get_debug_msg()}"
        shape = g.get_shape(x)
        assert is_static_shape(
            shape
        ), f"not implemented for shape={shape!r} for x={x!r}{g.get_debug_msg()}"
        dim_size = np.array(shape)[cdims]
        itype = g.get_type(x)
        dtype = tensor_dtype_to_np_dtype(itype)
        numel = np.prod(dim_size).astype(dtype)
        mul = g.op.Mul(var, numel, name=name)
        sub = g.op.Sub(numel, np.array([correction], dtype=dtype), name=name)
        var = g.op.Div(mul, sub, name=name)

    res = g.op.Sqrt(var, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
    return res


def _std_var_correction(
    g: GraphBuilder,
    x: T,
    dim: Optional[Union[int, List[int]]],
    correction: Optional[float],
    keepdim: bool,
    name: str,
) -> T:
    """Computes biased or unbiased variance (before sqrt for std).

    Returns:
        The variance tensor (same dtype as *x*).
    """
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    # correction=None means no Bessel correction (same as correction=0)
    apply_correction = correction is not None and correction > 0

    if dim is None:
        mean = g.op.ReduceMeanAnyOpset(x, name=name, keepdims=1)
        sub_mean = g.op.Sub(x, mean, name=name)
        sqr_mean = g.op.Mul(sub_mean, sub_mean, name=name)
        var = g.op.ReduceMeanAnyOpset(sqr_mean, name=name, keepdims=1 if keepdim else 0)
        if apply_correction:
            assert g.has_shape(
                x
            ), f"not implemented if shape of x={x!r} is missing{g.get_debug_msg()}"
            shape = g.get_shape(x)
            assert is_static_shape(
                shape
            ), f"not implemented for shape={shape!r} for x={x!r}{g.get_debug_msg()}"
            numel = np.prod(shape).astype(dtype)
            mul = g.op.Mul(var, numel, name=name)
            sub = g.op.Sub(numel, np.array([correction], dtype=dtype), name=name)
            var = g.op.Div(mul, sub, name=name)
    else:
        cdims = np.array([dim] if isinstance(dim, int) else list(dim), dtype=np.int64)
        mean = g.op.ReduceMeanAnyOpset(x, cdims, name=name, keepdims=1)
        sub_mean = g.op.Sub(x, mean, name=name)
        sqr_mean = g.op.Mul(sub_mean, sub_mean, name=name)
        var = g.op.ReduceMeanAnyOpset(sqr_mean, cdims, name=name, keepdims=1 if keepdim else 0)
        if apply_correction:
            assert g.has_shape(
                x
            ), f"not implemented if shape of x={x!r} is missing{g.get_debug_msg()}"
            shape = g.get_shape(x)
            assert is_static_shape(
                shape
            ), f"not implemented for shape={shape!r} for x={x!r}{g.get_debug_msg()}"
            dim_size = np.array(shape)[cdims]
            numel = np.prod(dim_size).astype(dtype)
            mul = g.op.Mul(var, numel, name=name)
            sub = g.op.Sub(numel, np.array([correction], dtype=dtype), name=name)
            var = g.op.Div(mul, sub, name=name)
    return var


def aten_std_correction(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    correction: Optional[float] = 1,
    keepdim: bool = False,
    name: str = "std_correction",
) -> T:
    """Computes the standard deviation with optional Bessel correction."""
    var = _std_var_correction(g, x, dim, correction, keepdim, name)
    res = g.op.Sqrt(var, outputs=outputs, name=name)
    if not sts:
        set_type_shape_reduce_op(g, outputs[0], x, keepdim=1 if keepdim else 0)
    return res


def aten_std_mean_correction(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    correction: Optional[float] = 1,
    keepdim: bool = False,
    name: str = "std_mean_correction",
) -> Tuple[T, T]:
    """Computes the standard deviation and mean with optional Bessel correction."""
    var = _std_var_correction(g, x, dim, correction, keepdim, name)
    std = g.op.Sqrt(var, outputs=outputs[:1], name=name)
    if dim is None:
        mean = g.op.ReduceMeanAnyOpset(
            x, name=name, keepdims=1 if keepdim else 0, outputs=outputs[1:2]
        )
    else:
        cdims = np.array([dim] if isinstance(dim, int) else list(dim), dtype=np.int64)
        mean = g.op.ReduceMeanAnyOpset(
            x, cdims, name=name, keepdims=1 if keepdim else 0, outputs=outputs[1:2]
        )
    if not sts:
        set_type_shape_reduce_op(g, outputs[0], x, keepdim=1 if keepdim else 0)
        set_type_shape_reduce_op(g, outputs[1], x, keepdim=1 if keepdim else 0)
    return std, mean


def aten_std_mean(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    *,
    correction: Optional[float] = 1,
    keepdim: bool = False,
    name: str = "std_mean",
) -> Tuple[T, T]:
    """std_mean: delegates to :func:`aten_std_mean_correction` with the same defaults."""
    return aten_std_mean_correction(
        g, sts, outputs, x, dim=dim, correction=correction, keepdim=keepdim, name=name
    )


def aten_sub(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, y: T, name="sub"
) -> T:
    "sub"
    x, y = prepare_inputs_homogeneous_operator(g, x, y)
    res = g.op.Sub(x, y, outputs=outputs, name=name)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_sub_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: float,
    name: str = "sub_Tensor",
) -> T:
    "sub"
    assert alpha == 1, f"sub_Tensor not implemented for alpha={alpha}{g.get_debug_msg()}"
    return aten_sub(g, sts, outputs, x, y, name=name)


def aten_sub__Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    alpha: float,
    name: str = "sub__Tensor",
) -> T:
    "sub"
    return aten_sub_Tensor(g, sts, outputs, x, y, alpha, name=name)


def aten_sum(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]] = None,
    keepdim: bool = False,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name="sum",
) -> T:
    "reducesum"
    assert g.has_type(x), f"sum: type of {x!r} must be known{g.get_debug_msg()}"
    if dtype is None and g.get_type(x) == TensorProto.BOOL:
        dtype = g.torch.int64
    if dtype is not None:
        itype = torch_dtype_to_onnx_dtype(dtype)
        xc = g.op.Cast(x, to=itype)
    else:
        xc = x

    if dim is None:
        result = g.op.ReduceSumAnyOpset(xc, keepdims=keepdim, outputs=outputs, name=name)
    else:
        adim = np.array([dim] if isinstance(dim, int) else dim, dtype=np.int64)
        result = g.op.ReduceSumAnyOpset(xc, adim, keepdims=keepdim, outputs=outputs, name=name)
    if not sts:
        set_type_shape_reduce_op(g, outputs[0], x, keepdim=keepdim)
    return result


def aten_sum_dim_IntList(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: Optional[Union[int, List[int]]],
    keepdim: bool,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    name: str = "sum_dim_IntList",
) -> T:
    "reducesum, sum_dim_IntList"
    if dtype is None:
        itype = g.get_type_known(outputs[0])
        if itype != g.get_type(x):
            # torch sometimes cast the results into in64
            x = g.op.Cast(x, to=itype, name=name)
        return aten_sum(g, sts, outputs, x, dim, keepdim)

    res = aten_sum(g, sts, None, x, dim, keepdim)
    itype = torch_dtype_to_onnx_dtype(dtype)
    result = g.op.Cast(res, to=itype, outputs=outputs, name=name)
    return result


def aten_sym_constrain_range_for_size(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    dim: Any,
    min: Optional[int] = None,
    max: Optional[int] = None,
    name: str = "sym_constrain_range_for_size",
):
    "assert sym_constrain_range_for_size"
    return g.op.Cast(dim, name=name, to=TensorProto.BOOL, outputs=outputs)


def aten_sym_float(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "sym_float",
):
    "assert sym_float"
    return g.op.Cast(x, name=name, to=TensorProto.FLOAT, outputs=outputs)


def aten_sym_max(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "sym_max",
) -> T:
    """sym_max"""
    assert not isinstance(x, (int, float, g.torch.Tensor)) or not isinstance(
        y, (int, float, g.torch.Tensor)
    ), f"Both x={x} and y={y} are constants, this should not happen{g.get_debug_msg()}"
    itype = None
    if isinstance(x, (int, float)):
        assert g.has_type(y), f"Type missing for y={y!r}{g.get_debug_msg()}"
        itype = g.get_type(y)
        x = np.array(x, dtype=tensor_dtype_to_np_dtype(itype))
    if isinstance(y, (int, float)):
        assert g.has_type(x), f"Type missing for x={x!r}{g.get_debug_msg()}"
        itype = g.get_type(x)
        y = np.array(y, dtype=tensor_dtype_to_np_dtype(itype))
    res = g.op.Max(x, y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y, itype=itype)
    return res


def aten_sym_min(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "sym_min",
) -> T:
    """sym_min"""
    assert not isinstance(x, (int, float, g.torch.Tensor)) or not isinstance(
        y, (int, float, g.torch.Tensor)
    ), f"Both x={x} and y={y} are constants, this should not happen{g.get_debug_msg()}"
    itype = None
    if isinstance(x, (int, float)):
        assert g.has_type(y), f"Type missing for y={y!r}{g.get_debug_msg()}"
        itype = g.get_type(y)
        x = np.array(x, dtype=tensor_dtype_to_np_dtype(itype))
    if isinstance(y, (int, float)):
        assert g.has_type(x), f"Type missing for x={x!r}{g.get_debug_msg()}"
        itype = g.get_type(x)
        y = np.array(y, dtype=tensor_dtype_to_np_dtype(itype))
    res = g.op.Min(x, y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y, itype=itype)
    return res


def aten_sym_not(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "sym_not",
) -> T:
    """sym_not"""
    assert not isinstance(
        x, (bool, g.torch.Tensor)
    ), f"x={x} is constants, this should not happen{g.get_debug_msg()}"
    res = g.op.Not(x, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x)
    return res


def aten_sym_size_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    name: str = "sym_size_int",
) -> T:
    """Shape + Squeeze"""
    assert (
        g.main_opset >= 15
    ), f"aten_sym_size_int is not implemented for opset < 15{g.get_debug_msg()}"
    assert isinstance(dim, int), f"type(dim)={type(int)} must be an int{g.get_debug_msg()}"
    shape_x = g.op.Shape(x, name=name, start=dim, end=dim + 1)
    g.set_type(shape_x, TensorProto.INT64)
    g.set_shape(shape_x, (1,))
    res = g.op.Squeeze(shape_x, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, TensorProto.INT64)
        g.set_shape(res, tuple())
    return res


def aten_sym_sum(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    args,
    name: str = "sym_sum",
) -> T:
    """sym_sum"""
    if len(args) == 0:
        return g.op.Identity(
            g.make_initializer("", np.array(0, dtype=np.int64), source="aten_sym_sum"),
            name=name,
            outputs=outputs,
        )
    args = [
        (
            a
            if isinstance(a, str)
            else g.make_initializer("", np.array(a, dtype=np.int64), source=f"aten_sym_sum.{i}")
        )
        for i, a in enumerate(args)
    ]
    if len(args) == 1:
        return g.op.Identity(args[0], name=name, outputs=outputs)
    if len(args) == 2:
        return g.op.Add(args[0], args[1], name=name, outputs=outputs)
    res = g.op.Sum(*args, name=name, outputs=outputs)
    if not sts:
        g.set_type(res, g.get_type(args[0]))
        g.set_shape(res, g.get_shape(args[0]))
    return res


def aten__to_copy(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
) -> T:
    "identity"
    assert layout in (None, g.torch.strided), f"_to_copy implemented with layout={layout!r}"
    # assert device is None, f"_to_copy implemented with device={device!r}"
    assert pin_memory is None, f"_to_copy implemented with pin_memory={pin_memory!r}"
    assert not non_blocking, f"_to_copy implemented with non_blocking={non_blocking!r}"
    assert memory_format is None, f"_to_copy implemented with memory_format={memory_format!r}"
    if dtype is None and device is None:
        return g.op.Identity(x, outputs=outputs, name="_to_copy")
    itype = torch_dtype_to_onnx_dtype(dtype)
    assert (
        isinstance(itype, int) and itype > 0
    ), f"Unexpected value for itype={itype}, dtype={dtype}"
    res = g.op.Cast(x, to=itype, outputs=outputs, name="_to_copy")
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=itype, device=device)
    return res


def aten_t(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, name: str = "t"
) -> T:
    "transpose"
    res = g.op.Transpose(x, perm=[1, 0], outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = list(g.get_shape(x))
            assert len(shape) == 2, f"Unexpected shape={shape}, should be 2D"
            shape[0], shape[1] = shape[1], shape[0]
            g.set_shape(res, tuple(shape))
        else:
            g.set_rank(res, g.get_rank(x))
    return res


def aten_take(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: T,
    name: str = "take",
) -> T:
    """Gathers flattened input values with the shape of the indices."""
    res = g.op.Gather(
        g.op.Reshape(x, np.array([-1], dtype=np.int64), name=name),
        indices,
        name=name,
        outputs=outputs,
    )
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(indices):
            g.set_shape(res, g.get_shape(indices))
        elif g.has_rank(indices):
            g.set_rank(res, g.get_rank(indices))
    return res


def aten_tan(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "tan"
    res = g.make_node("Tan", [x], outputs, name="tan")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_tanh(g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T) -> T:
    "tanh"
    res = g.make_node("Tanh", [x], outputs, name="tanh")
    if not sts:
        set_type_shape_unary_op(g, outputs[0], x)
    return res


def aten_tanhshrink(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "tanhshrink",
) -> T:
    """Computes tanhshrink: x - tanh(x)."""
    tanh_x = g.op.Tanh(x, name=name)
    res = g.op.Sub(x, tanh_x, outputs=outputs, name=name)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_tanh_backward(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], out_grad: T, y: T
) -> T:
    "tanh backward"
    # out_grad * (1 - y * y)
    dtype = tensor_dtype_to_np_dtype(g.get_type(y))
    yy = g.op.Pow(y, np.array([2], dtype=np.int64), name="tanh_backward")
    _1yy = g.op.Sub(np.array([1], dtype=dtype), yy, name="tanh_backward")
    res = g.op.Mul(out_grad, _1yy, outputs=outputs, name="tanh_backward")

    set_type_shape_unary_op(g, yy, y)
    set_type_shape_unary_op(g, _1yy, y)
    if not sts:
        set_type_shape_unary_op(g, res, y)
    return res


def _aten_tensor_int1(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    indices: Tuple[Any, ...],
    axes: List[int],
    expand_axes: List[int],
    name: str = "_aten_tensor_int1",
) -> T:
    assert isinstance(axes, list), f"Unexpected type {type(axes)} for axes"
    assert all_int(axes), f"Expected only integer axis but got {axes}"
    assert all_int(indices), f"Expected only integer axis but got {indices}"
    assert len(axes) == 1, f"Length mismatch {len(axes)} != 1"

    # axes
    indices_name = g.unique_name(f"{outputs[0]}_indices")
    g.make_initializer(
        indices_name, np.array(indices, dtype=np.int64), source="_aten_tensor_int1.indices"
    )

    res = g.make_node(
        "Gather", [input_name, indices_name], outputs=outputs, axis=axes[0], name=name
    )

    if expand_axes:
        raise RuntimeError(f"Not implemented when expand_axes={expand_axes}.")
    if not sts:
        dtype = g.get_type(input_name)
        g.set_type(res, dtype)
        if g.has_shape(input_name):
            shape = g.get_shape(input_name)
            new_shape = g._apply_slice_to_shape(
                shape, indices, axes=axes, expand_axes=expand_axes
            )
            if g.has_shape(outputs[0]) and new_shape != g.get_shape(outputs[0]):
                raise RuntimeError(
                    f"Shape for node {res!r} is already set to "
                    f"{g.get_shape(res)} with type "
                    f"{g.get_type(res)} (expecting {dtype}) "
                    f"new_shape={new_shape}, shape={shape}, index_slice={indices}, "
                    f"axes={axes}, expand_axes={expand_axes}"
                    f"{g.get_debug_msg()}"
                )
            g.set_shape(res, new_shape)
        else:
            g.set_rank(res, g.get_rank(input_name))
    return res


def aten_tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    indices: Optional[Tuple[Any, ...]] = None,
    dtype: Optional[Any] = None,
    device: Optional[Any] = None,  # ignored – ONNX device placement is runtime-controlled
    requires_grad: bool = False,  # ignored – ONNX has no autograd
) -> T:
    "[..., :, ...]"
    if indices is None:
        # x is some data to convert into a Tensor
        if isinstance(x, (int, float, bool)):
            if dtype is not None:
                onnx_type = dtype_to_tensor_dtype(dtype)
                np_dtype = tensor_dtype_to_np_dtype(onnx_type)
            elif isinstance(x, bool):
                np_dtype = np.bool_
            elif isinstance(x, int):
                np_dtype = np.int64
            else:
                np_dtype = np.float32
            cst = np.array(x, dtype=np_dtype)
            return g.make_initializer(outputs[0], cst, source="aten_tensor.scalar")
        if isinstance(x, list) and all_int_or_float(x):
            if dtype is not None:
                onnx_type = dtype_to_tensor_dtype(dtype)
                np_dtype = tensor_dtype_to_np_dtype(onnx_type)
                cst = np.array(x, dtype=np_dtype)
            elif all_int(x):
                cst = np.array(x, dtype=np.int64)
            elif all_float(x):
                cst = np.array(x, dtype=np.float32)
            else:
                raise RuntimeError(
                    f"Unable to convert to guess value dtype for x={x}{g.get_debug_msg()}"
                )

            return g.make_initializer(outputs[0], cst, source="aten_tensor.list")
        raise RuntimeError(f"Unable to convert a value into a tensor, x={x}{g.get_debug_msg()}")

    if isinstance(indices, tuple) and len(indices) == 1:
        if isinstance(indices[0], list) and all_int(indices[0]):
            return _aten_tensor_int1(g, sts, outputs, x, indices, [0], [])
    raise RuntimeError(f"Unable to handle getitem with indices={indices}{g.get_debug_msg()}")


def aten_threshold_backward(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    grad_output: T,
    x: T,
    threshold: float,
    name: str = "threshold_backward",
) -> T:
    "lessorequal"
    dtype = tensor_dtype_to_np_dtype(g.get_type(grad_output))
    le = g.op.LessOrEqual(x, np.array([threshold], dtype=dtype), name=name)
    res = g.op.Where(le, np.array([0], dtype=dtype), grad_output, outputs=outputs, name=name)
    set_type_shape_unary_op(g, le, x, TensorProto.BOOL)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_transpose(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    dim0: int,
    dim1: int,
    name: str = "transpose",
) -> T:
    "transpose"
    perm = list(range(g.rank(input_name)))
    perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
    res = g.make_node("Transpose", [input_name], outputs, perm=perm, name=name)
    if not sts:
        g.set_type(outputs[0], g.get_type(input_name))
        if g.has_shape(input_name):
            shape = list(g.get_shape(input_name))
            shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
            g.set_shape(outputs[0], tuple(shape))
        elif g.has_rank(input_name):
            g.set_rank(outputs[0], g.has_rank(input_name))
    return res


def aten_transpose_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    dim0: int,
    dim1: int,
    name: str = "transpose_int",
) -> T:
    "transpose"
    return aten_transpose(g, sts, outputs, input_name, dim0, dim1, name=name)


def aten_numpy_T(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    name: str = "numpy_T",
) -> T:
    "transpose"
    return aten_transpose(g, sts, outputs, input_name, 1, 0, name=name)


def aten_to(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    *args: List[Any],
    name: str = "to",
    **kwargs: Dict[str, Any],
) -> T:
    "cast"
    from ._aten_methods import aten_meth_to

    return aten_meth_to(g, sts, outputs, input_name, *args, name=name, **kwargs)


def aten_to_device(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    *args: List[Any],
    name: str = "to_device",
    **kwargs: Dict[str, Any],
) -> T:
    "to_device -> Identity, Cast"
    from ._aten_methods import aten_meth_to

    return aten_meth_to(g, sts, outputs, input_name, *args, name=name, **kwargs)


def aten_to_dtype(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    *args: List[Any],
    name: str = "to_dtype",
    **kwargs: Dict[str, Any],
) -> T:
    "cast"
    from ._aten_methods import aten_meth_to

    return aten_meth_to(g, sts, outputs, input_name, *args, name=name, **kwargs)


def aten_to_dtype_layout(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    input_name: T,
    *args: List[Any],
    name: str = "to_dtype_layout",
    **kwargs: Dict[str, Any],
) -> T:
    "cast"
    from ._aten_methods import aten_meth_to

    return aten_meth_to(g, sts, outputs, input_name, *args, name=name, **kwargs)


def aten_topk(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    k: T,
    dim: int = -1,
    largest: bool = True,
    sorted: bool = True,
    name="topk",
) -> Tuple[T, T]:
    """topk"""
    assert len(outputs) == 2, f"topk not implemented for outputs={outputs}{g.get_debug_msg()}"
    res = g.op.TopK(
        x,
        (
            np.array([k], dtype=np.int64)
            if isinstance(k, int)
            else g.op.Reshape(k, g.MINUS_ONE, name=name)
        ),
        axis=dim,
        largest=1 if largest else 0,
        sorted=1 if sorted else 0,
        outputs=outputs,
    )
    if not res:
        g.set_type(res[0], g.get_type(x))
        g.set_type(res[1], TensorProto.INT64)
        g.get_rank(res[0], g.get_rank(x))
        g.get_rank(res[1], g.get_rank(x))
    return res


def aten_tril(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, diagonal: int = 0
) -> T:
    """tril"""

    if diagonal == 0:
        res = g.op.Trilu(x, upper=0, outputs=outputs)
    else:
        res = g.op.Trilu(x, np.array(diagonal, dtype=np.int64), upper=0, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_true_divide(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "true_divide",
) -> T:
    """Delegates true division to the truediv implementation."""
    return aten_truediv(g, sts, outputs, x, y, name=name)


def aten_true_divide_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "true_divide_Tensor",
) -> T:
    """Delegates true division (Tensor overload) to the truediv implementation."""
    return aten_truediv(g, sts, outputs, x, y, name=name)


def aten_true_divide_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "true_divide_Scalar",
) -> T:
    """Delegates true division (Scalar overload) to the truediv implementation."""
    return aten_truediv(g, sts, outputs, x, y, name=name)


def aten_truediv(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "truediv",
) -> T:
    "truediv"
    assert (not isinstance(x, str) or g.has_type(x)) and (
        not isinstance(y, str) or g.has_type(y)
    ), f"Missing types for {x!r} and {y!r}{g.get_debug_msg()}"
    itypes = {TensorProto.INT32, TensorProto.INT64, TensorProto.UINT32, TensorProto.UINT64}
    if (isinstance(x, int) or g.get_type(x) in itypes) and (
        isinstance(y, int) or g.get_type(y) in itypes
    ):
        # The division needs to
        itype = g.get_type_known(outputs[0])
        if itype is None or itype not in itypes:
            name = f"{name}B"
            # Let's cast, the default is float32 with torch.
            if itype is None:
                itype = TensorProto.FLOAT
            dtype = tensor_dtype_to_np_dtype(itype)
            res = g.op.Div(
                (
                    g.op.Cast(x, to=itype, name=name)
                    if isinstance(x, str)
                    else np.array(x, dtype=dtype)
                ),
                (
                    g.op.Cast(y, to=itype, name=name)
                    if isinstance(y, str)
                    else np.array(y, dtype=dtype)
                ),
                outputs=outputs,
                name=name,
            )
            if not sts:
                set_type_shape_binary_op(g, outputs[0], x, y, itype=itype)
            return res

    x, y = prepare_inputs_homogeneous_operator(g, x, y)
    res = g.op.Div(x, y, outputs=outputs, name=f"{name}A")
    if not sts:
        set_type_shape_binary_op(g, outputs[0], x, y)
    return res


def aten_triu(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    diagonal: Union[int, T] = 0,
) -> T:
    """trilu"""
    if isinstance(diagonal, int):
        k = np.array(diagonal, dtype=np.int64)
    elif isinstance(diagonal, str):
        k = diagonal
    elif isinstance(diagonal, g.torch.Tensor):
        assert tuple(diagonal.shape) in (
            tuple(),
            (1,),
        ), f"Unexpected for diagonal={diagonal}{g.get_debug_msg()}"
        value = int(
            diagonal.cpu().numpy() if len(diagonal.shape) == 0 else diagonal.cpu().numpy()[0]
        )
        k = np.array(value, dtype=np.int64)
    else:
        raise AssertionError(
            f"triu: unexpected type={type(diagonal)} for diagonal{g.get_debug_msg()}"
        )
    res = g.op.Trilu(x, k, upper=1, name="triu", outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_trunc(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    name: str = "aten_trunc",
) -> T:
    """aten_trunc"""
    res = g.op.Mul(
        g.op.Floor(g.op.Abs(x, name=name), name=name),
        g.op.Sign(x, name=name),
        name=name,
        outputs=outputs,
    )
    if not sts:
        set_type_shape_unary_op(g, res, x)
    return res


def aten_type_as(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    other: int,
    name: str = "type_as",
) -> T:
    """castlike"""
    if g.get_type(x) == g.get_type(other):
        return g.op.Identity(x, name=name, outputs=outputs)
    # res = g.op.CastLike(x, other, name=name, outputs=outputs)
    res = g.op.Cast(x, to=g.get_type(other), name=name, outputs=outputs)
    if not sts:
        set_type_shape_unary_op(g, res, x, itype=g.get_type(other))
    return res


def aten_unbind_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int = 0,
    use_sequence: bool = False,
    name: str = "unbind.int",
) -> Tuple[T, ...]:
    """split"""
    assert not use_sequence, f"Not implemented for use_sequence={use_sequence}"
    assert g.has_shape(x), f"Not implemented when the input {x!r} has no shape{g.get_debug_msg()}"
    shape = g.get_shape(x)
    if isinstance(shape[dim], int):
        n = shape[dim]
    elif len(outputs) > 1:
        n = len(outputs)
    else:
        raise AssertionError(
            f"Not implemented when shape on this axis is dynamic "
            f"dim={dim}, name={name!r}, shape={shape!r}{g.get_debug_msg()}"
        )

    if n == 1:
        out = g.unique_name(f"{outputs[0]}#0")
        return (
            g.op.SqueezeAnyOpset(x, np.array([dim], dtype=np.int64), outputs=[out], name=name),
        )

    if len(outputs) == 1:
        o = outputs[0]
        unbind_outputs = [f"{o}_u{i}" for i in range(n)]
        new_outputs = [g.unique_name(f"{o}#{i}") for i in range(n)]
    else:
        unbind_outputs = [g.unique_name(f"{o}{i}") for i, o in enumerate(outputs)]
        new_outputs = outputs

    res = g.make_node("Split", [x], unbind_outputs, axis=dim, num_outputs=n, name=name)
    dim_np = g.make_initializer(
        "", np.array([dim], dtype=np.int64), source="aten_unbind_int.dim_np"
    )
    final = []
    for o, u in zip(new_outputs, res):
        final.append(g.make_node("Squeeze", [u, dim_np], [o], name=name))
    res = tuple(final)
    if not sts:
        shape = g.get_shape(x)
        new_shape = list(shape)
        del new_shape[dim]
        t = g.get_type(x)
        for o in res:
            g.set_type(o, t)
            g.get_shape(o, new_shape)
    return res


def aten_unflatten_int(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    sizes: List[int],
    name: str = "unflatten_int",
) -> T:
    "unflatten --> Reshape"
    assert isinstance(dim, int), f"dim={dim} is not an int{g.get_debug_msg()}"
    assert g.has_rank(x), f"rank(x) is missing{g.get_debug_msg()}"
    if all(isinstance(d, int) for d in sizes):
        if 0 in sizes:
            # Empty indices replace the axis with `sizes` without Reshape's copy-on-zero rule.
            return g.op.Gather(
                x, np.empty(sizes, dtype=np.int64), axis=dim, name=name, outputs=outputs
            )
        if dim == -1 or dim == g.get_rank(x) - 1:
            res = g.op.Reshape(
                x,
                np.array([*[0 for i in range(g.get_rank(x) - 1)], *sizes], dtype=np.int64),
                name=name,
                outputs=outputs,
            )
            if sts:
                g.set_type(res, g.get_type(x))
                if g.has_shape(x):
                    sh = list(g.get_shape(x))
                    if all(i > 0 for i in sizes):
                        g.set_shape(res, (*sh[:-1], *sizes))
                    elif isinstance(sh[dim], int):
                        sh2 = list(sizes)
                        sh2[sh2.index(-1)] = int(sh[dim] // np.prod([i for i in sizes if i > 0]))
                        g.set_shape(res, (*sh[:-1], *sh2))
                    else:
                        g.set_rank(res, g.get_rank(x) + len(sizes) - 1)
                else:
                    g.set_rank(res, g.get_rank(x) + len(sizes) - 1)
            return res

        if g.has_shape(x) and is_static_shape(g.get_shape(x)):
            shape = list(g.get_shape(x))
            dim = (dim + len(shape)) % len(shape)
            shape[dim : dim + 1] = sizes
            return g.op.Reshape(x, np.array(shape, dtype=np.int64), name=name, outputs=outputs)

        if dim == 0:
            shape = g.op.Shape(x, name=name, start=1)
            new_shape = g.op.Concat(np.array(sizes, dtype=np.int64), shape, axis=0, name=name)
            res = g.op.Reshape(x, new_shape, name=name, outputs=outputs)
            if sts:
                g.set_type(res, g.get_type(x))
                if g.has_shape(x):
                    sh = list(g.get_shape(x))
                    if all(i > 0 for i in sizes):
                        g.set_shape(res, (*sh[:-1], *sizes))
                    elif isinstance(sh[dim], int):
                        sh2 = list(sizes)
                        sh2[sh2.index(-1)] = int(sh[dim] // np.prod([i for i in sizes if i > 0]))
                        g.set_shape(res, (*sh[:-1], *sh2))
                    else:
                        g.set_rank(res, g.get_rank(x) + len(sizes) - 1)
                else:
                    g.set_rank(res, g.get_rank(x) + len(sizes) - 1)
            return res

        shape1 = g.op.Shape(x, end=dim, name=name)
        shape2 = g.op.Shape(x, start=dim + 1, name=name)
        new_shape = g.op.Concat(
            shape1, np.array(sizes, dtype=np.int64), shape2, axis=0, name=name
        )
        res = g.op.Reshape(x, new_shape, name=name, outputs=outputs)
        if sts:
            g.set_type(res, g.get_type(x))
            if g.has_shape(x):
                sh = list(g.get_shape(x))
                g.set_shape(res, (*sh[:dim], *sizes, *sh[dim + 1 :]))
            elif g.has_rank(x):
                g.set_rank(res, g.get_rank(x) + len(sizes) - 1)
        return res

    # dynamic sizes
    rkx = g.get_rank(x)
    concat_inputs = [g.op.Shape(x, end=dim, name=name)] if dim > 0 else []
    for s in sizes:
        if isinstance(s, int):
            concat_inputs.append(np.array([s], dtype=np.int64))
        else:
            concat_inputs.append(g.op.UnsqueezeAnyOpset(s, g.ZERO, name=name))
    if ((dim + rkx) % rkx) + 1 < rkx:
        concat_inputs.append(g.op.Shape(x, start=dim + 1, name=name))
    new_shape = g.op.Concat(*concat_inputs, axis=0, name=name)
    res = g.op.Reshape(x, new_shape, name=name, outputs=outputs)
    if sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x) and -1 not in sizes:
            sh = g.get_shape(x)
            g.set_shape(res, (*sh[:dim], *sizes, *sh[dim + 1 :]))
        else:
            g.set_rank(res, g.get_rank(x) + len(sizes) - 1)
    return res


def aten_unfold(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dimension: int,
    size: int,
    step: int,
    name: str = "unfold",
) -> T:
    "unfold"
    assert g.has_shape(x), f"Not implemented when x={x!r} has no shape{g.get_debug_msg()}"
    shape = g.get_shape(x)
    rk = len(shape)
    if rk == 0:
        if size == 1:
            return g.op.UnsqueezeAnyOpset(x, g.ZERO, name=name, outputs=outputs)
        vector = g.op.UnsqueezeAnyOpset(x, g.ZERO, name=name)
        return g.op.Slice(vector, g.ZERO, g.ZERO, g.ZERO, name=name, outputs=outputs)

    dimension = dimension + rk if dimension < 0 else dimension
    sizedim = shape[dimension]
    assert is_static_dimension(
        sizedim
    ), f"Dynamic shape is not implemented for x={x!r} and shape={shape!r}{g.get_debug_msg()}"

    stack = [
        g.op.Slice(
            x,
            np.array([low], dtype=np.int64),
            np.array([low + size], dtype=np.int64),
            np.array([dimension], dtype=np.int64),
            name=name,
        )
        for low in range(0, sizedim - size + 1, step)
    ]
    perm = list(range(rk))
    perm.append(perm.pop(dimension))
    unsqueeze = [
        g.op.UnsqueezeAnyOpset(
            g.op.Transpose(t, perm=perm, name=name),
            np.array([dimension], dtype=np.int64),
            name=name,
        )
        for t in stack
    ]
    if len(unsqueeze) == 1:
        return g.op.Identity(unsqueeze[0], name=name, outputs=outputs)
    return g.op.Concat(*unsqueeze, axis=dimension, name=name, outputs=outputs)


def aten_unique_consecutive(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    return_inverse: bool = False,
    return_counts: bool = False,
    dim: Optional[int] = None,
    name: str = "unique_consecutive",
) -> Tuple[T, ...]:
    """unique_consecutive"""
    assert g.get_type(x), f"type is missing for x={x!r}{g.get_debug_msg()}"
    itype = g.get_type(x)
    assert itype in (TensorProto.INT32, TensorProto.INT64), (
        f"This function is only implemented for INT32 and INT64 but "
        f"type(x) is {onnx_dtype_name(itype)}{g.get_debug_msg()}"
    )
    original_x = x
    if dim is None:
        assert g.has_rank(x), f"Rank of x={x!r} must be known if dim={dim}{g.get_debug_msg()}"
        if g.get_rank(x) != 1:
            x = g.op.Reshape(x, g.MINUS_ONE, name=name)
    else:
        assert g.has_rank(x), f"Rank of x={x!r} must be known {g.get_debug_msg()}"
        assert g.get_rank(x) == 1 and dim == 0, (
            f"Not implemented for x={x!r} with rank={g.get_rank(x)} and dim={dim}"
            f"{g.get_debug_msg()}"
        )

    shape_x = g.op.Shape(x, name=name)
    previous = g.op.Slice(x, g.ZERO, g.MINUS_ONE, g.ZERO, name=name)
    current = g.op.Slice(x, g.ONE, shape_x, g.ZERO, name=name)
    changed = g.op.Not(g.op.Equal(previous, current, name=name), name=name)
    # The first element always starts a group; an empty input has no group.
    diff = g.op.Slice(
        g.op.Concat(np.array([True]), changed, axis=0, name=name),
        g.ZERO,
        shape_x,
        g.ZERO,
        name=name,
    )
    res = g.op.Compress(x, diff, axis=0, name=name, outputs=outputs[:1])
    new_dim = g.unique_dimension_name("unique_consecutive")
    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_shape(res, (new_dim,))
    if len(outputs) == 1:
        return res

    # Not requested but the fx graph still wants them, so we give dummies.
    assert (
        len(outputs) == 3
    ), f"Unexpected number of expected outputs={outputs}{g.get_debug_msg()}"

    # PyTorch nightly changed unique_consecutive to return int64 for inverse and
    # counts even when the input is int32.  Determine per-output types from sts
    # (sts["dtype"] is a tuple for multi-output ops) so that the ONNX ops
    # produce the correct dtype and avoid a type-conflict with _set_shape_and_type.
    sts_dtype = sts.get("dtype") if sts else None

    def _out_itype(idx: int) -> int:
        if isinstance(sts_dtype, tuple) and len(sts_dtype) > idx and sts_dtype[idx] is not None:
            return torch_dtype_to_onnx_dtype(sts_dtype[idx])
        return itype

    inv_itype = _out_itype(1)
    cnt_itype = _out_itype(2)

    inverse = g.op.Sub(
        g.op.CumSum(g.op.Cast(diff, to=inv_itype, name=name), g.ZERO, name=name),
        g.ONE if inv_itype == TensorProto.INT64 else np.array([1], dtype=np.int32),
        name=name,
        outputs=outputs[1:2] if x == original_x else None,
    )
    if x != original_x:
        reshape_attrs = {"allowzero": 1} if g.main_opset >= 14 else {}
        inverse = g.op.Reshape(
            inverse,
            g.op.Shape(original_x, name=name),
            name=name,
            outputs=outputs[1:2],
            **reshape_attrs,
        )
    shape_x_cast = (
        shape_x if cnt_itype == TensorProto.INT64 else g.op.Cast(shape_x, to=cnt_itype, name=name)
    )
    indices = g.op.Range(
        g.ZERO_NO_DIM if cnt_itype == TensorProto.INT64 else np.array(0, dtype=np.int32),
        g.op.SqueezeAnyOpset(shape_x_cast, name=name),
        g.ONE_NO_DIM if cnt_itype == TensorProto.INT64 else np.array(1, dtype=np.int32),
        name=name,
    )
    points = g.op.Compress(indices, diff, axis=0, name=name)
    g.set_type(points, cnt_itype)
    g.set_shape(points, (new_dim,))
    lagp = g.op.Slice(
        g.op.Concat(points, shape_x_cast, axis=0, name=name),
        g.ONE,
        np.array([_INT64_MAX], dtype=np.int64),
        g.ZERO,
        name=name,
    )
    counts = g.op.Sub(lagp, points, name=name, outputs=outputs[2:])
    if not sts:
        set_type_shape_unary_op(g, inverse, original_x, itype=inv_itype)
        g.set_type(counts, cnt_itype)
        g.set_shape(counts, (new_dim,))
    return (res, inverse, counts)


def aten_unsqueeze(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    name: str = "unsqueeze",
) -> T:
    "unsqueeze"
    assert isinstance(dim, int), f"Not implemented for dim={dim!r}"
    res = g.op.UnsqueezeAnyOpset(x, np.array([dim], dtype=np.int64), outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = list(g.get_shape(x))
            shape.insert(dim, 1)
            g.set_shape(res, tuple(shape))
        else:
            g.set_rank(res, g.get_rank(x) + 1)
    return res


def aten_unsqueeze_(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dim: int,
    name: str = "unsqueeze_",
) -> T:
    "`unsqueeze_`, inplace modifications are not allowed, we assume they were removed"
    assert isinstance(dim, int), f"Not implemented for dim={dim!r}"
    res = g.op.UnsqueezeAnyOpset(x, np.array([dim], dtype=np.int64), outputs=outputs, name=name)
    if not sts:
        g.set_type(res, g.get_type(x))
        if g.has_shape(x):
            shape = list(g.get_shape(x))
            shape.insert(dim, 1)
            g.set_shape(res, tuple(shape))
        else:
            g.set_rank(res, g.get_rank(x) + 1)
    return res


def _aten_upsample_output_size(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    mode: str,
    coordinate_transformation_mode: str,
    d: int,
    name: str = "upsample_output_size",
    antialias: bool = False,
) -> T:
    batch_channel = None
    if g.has_shape(x):
        shape = g.get_shape(x)
        if is_static_shape(shape):
            batch_channel = g.make_initializer(
                "",
                np.array(shape[:2], dtype=np.int64),
                source="_aten_upsample_output_size.batch_channel",
            )
    if batch_channel is None:
        batch_channel = g.op.Shape(x, start=0, end=2, name=name)
    if isinstance(output_size, (tuple, list)):
        if is_static_shape(output_size):
            rsize = g.make_initializer(
                "",
                np.array(output_size, dtype=np.int64),
                source="_aten_upsample_output_size.rsize",
            )
        else:
            concat_inputs = []
            for o in output_size:
                if isinstance(o, str):
                    concat_inputs.append(g.op.UnsqueezeAnyOpset(o, g.ZERO, name=name))
                elif isinstance(o, int):
                    concat_inputs.append(np.array([o], dtype=np.int64))
                else:
                    raise RuntimeError(
                        f"Unexpected type {type(o)} in output_size={output_size}"
                        f"{g.get_debug_msg()}"
                    )
            rsize = g.op.Concat(*concat_inputs, axis=0, name=name)
    else:
        assert isinstance(
            output_size, str
        ), f"Unexpected type {type(output_size)} for output_size"
        rsize = output_size
    new_output_size = g.op.Concat(batch_channel, rsize, axis=0, name=name)
    resize_kwargs: Dict[str, Any] = dict(
        mode=mode,
        coordinate_transformation_mode=coordinate_transformation_mode,
        nearest_mode="floor",
        outputs=outputs,
        name=name,
    )
    if antialias:
        # ONNX Resize supports antialias since opset 18.
        resize_kwargs["antialias"] = 1
    res = g.op.Resize(x, None, None, new_output_size, **resize_kwargs)
    if not sts:
        g.set_type(res, g.get_type(x))
        g.set_rank(res, g.get_rank(x))
    return res


def aten_upsample_linear1d_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scales: Optional[float] = None,
    name: str = "upsample_linear1d_vec",
) -> T:
    """upsample_linear1d"""
    assert scales is None, f"Unexpected scales={scales!r}{g.get_debug_msg()}"
    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="linear",
        coordinate_transformation_mode=(
            "align_corners" if align_corners else "pytorch_half_pixel"
        ),
        d=1,
        name=name,
    )


def aten_upsample_nearest2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    scale_h: Optional[float] = None,
    scale_w: Optional[float] = None,
    name: str = "upsample_nearest2d",
) -> T:
    """resize"""
    assert output_size is not None, "Not implemented when size is None"

    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        d=2,
        name=name,
    )


def aten_upsample_nearest3d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    scale_d: Optional[float] = None,
    scale_h: Optional[float] = None,
    scale_w: Optional[float] = None,
    name: str = "upsample_nearest3d",
) -> T:
    """resize"""
    assert output_size is not None, "Not implemented when size is None"

    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        d=3,
        name=name,
    )


def _upsample_compute_output_size(input_size, output_size, scale_factors):
    spatial_dimensions = len(input_size) - 2
    if output_size is not None:
        assert scale_factors is None, f"scale_factors={scale_factors}"
        assert len(output_size) == spatial_dimensions, f"output_size={output_size}"
        return output_size
    if scale_factors is not None:
        assert output_size is None, f"scale_factors={scale_factors}, output_size={output_size}"
        assert len(scale_factors) == spatial_dimensions, f"output_size={scale_factors}"
        output_size = []
        for i, s in enumerate(scale_factors):
            assert isinstance(
                s, (int, float)
            ), f"Not implemented when a shape is dynamic, scale_factors={scale_factors}"
            size = input_size[i + 2]
            assert (
                isinstance(size, int) or s == 1
            ), f"Not implemented for symbolic size {size!r} with scale {s}"
            output_size.append(size if s == 1 else int(size * s))
        return output_size
    raise AssertionError("Either scale_factors or output_size must be specified.")


def aten_upsample_bicubic2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scale_d: Optional[float] = None,
    scale_h: Optional[float] = None,
    name: str = "upsample_bicubic2d",
) -> T:
    """resize"""
    assert output_size is not None, "Not implemented when size is None"

    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="cubic",
        coordinate_transformation_mode=(
            "align_corners" if align_corners else "pytorch_half_pixel"
        ),
        d=2,
        name=name,
    )


def _upsample_bilinear2d_with_scales(
    g: GraphBuilder,
    x: T,
    output_size: T,
    scales: Sequence[Optional[float]],
    outputs: List[str],
    name: str,
) -> T:
    """Samples at the given scales without changing the requested output size."""
    itype = g.get_type(x)
    shape = g.get_shape(x) if g.has_shape(x) else None
    if (
        itype not in (TensorProto.DOUBLE, TensorProto.UINT8)
        and shape is not None
        and is_static_shape(shape[2:])
        and isinstance(output_size, (tuple, list))
        and is_static_shape(output_size)
    ):
        # PyTorch uses identity coordinates on axes whose length does not change.
        resize_scales = np.array(
            [
                1,
                1,
                *(1 if i == o else s or o / i for i, o, s in zip(shape[2:], output_size, scales)),
            ],
            dtype=np.float32,
        )
        spatial_shape = np.array(shape[2:], dtype=np.float64)
        if all(
            np.array_equal(np.floor(spatial_shape.astype(dtype) * resize_scales[2:]), output_size)
            for dtype in (np.float32, np.float64)
        ):
            return g.op.Resize(
                x,
                None,
                resize_scales,
                mode="linear",
                coordinate_transformation_mode="half_pixel",
                outputs=outputs,
                name=name,
            )

    # Resize takes either sizes or float32 scales. When those scales would
    # change the extent or lose double precision, interpolate each axis directly.
    ctype = TensorProto.DOUBLE if itype == TensorProto.DOUBLE else TensorProto.FLOAT
    dtype = np.float64 if ctype == TensorProto.DOUBLE else np.float32
    half, one = np.array(0.5, dtype=dtype), np.array(1, dtype=dtype)
    shape_tensor = g.op.Shape(x, name=name)
    res = x if itype == ctype else g.op.Cast(x, to=ctype, name=name)
    # The byte kernel rounds each pass, starting with the width.
    axes = (1, 0) if itype == TensorProto.UINT8 else (0, 1)
    for i in axes:
        scale = scales[i]
        axis = i + 2
        size = g.op.Gather(shape_tensor, np.array(axis, dtype=np.int64), axis=0, name=name)
        length = (
            g.op.Gather(output_size, np.array(i, dtype=np.int64), axis=0, name=name)
            if isinstance(output_size, str)
            else output_size[i]
        )
        if isinstance(length, int):
            length = np.array(length, dtype=np.int64)
        index = g.op.Cast(
            g.op.Range(g.ZERO_NO_DIM, length, g.ONE_NO_DIM, name=name), to=ctype, name=name
        )
        if scale is not None and scale > 0:
            step = np.array(1 / scale, dtype=dtype)
        else:
            step = g.op.Div(
                g.op.Cast(size, to=ctype, name=name),
                g.op.Cast(length, to=ctype, name=name),
                name=name,
            )
        coord = g.op.Sub(
            g.op.Mul(g.op.Add(index, half, name=name), step, name=name), half, name=name
        )
        same_size = g.op.Equal(size, length, name=name)
        coord = g.op.Where(same_size, index, coord, name=name)
        last = g.op.Sub(size, g.ONE_NO_DIM, name=name)
        coord = g.op.Clip(
            coord, np.array(0, dtype=dtype), g.op.Cast(last, to=ctype, name=name), name=name
        )
        low = g.op.Cast(coord, to=TensorProto.INT64, name=name)
        advance = g.op.And(
            g.op.Not(same_size, name=name), g.op.Less(low, last, name=name), name=name
        )
        high = g.op.Add(low, g.op.Cast(advance, to=TensorProto.INT64, name=name), name=name)
        weight = g.op.Sub(coord, g.op.Cast(low, to=ctype, name=name), name=name)
        if axis == 2:
            weight = g.op.UnsqueezeAnyOpset(weight, np.array([1], dtype=np.int64), name=name)
        lo = g.op.Gather(res, low, axis=axis, name=name)
        hi = g.op.Gather(res, high, axis=axis, name=name)
        res = g.op.Add(
            g.op.Mul(lo, g.op.Sub(one, weight, name=name), name=name),
            g.op.Mul(hi, weight, name=name),
            name=name,
        )
        if itype == TensorProto.UINT8:
            res = g.op.Floor(g.op.Add(res, half, name=name), name=name)
    if itype == ctype:
        return g.op.Identity(res, outputs=outputs, name=name)
    return g.op.Cast(res, to=itype, outputs=outputs, name=name)


def aten_upsample_bilinear2d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
    name: str = "upsample_bilinear2d",
) -> T:
    """resize"""
    assert output_size is not None, "Not implemented when size is None"

    scales = tuple(s if s is not None and s > 0 else None for s in (scales_h, scales_w))
    if not align_corners and any(s is not None for s in scales):
        res = _upsample_bilinear2d_with_scales(g, x, output_size, scales, outputs, name)
        if (
            g.has_shape(x)
            and isinstance(output_size, (tuple, list))
            and is_static_shape(output_size)
        ):
            g.set_shape(res, (*g.get_shape(x)[:2], *output_size), allow_zero=True)
        return res

    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="linear",
        coordinate_transformation_mode=("align_corners" if align_corners else "half_pixel"),
        d=2,
        name=name,
    )


def aten_upsample_bicubic2d_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scale_factors: Optional[Sequence[float]] = None,
    name: str = "upsample_bicubic2d_vec",
) -> T:
    """resize"""
    assert g.has_shape(x), f"Not implemented when {x!r} has no shape{g.get_debug_msg()}"
    osize = _upsample_compute_output_size(g.get_shape(x), output_size, scale_factors)
    return aten_upsample_bicubic2d(
        g,
        sts,
        outputs,
        x,
        osize,
        scale_d=None,
        scale_h=None,
        align_corners=align_corners,
        name=name,
    )


def aten_upsample_bilinear2d_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scale_factors: Optional[Sequence[float]] = None,
    name: str = "upsample_bilinear2d_vec",
) -> T:
    """resize"""
    assert g.has_shape(x), f"Not implemented when {x!r} has no shape{g.get_debug_msg()}"
    osize = _upsample_compute_output_size(g.get_shape(x), output_size, scale_factors)
    return aten_upsample_bilinear2d(
        g,
        sts,
        outputs,
        x,
        osize,
        scales_h=scale_factors[0] if scale_factors is not None else None,
        scales_w=scale_factors[1] if scale_factors is not None else None,
        align_corners=align_corners,
        name=name,
    )


def aten__upsample_bilinear2d_aa(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
    name: str = "_upsample_bilinear2d_aa",
) -> T:
    """resize with antialias"""
    assert output_size is not None, "Not implemented when size is None"

    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="linear",
        coordinate_transformation_mode=(
            "align_corners" if align_corners else "pytorch_half_pixel"
        ),
        d=2,
        name=name,
        antialias=True,
    )


def aten__upsample_bilinear2d_aa_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scale_factors: Optional[Sequence[float]] = None,
    name: str = "_upsample_bilinear2d_aa_vec",
) -> T:
    """resize with antialias"""
    assert g.has_shape(x), f"Not implemented when {x!r} has no shape{g.get_debug_msg()}"
    osize = _upsample_compute_output_size(g.get_shape(x), output_size, scale_factors)
    return aten__upsample_bilinear2d_aa(
        g,
        sts,
        outputs,
        x,
        osize,
        scales_h=None,
        scales_w=None,
        align_corners=align_corners,
        name=name,
    )


def aten__upsample_bicubic2d_aa(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
    name: str = "_upsample_bicubic2d_aa",
) -> T:
    """resize with antialias"""
    assert output_size is not None, "Not implemented when size is None"

    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="cubic",
        coordinate_transformation_mode=(
            "align_corners" if align_corners else "pytorch_half_pixel"
        ),
        d=2,
        name=name,
        antialias=True,
    )


def aten__upsample_bicubic2d_aa_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scale_factors: Optional[Sequence[float]] = None,
    name: str = "_upsample_bicubic2d_aa_vec",
) -> T:
    """resize with antialias"""
    assert g.has_shape(x), f"Not implemented when {x!r} has no shape{g.get_debug_msg()}"
    osize = _upsample_compute_output_size(g.get_shape(x), output_size, scale_factors)
    return aten__upsample_bicubic2d_aa(
        g,
        sts,
        outputs,
        x,
        osize,
        scales_h=None,
        scales_w=None,
        align_corners=align_corners,
        name=name,
    )


def aten_upsample_nearest2d_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: Optional[T] = None,
    scale_factors: Optional[List[int]] = None,
    name: str = "upsample_nearest2d_vec",
) -> T:
    "resize"
    assert g.has_shape(x), f"Not implemented when {x!r} has no shape{g.get_debug_msg()}"
    osize = _upsample_compute_output_size(g.get_shape(x), output_size, scale_factors)
    return aten_upsample_nearest2d(
        g, sts, outputs, x, osize, scale_h=None, scale_w=None, name=name
    )


def aten_upsample_nearest3d_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: Optional[T] = None,
    scale_factors: Optional[List[int]] = None,
    name: str = "upsample_nearest3d_vec",
) -> T:
    "resize"
    assert g.has_shape(x), f"Not implemented when {x!r} has no shape{g.get_debug_msg()}"
    osize = _upsample_compute_output_size(g.get_shape(x), output_size, scale_factors)
    return aten_upsample_nearest3d(
        g, sts, outputs, x, osize, scale_h=None, scale_d=None, scale_w=None, name=name
    )


def aten_upsample_trilinear3d(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scale_d: Optional[float] = None,
    scale_h: Optional[float] = None,
    scale_w: Optional[float] = None,
    name: str = "upsample_trilinear3d",
) -> T:
    """resize"""
    assert output_size is not None, "Not implemented when size is None"

    return _aten_upsample_output_size(
        g,
        sts,
        outputs,
        x,
        output_size,
        mode="linear",
        coordinate_transformation_mode=(
            "align_corners" if align_corners else "pytorch_half_pixel"
        ),
        d=3,
        name=name,
    )


def aten_upsample_trilinear3d_vec(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    output_size: T,
    align_corners: bool,
    scale_factors: Optional[Sequence[float]] = None,
    name: str = "upsample_trilinear3d_vec",
) -> T:
    """resize"""
    assert g.has_shape(x), f"Not implemented when {x!r} has no shape{g.get_debug_msg()}"
    osize = _upsample_compute_output_size(g.get_shape(x), output_size, scale_factors)
    return aten_upsample_trilinear3d(
        g,
        sts,
        outputs,
        x,
        osize,
        scale_h=None,
        scale_d=None,
        scale_w=None,
        align_corners=align_corners,
        name=name,
    )


def aten_interpolate(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    size: Optional[T] = None,
    mode: str = "bilinear",
    align_corners: Optional[bool] = None,
    scale_factor: Optional[Union[float, Sequence[float]]] = None,
    recompute_scale_factor: bool = False,
    antialias: bool = False,
    name: str = "interpolate",
) -> T:
    "interpolate"
    assert g.has_rank(x), f"Rank is missing for {x!r} (interpolate){g.get_debug_msg()}"
    rk = g.get_rank(x)
    if rk - 2 == 2:
        if mode == "bilinear":
            assert not recompute_scale_factor, (
                f"not implemented for recompute_scale_factor={recompute_scale_factor}"
                f"{g.get_debug_msg()}"
            )
            assert not antialias, f"not implemented for antialias={antialias}{g.get_debug_msg()}"
            if isinstance(scale_factor, (int, float)):
                scale_factor = [scale_factor] * (rk - 2)
            return aten_upsample_bilinear2d_vec(
                g,
                sts,
                outputs,
                x,
                output_size=[size] * (rk - 2) if isinstance(size, int) else size,
                align_corners=align_corners,
                scale_factors=scale_factor,
                name=name,
            )
    raise NotImplementedError(
        f"aten_interpolate not implemented for rank(x)={rk}, "
        f"size={size}, mode={mode!r}, align_corners={align_corners!r}, "
        f"scale_factor={scale_factor!r}, "
        f"recompute_scale_factor={recompute_scale_factor}, antialias={antialias}"
        f"{g.get_debug_msg()}"
    )


def aten_view(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    size: T,
    node_name: str = "view",
) -> T:
    "slice"
    if isinstance(size, (int, tuple, list)):
        asize = [size] if isinstance(size, int) else list(size)
        if len(asize) == 0:
            # Squeeze?
            assert g.has_shape(x) and g.get_shape(x) in (tuple(), (1,)), (
                f"Cannot reshape {x!r} if its shape is "
                f"{g.get_shape(x) if g.has_shape(x) else '?'}"
                f"{g.get_debug_msg()}"
            )
            if g.get_shape(x) == tuple():
                return g.op.Identity(x, name=node_name, outputs=outputs)
            return g.op.SqueezeAnyOpset(x, g.ZERO, name=node_name, outputs=outputs)

        if is_static_shape(asize):
            asize = np.array(asize, dtype=np.int64)
            assert (
                len(asize.shape) == 1
            ), f"Unexpected shape for view, size={size}{g.get_debug_msg()}"
        elif g.is_dynamic_shape(asize):
            asize = g.make_shape_from_results(asize, name=node_name)
        else:
            raise RuntimeError(f"aten_view not implemented when size={size!r}{g.get_debug_msg()}")
        res = g.op.Reshape(x, asize, outputs=outputs, name=node_name)
        if not sts:
            set_type_shape_reshape(g, res, x, asize)
        return res

    csize = g.op.Cast(size, to=TensorProto.INT64, name=node_name)
    res = g.op.Reshape(x, csize, outputs=outputs, name=node_name)
    if not sts:
        set_type_shape_reshape(g, res, x, size)
    return res


def aten__unsafe_view(
    g: GraphBuilder, sts: Optional[Dict[str, Any]], outputs: List[str], x: T, size: T
) -> T:
    "slice"
    return aten_view(g, sts, outputs, x, size, node_name="_unsafe_view")


def aten_where(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    condition: T,
    x: Optional[T] = None,
    other: Optional[T] = None,
    name: str = "where",
) -> T:
    """where"""
    if other is None and x is None:
        return aten_nonzero(g, sts, outputs, condition, as_tuple=True, name=f"{name}_nonzero")
    assert x, f"where: x is missing{g.get_debug_msg()}"
    assert isinstance(
        condition, str
    ), f"Unexpected type for condition {type(condition)}{g.get_debug_msg()}"
    assert isinstance(x, str), f"Unexpected type for x {type(x)}{g.get_debug_msg()}"
    if isinstance(other, (float, int)):
        assert g.has_type(x), f"missing type for x={x!r}{g.get_debug_msg()}"
        other = np.array(other, dtype=tensor_dtype_to_np_dtype(g.get_type(x)))
    assert other is not None, f"where: other is missing{g.get_debug_msg()}"
    res = g.op.Where(condition, x, other, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, condition, x, other, begin=1)
    return res


def aten_where_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    condition: T,
    x: T,
    other: T,
    name: str = "where_Scalar",
) -> T:
    """
    where

    This function may introduce some type issues when 'x' and 'other' are both floats.
    Implicit cast may be done by torch. Checks what happens after this node.
    """
    if isinstance(x, float) and isinstance(other, float) and g.get_type_known(outputs[0]):
        itype = g.get_type_known(outputs[0])
        dtype = tensor_dtype_to_np_dtype(itype)
        res = g.op.Where(
            condition,
            np.array(x, dtype=dtype),
            np.array(other, dtype=dtype),
            name=name,
            outputs=outputs,
        )
        if not sts:
            g.set_type(res, itype)
            if g.has_shape(condition):
                g.set_shape(res, g.get_shape(condition))
            elif g.has_rank(condition):
                g.set_rank(res, g.get_rank(condition))
        return res

    if isinstance(x, float) and isinstance(other, str):
        assert g.has_type(other), f"Type is missing for {other!r}{g.get_debug_msg()}"
        dtype = tensor_dtype_to_np_dtype(g.get_type(other))
        x = np.array([x], dtype=dtype)

    if isinstance(x, str) and isinstance(other, float):
        assert g.has_type(x), f"Type is missing for {x!r}{g.get_debug_msg()}"
        dtype = tensor_dtype_to_np_dtype(g.get_type(x))
        other = np.array([other], dtype=dtype)

    assert isinstance(x, str) or isinstance(other, str), (
        f"aten_where not implemented when both constants are float, "
        f"x={x}, other={other}{g.get_debug_msg()}"
    )
    return aten_where(g, sts, outputs, condition, x, other, name=name)


def aten_where_ScalarOther(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    condition: T,
    x: T,
    other: T,
    name: str = "where_ScalarOther",
) -> T:
    "where"
    return aten_where_Scalar(g, sts, outputs, condition, x, other, name=name)


def aten_where_ScalarSelf(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    condition: T,
    x: T,
    other: T,
    name: str = "where_ScalarSelf",
) -> T:
    """where"""
    return aten_where_Scalar(g, sts, outputs, condition, x, other, name=name)


def aten_where_self(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    condition: T,
    x: T,
    other: T,
    name: str = "where_self",
) -> T:
    """where"""
    return aten_where(g, sts, outputs, condition, x, other, name=name)


def aten_wrap_with_autocast(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    device_type: str,
    dtype: Optional["torch.dtype"],  # noqa: F821
    enabled: bool,
    cache_enabled: Optional[bool],
    wrapped_func,
    *args: Sequence[T],
    **kwargs,
) -> T:
    "identity, calling a local function"
    # dtype is mentioned in the doc_string and should remain unless the graph is inlined.
    assert g.has_local_function(
        wrapped_func, domain=g.local_domain
    ), f"No local function {wrapped_func!r}, domain={g.local_domain!r}\n{g.pretty_text()}"
    assert all(
        isinstance(_, str) for _ in args
    ), f"Unexpected input types args={args}{g.get_debug_msg()}"

    # When autocast is enabled with a floating-point target dtype, torch.export
    # captures the body subgraph with the *original* input dtypes (e.g. float32).
    # CustomTracer.fix_autocast_subgraph_dtypes (called from remove_inplace_nodes)
    # promotes the body's placeholder meta["val"] to the autocast dtype so the
    # function body is consistently typed.  The casts here additionally cover the
    # call-site: the main graph still passes float32 tensors, so we must cast
    # them to the autocast target dtype before calling the local function.
    _FLOAT_DTYPES = frozenset(
        {TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16, TensorProto.BFLOAT16}
    )
    cast_args = list(args)
    if enabled and dtype is not None:
        onnx_dtype = torch_dtype_to_onnx_dtype(dtype)
        if onnx_dtype in _FLOAT_DTYPES:
            for i, a in enumerate(cast_args):
                if g.has_type(a):
                    a_type = g.get_type(a)
                    if a_type in _FLOAT_DTYPES and a_type != onnx_dtype:
                        cast_args[i] = _cast_inputs(
                            g, a, onnx_dtype, name="wrap_with_autocast_cast"
                        )

    local_outputs = g.get_local_function_outputs(wrapped_func, domain=g.local_domain)
    if len(outputs) == len(local_outputs):
        return g.make_node(
            wrapped_func,
            cast_args,
            outputs,
            name="wrap_with_autocast",
            domain=g.local_domain,
            doc_string=f"wrap_with_autocast(..., dtype={dtype})" if dtype is not None else "",
        )
    assert len(outputs) == 1, (
        f"Unexpected outputs={outputs} but local_outputs={local_outputs} "
        f"for function {wrapped_func!r}{g.get_debug_msg()}"
    )
    new_outputs = [f"{outputs[0]}#{i}" for i in range(len(local_outputs))]
    return g.make_node(
        wrapped_func, cast_args, new_outputs, name="wrap_with_autocast", domain=g.local_domain
    )


def aten_wrap_with_set_grad_enabled(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    enable_grad: bool,
    wrapped_func,
    *args: Sequence[T],
    **kwargs,
) -> T:
    "identity"
    assert not enable_grad, f"Not implemented with enable_grad={enable_grad}{g.get_debug_msg()}"
    assert g.has_local_function(
        wrapped_func, domain=g.local_domain
    ), f"No local function {wrapped_func!r}{g.get_debug_msg()}"
    assert all(
        isinstance(_, str) for _ in args
    ), f"Unexpected input types args={args}{g.get_debug_msg()}"
    local_outputs = g.get_local_function_outputs(wrapped_func, domain=g.local_domain)
    if len(outputs) == len(local_outputs):
        return g.make_node(
            wrapped_func, args, outputs, name="wrap_with_set_grad_enabled", domain=g.local_domain
        )
    assert len(outputs) == 1, (
        f"Unexpected outputs={outputs} but local_outputs={local_outputs} "
        f"for function {wrapped_func!r}{g.get_debug_msg()}"
    )
    new_outputs = [f"{outputs[0]}#{i}" for i in range(len(local_outputs))]
    return g.make_node(
        wrapped_func, args, new_outputs, name="wrap_with_set_grad_enabled", domain=g.local_domain
    )


def aten_xlogy(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "xlogy",
) -> T:
    """xlogy: computes ``x * log(y)`` with the convention that ``xlogy(0, y) == 0``."""
    x, y = prepare_inputs_homogeneous_operator(g, x, y)
    itype = g.get_type(x)
    dtype = tensor_dtype_to_np_dtype(itype)
    zero = np.array(0, dtype=dtype)
    is_zero = g.op.Equal(x, zero, name=name)
    log_y = g.op.Log(y, name=name)
    x_times_log_y = g.op.Mul(x, log_y, name=name)
    res = g.op.Where(is_zero, zero, x_times_log_y, name=name, outputs=outputs)
    if not sts:
        set_type_shape_binary_op(g, res, x, y)
    return res


def aten_xlogy_Tensor(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "xlogy_Tensor",
) -> T:
    """xlogy.Tensor: computes ``x * log(y)`` with the convention that ``xlogy(0, y) == 0``."""
    return aten_xlogy(g, sts, outputs, x, y, name=name)


def aten_xlogy_Scalar(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    y: T,
    name: str = "xlogy_Scalar",
) -> T:
    """xlogy.Scalar: computes ``x * log(y)`` with the convention that ``xlogy(0, y) == 0``."""
    return aten_xlogy(g, sts, outputs, x, y, name=name)


def aten_zero(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    memory_format: Optional[str] = None,
    name: str = "zero",
) -> T:
    "constantofshape"
    return aten_zeros_like(
        g,
        sts,
        outputs,
        x,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        name=name,
    )


def aten_zeros(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    size: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    requires_grad: bool = False,
    name: str = "zeros",
) -> T:
    "constantofshape"
    return aten_full(
        g,
        sts,
        outputs,
        size,
        fill_value=None,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        requires_grad=requires_grad,
        name=name,
    )


def aten_zeros_like(
    g: GraphBuilder,
    sts: Optional[Dict[str, Any]],
    outputs: List[str],
    x: T,
    dtype: Optional["torch.dtype"] = None,  # noqa: F821
    layout=None,
    device: Optional["torch.device"] = None,  # noqa: F821
    pin_memory=None,
    memory_format: Optional[str] = None,
    name: str = "zeros_like",
) -> T:
    "constantofshape"
    assert (
        memory_format is None
    ), f"unexpected value for memory_format={memory_format}{g.get_debug_msg()}"
    return aten_full_like(
        g,
        sts,
        outputs,
        x,
        fill_value=None,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        name=name,
    )
