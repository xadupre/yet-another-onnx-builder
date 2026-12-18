import functools
import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar, Union, cast
import numpy as np
from onnx_light.onnx import ValueInfoProto
from ..typing import GraphBuilderExtendedProtocol
from .onnx_helper import np_dtype_to_tensor_dtype


def extract_value_info_proto(vip: ValueInfoProto) -> Tuple[str, int, Optional[Tuple]]:
    """Extract ``(name, elem_type, shape)`` from a :class:`onnx.ValueInfoProto`.

    :param vip: an ONNX value-info descriptor
    :return: tuple ``(name, elem_type, shape)`` where *shape* is ``None`` when
        no shape information is present, and otherwise a tuple whose elements
        are ``int`` for static dimensions, a non-empty ``str`` for symbolic
        dimensions, and an auto-generated name such as ``"_unk_0_"`` for
        dimensions with no value and no symbolic name.
    """
    name = vip.name
    tt = vip.type.tensor_type
    elem_type = tt.elem_type
    if tt.HasField("shape"):
        shape_dims = [
            (dim.dim_param if dim.dim_param else (dim.dim_value or f"dim_{name}_{idim}"))
            for idim, dim in enumerate(tt.shape.dim)
        ]
        shape: Optional[Tuple] = tuple(shape_dims)
    else:
        shape = None
    return name, elem_type, shape


def is_arg_tuple_spec(arg: Any) -> bool:
    """Return True if *arg* is a ``(name, dtype, shape)`` input specification.

    Supported format::

        ('input_name', np.float32, ('N', 4))

    where

    * ``name`` is a :class:`str`
    * ``dtype`` is a :class:`numpy.dtype` instance, a numpy scalar-type class
      (e.g. ``np.float32``), or anything accepted by ``np.dtype(...)``
    * ``shape`` is a :class:`tuple` or :class:`list` whose elements are
      integers (static dimensions) or strings (symbolic dimensions).
    """
    if not (isinstance(arg, tuple) and len(arg) == 3 and isinstance(arg[0], str)):
        return False
    if not isinstance(arg[2], (tuple, list)):
        return False
    if not all(isinstance(d, (int, str)) for d in arg[2]):
        return False
    return True


def _dataframe_columns(arg: Any) -> List[Any]:
    """Return the list of column names of a DataFrame (duck-type, no pandas import)."""
    return list(arg.columns)


def _dataframe_to_dtypes(df: Any) -> Dict[str, Union[np.dtype, type]]:
    """Convert a pandas-like DataFrame to a ``{column: dtype}`` mapping.

    The conversion avoids importing pandas directly so that pandas remains an
    optional dependency.  Every column's ``dtype`` attribute is extracted and
    stored under the column name as a key.

    :param df: a pandas-like :class:`~pandas.DataFrame`.
    :return: a plain ``dict`` mapping each column name to its numpy dtype.
    """
    return {col: df[col].dtype for col in _dataframe_columns(df)}


def _is_dataframe(arg: Any) -> bool:
    """Return ``True`` when *arg* is a pandas DataFrame (duck-type check).

    The check avoids importing pandas directly so that pandas remains an
    optional dependency.  A DataFrame is identified by the presence of a
    ``dtypes`` attribute (per-column dtype series) combined with the absence
    of a plain ``dtype`` attribute (which numpy arrays carry) and the
    presence of a ``to_numpy`` method.
    """
    return hasattr(arg, "dtypes") and not hasattr(arg, "dtype") and hasattr(arg, "to_numpy")


def register_inputs(
    g: GraphBuilderExtendedProtocol,
    args: Tuple[Any, ...],
    input_names: Optional[Sequence[str]],
    dynamic_shapes: Optional[Tuple[Dict[int, str]]],
) -> List[str]:
    """Resolve *input_names* and register each input with the graph builder *g*.

    :param g: graph builder (:class:`~yobx.typing.GraphBuilderExtendedProtocol`)
    :param args: input descriptors — numpy arrays, pandas DataFrames,
        :class:`onnx.ValueInfoProto` objects, or ``(name, dtype, shape)`` tuples.
        A pandas :class:`~pandas.DataFrame` is expanded column-by-column: each
        column is registered as a separate 1-D ONNX graph input (named after
        the column), and an ONNX ``Unsqueeze`` + ``Concat`` node sequence
        assembles them back into a 2-D matrix ``(batch, n_cols)`` that is
        passed to the converter under the resolved input name.
    :param input_names: optional explicit names; overrides names embedded in
        :class:`~onnx.ValueInfoProto` / tuple descriptors when provided.  For
        DataFrame args this controls the name of the assembled 2-D tensor, not
        the per-column input names.
    :param dynamic_shapes: per-input axis-to-symbol mapping used only for
        numpy-array and DataFrame inputs; ``None`` defaults to ``{0: "batch"}``
    :return: the resolved list of input names (same length as *args*)
    """
    if input_names:
        if len(input_names) != len(args):
            raise ValueError(f"Length mismatch: {len(args)=} but input_names={input_names!r}")
        resolved_names: List[str] = list(input_names)
    else:
        # Derive default input names; for ValueInfoProto or tuple specs use the
        # embedded name.
        default_names = []
        for j, arg in enumerate(args):
            if isinstance(arg, ValueInfoProto):
                default_names.append(arg.name or (f"X{j}" if len(args) > 1 else "X"))
            elif is_arg_tuple_spec(arg):
                default_names.append(arg[0])
            else:
                default_names.append("X" if len(args) == 1 else f"X{j}")
        resolved_names = default_names

    expanded_names = []
    for i, (name, arg) in enumerate(zip(resolved_names, args)):
        if isinstance(arg, ValueInfoProto):
            # Use name/type/shape directly from the ValueInfoProto.
            _, elem_type, shape = extract_value_info_proto(arg)
            g.make_tensor_input(name, elem_type, shape, device=-1)
            expanded_names.append(name)
        elif is_arg_tuple_spec(arg):
            # Use name/dtype/shape directly from the (name, dtype, shape) tuple.
            _, arg_dtype, arg_shape = arg
            elem_type = np_dtype_to_tensor_dtype(np.dtype(arg_dtype))
            g.make_tensor_input(name, elem_type, tuple(arg_shape), device=-1)
            expanded_names.append(name)
        elif _is_dataframe(arg):
            # Each DataFrame column becomes a separate (batch, 1) ONNX graph input.
            ds = dynamic_shapes[i] if dynamic_shapes else {0: "batch"}
            batch_dim = ds.get(0, "batch")
            col_shape = (batch_dim, 1)

            columns = _dataframe_columns(arg)
            for col in columns:
                series = arg[col]
                categories = getattr(series.dtype, "categories", None)
                dtype = series.dtype if categories is None else categories.dtype
                if dtype.kind == "O":
                    values = series.dropna().unique() if categories is None else categories
                    if all(isinstance(value, str) for value in values):
                        dtype = np.dtype(np.str_)
                elif categories is not None and dtype.kind in "biu" and series.isna().any():
                    # A numeric category column needs a floating ONNX type to carry NaN.
                    dtype = np.dtype(np.float64)
                col_elem_type = np_dtype_to_tensor_dtype(dtype)
                col_name = (
                    str(col).replace(" ", "_").replace("(", "").replace(")", "").replace(",", "_")
                )
                g.make_tensor_input(col_name, col_elem_type, col_shape, device=-1)
                expanded_names.append(col_name)
        else:
            if dynamic_shapes:
                ds = dynamic_shapes[i]
            else:
                ds = {0: "batch"}
            shape = list(arg.shape)  # type: ignore
            for axis, dim in ds.items():
                shape[axis] = dim  # type: ignore
            g.make_tensor_input(  # type: ignore
                name, np_dtype_to_tensor_dtype(arg.dtype), tuple(shape), device=-1  # type: ignore
            )  # type: ignore
            expanded_names.append(name)
    return expanded_names


CONVERSION_LISTENERS: List[Callable[[Dict[str, str]], None]] = []
"""
Functions called after every conversion made by a function decorated with
:func:`record_conversion`, :class:`yobx.ext_test_case.ExtTestCase` uses it
to build a test report.
"""
_CONVERSION_DEPTH = [0]
_SHORT_DTYPES = {
    "float64": "fp64",
    "float32": "fp32",
    "float16": "fp16",
    "bfloat16": "bf16",
    "double": "fp64",
    "float": "fp32",
    "half": "fp16",
}


def _short_option(value: Any) -> str:
    if value is None or isinstance(value, (bool, int, float, str)):
        return str(value)
    if isinstance(value, dict) and all(
        isinstance(v, (bool, int, float, str)) for v in value.values()
    ):
        return "{" + ",".join(f"{k}:{v}" for k, v in value.items()) + "}"
    return type(value).__name__


def describe_conversion(
    library: str, model: Any, args: Any, kwargs: Dict[str, Any]
) -> Dict[str, str]:
    """
    Describes a conversion with short strings.

    :param library: converted library
    :param model: converted model
    :param args: dummy inputs
    :param kwargs: options given to the conversion function

    Returns:
        A dictionary with keys ``library``, ``model_id``, ``dtype``, ``provider``,
        ``options``.
    """
    dtype, provider = "", ""
    flat = list(args.values()) if isinstance(args, dict) else args
    flat = flat if isinstance(flat, (list, tuple)) else [flat]
    for arg in flat:
        if isinstance(arg, np.dtype) or (isinstance(arg, type) and issubclass(arg, np.generic)):
            name = np.dtype(arg).name
        elif hasattr(arg, "dtype"):
            name = str(arg.dtype).removeprefix("torch.").removeprefix("tf.")
        else:
            continue
        if not dtype or name in _SHORT_DTYPES:
            dtype = _SHORT_DTYPES.get(name, name)
        device_type = getattr(getattr(arg, "device", None), "type", None)
        if not provider and isinstance(device_type, str):
            provider = device_type
        if name in _SHORT_DTYPES:
            break
    if isinstance(model, str):
        model_id = "query"
    elif inspect.isfunction(model):
        model_id = model.__name__
    else:
        model_id = type(model).__name__
    strategy = getattr(kwargs.get("export_options"), "strategy", None)
    if strategy:
        library = f"{library}-{strategy}"
    options = ";".join(
        f"{k}={_short_option(v)}"
        for k, v in sorted(kwargs.items())
        if k not in {"kwargs", "verbose", "filename"}
    )
    return dict(
        library=library, model_id=model_id, dtype=dtype, provider=provider, options=options
    )


_F = TypeVar("_F", bound=Callable[..., Any])


def record_conversion(library: str) -> Callable[[_F], _F]:
    """
    Decorates a conversion function whose first two parameters are the model
    and the dummy inputs,
    every function in :data:`CONVERSION_LISTENERS` receives the result of
    :func:`describe_conversion` before every outermost conversion.

    :param library: converted library

    Returns:
        The decorator.
    """

    def decorator(fct: _F) -> _F:
        model_name, args_name = list(inspect.signature(fct).parameters)[:2]

        @functools.wraps(fct)
        def wrapper(*args, **kwargs):
            if CONVERSION_LISTENERS and _CONVERSION_DEPTH[0] == 0:
                description = describe_conversion(
                    library,
                    args[0] if args else kwargs.get(model_name),
                    args[1] if len(args) > 1 else kwargs.get(args_name, ()),
                    {k: v for k, v in kwargs.items() if k not in {model_name, args_name}},
                )
                for listener in CONVERSION_LISTENERS:
                    listener(description)
            _CONVERSION_DEPTH[0] += 1
            try:
                return fct(*args, **kwargs)
            finally:
                _CONVERSION_DEPTH[0] -= 1

        return cast(_F, wrapper)

    return decorator
