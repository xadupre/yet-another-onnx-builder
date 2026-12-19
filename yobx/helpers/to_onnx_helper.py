import contextvars
import functools
import inspect
import os
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar, Union, cast
import numpy as np
from onnx_light.onnx import ValueInfoProto
from ..typing import GraphBuilderExtendedProtocol
from .onnx_helper import np_dtype_to_tensor_dtype, tensor_dtype_to_np_dtype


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
_CONVERSION_DEPTH = contextvars.ContextVar("_CONVERSION_DEPTH", default=0)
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
    if isinstance(value, Enum):
        return str(value.value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return str(value)
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                f"{key}={_short_option(item)}"
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            )
            + "}"
        )
    if hasattr(value, "__dict__"):
        simple = {
            key: item
            for key, item in vars(value).items()
            if isinstance(item, (bool, int, float, str, Enum))
        }
        if simple:
            return f"{type(value).__name__}{_short_option(simple)}"
    return type(value).__name__


def _input_dtype(value: Any) -> Optional[str]:
    """Returns the dtype name for one supported input descriptor."""
    if isinstance(value, ValueInfoProto):
        return tensor_dtype_to_np_dtype(value.type.tensor_type.elem_type).name
    if is_arg_tuple_spec(value):
        return np.dtype(value[1]).name
    if isinstance(value, np.dtype):
        return value.name
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    if isinstance(value, str) and value in {
        *_SHORT_DTYPES,
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }:
        return value
    if hasattr(value, "dtype"):
        return str(value.dtype).removeprefix("torch.").removeprefix("tf.")
    return None


def _input_values(value: Any):
    """Yields dtypes and tensors nested in supported conversion input descriptors."""
    if isinstance(value, ValueInfoProto) or is_arg_tuple_spec(value):
        yield value
    elif _is_dataframe(value):
        for dtype in value.dtypes:
            yield from _input_values(dtype)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _input_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _input_values(item)
    else:
        yield value


def describe_conversion(
    library: str,
    model: Any,
    args: Any,
    kwargs: Dict[str, Any],
    input_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Describes a conversion with short strings.

    :param library: converted library
    :param model: converted model
    :param args: dummy inputs
    :param kwargs: options given to the conversion function

    Returns:
        A dictionary with keys ``library``, ``model_id``, ``dtype``, ``provider``,
        ``options``, and ``block-contrib-ops`` for block exports.
    """
    dtype, provider = "", ""
    inputs = [*_input_values(args), *_input_values(input_kwargs or {})]
    for arg in inputs:
        name = _input_dtype(arg)
        if name is None:
            continue
        if not dtype or name in _SHORT_DTYPES:
            dtype = _SHORT_DTYPES.get(name, name)
            # The provider must come from the input defining the selected dtype.
            device_type = getattr(getattr(arg, "device", None), "type", None)
            provider = device_type if isinstance(device_type, str) else ""
        if name in _SHORT_DTYPES:
            break
    if library == "sql" and isinstance(model, str):
        model_id = "query"
    elif isinstance(model, str):
        model_id = model
    elif isinstance(model, os.PathLike):
        model_id = os.fspath(model)
    elif inspect.isfunction(model):
        model_id = model.__name__
    else:
        model_id = type(model).__name__
    export_options = kwargs.get("export_options")
    strategy = getattr(export_options, "strategy", None)
    if strategy:
        library = f"{library}-{strategy}"
    options = ";".join(
        f"{k}={_short_option(v)}"
        for k, v in sorted(kwargs.items())
        if k not in {"kwargs", "verbose", "filename"}
    )
    description = dict(
        library=library, model_id=model_id, dtype=dtype, provider=provider, options=options
    )
    if strategy == "block":
        contrib_ops = getattr(export_options, "block_contrib_ops", None)
        if contrib_ops is not None:
            description["block-contrib-ops"] = (
                "yes" if contrib_ops is True else "no" if contrib_ops is False else contrib_ops
            )
    return description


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
            if CONVERSION_LISTENERS and _CONVERSION_DEPTH.get() == 0:
                bound = inspect.signature(fct).bind_partial(*args, **kwargs)
                parameters = inspect.signature(fct).parameters
                bound_arguments = bound.arguments
                input_kwargs = bound_arguments.get("kwargs")
                options = {
                    key: value
                    for key, value in bound_arguments.items()
                    if key not in {model_name, args_name, "kwargs"}
                }
                for parameter in parameters.values():
                    if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                        options.update(bound_arguments.get(parameter.name, {}))
                description = describe_conversion(
                    library,
                    bound_arguments.get(model_name),
                    bound_arguments.get(args_name, ()),
                    options,
                    input_kwargs if isinstance(input_kwargs, dict) else None,
                )
                for listener in CONVERSION_LISTENERS:
                    listener(description)
            token = _CONVERSION_DEPTH.set(_CONVERSION_DEPTH.get() + 1)
            try:
                return fct(*args, **kwargs)
            finally:
                _CONVERSION_DEPTH.reset(token)

        return cast(_F, wrapper)

    return decorator
