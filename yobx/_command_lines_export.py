import os
import pickle
from argparse import ArgumentParser, ArgumentTypeError, RawTextHelpFormatter
from typing import Any, List, Tuple, Union

import numpy

from .convert import DEFAULT_TARGET_OPSET, guess_export, to_onnx


def _parse_shape(value: str) -> Tuple[Union[int, str], ...]:
    """Parses static sizes and symbolic dimensions from a comma-separated shape."""
    if value.strip() == "()":
        return ()
    shape: List[Union[int, str]] = []
    for part in value.split(","):
        dim = part.strip()
        if dim.isdecimal():
            shape.append(int(dim))
        elif dim.isidentifier():
            shape.append(dim)
        else:
            raise ArgumentTypeError(
                f"Invalid dimension {dim!r}; use a non-negative integer or a name "
                "such as 'batch'."
            )
    return tuple(shape)


def get_parser_export() -> ArgumentParser:
    """Creates the parser for exporting a model to ONNX."""
    parser = ArgumentParser(
        prog="export",
        description=(
            "Exports a trusted scikit-learn or PyTorch model to ONNX. "
            "Loading pickle, joblib, PyTorch, or Python files can execute arbitrary code."
        ),
        formatter_class=RawTextHelpFormatter,
    )
    parser.add_argument("input", help="Model file: .pkl, .pickle, .joblib, .pt, .pth, or .py.")
    parser.add_argument("-o", "--output", required=True, help="Output ONNX file.")
    parser.add_argument(
        "--format",
        choices=["auto", "pickle", "joblib", "torch", "python"],
        default="auto",
        help="Input serialization format (default: inferred from the file extension).",
    )
    parser.add_argument(
        "--shape",
        action="append",
        type=_parse_shape,
        metavar="DIMS",
        help=(
            "Input shape, e.g. batch,4 or 2,4; names denote dynamic dimensions. "
            "Use () for a scalar. Repeat for multiple inputs."
        ),
    )
    parser.add_argument(
        "--dtype",
        action="append",
        choices=[
            "float16",
            "float32",
            "float64",
            "bfloat16",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "bool",
            "str",
            "object",
        ],
        help=(
            "Input dtype when --example is absent (default: float32). "
            "Give one for all inputs or repeat once per input."
        ),
    )
    parser.add_argument(
        "--example",
        action="append",
        metavar="FILE.npy",
        help=(
            "Example input as a NumPy .npy file; repeat for multiple inputs. "
            "Optional --shape arguments specify dynamic dimensions."
        ),
    )
    parser.add_argument(
        "--input-name",
        action="append",
        help="ONNX input name; repeat once per input (default: X, or X0, X1, ...).",
    )
    parser.add_argument(
        "--model-name", help="Model variable in a Python input file (default: auto-detect)."
    )
    parser.add_argument(
        "--args-name",
        help="Example-input variable in a Python input file (default: auto-detect).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_TARGET_OPSET,
        help=f"ONNX opset version (default: {DEFAULT_TARGET_OPSET}).",
    )
    parser.add_argument("-v", "--verbose", type=int, default=0, help="Verbosity level.")
    return parser


def _cmd_export(argv: List[Any]) -> None:
    from .ext_test_case import has_sklearn, has_torch

    parser = get_parser_export()
    options = parser.parse_args(argv[1:])
    if options.opset < 1:
        parser.error("--opset must be positive")
    for path in [options.input, *(options.example or [])]:
        if os.path.realpath(path) == os.path.realpath(options.output) or (
            os.path.exists(path)
            and os.path.exists(options.output)
            and os.path.samefile(path, options.output)
        ):
            parser.error("the output must not overwrite a model or example input")

    file_format = options.format
    if file_format == "auto":
        extension = os.path.splitext(options.input)[1].lower()
        file_format = {
            ".pkl": "pickle",
            ".pickle": "pickle",
            ".joblib": "joblib",
            ".pt": "torch",
            ".pth": "torch",
            ".py": "python",
        }.get(extension)
        if file_format is None:
            parser.error("unrecognized input extension; specify --format")

    if file_format == "python":
        if options.shape or options.dtype or options.example or options.input_name:
            parser.error("Python files must define their inputs, names, and shapes in the file")
        export_args = guess_export(
            options.input, model_name=options.model_name, args_name=options.args_name
        )
        if has_torch():
            import torch

            if isinstance(export_args["model"], torch.nn.Module):
                export_args["model"].eval()
        artifact = to_onnx(**export_args, target_opset=options.opset, verbose=options.verbose)
        artifact.save(options.output)
        return

    if options.model_name is not None or options.args_name is not None:
        parser.error("--model-name and --args-name are only supported for Python files")
    if not options.shape and not options.example:
        parser.error("provide at least one --shape or --example")
    if options.example and options.dtype:
        parser.error(
            "--dtype cannot be combined with --example; the .npy files define the dtypes"
        )
    if options.shape and options.example and len(options.shape) != len(options.example):
        parser.error("provide one --shape per --example")

    examples = None
    if options.example:
        examples = []
        for path in options.example:
            if os.path.splitext(path)[1].lower() != ".npy":
                parser.error("--example must be a NumPy .npy file")
            example = numpy.load(path, allow_pickle=False)
            if not isinstance(example, numpy.ndarray):
                example.close()
                parser.error("--example must contain a single NumPy array")
            examples.append(example)
    if options.shape is not None:
        shapes = options.shape
    else:
        assert examples is not None
        shapes = [tuple(example.shape) for example in examples]
    count = len(shapes)
    names = options.input_name or (["X"] if count == 1 else [f"X{i}" for i in range(count)])
    if len(names) != count or len(set(names)) != count or not all(names):
        parser.error("provide a distinct non-empty --input-name for each input")

    dtypes = options.dtype or ["float32"]
    if len(dtypes) == 1:
        dtypes = dtypes * count
    elif len(dtypes) != count:
        parser.error("provide one --dtype for all inputs or one per input")

    symbol_sizes: dict[str, int] = {}
    if examples is not None:
        for shape, example in zip(shapes, examples):
            if len(shape) != example.ndim:
                parser.error(f"shape {shape!r} does not match example shape {example.shape!r}")
            for dim, size in zip(shape, example.shape):
                if isinstance(dim, int) and dim != size:
                    parser.error(
                        f"shape {shape!r} does not match example shape {example.shape!r}"
                    )
                if isinstance(dim, str):
                    if dim in symbol_sizes and symbol_sizes[dim] != size:
                        parser.error(f"symbolic dimension {dim!r} has inconsistent example sizes")
                    symbol_sizes[dim] = size

    if file_format == "pickle":
        with open(options.input, "rb") as stream:
            model = pickle.load(stream)
    elif file_format == "joblib":
        import joblib

        model = joblib.load(options.input)
    else:
        import torch

        model = torch.load(options.input, map_location="cpu", weights_only=False)

    is_torch = False
    if has_torch():
        import torch

        is_torch = isinstance(model, torch.nn.Module)
    is_sklearn = False
    if not is_torch and has_sklearn():
        from sklearn.base import BaseEstimator

        is_sklearn = isinstance(model, BaseEstimator)
    if not is_torch and not is_sklearn:
        parser.error(
            f"expected a complete scikit-learn estimator or torch.nn.Module, got "
            f"{type(model).__name__}; a state_dict alone does not include the model architecture"
        )

    if is_torch:
        import torch

        model.cpu().eval()
        tensors = []
        for index, shape in enumerate(shapes):
            if examples is not None:
                example = examples[index]
                if not example.dtype.isnative or not isinstance(
                    getattr(torch, example.dtype.name, None), torch.dtype
                ):
                    parser.error(f"unsupported PyTorch example dtype {example.dtype}")
                tensors.append(torch.from_numpy(example))
            else:
                dtype = getattr(torch, dtypes[index], None)
                if not isinstance(dtype, torch.dtype):
                    parser.error(f"unsupported PyTorch dtype {dtypes[index]!r}")
                tensors.append(
                    torch.zeros(tuple(2 if isinstance(d, str) else d for d in shape), dtype=dtype)
                )
        symbols = {
            dim: torch.export.Dim(dim)
            for shape in shapes
            for dim in shape
            if isinstance(dim, str)
        }
        torch_dynamic_shapes = tuple(
            {axis: symbols[dim] for axis, dim in enumerate(shape) if isinstance(dim, str)} or None
            for shape in shapes
        )
        artifact = to_onnx(
            model,
            tuple(tensors),
            input_names=names,
            dynamic_shapes=torch_dynamic_shapes if any(torch_dynamic_shapes) else None,
            target_opset=options.opset,
            verbose=options.verbose,
        )
    else:
        sklearn_dynamic_shapes = tuple(
            {axis: dim for axis, dim in enumerate(shape) if isinstance(dim, str)}
            for shape in shapes
        )
        if examples is not None:
            inputs = tuple(examples)
        else:
            import ml_dtypes

            inputs = tuple(
                (name, numpy.dtype(ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype), shape)
                for name, dtype, shape in zip(names, dtypes, shapes)
            )
        artifact = to_onnx(
            model,
            inputs,
            input_names=names,
            dynamic_shapes=sklearn_dynamic_shapes,
            target_opset=options.opset,
            verbose=options.verbose,
        )
    artifact.save(options.output)
