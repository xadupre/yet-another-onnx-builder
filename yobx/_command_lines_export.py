import os
import pickle
from collections import Counter
from argparse import ArgumentParser, ArgumentTypeError, Namespace, RawDescriptionHelpFormatter
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy

from .container.pipeline import PIPELINE_EXTENSIONS
from .convert import DEFAULT_TARGET_OPSET, guess_export, to_onnx

_TORCH_STRATEGIES = (
    "none",
    "nostrict",
    "nostrict-dec",
    "nostrict-decall",
    "strict",
    "strict-dec",
    "strict-decall",
    "tracing",
    "new-tracing",
    "compile",
    "jit",
    "jit-dec",
    "jit-decall",
    "dec",
    "decall",
    "fake",
    "transformers",
    "block",
)


_CONTRIB_OPS: Dict[Optional[str], Union[bool, str]] = {
    None: True,
    "yes": True,
    "no": False,
    "both": "both",
}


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
        usage="python -m yobx export INPUT -o OUTPUT [options]",
        description=(
            "Exports trusted models to ONNX. Loading pickle, joblib, PyTorch, or\n"
            "Python files can execute arbitrary code.\n\n"
            "Examples:\n"
            "  python -m yobx export model.pkl -o model.onnx --shape batch,4  # scikit-learn\n"
            "  python -m yobx export model.pt -o model.onnx --shape 2,4 --strategy strict\n"
            "  python -m yobx export model.py -o model.onnx  # Python definition\n"
            "  python -m yobx export model.py -o model.onnx --args-name samples\n"
            "  python -m yobx export linear.pt -o linear.onnx --shape batch,4 "
            "--input-name features --dtype float64\n"
            "  python -m yobx export model.pt -o model.onnx --shape batch,4 --shape batch,8 "
            "--input-name features --input-name context  # two inputs of different widths\n"
            "  python -m yobx export decoder.pt -o decoder.pipeline --strategy block\n"
            "  python -m yobx export ./checkpoint -o decoder.pipeline --format transformers\n"
            "  python -m yobx export no_cache.py -o decoder.onnx --strategy transformers\n\n"
            "Create a random-weight LLM, then export it:\n"
            "  python -m yobx model-id -m arnir0/Tiny-LLM --random-weights "
            "--num-hidden-layers 2 -o ./random-llm\n"
            "  python -m yobx export ./random-llm --format transformers -o random-llm.pipeline\n"
        ),
        formatter_class=RawDescriptionHelpFormatter,
        epilog=(
            "See the export documentation for complete examples, including TensorFlow/Keras,\n"
            "LiteRT, NumPy, SQL, and Polars Python definitions. Transformers decoders are\n"
            "saved as a PipelineProto (.pipeline or .pipe-onnx) storing config.json and\n"
            "generation_config.json, also copied next to it. For unquantized Transformers\n"
            "exports, keep the original Safetensors files under the ONNX output directory."
        ),
    )
    parser.add_argument(
        "input", help="Path to a model file or checkpoint directory, or a Hub model ID."
    )
    parser.add_argument("-o", "--output", required=True, help="Output ONNX file.")
    parser.add_argument(
        "--format",
        choices=["auto", "pickle", "joblib", "torch", "python", "transformers"],
        default="auto",
        help=(
            "Default: %(default)s, which selects the format from the file extension. "
            "Override it for a differently named file, or use 'transformers' for a checkpoint."
        ),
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
            "Give one for all inputs or repeat once per input. "
            "For Transformers this is the model, activation, and KV-cache dtype."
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
    parser.add_argument(
        "--strategy",
        metavar="NAME",
        choices=_TORCH_STRATEGIES,
        help=(
            "PyTorch export strategy (default: nostrict; block for --format transformers). "
            "Choices: " + ", ".join(_TORCH_STRATEGIES) + "."
        ),
    )
    transformers = parser.add_argument_group(
        "Transformers checkpoint options (uses the block exporter with --format transformers)"
    )
    transformers.add_argument("--revision", help="Hub branch, tag, or commit (default: main).")
    transformers.add_argument(
        "--block-quantization",
        choices=["int2", "int4", "int8", "fp8", "fp4"],
        help="Quantizes linear weights while preserving the activation and KV-cache dtype.",
    )
    transformers.add_argument(
        "--block-quantization-block-size",
        type=int,
        metavar="N",
        help="Number of consecutive weights sharing a quantization scale (default: 32).",
    )
    transformers.add_argument(
        "--block-quantization-method",
        choices=["absmax", "absmax_full_range", "least_squares", "alternating", "grid", "exact"],
        help="Data-free method computing the quantization scales (default: absmax).",
    )
    transformers.add_argument(
        "--block-contrib-ops",
        choices=["yes", "no", "both"],
        help=(
            "yes uses com.microsoft operators (GroupQueryAttention, RotaryEmbedding, "
            "SkipSimplifiedLayerNormalization, MatMulNBits) run by onnxruntime, "
            "no uses standard operators only, both saves the standard model with the "
            "com.microsoft one as the rewriting named 'com.microsoft' (default: yes)."
        ),
    )
    return parser


def _export_transformers(options: Namespace, parser: ArgumentParser) -> None:
    if (
        options.shape
        or options.example
        or options.input_name
        or options.model_name is not None
        or (options.args_name is not None)
    ):
        parser.error("Transformers checkpoint exports derive their inputs from the model")
    dtypes = options.dtype or ["float32"]
    if len(dtypes) != 1 or dtypes[0] not in {"float32", "float16", "bfloat16"}:
        parser.error(
            "a Transformers checkpoint requires one dtype: float32, float16, or bfloat16"
        )
    if not options.output.endswith(PIPELINE_EXTENSIONS):
        parser.error(
            "a Transformers checkpoint is saved as a PipelineProto, "
            f"the output must end with {' or '.join(PIPELINE_EXTENSIONS)}"
        )

    import torch

    from .torch.in_transformers.builders import build_block_checkpoint

    build_block_checkpoint(
        options.input,
        options.output,
        revision=options.revision or "main",
        dtype=getattr(torch, dtypes[0]),
        target_opset=options.opset,
        quantization=options.block_quantization,
        block_size=(
            32
            if options.block_quantization_block_size is None
            else options.block_quantization_block_size
        ),
        quantization_method=options.block_quantization_method or "absmax",
        contrib_ops=_CONTRIB_OPS[options.block_contrib_ops],
        verbose=options.verbose,
    )
    if options.verbose:
        print(f"Exported {options.input!r} to {options.output!r}")


def _load_serialized_model(filename: str, file_format: str) -> Any:
    if file_format == "pickle":
        with open(filename, "rb") as stream:
            return pickle.load(stream)
    if file_format == "joblib":
        import joblib

        return joblib.load(filename)

    import torch

    return torch.load(filename, map_location="cpu", weights_only=False)


def _print_node_type_distribution(filename: str) -> None:
    """
    Prints the number of nodes per operator type of a saved ONNX model or of every
    stage of a saved pipeline, and of every rewriting they store.
    """
    from yobx._onnx_shim import onnx
    from onnx_light.onnx_core.optimization import apply_rewritings_to_model

    proto = onnx.load(filename, load_external_data=False)
    if isinstance(proto, onnx.PipelineProto):
        stages = [
            (f" of stage {stage!r}", getattr(proto, stage))
            for stage in ("encoder", "embedding", "prefill", "decode")
            if proto.HasField(stage)
        ]
    else:
        stages = [("", proto)]
    for stage, model in stages:
        variants = [(stage, model)] + [
            (
                f"{stage} with rewriting {name!r}",
                apply_rewritings_to_model(model, model.rewritings[name]),
            )
            for name in model.rewritings
        ]
        for label, variant in variants:
            counts: Counter = Counter()
            for nodes in [variant.graph.node, *(f.node for f in variant.functions)]:
                for node in nodes:
                    counts[f"{node.domain}.{node.op_type}" if node.domain else node.op_type] += 1
            print(f"Node type distribution{label} ({sum(counts.values())} nodes):")
            for op_type, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
                print(f"  {op_type}: {count}")


def _cmd_export(argv: List[Any]) -> None:
    parser = get_parser_export()
    options = parser.parse_args(argv[1:])
    _export(options, parser)
    if options.verbose:
        _print_node_type_distribution(options.output)


def _export(options: Namespace, parser: ArgumentParser) -> None:
    from .ext_test_case import has_sklearn, has_torch

    if options.opset < 1:
        parser.error("--opset must be positive")
    for path in [options.input, *(options.example or [])]:
        if os.path.realpath(path) == os.path.realpath(options.output) or (
            os.path.exists(path)
            and os.path.exists(options.output)
            and os.path.samefile(path, options.output)
        ):
            parser.error("the output must not overwrite a model or example input")

    if options.format == "transformers":
        if options.strategy not in (None, "block"):
            parser.error(
                "--format transformers uses block; use a Python model definition "
                "to select a different strategy"
            )
        _export_transformers(options, parser)
        return
    if any(
        value is not None
        for value in (
            options.revision,
            options.block_quantization,
            options.block_quantization_block_size,
            options.block_quantization_method,
            options.block_contrib_ops,
        )
    ):
        parser.error("checkpoint options require --format transformers")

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
                if options.strategy is not None:
                    from .torch import ExportOptions

                    export_args["export_options"] = ExportOptions(strategy=options.strategy)
        if options.strategy is not None and "export_options" not in export_args:
            parser.error("--strategy requires a PyTorch model")
        artifact = to_onnx(**export_args, target_opset=options.opset, verbose=options.verbose)
        artifact.save(options.output)
        return

    if options.model_name is not None or options.args_name is not None:
        parser.error("--model-name and --args-name are only supported for Python files")
    if options.strategy == "block":
        if options.shape or options.example or options.dtype or options.input_name:
            parser.error(
                "--strategy block derives its inputs from the model; "
                "omit --shape, --example, --dtype, and --input-name"
            )
        if not has_torch():
            parser.error("--strategy requires a PyTorch model")
        if not options.output.endswith(PIPELINE_EXTENSIONS):
            parser.error(
                "--strategy block saves a PipelineProto, "
                f"the output must end with {' or '.join(PIPELINE_EXTENSIONS)}"
            )

        import torch

        from .torch import ExportOptions

        model = _load_serialized_model(options.input, file_format)
        if not isinstance(model, torch.nn.Module):
            parser.error("--strategy requires a PyTorch model")
        artifact = to_onnx(
            model.cpu().eval(),
            target_opset=options.opset,
            verbose=options.verbose,
            export_options=ExportOptions(strategy="block"),
        )
        artifact.save(options.output)
        return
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

    model = _load_serialized_model(options.input, file_format)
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
    if options.strategy is not None and not is_torch:
        parser.error("--strategy requires a PyTorch model")

    if is_torch:
        import torch
        from .torch import ExportOptions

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
            export_options=(
                ExportOptions(strategy=options.strategy) if options.strategy is not None else None
            ),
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
