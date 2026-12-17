import argparse
import os
import re
import sys
import textwrap
from yobx._onnx_shim import onnx
from typing import Any, Dict, List, Literal, Optional, cast
from argparse import ArgumentParser, RawTextHelpFormatter, BooleanOptionalAction
from ._command_lines_export import _cmd_export


def process_outputname(output_name: str, input_name: str) -> str:
    """
    If 'output_name' starts with '+', then it is modified into
    ``<input_name_no_extension><output_name>.extension``.
    """
    if not output_name.startswith("+"):
        return output_name
    name, ext = os.path.splitext(input_name)
    return f"{name}{output_name[1:]}{ext}"


class _ParseNamedDict(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        assert ":" in values, f"':' missing from {values!r}"
        namespace_key, rest = values.split(":", 1)
        pairs = rest.split(",")
        inner_dict = {}

        for pair in pairs:
            if "=" not in pair:
                raise argparse.ArgumentError(self, f"Expected '=' in pair '{pair}'")
            key, value = pair.split("=", 1)
            inner_dict[key] = value
        assert inner_dict, f"Unable to parse {rest!r} into a dictionary"
        if not hasattr(namespace, self.dest) or getattr(namespace, self.dest) is None:
            setattr(namespace, self.dest, {})
        assert isinstance(
            getattr(namespace, self.dest), dict
        ), f"Unexpected type for namespace.{self.dest}={getattr(namespace, self.dest)}"
        getattr(namespace, self.dest).update({namespace_key: inner_dict})


def get_parser_find() -> ArgumentParser:
    parser = ArgumentParser(
        prog="find",
        description=textwrap.dedent("""
            Look into a model and search for a set of names,
            tells which node is consuming or producing it.
            """),
        epilog="Enables some quick validation.",
    )
    parser.add_argument("-i", "--input", type=str, required=True, help="onnx model to search")
    parser.add_argument(
        "-n",
        "--names",
        type=str,
        required=False,
        help="Names to look at comma separated values, if 'SHADOW', "
        "search for shadowing names.",
    )
    parser.add_argument("-v", "--verbose", default=0, type=int, required=False, help="verbosity")
    parser.add_argument(
        "--v2",
        default=False,
        action=BooleanOptionalAction,
        help="Uses enumerate_results instead of onnx_find.",
    )
    return parser


def _cmd_find(argv: List[Any]):
    from .helpers.onnx_helper import onnx_find, enumerate_results, shadowing_names

    parser = get_parser_find()
    args = parser.parse_args(argv[1:])
    if args.names == "SHADOW":
        onx = onnx.load(args.input, load_external_data=False)
        s, ps = shadowing_names(onx)[:2]
        print(f"shadowing names: {s}")
        print(f"post-shadowing names: {ps}")
    elif args.v2:
        onx = onnx.load(args.input, load_external_data=False)
        names = set(args.names.split(",")) if args.names is not None else set()
        res = list(enumerate_results(onx, name=names, verbose=args.verbose))
        if not args.verbose:
            print("\n".join(map(str, res)))
    else:
        watch = set(args.names.split(",")) if args.names is not None else None
        onnx_find(args.input, verbose=args.verbose, watch=watch)


def get_parser_bench_report() -> ArgumentParser:
    parser = ArgumentParser(
        prog="bench-report",
        description=textwrap.dedent("""
            Combines benchmark results from CSV files and ZIP archives into an
            Excel workbook with one sheet per view. Each input row is a dated
            benchmark result identified by the run's configuration.
            """),
        epilog=textwrap.dedent("""
            examples:

                python -m yobx bench-report results.xlsx raw/*.zip -v 1
                python -m yobx bench-report results.xlsx raw/*.zip raw/*.csv -v 1 \\
                    --no-raw  --keep-last-date --filter-out "exporter:test-exporter"

            Another to create timeseries:

                python -m yobx bench-report history.xlsx raw/*.csv -v 1 --no-raw \\
                    --no-recent
            """),
        formatter_class=RawTextHelpFormatter,
    )
    parser.add_argument("output", help="output excel file")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="input csv or zip files, at least 1, it can be a name, or search path",
    )
    parser.add_argument(
        "--filter", default="rawdata_.*.csv", help="filter for input files inside zip files"
    )
    parser.add_argument(
        "--recent",
        default=True,
        action=BooleanOptionalAction,
        help="Keeps only the most recent experiment for the same set of keys.",
    )
    parser.add_argument(
        "--keep-last-date",
        default=False,
        action=BooleanOptionalAction,
        help="Rewrite all dates to the last one to simplify the analysis, "
        "this assume changing the date does not add ambiguity, if any, option "
        "--recent should be added.",
    )
    parser.add_argument(
        "--raw", default=True, action=BooleanOptionalAction, help="Keeps the raw data in a sheet."
    )
    parser.add_argument("-t", "--time", default="DATE", help="Date or time column")
    parser.add_argument(
        "-k",
        "--keys",
        default="^version_.*,^model_.*,device,opt_patterns,suite,memory_peak,"
        "machine,exporter,dynamic,rtopt,dtype,device,architecture",
        help="List of columns to consider as keys, "
        "multiple values are separated by `,`\n"
        "regular expressions are allowed",
    )
    parser.add_argument(
        "--drop-keys",
        default="",
        help="Drops keys from the given list. Something it is faster "
        "to remove one than to select all the remaining ones.",
    )
    parser.add_argument(
        "-w",
        "--values",
        default="^time_.*,^disc.*,^ERR_.*,CMD,^ITER.*,^onnx_.*,^op_onnx_.*,^peak_gpu_.*",
        help="List of columns to consider as values, "
        "multiple values are separated by `,`\n"
        "regular expressions are allowed",
    )
    parser.add_argument(
        "-i", "--ignored", default="^version_.*", help="List of columns to ignore"
    )
    parser.add_argument(
        "-f",
        "--formula",
        default="speedup,bucket[speedup],ERR1,n_models,n_model_eager,"
        "n_model_running,n_model_acc01,n_model_acc001,n_model_dynamic,"
        "n_model_pass,n_model_faster,"
        "n_model_faster2x,n_model_faster3x,n_model_faster4x,n_node_attention,"
        "n_node_attention23,n_node_rotary_embedding,n_node_rotary_embedding23,"
        "n_node_gqa,n_node_layer_normalization,n_node_layer_normalization23,"
        "peak_gpu_torch,peak_gpu_nvidia,n_node_control_flow,n_node_random,"
        "n_node_constant,n_node_shape,n_node_expand,"
        "n_node_function,n_node_initializer,n_node_scatter,"
        "time_export_unbiased,onnx_n_nodes_no_cst,n_node_initializer_small",
        help="Columns to compute after the aggregation was done.",
    )
    parser.add_argument(
        "--views",
        default="agg-suite,agg-all,disc,speedup,time,time_export,err,cmd,"
        "bucket-speedup,raw-short,counts,peak-gpu,onnx",
        help=textwrap.dedent("""
            Views to add to the output files. Each view becomes a tab.
            A view is defined by its name, among
            agg-suite, agg-all, disc, speedup, time, time_export, err,
            cmd, bucket-speedup, raw-short, counts, peak-gpu, onnx.
            Their definition is part of class CubeLogsPerformance.
            """),
    )
    parser.add_argument("--csv", default="raw-short", help="Views to dump as csv files.")
    parser.add_argument("-v", "--verbose", type=int, default=0, help="verbosity")
    parser.add_argument(
        "--filter-in",
        default="",
        help="adds a filter to filter in data, syntax is\n"
        '``"<column1>:<value1>;<value2>//<column2>:<value3>"`` ...',
    )
    parser.add_argument(
        "--filter-out",
        default="",
        help="adds a filter to filter out data, syntax is\n"
        '``"<column1>:<value1>;<value2>//<column2>:<value3>"`` ...',
    )
    parser.add_argument(
        "--sbs",
        help=textwrap.dedent("""
            Defines an exporter to compare to another, there must be at least
            two arguments defined with --sbs. Example:
                --sbs dynamo:exporter=onnx-dynamo,opt=ir,attn_impl=eager
                --sbs custom:exporter=custom,opt=default,attn_impl=eager
            """),
        action=_ParseNamedDict,
    )
    return parser


def _cmd_bench_report(argv: List[Any]):
    parser = get_parser_bench_report()
    args = parser.parse_args(argv[1:])

    from .helpers._log_helper import open_dataframe, enumerate_csv_files, filter_data
    from .helpers.cube_helper import CubeLogsPerformance

    reg = re.compile(args.filter)

    csv = list(
        enumerate_csv_files(
            args.inputs, verbose=args.verbose, filtering=lambda name: bool(reg.search(name))
        )
    )
    assert csv, f"No csv files in {args.inputs}, args.filter={args.filter!r}, csv={csv}"
    if args.verbose:
        try:
            from tqdm import tqdm

            loop = tqdm(csv)
        except ImportError:
            loop = csv
    else:
        loop = csv
    dfs = []
    for c in loop:
        df = open_dataframe(c)
        assert (
            args.time in df.columns
        ), f"Missing time column {args.time!r} in {c!r}\n{df.head()}\n{sorted(df.columns)}"
        dfs.append(filter_data(df, filter_in=args.filter_in, filter_out=args.filter_out))

    drop_keys = set(args.drop_keys.split(","))
    cube = CubeLogsPerformance(
        dfs,
        time=args.time,
        keys=[a for a in args.keys.split(",") if a and a not in drop_keys],
        values=[a for a in args.values.split(",") if a],
        ignored=[a for a in args.ignored.split(",") if a],
        recent=args.recent,
        formulas={k: k for k in args.formula.split(",")},
        keep_last_date=args.keep_last_date,
    )
    cube.load(verbose=max(args.verbose - 1, 0))
    if args.verbose:
        print(f"Dumps final file into {args.output!r}")
    cube.to_excel(
        args.output,
        {k: k for k in args.views.split(",")},
        verbose=args.verbose,
        csv=args.csv.split(","),
        raw=args.raw,
        time_mask=True,
        sbs=args.sbs,
    )
    if args.verbose:
        print(f"Wrote {args.output!r}")


def get_parser_print() -> ArgumentParser:
    parser = ArgumentParser(
        prog="print",
        description="Displays an ONNX model as text, Graphviz DOT, or a Mermaid flowchart.",
        formatter_class=RawTextHelpFormatter,
    )
    parser.add_argument(
        "fmt",
        choices=["dot", "onnx-compact", "mermaid", "pretty", "printer", "raw", "shape"],
        help=textwrap.dedent("""
            dot          - converts the graph into Graphviz DOT
            mermaid      - converts the graph into a Mermaid flowchart
            onnx-compact - translates the model into compact Python code
            pretty       - an improved rendering
            printer      - onnx.printer.to_text(...)
            raw          - just prints the model with print(...)
            shape        - prints every node with input and output shapes

            """.strip("\n")),
    )
    parser.add_argument("input", help="ONNX model to display.")
    parser.add_argument("-o", "--output", help="Writes to a file instead of standard output.")
    parser.add_argument("-v", "--verbose", type=int, default=0, help="Verbosity level.")
    parser.add_argument(
        "-r",
        "--run",
        choices=["svg", "png"],
        help="Renders the DOT output with Graphviz; requires 'dot' format and --output.",
    )
    return parser


def _cmd_print(argv: List[Any]):
    import subprocess

    parser = get_parser_print()
    args = parser.parse_args(argv[1:])
    if args.run and (args.fmt != "dot" or not args.output):
        parser.error("--run requires 'dot' format and --output")
    outname = process_outputname(args.output, args.input) if args.output else None
    image = f"{outname}.{args.run}" if args.run else None
    for path in (outname, image):
        if path and (
            os.path.realpath(path) == os.path.realpath(args.input)
            or (
                os.path.exists(path)
                and os.path.exists(args.input)
                and os.path.samefile(path, args.input)
            )
        ):
            parser.error("the output must not overwrite the input model")
    if args.verbose:
        print(f"-- loads {args.input!r} and converts it to {args.fmt}", file=sys.stderr)
    onx = onnx.load(args.input, load_external_data=args.fmt not in {"dot", "mermaid"})
    rendered = _format_model(onx, args.fmt)
    if outname is None:
        print(rendered)
        return
    with open(outname, "w", encoding="utf-8") as stream:
        stream.write(rendered)
    if image:
        try:
            subprocess.run(["dot", f"-T{args.run}", outname, "-o", image], check=True)
        except FileNotFoundError:
            parser.exit(1, "Graphviz executable 'dot' was not found.\n")
        except subprocess.CalledProcessError as exc:
            parser.exit(1, f"Graphviz 'dot' exited with status {exc.returncode}.\n")


def _format_model(onx: onnx.ModelProto, fmt: str) -> str:
    from .helpers.onnx_helper import pretty_onnx

    if fmt == "onnx-compact":
        from onnx_light.tools import translate

        return translate(onx, api="onnx-compact")
    if fmt == "raw":
        return str(onx)
    if fmt == "pretty":
        return pretty_onnx(onx)
    if fmt == "printer":
        return onnx.printer.to_text(onx)
    if fmt == "shape":
        from onnx_light.onnx_core.shape_inference import ShapesContext
        from .helpers.onnx_helper import check_model_input_ranks

        check_model_input_ranks(onx)
        context = ShapesContext()
        context.compute_shape_model(onx)
        context.apply_inferred_shapes_to_model(onx)
        shapes = {
            name: tuple(None if dim == "" else dim for dim in context.get(name).shape.dims())
            for name in context.names()
        }
        types = {name: context.get(name).dtype for name in context.names()}
        return f"{pretty_onnx(onx)}\n--SHAPE--\n{shapes}\n--TYPE--\n{types}"
    if fmt == "mermaid":
        from onnx_light.tools import to_mermaid

        return to_mermaid(onx)
    if fmt == "dot":
        from .helpers.dot_helper import to_dot

        return to_dot(onx)
    raise ValueError(f"Unexpected value fmt={fmt!r}")


def get_parser_architecture() -> ArgumentParser:
    parser = ArgumentParser(
        prog="architecture",
        description="Describes a Transformers or vLLM causal language model in ONNX. "
        "The graph is not executable and no checkpoint weights are downloaded.",
    )
    parser.add_argument(
        "-m", "--model", required=True, help="Hugging Face model ID or local config directory."
    )
    parser.add_argument("-o", "--output", required=True, help="Output ONNX file.")
    parser.add_argument(
        "--backend",
        choices=["transformers", "vllm"],
        default="transformers",
        help="Model implementation to observe (default: transformers).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="vLLM model dtype (default: auto).",
    )
    parser.add_argument(
        "--kv-cache-memory-mb",
        type=int,
        default=64,
        help="vLLM KV-cache allocation in MiB (default: 64).",
    )
    parser.add_argument(
        "--attention-backend",
        help="vLLM attention backend, for example TRITON_ATTN (default: automatic).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.5,
        help="vLLM GPU memory budget fraction (default: 0.5).",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=3,
        help="Number of sample input tokens (default: 3).",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Include Transformers KV-cache outputs. vLLM always uses its cache.",
    )
    parser.add_argument(
        "--past-length",
        type=int,
        default=0,
        help="Number of tokens to prefill before tracing (default: 0). "
        "A positive value implies --use-cache for Transformers, or selects a vLLM decode step.",
    )
    parser.add_argument(
        "--tracing",
        choices=["export", "compile", "execution"],
        help="Transformers tracing method (default: export). vLLM observes actual execution.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        nargs="?",
        const=1,
        default=0,
        help="Verbosity: -v (or -v 1) prints the steps and a summary of the saved model "
        "(default: 0).",
    )
    return parser


def _print_architecture_summary(path: str, elapsed: float) -> None:
    """Prints the content of a saved architecture model."""
    import json

    model = onnx.load(path, load_external_data=False)
    triton = 0
    for scope in (model.graph, *model.functions):
        for node in scope.node:
            for prop in node.metadata_props:
                if str(prop.key) == "yobx.triton.kernels":
                    triton += len(json.loads(str(prop.value)))
    print(f"[architecture] saved {path!r} ({os.path.getsize(path) / 2**20:.2f} MiB)")
    print(
        f"[architecture] {len(model.graph.input)} inputs, {len(model.graph.output)} outputs, "
        f"{len(model.graph.node)} main nodes, {len(model.functions)} functions, "
        f"{sum(len(function.node) for function in model.functions)} function nodes, "
        f"{triton} Triton kernels with provenance"
    )
    print(f"[architecture] done in {elapsed:.1f}s")


def _cmd_architecture(argv: List[Any]):
    import time

    parser = get_parser_architecture()
    args = parser.parse_args(argv[1:])
    if args.sequence_length < 1:
        parser.error("--sequence-length must be positive")
    if args.past_length < 0:
        parser.error("--past-length must be nonnegative")
    if args.backend == "vllm":
        if args.tracing is not None:
            parser.error("--tracing is only supported by the transformers backend")
        if args.past_length and args.sequence_length != 1:
            parser.error("vLLM decode capture requires --sequence-length 1")
        if args.kv_cache_memory_mb < 1:
            parser.error("--kv-cache-memory-mb must be positive")
        if not 0 < args.gpu_memory_utilization <= 1:
            parser.error("--gpu-memory-utilization must be in (0, 1]")
        from .torch.vllm_architecture import export_vllm_architecture

        begin = time.perf_counter()
        if args.verbose:
            phase = "decode" if args.past_length else "prefill"
            print(f"[architecture] running vLLM {phase} for {args.model!r}")
        result = export_vllm_architecture(
            args.model,
            args.output,
            sequence_length=args.sequence_length,
            past_length=args.past_length,
            dtype=args.dtype,
            attention_backend=args.attention_backend,
            gpu_memory_utilization=args.gpu_memory_utilization,
            kv_cache_memory_bytes=args.kv_cache_memory_mb * 1024 * 1024,
        )
        if args.verbose:
            print(
                f"[architecture] captured {result['phase']}, "
                f"generated token ids {result['generated_token_ids']}"
            )
            _print_architecture_summary(args.output, time.perf_counter() - begin)
        return

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from .torch import register_flattening_functions, to_arch_onnx

    begin = time.perf_counter()
    if args.verbose:
        print(f"[architecture] loading configuration {args.model!r}")
    config = AutoConfig.from_pretrained(args.model)
    if config.is_encoder_decoder:
        parser.error("architecture requires a decoder-only causal language model")
    use_cache = args.use_cache or args.past_length > 0
    if args.verbose:
        print(f"[architecture] creating {config.architectures} with random weights")
    model = AutoModelForCausalLM.from_config(config).eval()
    kwargs: Dict[str, Any] = {
        "input_ids": torch.zeros((1, args.sequence_length), dtype=torch.long),
        "use_cache": use_cache,
    }
    with torch.no_grad():
        if args.past_length:
            if args.verbose:
                print(f"[architecture] prefilling {args.past_length} tokens")
            prefill = model(
                input_ids=torch.zeros((1, args.past_length), dtype=torch.long),
                use_cache=True,
                return_dict=True,
            )
            cache = getattr(prefill, "cache", None)
            if cache is None:
                parser.error("the model did not return a KV cache during prefill")
            kwargs["cache"] = cache
        tracing = cast(Literal["export", "compile", "execution"], args.tracing or "export")
        if args.verbose:
            print(
                f"[architecture] tracing {args.sequence_length} tokens with "
                f"tracing={tracing!r}, use_cache={use_cache}"
            )
        with register_flattening_functions(patch_transformers=use_cache):
            artifact = to_arch_onnx(model, kwargs=kwargs, tracing=tracing)
    artifact.save(args.output)
    if args.verbose:
        _print_architecture_summary(args.output, time.perf_counter() - begin)


def get_parser_model_id() -> ArgumentParser:
    """Creates the parser for saving a local Transformers checkpoint."""
    parser = ArgumentParser(
        prog="model-id",
        description=(
            "Saves a local Transformers checkpoint for use with 'export', "
            "with pretrained weights or with random weights."
        ),
    )
    parser.add_argument(
        "-m", "--model", required=True, help="Hub model ID or local model directory."
    )
    parser.add_argument(
        "-o", "--output", required=True, help="New or empty checkpoint directory."
    )
    parser.add_argument("--revision", default="main", help="Hub branch, tag, or commit.")
    parser.add_argument(
        "--random-weights",
        action=BooleanOptionalAction,
        default=False,
        help="Initializes weights from the configuration instead of reading pretrained weights.",
    )
    parser.add_argument(
        "--num-hidden-layers",
        type=int,
        help="Overrides the number of hidden layers (default: keeps the source model's depth).",
    )
    return parser


def _cmd_model_id(argv: List[Any]) -> None:
    from pathlib import Path

    parser = get_parser_model_id()
    args = parser.parse_args(argv[1:])
    if args.num_hidden_layers is not None and args.num_hidden_layers < 1:
        parser.error("--num-hidden-layers must be positive")
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output must be a new or empty directory")

    from .transformers_model import load_transformers_model

    model = load_transformers_model(
        args.model,
        revision=args.revision,
        num_hidden_layers=args.num_hidden_layers,
        random_weights=args.random_weights,
    )
    model.save_pretrained(output)
    print(f"Saved a Transformers checkpoint to {str(output)!r}")


def get_parser_stats() -> ArgumentParser:
    parser = ArgumentParser(
        prog="stats",
        description=textwrap.dedent("""
            Computes statistics on an ONNX model:
            number of nodes per op_type and inferred input/output shapes.
            """),
        formatter_class=RawTextHelpFormatter,
    )
    parser.add_argument("input", type=str, help="onnx model to analyze")
    parser.add_argument(
        "-o",
        "--output",
        default="",
        type=str,
        required=False,
        help="output file (.xlsx or .csv) or empty to print on standard output",
    )
    parser.add_argument("-v", "--verbose", type=int, default=0, required=False, help="verbosity")
    return parser


def _cmd_stats(argv: List[Any]):
    from .helpers.stats_helper import model_statistics

    parser = get_parser_stats()
    args = parser.parse_args(argv[1:])
    if args.verbose:
        print(f"-- loads {args.input!r}")
    onx = onnx.load(args.input, load_external_data=False)
    if args.verbose:
        print("-- computes statistics")
    stats = model_statistics(onx, verbose=args.verbose)

    if args.output:
        outname = process_outputname(args.output, args.input)
        assert outname.endswith(
            (".csv", ".xlsx")
        ), f"Unexpected extension for outname={outname!r}"
        import pandas

        df = pandas.DataFrame(
            stats["node_stats"], columns=["op_type", "name", "inputs", "outputs"]
        )
        if outname.endswith(".csv"):
            df.to_csv(outname, index=False)
        else:
            df.to_excel(outname, index=False)
    else:
        _print_model_statistics(stats)


def _print_model_statistics(stats: Dict[str, Any]) -> None:
    """Prints model node counts on standard output."""
    print(f"Number of nodes: {stats['n_nodes']}")
    print("")
    print("Node counts per op_type:")
    for op, count in sorted(stats["node_count_per_op_type"].items()):
        print(f"  {op}: {count}")


_COMMANDS = {
    "architecture": (_cmd_architecture, "describes a Transformers architecture in ONNX"),
    "bench-report": (
        _cmd_bench_report,
        "combines benchmark CSV/ZIP results into an Excel workbook",
    ),
    "export": (_cmd_export, "exports a model file or Transformers checkpoint to ONNX"),
    "find": (_cmd_find, "finds nodes by tensor name"),
    "model-id": (
        _cmd_model_id,
        "saves a Transformers checkpoint with pretrained or random weights",
    ),
    "print": (_cmd_print, "displays an ONNX model as text, DOT, or Mermaid"),
    "stats": (_cmd_stats, "computes statistics on an ONNX model"),
}


def get_main_parser() -> ArgumentParser:
    commands = "\n".join(f"  {name:22} {help_text}" for name, (_, help_text) in _COMMANDS.items())
    return ArgumentParser(
        prog="yobx",
        description="Exports models to ONNX and inspects ONNX graphs.",
        usage="yobx <command> [options]",
        formatter_class=RawTextHelpFormatter,
        epilog=f"Commands:\n{commands}\n\nRun 'python -m yobx <command> --help' for details.",
    )


def main(argv: Optional[List[Any]] = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in ("--help", "-h"):
        get_main_parser().print_help()
        return
    cmd = argv[0]
    if cmd not in _COMMANDS:
        get_main_parser().error(f"unknown command {cmd!r}; use --help to list commands")
    _COMMANDS[cmd][0](argv)
