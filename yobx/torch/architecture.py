"""Describes a traced Torch model as a hierarchical, non-executable ONNX model."""

import inspect
import json
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Sequence

import torch
from onnx_light import onnx
from onnx_light.onnx import helper

from ..builder.onnxlight import OnnxLightGraphBuilder
from ..container import ExportArtifact, ExtendedModelContainer
from ..container.model_container import make_large_tensor_proto
from ..builder.onnxlight import FunctionOptions
from ._architecture_tracing import (
    _CompiledInvocation,
    _MetadataInterpreter,
    _OpaqueReference,
    _TensorDescription,
    _snapshot,
    _tensor_version,
    _trace_with_compile,
    _type_name,
)
from .torch_helper import torch_dtype_to_onnx_dtype

ARCHITECTURE_DOMAIN = "org.yobx.architecture"
TORCH_TRACE_DOMAIN = "org.yobx.torch"
ARCHITECTURE_METADATA_KEY = "yobx.architecture"
TRITON_METADATA_KEY = "yobx.triton.kernels"
_MISSING = object()


def _json_value(value: Any, parents: frozenset[int] = frozenset()) -> Any:
    """Returns JSON-compatible configuration data or a sentinel."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    if isinstance(value, (tuple, list, dict)):
        if id(value) in parents:
            return _MISSING
        parents = parents | {id(value)}
    if isinstance(value, (tuple, list)):
        items = [_json_value(item, parents) for item in value]
        return _MISSING if any(item is _MISSING for item in items) else items
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        mapping = {key: _json_value(item, parents) for key, item in value.items()}
        return _MISSING if any(item is _MISSING for item in mapping.values()) else mapping
    return _MISSING


def _public_attributes(value: Any) -> dict[str, Any]:
    """Returns simple public attributes without reading tensor contents."""
    result = {}
    for name, item in vars(value).items():
        if name.startswith("_"):
            continue
        converted = _json_value(item)
        if converted is not _MISSING:
            result[name] = converted
    return result


def _qualified_name(path: str, name: str) -> str:
    """Returns a qualified module member name."""
    return f"{path}.{name}" if path else name


def _target_name(target: Any) -> str:
    """Returns a stable description of an FX target."""
    if isinstance(target, str):
        return target
    if isinstance(target, torch._ops.OpOverload):
        return str(target)
    module = getattr(target, "__module__", None)
    name = getattr(target, "__qualname__", None)
    if module and name:
        return f"{module}.{name}"
    return str(target)


def _operator_name(name: str) -> str:
    """Returns an ONNX operator name derived from a Python class name."""
    name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if not name or not name[0].isalpha():
        name = f"Module_{name}"
    return name


@dataclass(frozen=True)
class _Value:
    name: str
    elem_type: int
    shape: tuple[Any, ...]


@dataclass
class _State:
    kind: str
    tensor: torch.Tensor
    value: _Value
    names: list[str] = field(default_factory=list)


@dataclass
class _RecordedNode:
    op_type: str
    inputs: list[str]
    outputs: list[str]
    domain: str
    name: str
    attributes: dict[str, Any]
    stack: list[tuple[str, str, str]]
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class _Region:
    path: str
    module_type: str
    key: str
    start: int
    end: int = 0
    children: list[Any] = field(default_factory=list)


class _OpaqueTracer(torch.fx.Tracer):
    """Leaves explicitly selected module calls opaque."""

    def __init__(self, module_ids: set[int]) -> None:
        super().__init__()
        self.module_ids = module_ids
        self.call_counts: dict[str, int] = {}
        self.call_stack: list[tuple[str, str, str]] = []

    def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
        """Returns whether the selected module is opaque."""
        return id(m) in self.module_ids

    def call_module(
        self,
        m: torch.nn.Module,
        forward: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Records a distinct invocation for each traced module call."""
        path = self.path_of_module(m)
        count = self.call_counts.get(path, 0)
        self.call_counts[path] = count + 1
        self.call_stack.append((f"{path}@{count}", path, _type_name(m)))
        try:
            return super().call_module(m, forward, args, kwargs)
        finally:
            self.call_stack.pop()

    def create_node(
        self,
        kind: str,
        target: Any,
        args: Any,
        kwargs: Any,
        name: Optional[str] = None,
        type_expr: Any = None,
    ) -> torch.fx.Node:
        """Associates an FX operation with its observed invocation stack."""
        node = super().create_node(kind, target, args, kwargs, name=name, type_expr=type_expr)
        if self.call_stack:
            node.meta["architecture_stack"] = list(self.call_stack)
        return node


@dataclass
class _TrackedTensor:
    tensor: torch.Tensor
    value: _Value
    version: Optional[int]


def _trace_with_opaque_modules(
    model: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], paths: set[str]
) -> tuple[torch.fx.GraphModule, list[tuple[torch.fx.Node, Any]], str, str]:
    """Traces around opaque modules and observes their actual sample outputs."""
    signature = inspect.signature(model.forward)
    if any(
        parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for parameter in signature.parameters.values()
    ):
        raise NotImplementedError(
            "Opaque-module tracing requires a forward without *args/**kwargs."
        )
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    for name, value in bound.arguments.items():
        if not isinstance(value, torch.Tensor) and any(
            isinstance(leaf, torch.Tensor) for leaf in torch.utils._pytree.tree_leaves(value)
        ):
            raise NotImplementedError(
                f"Opaque-module tracing does not support nested tensor input {name!r}."
            )
    concrete = {
        name: value
        for name, value in bound.arguments.items()
        if not isinstance(value, torch.Tensor)
    }
    modules = dict(model.named_modules(remove_duplicate=False))
    tracer = _OpaqueTracer({id(modules[path]) for path in paths})
    graph = tracer.trace(model, concrete_args=concrete)
    graph_module = torch.fx.GraphModule(model, graph)
    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    values = list(bound.arguments.values())
    if len(placeholders) != len(values):
        raise NotImplementedError("Opaque-module tracing could not align the forward inputs.")
    _MetadataInterpreter(graph_module).run(*values)
    output_node = next((node for node in graph.nodes if node.op == "output"), None)
    if output_node is None:
        raise ValueError("The traced FX graph has no output.")
    _, output_spec = torch.utils._pytree.tree_flatten(output_node.args[0])
    return graph_module, list(zip(placeholders, values)), str(signature), str(output_spec)


class _ArchitectureTrace:
    """Combines inspected modules and state with a captured FX graph."""

    def __init__(self, model: torch.nn.Module, weights: str) -> None:
        self.model = model
        self.weights = weights
        self.graph = OnnxLightGraphBuilder(
            {"": 18, ARCHITECTURE_DOMAIN: 1, TORCH_TRACE_DOMAIN: 1}, ir_version=10
        )
        self.modules = dict(model.named_modules(remove_duplicate=False))
        self.values: dict[torch.fx.Node, Any] = {}
        self.value_infos: dict[str, _Value] = {}
        self.states: list[_State] = []
        self.state_by_name: dict[str, _State] = {}
        self.state_by_object: dict[tuple[str, int], _State] = {}
        self.user_inputs: list[_Value] = []
        self.input_metadata: list[dict[str, Any]] = []
        self.output_metadata: list[dict[str, Any]] = []
        self.nodes: list[_RecordedNode] = []
        self.opaque_subgraphs: list[str] = []
        self.opaque_values: list[dict[str, Any]] = []
        self.compile_segments: list[dict[str, Any]] = []
        self.execution_calls: list[dict[str, Any]] = []
        self.execution_info: dict[str, Any] = {}
        self.call_attributes: dict[str, dict[str, Any]] = {}
        self.compile_unversioned_tensors = False
        self.shape_constraints: dict[str, str] = {}
        self.used_modules: set[str] = set()
        self.empty_outputs: set[str] = set()
        self.empty_functions: set[tuple[str, str]] = set()
        self.synthetic_effect_outputs: list[str] = []
        for name, parameter in model.named_parameters(remove_duplicate=False):
            self.register_state("parameter", name, parameter)
        for name, buffer in model.named_buffers(remove_duplicate=False):
            self.register_state("buffer", name, buffer)

    def value_name(self, name: str) -> str:
        """Preserves an observed value name when it has not already been allocated."""
        if name in self.value_infos:
            return self.graph.unique_name(name)
        return self.graph.reserve_preferred_names([name])[0]

    def value(self, name: str, dtype: torch.dtype, shape: Sequence[Any]) -> _Value:
        """Allocates a typed ONNX value."""
        dimensions = tuple(dim if isinstance(dim, int) else str(dim) for dim in shape)
        value = _Value(self.value_name(name), torch_dtype_to_onnx_dtype(dtype), dimensions)
        self.value_infos[value.name] = value
        return value

    def register_state(self, kind: str, name: str, tensor: torch.Tensor) -> _State:
        """Registers one parameter, buffer or captured tensor and its aliases."""
        if name in self.state_by_name:
            return self.state_by_name[name]
        key = (kind, id(tensor))
        state = self.state_by_object.get(key)
        if state is None:
            state = _State(kind, tensor, self.value(f"{kind}.{name}", tensor.dtype, tensor.shape))
            self.state_by_object[key] = state
            self.states.append(state)
        state.names.append(name)
        self.state_by_name[name] = state
        return state

    def add_program_inputs(self, program: torch.export.ExportedProgram) -> None:
        """Maps exported parameters, buffers, constants and user inputs."""
        from torch.export.graph_signature import (
            ConstantArgument,
            InputKind,
            SymBoolArgument,
            SymFloatArgument,
            SymIntArgument,
            TensorArgument,
        )

        placeholders = [node for node in program.graph.nodes if node.op == "placeholder"]
        specs = program.graph_signature.input_specs
        if len(placeholders) != len(specs):
            raise ValueError("The exported graph and input signature have different lengths.")
        for node, spec in zip(placeholders, specs):
            if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
                if spec.target is None:
                    raise ValueError(f"Exported input {node.name!r} has no state target.")
                target = str(spec.target)
                state = self.state_by_name.get(target)
                if state is None:
                    tensors = (
                        program.state_dict if target in program.state_dict else program.constants
                    )
                    if target not in tensors or not isinstance(tensors[target], torch.Tensor):
                        raise ValueError(
                            f"Exported tensor {target!r} is missing from model state."
                        )
                    kind = {
                        InputKind.PARAMETER: "parameter",
                        InputKind.BUFFER: "buffer",
                        InputKind.CONSTANT_TENSOR: "constant",
                    }[spec.kind]
                    state = self.register_state(kind, target, tensors[target])
                self.values[node] = state.value
            elif spec.kind == InputKind.USER_INPUT:
                if isinstance(
                    spec.arg, (TensorArgument, SymIntArgument, SymFloatArgument, SymBoolArgument)
                ):
                    value = self.make_result(node.name, node.meta.get("val", _MISSING))
                    if not isinstance(value, _Value):
                        raise NotImplementedError(f"Unsupported tensor input {node.name!r}.")
                    self.values[node] = value
                    self.user_inputs.append(value)
                    self.input_metadata.append({"name": node.name, "value": value.name})
                elif isinstance(spec.arg, ConstantArgument):
                    self.values[node] = spec.arg.value
                    self.input_metadata.append(
                        {"name": node.name, "specialized": self.encode_literal(spec.arg.value)}
                    )
                else:
                    raise NotImplementedError(f"Unsupported exported input {spec.arg!r}.")
            else:
                raise NotImplementedError(f"Unsupported exported input kind {spec.kind!r}.")

    def add_fx_inputs(self, inputs: list[tuple[torch.fx.Node, Any]]) -> None:
        """Maps sample inputs and specialized arguments in an FX trace."""
        for node, sample in inputs:
            if isinstance(sample, torch.Tensor):
                value = self.make_result(node.name, node.meta["architecture_value"])
                if not isinstance(value, _Value):
                    raise NotImplementedError(f"Unsupported FX input {node.name!r}.")
                self.values[node] = value
                self.user_inputs.append(value)
                self.input_metadata.append({"name": node.name, "value": value.name})
            else:
                self.values[node] = sample
                self.input_metadata.append(
                    {"name": node.name, "specialized": self.encode_literal(sample)}
                )

    def add_compile_inputs(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> dict[int, _TrackedTensor]:
        """Registers model state and the original inputs before compiled execution."""
        tracked = {
            id(state.tensor): _TrackedTensor(
                state.tensor, state.value, _tensor_version(state.tensor)
            )
            for state in self.states
        }
        user_tensors: dict[int, _Value] = {}
        bound = inspect.signature(self.model.forward).bind(*args, **kwargs)
        for name, argument in bound.arguments.items():
            leaves = torch.utils._pytree.tree_leaves(argument)
            if not leaves:
                self.input_metadata.append(
                    {"name": name, "specialized": self.encode_literal(argument)}
                )
            for index, sample in enumerate(leaves):
                leaf_name = name if len(leaves) == 1 else f"{name}_{index}"
                if isinstance(sample, torch.Tensor):
                    if _tensor_version(sample) is None:
                        self.compile_unversioned_tensors = True
                    value = user_tensors.get(id(sample))
                    if value is None:
                        value = self.value(leaf_name, sample.dtype, sample.shape)
                        self.user_inputs.append(value)
                        user_tensors[id(sample)] = value
                    tracked[id(sample)] = _TrackedTensor(sample, value, _tensor_version(sample))
                    self.input_metadata.append({"name": leaf_name, "value": value.name})
                else:
                    self.input_metadata.append(
                        {"name": leaf_name, "specialized": self.encode_literal(sample)}
                    )
        return tracked

    def compile_constant(self, node: torch.fx.Node, tensor: torch.Tensor) -> Optional[_State]:
        """Finds a captured tensor stored on the model or in a global variable."""
        state = None
        for path, module in self.modules.items():
            for name, value in vars(module).items():
                if value is tensor:
                    state = self.register_state("constant", _qualified_name(path, name), tensor)
        if state is not None:
            return state
        grapharg = node.meta.get("grapharg")
        source = getattr(grapharg, "source", None)
        source_name = getattr(source, "name", None)
        if isinstance(source_name, str) and source_name.startswith("G["):
            return self.register_state("constant", f"torch.compile.{source_name}", tensor)
        return None

    def add_opaque_value(self, name: str, observed: Any, reason: str) -> _Value:
        """Represents an observed value whose Python-side origin was not traced."""
        value = self.make_result(f"opaque_{name}", observed)
        if not isinstance(value, _Value):
            raise NotImplementedError(f"Cannot represent the opaque compiled value {name!r}.")
        self.nodes.append(
            _RecordedNode(
                "OpaqueValue",
                [],
                [value.name],
                ARCHITECTURE_DOMAIN,
                value.name,
                {"reason": reason},
                [],
            )
        )
        self.opaque_values.append({"value": value.name, "reason": reason})
        return value

    def make_result(self, name: str, result: Any) -> Any:
        """Allocates ONNX values for the tensor and scalar leaves of a result."""
        if isinstance(result, torch.Tensor):
            return self.value(name, result.dtype, result.shape)
        if isinstance(result, _TensorDescription):
            return self.value(name, result.dtype, result.shape)
        if isinstance(result, (tuple, list)):
            values = [self.make_result(f"{name}_{i}", item) for i, item in enumerate(result)]
            return tuple(values) if isinstance(result, tuple) else values
        if isinstance(result, dict):
            return {key: self.make_result(f"{name}_{key}", item) for key, item in result.items()}
        if result is None:
            return None
        if isinstance(result, (bool, torch.SymBool)):
            return self.value(name, torch.bool, ())
        if isinstance(result, (int, torch.SymInt)):
            return self.value(name, torch.int64, ())
        if isinstance(result, (float, torch.SymFloat)):
            return self.value(name, torch.float64, ())
        if isinstance(result, str):
            value = _Value(self.value_name(name), onnx.TensorProto.STRING, ())
            self.value_infos[value.name] = value
            return value
        raise NotImplementedError(
            f"Cannot describe the traced result of {name!r}: {_type_name(result)}."
        )

    def resolve(self, value: Any) -> Any:
        """Resolves FX nodes while preserving nested argument structures."""
        if isinstance(value, torch.fx.Node):
            if value not in self.values:
                raise ValueError(f"FX value {value.name!r} has not been produced.")
            return self.values[value]
        if isinstance(value, tuple):
            return tuple(self.resolve(item) for item in value)
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: self.resolve(item) for key, item in value.items()}
        if isinstance(value, slice):
            return slice(
                self.resolve(value.start), self.resolve(value.stop), self.resolve(value.step)
            )
        return value

    def encode_literal(self, value: Any) -> Any:
        """Encodes a static argument without serializing tensor contents."""
        if isinstance(value, _OpaqueReference):
            return {"opaque": value.kind, "name": value.name}
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else {"float": str(value)}
        if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return {"symbolic": str(value), "type": _type_name(value)}
        if isinstance(value, tuple):
            return {"tuple": [self.encode_literal(item) for item in value]}
        if isinstance(value, list):
            return {"list": [self.encode_literal(item) for item in value]}
        if isinstance(value, dict):
            return {
                "dict": [
                    [self.encode_literal(key), self.encode_literal(item)]
                    for key, item in value.items()
                ]
            }
        if isinstance(value, slice):
            return {
                "slice": [
                    self.encode_literal(value.start),
                    self.encode_literal(value.stop),
                    self.encode_literal(value.step),
                ]
            }
        if isinstance(value, torch.Tensor):
            raise NotImplementedError(
                "An unregistered tensor cannot be encoded as an FX argument."
            )
        if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
            return {"type": _type_name(value), "value": str(value)}
        return {"opaque": _type_name(value)}

    def encode_argument(self, value: Any, inputs: list[str]) -> Any:
        """Encodes an argument and collects its ONNX value references."""
        if isinstance(value, _Value):
            index = len(inputs)
            inputs.append(value.name)
            return {"input": index}
        if isinstance(value, tuple):
            return {"tuple": [self.encode_argument(item, inputs) for item in value]}
        if isinstance(value, list):
            return {"list": [self.encode_argument(item, inputs) for item in value]}
        if isinstance(value, dict):
            return {
                "dict": [
                    [self.encode_literal(key), self.encode_argument(item, inputs)]
                    for key, item in value.items()
                ]
            }
        if isinstance(value, slice):
            return {
                "slice": [
                    self.encode_argument(value.start, inputs),
                    self.encode_argument(value.stop, inputs),
                    self.encode_argument(value.step, inputs),
                ]
            }
        return self.encode_literal(value)

    def module_path(self, path: str) -> str:
        """Maps a Dynamo module source to the inspected module hierarchy."""
        if path in self.modules:
            return path
        normalized = re.sub(r"\[(\d+)\]", r".\1", path)
        normalized = re.sub(r"\[['\"]([^'\"]+)['\"]\]", r".\1", normalized)
        normalized = normalized.replace("._modules.", ".")
        if normalized in ("L.self", "L.args.0"):
            return ""
        matches = [name for name in self.modules if name and normalized.endswith(f".{name}")]
        return max(matches, key=len) if matches else path

    def stack(self, node: torch.fx.Node, prefix: str = "") -> list[tuple[str, str, str]]:
        """Returns the traced module stack for an FX node."""
        if "architecture_stack" in node.meta:
            result = list(node.meta["architecture_stack"])
            self.used_modules.update(path for _, path, _ in result)
            return result
        result = []
        for key, entry in node.meta.get("nn_module_stack", {}).items():
            path, module_type = entry
            path = self.module_path(str(path))
            if not path:
                continue
            module = self.modules.get(path)
            type_name = _type_name(module) if module is not None else str(module_type)
            call_key = f"{prefix}:{key}" if prefix else str(key)
            result.append((call_key, path, type_name))
            self.used_modules.add(path)
        return result

    def add_get_attr(self, node: torch.fx.Node, graph_module: torch.fx.GraphModule) -> None:
        """Maps captured tensor attributes or explicitly opaque graph references."""
        target = str(node.target)
        obj: Any = graph_module
        for part in target.split("."):
            obj = getattr(obj, part)
        if isinstance(obj, torch.Tensor):
            state = self.state_by_name.get(target) or self.register_state("constant", target, obj)
            self.values[node] = state.value
        elif isinstance(obj, torch.fx.GraphModule):
            self.values[node] = _OpaqueReference(target, "fx_subgraph")
            self.opaque_subgraphs.append(target)
        else:
            simple = _json_value(obj)
            self.values[node] = (
                simple if simple is not _MISSING else _OpaqueReference(target, _type_name(obj))
            )

    def add_node(
        self, node: torch.fx.Node, observed: Any = _MISSING, stack_prefix: str = ""
    ) -> None:
        """Adds an FX operation or an explicitly opaque module invocation."""
        args = self.resolve(node.args)
        kwargs = self.resolve(node.kwargs)
        if node.op == "call_function" and node.target is operator.getitem:
            if isinstance(args[0], (tuple, list)) and isinstance(args[1], (int, slice)):
                self.values[node] = args[0][args[1]]
                return
            if isinstance(args[0], dict) and isinstance(args[1], (int, str)):
                self.values[node] = args[0][args[1]]
                return
        metadata = (
            observed
            if observed is not _MISSING
            else node.meta.get("architecture_value", node.meta.get("val", _MISSING))
        )
        if metadata is _MISSING and not node.users:
            metadata = None
        result = self.make_result(node.name, metadata)
        self.values[node] = result
        inputs: list[str] = []
        encoded_args = self.encode_argument(args, inputs)
        encoded_kwargs = self.encode_argument(kwargs, inputs)
        outputs = [value.name for value in self.flatten_values(result)]
        stack = self.stack(node, stack_prefix)
        attributes: dict[str, Any] = {
            "fx_kind": node.op,
            "fx_target": _target_name(node.target),
            "args_json": json.dumps(encoded_args, sort_keys=True),
            "kwargs_json": json.dumps(encoded_kwargs, sort_keys=True),
        }
        if node.op == "call_module":
            path = str(node.target)
            module = self.modules[path]
            self.used_modules.add(path)
            if stack and stack[-1][1] == path:
                stack.pop()
            attributes.update(
                {
                    "module_path": path,
                    "module_type": _type_name(module),
                    "module_attributes": json.dumps(_public_attributes(module), sort_keys=True),
                    "owned_state_json": json.dumps(
                        [
                            name
                            for state in self.states
                            for name in state.names
                            if name.startswith(f"{path}.")
                        ]
                    ),
                    "opaque": 1,
                }
            )
            op_type = _operator_name(type(module).__name__)
            domain = ARCHITECTURE_DOMAIN
        else:
            op_type = _target_name(node.target)
            domain = TORCH_TRACE_DOMAIN
        self.nodes.append(
            _RecordedNode(op_type, inputs, outputs, domain, node.name, attributes, stack)
        )

    def add_compile_graphs(
        self,
        invocations: list[_CompiledInvocation],
        output: Any,
        tracked: dict[int, _TrackedTensor],
    ) -> list[Any]:
        """Connects compiled FX graphs using observed tensor identities."""
        final_leaves = torch.utils._pytree.tree_leaves(output)
        final_versions = [_tensor_version(value) for value in final_leaves]
        if len(invocations) > 1:
            self.opaque_subgraphs.append("torch.compile:python_between_graphs")
        for index, invocation in enumerate(invocations):
            graph = invocation.graph_module.graph
            placeholders = [node for node in graph.nodes if node.op == "placeholder"]
            if len(placeholders) != len(invocation.inputs):
                raise ValueError("The compiled graph and its runtime inputs do not match.")
            segment_inputs = []
            for node, sample, version in zip(
                placeholders, invocation.inputs, invocation.versions_before
            ):
                if isinstance(sample, torch.Tensor):
                    if version is None:
                        self.compile_unversioned_tensors = True
                    previous = tracked.get(id(sample))
                    if previous is not None and previous.tensor is sample:
                        if previous.version == version and not (version is None and index > 0):
                            value = previous.value
                        else:
                            value = self.add_opaque_value(
                                node.name,
                                invocation.observations[node],
                                "Tensor changed or could not be verified between graphs.",
                            )
                    else:
                        state = self.compile_constant(node, sample)
                        if state is not None:
                            value = state.value
                        else:
                            value = self.add_opaque_value(
                                node.name,
                                invocation.observations[node],
                                "Tensor originated outside the captured compiled graphs.",
                            )
                    tracked[id(sample)] = _TrackedTensor(sample, value, version)
                    self.values[node] = value
                    segment_inputs.append(value.name)
                elif isinstance(sample, (bool, int, float, str)):
                    value = self.add_opaque_value(
                        node.name, sample, "Runtime scalar passed to a compiled graph."
                    )
                    self.values[node] = value
                    segment_inputs.append(value.name)
                else:
                    if any(
                        isinstance(leaf, torch.Tensor)
                        for leaf in torch.utils._pytree.tree_leaves(sample)
                    ):
                        raise NotImplementedError(
                            f"Nested tensor input {node.name!r} in a compiled FX graph."
                        )
                    self.values[node] = sample

            output_node = None
            for node in graph.nodes:
                if node.op == "placeholder":
                    continue
                if node.op == "get_attr":
                    self.add_get_attr(node, invocation.graph_module)
                elif node.op in ("call_function", "call_method", "call_module"):
                    self.add_node(
                        node, invocation.observations[node], stack_prefix=f"compile_{index}"
                    )
                    self.apply_compile_mutations(invocation, node)
                elif node.op == "output":
                    output_node = node
                else:
                    raise NotImplementedError(f"Unsupported compiled FX node kind {node.op!r}.")
            if output_node is None:
                raise ValueError("A compiled FX graph has no output.")

            mutated: dict[int, _Value] = {}
            for sample, before, after, description in zip(
                invocation.inputs,
                invocation.versions_before,
                invocation.versions_after,
                invocation.inputs_after,
            ):
                if not isinstance(sample, torch.Tensor):
                    continue
                alias = invocation.aliases.get(id(sample))
                changed = before is not None and after is not None and before != after
                if not changed and not (before is None and alias is not None):
                    continue
                if alias is None:
                    value = self.add_opaque_value(
                        f"mutation_{index}",
                        description,
                        "A compiled graph mutated an input through an unobserved alias.",
                    )
                else:
                    leaves = torch.utils._pytree.tree_leaves(self.values[alias[0]])
                    if alias[1] >= len(leaves) or not isinstance(leaves[alias[1]], _Value):
                        raise ValueError("A compiled tensor alias has no traced output.")
                    value = leaves[alias[1]]
                tracked[id(sample)] = _TrackedTensor(sample, value, after)
                mutated[id(sample)] = value

            described = torch.utils._pytree.tree_leaves(self.resolve(output_node.args[0]))
            actual = torch.utils._pytree.tree_leaves(invocation.output)
            if len(described) != len(actual):
                raise ValueError("The compiled FX output and observed output do not match.")
            segment_outputs = []
            for value, sample, version in zip(described, actual, invocation.output_versions):
                if isinstance(sample, torch.Tensor):
                    value = mutated.get(id(sample), value)
                    if not isinstance(value, _Value):
                        raise ValueError("A compiled tensor output has no traced value.")
                    tracked[id(sample)] = _TrackedTensor(sample, value, version)
                if isinstance(value, _Value):
                    segment_outputs.append(value.name)
            self.compile_segments.append(
                {"index": index, "inputs": segment_inputs, "outputs": segment_outputs}
            )

        outputs: list[Any] = []
        for index, (sample, version) in enumerate(zip(final_leaves, final_versions)):
            if isinstance(sample, torch.Tensor):
                if version is None:
                    self.compile_unversioned_tensors = True
                previous = tracked.get(id(sample))
                if (
                    previous is not None
                    and previous.tensor is sample
                    and previous.version == version
                    and not (version is None and len(invocations) > 1)
                ):
                    outputs.append(previous.value)
                else:
                    outputs.append(
                        self.add_opaque_value(
                            f"result_{index}",
                            _snapshot(sample),
                            "Output originated or changed outside the captured compiled graphs.",
                        )
                    )
            else:
                outputs.append(sample)
        return outputs

    def apply_compile_mutations(
        self, invocation: _CompiledInvocation, node: torch.fx.Node
    ) -> None:
        """Updates graph values after in-place operations and aliased mutations."""
        for identity, output_index in invocation.mutations.get(node, {}).items():
            if output_index is None:
                replacement = self.add_opaque_value(
                    f"mutation_{node.name}",
                    invocation.mutation_values[node][identity],
                    "A compiled operation mutated an aliased tensor.",
                )
            else:
                result_leaves, _ = torch.utils._pytree.tree_flatten(self.values[node])
                replacement = result_leaves[output_index]
                if not isinstance(replacement, _Value):
                    raise ValueError("A mutated compiled tensor has no traced output.")
            for source, tensor_ids in invocation.tensor_ids.items():
                if source not in self.values:
                    continue
                for leaf_index, source_id in tensor_ids:
                    if source_id != identity:
                        continue
                    source_leaves, source_spec = torch.utils._pytree.tree_flatten(
                        self.values[source]
                    )
                    source_leaves[leaf_index] = replacement
                    self.values[source] = torch.utils._pytree.tree_unflatten(
                        source_leaves, source_spec
                    )

    def flatten_values(self, value: Any) -> list[_Value]:
        """Returns ONNX value leaves in their original order."""
        if isinstance(value, _Value):
            return [value]
        if isinstance(value, (tuple, list)):
            return [leaf for item in value for leaf in self.flatten_values(item)]
        if isinstance(value, dict):
            return [leaf for item in value.values() for leaf in self.flatten_values(item)]
        return []

    def add_outputs(self, output: Any, kinds: Optional[list[str]]) -> list[_Value]:
        """Records output positions and exposes tensor-valued leaves."""
        leaves, _ = torch.utils._pytree.tree_flatten(output)
        if kinds is not None and len(kinds) != len(leaves):
            raise ValueError("The exported graph and output signature have different lengths.")
        outputs: list[_Value] = []
        seen: set[str] = set()
        for index, leaf in enumerate(leaves):
            resolved = self.resolve(leaf)
            values = self.flatten_values(resolved)
            names = []
            for value in values:
                if value.name in seen:
                    alias = _Value(
                        self.graph.unique_name(f"{value.name}_output"),
                        value.elem_type,
                        value.shape,
                    )
                    self.value_infos[alias.name] = alias
                    self.nodes.append(
                        _RecordedNode(
                            "Identity", [value.name], [alias.name], "", alias.name, {}, []
                        )
                    )
                    value = alias
                seen.add(value.name)
                names.append(value.name)
                outputs.append(value)
            record: dict[str, Any] = {"kind": kinds[index] if kinds else "USER_OUTPUT"}
            if names:
                record["values"] = names
            else:
                record["constant"] = self.encode_literal(resolved)
            self.output_metadata.append(record)
        return outputs

    def region_tree(self) -> _Region:
        """Groups consecutive traced nodes by their observed module call stacks."""
        root = _Region("", _type_name(self.model), "", 0)
        active = [root]
        for index, node in enumerate(self.nodes):
            common = 0
            while (
                common < len(node.stack)
                and common + 1 < len(active)
                and active[common + 1].key == node.stack[common][0]
                and active[common + 1].path == node.stack[common][1]
            ):
                common += 1
            while len(active) > common + 1:
                active.pop().end = index
            for key, path, module_type in node.stack[common:]:
                region = _Region(path, module_type, key, index)
                active[-1].children.append(region)
                active.append(region)
            active[-1].children.append(node)
        for region in active:
            region.end = len(self.nodes)
        return root

    def annotate(self, builder: OnnxLightGraphBuilder, name: str) -> None:
        """Records the type and shape observed for a traced value."""
        value = self.value_infos[name]
        builder.set_type(name, value.elem_type)
        builder.set_shape(name, value.shape, allow_zero=True)

    def emit_regions(self, root: _Region, outputs: list[_Value]) -> None:
        """Emits module functions and traced operations with the native builder."""
        producers: dict[str, int] = {}
        users: dict[str, list[int]] = {}
        for index, node in enumerate(self.nodes):
            for name in node.inputs:
                users.setdefault(name, []).append(index)
            for name in node.outputs:
                producers[name] = index
        output_names = {value.name for value in outputs}
        function_names: set[str] = set()

        def temporary_output(like: Optional[_Value] = None) -> str:
            name = self.graph.unique_name("yobx_empty_output")
            value = (
                _Value(name, like.elem_type, like.shape)
                if like is not None
                else _Value(name, onnx.TensorProto.BOOL, ())
            )
            self.value_infos[name] = value
            self.empty_outputs.add(name)
            return name

        def emit_node(builder: OnnxLightGraphBuilder, node: _RecordedNode) -> None:
            node_outputs = node.outputs or [temporary_output()]
            builder.make_node(
                node.op_type,
                node.inputs,
                node_outputs,
                domain=node.domain,
                name=node.name,
                attributes=node.attributes,
                _infer_shapes=False,
                _check_output_names=False,
            )
            for name in node_outputs:
                self.annotate(builder, name)

        def emit(region: _Region, parent: OnnxLightGraphBuilder) -> None:
            inputs: list[str] = []
            seen_inputs: set[str] = set()
            result: list[str] = []
            for recorded in self.nodes[region.start : region.end]:
                for name in recorded.inputs:
                    producer = producers.get(name)
                    if (producer is None or producer < region.start) and name not in seen_inputs:
                        inputs.append(name)
                        seen_inputs.add(name)
                for name in recorded.outputs:
                    if name in output_names or any(
                        position >= region.end for position in users.get(name, [])
                    ):
                        result.append(name)
            function_builder = parent.empty_copy()
            for name in inputs:
                value = self.value_infos[name]
                function_builder.make_tensor_input(name, value.elem_type, value.shape)
            for child in region.children:
                if isinstance(child, _Region):
                    emit(child, function_builder)
                else:
                    emit_node(function_builder, child)
            function_result = result
            if not function_result:
                last_node = function_builder.last_added_node
                if last_node is None or not last_node.output:
                    raise RuntimeError(f"Module call {region.path!r} has no traced operations.")
                function_result = [str(last_node.output[0])]
            for name in function_result:
                function_builder.make_tensor_output(name)

            module = self.modules.get(region.path)
            class_name = type(module).__name__ if module is not None else region.module_type
            function_name = _operator_name(class_name)
            if function_name in function_names or function_name in self.value_infos:
                function_name = self.graph.unique_name(function_name)
            else:
                function_name = self.graph.reserve_preferred_names([function_name])[0]
            function_names.add(function_name)

            def prepare_function(function: onnx.FunctionProto) -> None:
                function.attribute.extend(
                    [
                        "module_path",
                        "module_type",
                        "module_attributes",
                        "call_key",
                        *self.call_attributes.get(region.key, {}),
                    ]
                )
                referenced = dict.fromkeys(
                    str(name)
                    for node in function_builder.nodes
                    for name in (*node.input, *node.output)
                    if name
                )
                function.ClearField("value_info")
                function.value_info.extend(
                    function_builder.make_tensor_value_info_from_name(name) for name in referenced
                )

            initializers, key = parent.make_local_function(
                function_builder,
                FunctionOptions(name=function_name, domain=ARCHITECTURE_DOMAIN),
                infer_shapes=False,
                prepare_function=prepare_function,
            )
            if initializers:
                raise RuntimeError("Architecture functions must not contain initializers.")
            call_result = result
            if not call_result:
                self.empty_functions.add(key)
                call_result = [temporary_output(self.value_infos[function_result[0]])]
            parent.make_node(
                key[1],
                inputs,
                call_result,
                name=f"{region.path}/{function_name}",
                domain=key[0],
                _infer_shapes=False,
                _check_output_names=False,
                module_path=region.path,
                module_type=region.module_type,
                module_attributes=json.dumps(
                    _public_attributes(module) if module is not None else {}, sort_keys=True
                ),
                call_key=region.key,
                **self.call_attributes.get(region.key, {}),
            )
            for name in call_result:
                self.annotate(parent, name)

        for child in root.children:
            if isinstance(child, _Region):
                emit(child, self.graph)
            else:
                emit_node(self.graph, child)

    def remove_empty_outputs(self, model: onnx.ModelProto) -> None:
        """Restores zero-output calls after native builder finalization."""
        scopes = [model.graph, *model.functions]
        retained: set[str] = set()
        for scope in scopes:
            for node in scope.node:
                temporary = [str(name) for name in node.output if str(name) in self.empty_outputs]
                actual = [
                    str(name) for name in node.output if str(name) not in self.empty_outputs
                ]
                if temporary and not node.input and not actual:
                    retained.add(temporary[0])
                    self.synthetic_effect_outputs.append(temporary[0])
                    node.attribute.append(helper.make_attribute("yobx_synthetic_output", 1))
        for scope in scopes:
            for node in scope.node:
                if any(str(name) in self.empty_outputs for name in node.output):
                    outputs = [
                        str(name)
                        for name in node.output
                        if str(name) not in self.empty_outputs or str(name) in retained
                    ]
                    node.ClearField("output")
                    node.output.extend(outputs)
            infos = [
                value
                for value in scope.value_info
                if str(value.name) not in self.empty_outputs or str(value.name) in retained
            ]
            scope.ClearField("value_info")
            scope.value_info.extend(infos)
        for function in model.functions:
            if (str(function.domain), str(function.name)) in self.empty_functions:
                if function.input:
                    function.ClearField("output")
                else:
                    function.attribute.append("yobx_synthetic_output")

    def annotate_node_metadata(self, model: onnx.ModelProto) -> None:
        """Adds recorded node metadata after the native graph is finalized."""
        metadata = {node.name: node.metadata for node in self.nodes if node.metadata}
        remaining = set(metadata)
        for scope in [model.graph, *model.functions]:
            for node in scope.node:
                name = str(node.name)
                if name not in metadata:
                    continue
                existing = {str(item.key) for item in node.metadata_props}
                for key, value in metadata[name].items():
                    if key in existing:
                        raise ValueError(f"Duplicate metadata key {key!r} on node {name!r}.")
                    node.metadata_props.add(key=key, value=value)
                remaining.discard(name)
        if remaining:
            raise RuntimeError(f"Could not attach metadata to nodes {sorted(remaining)!r}.")

    def metadata(self, input_spec: str, output_spec: str, tracing: str) -> dict[str, Any]:
        """Returns the inspected architecture and traced signature metadata."""
        modules = []
        for path, module in self.modules.items():
            modules.append(
                {
                    "path": path,
                    "type": _type_name(module),
                    "attributes": _public_attributes(module),
                    "parameters": [
                        _qualified_name(path, name)
                        for name, _ in module.named_parameters(
                            recurse=False, remove_duplicate=False
                        )
                    ],
                    "buffers": [
                        _qualified_name(path, name)
                        for name, _ in module.named_buffers(recurse=False, remove_duplicate=False)
                    ],
                    "traced": path == "" or path in self.used_modules,
                    **(
                        {"backend": _type_name(module.impl)}
                        if tracing == "execution" and getattr(module, "impl", None) is not None
                        else {}
                    ),
                }
            )
        states = []
        storages: dict[int, tuple[Any, int]] = {}
        for state in self.states:
            entry: dict[str, Any] = {
                "name": state.names[0],
                "aliases": state.names[1:],
                "kind": state.kind,
                "value": state.value.name,
                "dtype": str(state.tensor.dtype),
                "shape": list(state.value.shape),
                "layout": str(state.tensor.layout),
                "requires_grad": state.tensor.requires_grad,
            }
            if state.tensor.layout == torch.strided:
                storage = state.tensor.untyped_storage()
                storage_id = id(storage)
                if storage_id not in storages:
                    storages[storage_id] = (storage, len(storages))
                entry["storage_group"] = storages[storage_id][1]
                offset = state.tensor.storage_offset()
                entry["storage_offset"] = offset if isinstance(offset, int) else str(offset)
                entry["stride"] = [
                    stride if isinstance(stride, int) else str(stride)
                    for stride in state.tensor.stride()
                ]
            states.append(entry)
        config = getattr(self.model, "config", None)
        configuration = (
            {"type": _type_name(config), "attributes": _public_attributes(config)}
            if config is not None and hasattr(config, "__dict__")
            else None
        )
        return {
            "version": 1,
            "weights": self.weights,
            "tracing": tracing,
            "input_spec": input_spec,
            "output_spec": output_spec,
            "inputs": self.input_metadata,
            "outputs": self.output_metadata,
            "modules": modules,
            "state": states,
            "configuration": configuration,
            "opaque_subgraphs": self.opaque_subgraphs,
            "opaque_values": self.opaque_values,
            "compile_segments": self.compile_segments,
            "execution_calls": self.execution_calls,
            "execution": self.execution_info,
            "compile_unversioned_tensors": self.compile_unversioned_tensors,
            "synthetic_effect_outputs": self.synthetic_effect_outputs,
            "shape_constraints": self.shape_constraints,
        }

    def build(
        self,
        outputs: list[_Value],
        input_spec: str,
        output_spec: str,
        tracing: str,
        large_model: bool,
        external_threshold: int,
    ) -> ExportArtifact:
        """Builds the descriptive model and optional external-weight container."""
        external: dict[str, torch.Tensor] = {}
        for value in self.user_inputs:
            self.graph.make_tensor_input(value.name, value.elem_type, value.shape)
        for state in self.states:
            if self.weights == "metadata":
                self.graph.make_node(
                    "State",
                    [],
                    [state.value.name],
                    name=state.value.name,
                    domain=ARCHITECTURE_DOMAIN,
                    _infer_shapes=False,
                    _check_output_names=False,
                    kind=state.kind,
                    names_json=json.dumps(state.names),
                )
                self.annotate(self.graph, state.value.name)
            elif self.weights == "inputs":
                self.graph.make_tensor_input(
                    state.value.name, state.value.elem_type, state.value.shape
                )
            else:
                tensor = state.tensor
                from torch._subclasses.fake_tensor import FakeTensor

                if tensor.is_meta or isinstance(tensor, FakeTensor):
                    raise ValueError(
                        f"Cannot include state {state.names[0]!r} "
                        "without concrete tensor storage; "
                        "use weights='metadata' or weights='inputs'."
                    )
                if tensor.layout != torch.strided:
                    raise NotImplementedError(
                        f"Cannot include non-strided state {state.names[0]!r}."
                    )
                if large_model and tensor.numel() >= external_threshold:
                    location = f"#{state.value.name}_{len(external)}"
                    placeholder = make_large_tensor_proto(
                        location, state.value.name, state.value.elem_type, state.value.shape
                    )
                    self.graph.make_initializer(
                        state.value.name, placeholder, give_unique_name=False
                    )
                    external[location] = tensor.detach()
                else:
                    self.graph.make_initializer(
                        state.value.name,
                        tensor.detach().cpu().contiguous(),
                        give_unique_name=False,
                    )
        self.emit_regions(self.region_tree(), outputs)
        for value in outputs:
            self.graph.make_tensor_output(value.name)
        artifact = self.graph.to_onnx(optimize=False, inline=False)
        model = artifact.proto
        if not isinstance(model, onnx.ModelProto):
            raise TypeError("The native graph builder did not return an ONNX model.")
        # The native builder generates an output when an empty output list is passed.
        self.remove_empty_outputs(model)
        self.annotate_node_metadata(model)
        model.graph.name = type(self.model).__name__
        model.graph.doc_string = "Descriptive architecture; custom operators are not executable."
        model.producer_name = "yobx.architecture"
        helper.set_model_props(
            model,
            {
                ARCHITECTURE_METADATA_KEY: json.dumps(
                    self.metadata(input_spec, output_spec, tracing), sort_keys=True
                )
            },
        )
        if large_model:
            artifact.container = ExtendedModelContainer(model, external)
        return artifact


def to_arch_onnx(
    model: torch.nn.Module,
    args: Optional[tuple[Any, ...]] = None,
    kwargs: Optional[dict[str, Any]] = None,
    *,
    weights: Literal["metadata", "inputs", "inline"] = "metadata",
    tracing: Literal["export", "compile", "execution"] = "export",
    dynamic_shapes: Any = None,
    strict: bool = False,
    opaque_modules: Optional[Sequence[str]] = None,
    large_model: bool = False,
    external_threshold: int = 1024,
) -> ExportArtifact:
    """Describes the architecture and traced data flow of a Torch model in ONNX.

    The default tracer is ``torch.export.export``. Consecutive operations with
    the same observed module call stack become local ONNX functions; their
    bodies retain the original FX operations as custom-domain nodes. Module
    hierarchy, configuration, state aliases, specialized inputs and structured
    output positions are stored as JSON in ``yobx.architecture`` model metadata.

    Args:
        model: The Torch module, including a Transformers model.
        args: Example positional inputs.
        kwargs: Example keyword inputs.
        weights: ``"metadata"`` records state descriptors without tensor data;
            ``"inputs"`` exposes state as typed graph inputs; ``"inline"``
            includes the concrete parameter, buffer and captured tensor values.
        tracing: ``"export"`` uses ``torch.export``; ``"compile"`` captures
            FX graphs executed by ``torch.compile`` on the sample inputs.
            An already compiled module is retraced from its original module
            with a descriptive backend, not its original compilation settings.
            ``"execution"`` observes an eager forward with module hooks and
            the dispatcher, and attaches actual profiled GPU kernel names.
            Observed Triton launches include their source and filename in node
            metadata when available. Leaf modules remain opaque.
            It requires an eager model and cannot be combined with
            ``dynamic_shapes``, ``strict``, ``opaque_modules`` or ``large_model``.
        dynamic_shapes: Shape constraints accepted by ``torch.export.export``.
        strict: Whether ``torch.export.export`` uses strict tracing.
        opaque_modules: Qualified module paths to leave opaque. This switches to
            symbolic FX tracing and executes the captured graph once on the
            example inputs to observe shapes. It requires flat tensor inputs,
            a forward without ``*args``/``**kwargs``, and no dynamic shapes.
            Selecting a shared module makes all its aliases opaque.
        large_model: Stores included weights in an external-data container.
        external_threshold: Minimum number of elements for external storage.

    Returns:
        An export artifact containing a descriptive ONNX model. Custom nodes are
        not executable by ONNX Runtime. The graph describes the sampled trace,
        not unobserved branches; dynamic FX subgraphs are marked opaque.
        Non-tensor constant outputs are recorded in metadata rather than as
        ONNX outputs. ``tracing="compile"`` executes the model once, uses
        sample-specialized shapes, and records Python between compiled graphs
        as opaque rather than inventing edges. Scalar results are sampled
        values. Trace errors are propagated instead of inventing edges.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    if weights not in {"metadata", "inputs", "inline"}:
        raise ValueError("weights must be 'metadata', 'inputs' or 'inline'.")
    if tracing not in {"export", "compile", "execution"}:
        raise ValueError("tracing must be 'export', 'compile' or 'execution'.")
    if large_model and weights != "inline":
        raise ValueError("large_model requires weights='inline'.")
    if not isinstance(external_threshold, int) or isinstance(external_threshold, bool):
        raise TypeError("external_threshold must be a nonnegative integer.")
    if external_threshold < 0:
        raise ValueError("external_threshold must be a nonnegative integer.")
    if args is None:
        args = ()
    if not isinstance(args, tuple):
        raise TypeError("args must be a tuple of example positional inputs.")
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise TypeError("kwargs must be a dictionary of example keyword inputs.")
    if isinstance(opaque_modules, str):
        raise TypeError("opaque_modules must be a sequence of qualified module paths.")
    paths = set(opaque_modules or ())
    if tracing == "execution":
        if paths or dynamic_shapes is not None or strict or large_model:
            raise ValueError(
                "tracing='execution' cannot be combined with opaque_modules, "
                "dynamic_shapes, strict or large_model."
            )
        from ._architecture_execution import ArchitectureObserver
        from torch._dynamo.eval_frame import OptimizedModule

        if isinstance(model, OptimizedModule):
            raise ValueError("tracing='execution' requires an eager, uncompiled model.")

        with ArchitectureObserver(model, weights=weights) as observer:
            model(*args, **kwargs)
        if observer.artifact is None:
            raise RuntimeError("The model did not execute an observable forward.")
        return observer.artifact
    if tracing == "compile":
        if paths or dynamic_shapes is not None or strict:
            raise ValueError(
                "tracing='compile' cannot be combined with opaque_modules, "
                "dynamic_shapes or strict."
            )
        from torch._dynamo.eval_frame import OptimizedModule

        while isinstance(model, OptimizedModule):
            model = model._orig_mod
    module_paths = dict(model.named_modules(remove_duplicate=False))
    if "" in paths or not paths.issubset(module_paths):
        raise ValueError("opaque_modules must contain existing non-root module paths.")
    builder = _ArchitectureTrace(model, weights)
    if tracing == "compile":
        tracked = builder.add_compile_inputs(args, kwargs)
        invocations, result, input_spec, output_spec = _trace_with_compile(model, args, kwargs)
        try:
            compile_output = builder.add_compile_graphs(invocations, result, tracked)
        finally:
            invocations.clear()
        outputs = builder.add_outputs(compile_output, None)
        return builder.build(
            outputs, input_spec, output_spec, "torch.compile", large_model, external_threshold
        )
    if paths:
        if dynamic_shapes is not None:
            raise ValueError("opaque_modules cannot be combined with dynamic_shapes.")
        graph_module, inputs, input_spec, output_spec = _trace_with_opaque_modules(
            model, args, kwargs, paths
        )
        builder.add_fx_inputs(inputs)
        kinds = None
        trace_name = "fx_opaque"
    else:
        program = torch.export.export(
            model, args, kwargs=kwargs, dynamic_shapes=dynamic_shapes, strict=strict
        )
        builder.shape_constraints = {
            str(symbol): str(constraint)
            for symbol, constraint in program.range_constraints.items()
        }
        graph_module = program.graph_module
        builder.add_program_inputs(program)
        kinds = [spec.kind.name for spec in program.graph_signature.output_specs]
        input_spec = str(program.call_spec.in_spec)
        output_spec = str(program.call_spec.out_spec)
        trace_name = "torch.export"
    output: Any = _MISSING
    for node in graph_module.graph.nodes:
        if node.op == "placeholder":
            continue
        if node.op == "get_attr":
            builder.add_get_attr(node, graph_module)
        elif node.op in ("call_function", "call_method", "call_module"):
            builder.add_node(node)
        elif node.op == "output":
            output = node.args[0]
        else:
            raise NotImplementedError(f"Unsupported FX node kind {node.op!r}.")
    if output is _MISSING:
        raise ValueError("The traced FX graph has no output.")
    outputs = builder.add_outputs(output, kinds)
    return builder.build(
        outputs, input_spec, output_spec, trace_name, large_model, external_threshold
    )
