"""Records sample values while tracing Torch architectures."""

from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch


def _type_name(value: Any) -> str:
    """Returns the qualified name of an object's type."""
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


@dataclass(frozen=True)
class _TensorDescription:
    dtype: torch.dtype
    shape: tuple[Any, ...]


@dataclass(frozen=True)
class _OpaqueReference:
    name: str
    kind: str


def _snapshot(value: Any) -> Any:
    """Records tensor metadata without retaining execution results."""
    if isinstance(value, torch.Tensor):
        return _TensorDescription(value.dtype, tuple(value.shape))
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    if isinstance(value, list):
        return [_snapshot(item) for item in value]
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return _OpaqueReference(_type_name(value), "runtime_object")


class _MetadataInterpreter(torch.fx.Interpreter):
    """Collects the types and shapes observed during a real FX execution."""

    def run_node(self, n: torch.fx.Node) -> Any:
        """Executes a node and records metadata for its result."""
        result = super().run_node(n)
        n.meta["architecture_value"] = _snapshot(result)
        return result


def _tensor_version(value: Any) -> Optional[int]:
    """Returns the mutation counter when a tensor exposes one."""
    if isinstance(value, torch.Tensor) and not torch.is_inference(value):
        return value._version
    return None


@dataclass
class _CompiledInvocation:
    graph_module: torch.fx.GraphModule
    inputs: tuple[Any, ...]
    versions_before: tuple[Optional[int], ...]
    versions_after: tuple[Optional[int], ...]
    inputs_after: tuple[Any, ...]
    output: Any
    output_versions: tuple[Optional[int], ...]
    observations: dict[torch.fx.Node, Any]
    aliases: dict[int, tuple[torch.fx.Node, int]]
    tensor_ids: dict[torch.fx.Node, tuple[tuple[int, int], ...]]
    mutations: dict[torch.fx.Node, dict[int, Optional[int]]]
    mutation_values: dict[torch.fx.Node, dict[int, Any]]


class _CompileInterpreter(_MetadataInterpreter):
    """Records observed results and in-place aliases in a compiled FX graph."""

    def __init__(self, module: torch.fx.GraphModule, inputs: tuple[Any, ...]) -> None:
        super().__init__(module)
        self.input_ids = {
            id(value)
            for value in torch.utils._pytree.tree_leaves(inputs)
            if isinstance(value, torch.Tensor)
        }
        self.observations: dict[torch.fx.Node, Any] = {}
        self.aliases: dict[int, tuple[torch.fx.Node, int]] = {}
        self.tensor_ids: dict[torch.fx.Node, tuple[tuple[int, int], ...]] = {}
        self.mutations: dict[torch.fx.Node, dict[int, Optional[int]]] = {}
        self.mutation_values: dict[torch.fx.Node, dict[int, Any]] = {}
        self.known_tensors = {
            id(value): value
            for value in torch.utils._pytree.tree_leaves(inputs)
            if isinstance(value, torch.Tensor)
        }

    def run_node(self, n: torch.fx.Node) -> Any:
        """Executes a node and records aliases of compiled graph inputs."""
        versions_before = {
            identity: _tensor_version(value) for identity, value in self.known_tensors.items()
        }
        result = super().run_node(n)
        self.observations[n] = n.meta["architecture_value"]
        leaves = torch.utils._pytree.tree_leaves(result)
        tensors = [
            (index, value)
            for index, value in enumerate(leaves)
            if isinstance(value, torch.Tensor)
        ]
        self.tensor_ids[n] = tuple((index, id(value)) for index, value in tensors)
        result_aliases = {id(value): index for index, value in tensors}
        changed = {}
        snapshots = {}
        for identity, value in self.known_tensors.items():
            before = versions_before[identity]
            after = _tensor_version(value)
            if before is not None and after is not None and before != after:
                changed[identity] = result_aliases.get(identity)
                snapshots[identity] = _snapshot(value)
        if changed:
            self.mutations[n] = changed
            self.mutation_values[n] = snapshots
        if n.op not in ("placeholder", "output"):
            for index, value in enumerate(torch.utils._pytree.tree_leaves(result)):
                if isinstance(value, torch.Tensor) and id(value) in self.input_ids:
                    self.aliases[id(value)] = (n, index)
        for _, value in tensors:
            self.known_tensors[id(value)] = value
        return result


def _trace_with_compile(
    model: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[list[_CompiledInvocation], Any, str, str]:
    """Executes one sample through a torch.compile backend that records FX graphs."""
    invocations: list[_CompiledInvocation] = []
    _, input_spec = torch.utils._pytree.tree_flatten((args, kwargs))

    def backend(graph_module: torch.fx.GraphModule, _example_inputs: list[Any]) -> Callable:
        @torch.compiler.disable
        def execute(*inputs: Any) -> Any:
            versions_before = tuple(_tensor_version(value) for value in inputs)
            interpreter = _CompileInterpreter(graph_module, inputs)
            output = interpreter.run(*inputs)
            invocations.append(
                _CompiledInvocation(
                    graph_module,
                    inputs,
                    versions_before,
                    tuple(_tensor_version(value) for value in inputs),
                    tuple(_snapshot(value) for value in inputs),
                    output,
                    tuple(
                        _tensor_version(value)
                        for value in torch.utils._pytree.tree_leaves(output)
                    ),
                    interpreter.observations,
                    interpreter.aliases,
                    interpreter.tensor_ids,
                    interpreter.mutations,
                    interpreter.mutation_values,
                )
            )
            return output

        return execute

    compiled = torch.compile(model, backend=backend, dynamic=False)
    completed = False
    try:
        output = compiled(*args, **kwargs)
        _, output_spec = torch.utils._pytree.tree_flatten(output)
        completed = True
        return invocations, output, str(input_spec), str(output_spec)
    finally:
        if not completed:
            invocations.clear()
