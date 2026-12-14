"""Captures a single torch.compile specialization for ONNX export."""

import inspect
import keyword
import operator
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import torch
from torch.export.graph_signature import OutputKind
from torch._subclasses.fake_tensor import FakeTensor

from ._architecture_tracing import _tensor_version

_TensorSignature = tuple[torch.Size, torch.dtype, torch.device, torch.layout, tuple[int, ...]]
_RegisteredState = dict[tuple[str, str], tuple[torch.Tensor, int | None]]


@dataclass(frozen=True)
class _Invocation:
    graph: torch.fx.GraphModule
    inputs: tuple[Any, ...]
    outputs: Any


_active_capture: ContextVar[list[_Invocation] | None] = ContextVar(
    "onnx_compile_capture", default=None
)


def _capture_backend(
    graph: torch.fx.GraphModule, _example_inputs: list[Any]
) -> Callable[..., Any]:
    """Records real FX arguments even when Dynamo reuses a cached graph."""

    @torch.compiler.disable
    def execute(*inputs: Any) -> Any:
        outputs = graph(*inputs)
        invocations = _active_capture.get()
        if invocations is not None:
            invocations.append(_Invocation(graph, inputs, outputs))
        return outputs

    return execute


@dataclass(frozen=True)
class _Sample:
    invocation: _Invocation
    args: tuple[torch.Tensor, ...]
    kwargs: dict[str, torch.Tensor]
    output_pytree: tuple[list[Any], torch.utils._pytree.TreeSpec]
    signature_values: tuple[Any, ...]
    tensor_signatures: tuple[_TensorSignature, ...]
    changed_state: tuple[str, ...]


def _tensor_signatures(values: tuple[Any, ...]) -> tuple[_TensorSignature, ...]:
    """Records the static tensor geometry used by the specialization."""
    return tuple(
        (
            value.shape,
            value.dtype,
            value.device,
            value.layout,
            value.stride() if value.layout == torch.strided else (),
        )
        for value in values
        if isinstance(value, torch.Tensor)
    )


def _snapshot_registered_state(model: torch.nn.Module) -> _RegisteredState:
    """Records registered tensor identities and mutation counters."""
    return {
        (kind, name): (tensor, _tensor_version(tensor))
        for kind, tensors in (
            ("parameter", model.named_parameters(remove_duplicate=False)),
            ("buffer", model.named_buffers(remove_duplicate=False)),
        )
        for name, tensor in tensors
    }


def _changed_registered_state(
    before: _RegisteredState, after: _RegisteredState
) -> tuple[str, ...]:
    """Returns the registered names that were rebound or mutated."""
    changed = []
    for key in before.keys() | after.keys():
        previous, current = before.get(key), after.get(key)
        if (
            previous is None
            or current is None
            or previous[0] is not current[0]
            or previous[1] != current[1]
        ):
            kind, name = key
            changed.append(f"{kind} {name!r}")
    return tuple(sorted(changed))


def _check_autocast() -> None:
    """Rejects ambient autocast that could change the captured graph's precision."""
    enabled = [
        device
        for device in torch._C._autocast_supported_devices()
        if torch.is_autocast_enabled(device)
    ]
    if enabled:
        raise NotImplementedError(
            f"Compile export does not support autocast on {', '.join(enabled)}."
        )


class CompiledOnnxModule(torch.nn.Module):
    """Runs inference and records the FX graph and values used by Dynamo."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        from torch._dynamo.eval_frame import OptimizedModule

        if not isinstance(model, torch.nn.Module):
            raise TypeError("compile_for_onnx requires a torch.nn.Module.")
        if isinstance(model, (OptimizedModule, CompiledOnnxModule)) or (
            getattr(model, "_compiled_call_impl", None) is not None
        ):
            raise TypeError("compile_for_onnx requires the original, uncompiled module.")
        self.model = model
        self.training = model.training
        self._sample: _Sample | None = None
        self._ran = False
        self._first_graph: torch.fx.GraphModule | None = None
        self._multiple_graphs = False
        compiled = torch.compile(model, backend=_capture_backend, fullgraph=True, dynamic=False)
        # Keeps the compiled wrapper out of the module hierarchy.
        self._run = partial(compiled)

    def forward(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> Any:
        """Runs one sample using real, flat tensor inputs."""
        self._sample = None
        self._ran = False
        if not all(
            isinstance(value, torch.Tensor)
            and not isinstance(value, FakeTensor)
            and not value.is_meta
            for value in (*args, *kwargs.values())
        ):
            raise TypeError("compile_for_onnx requires flat, real tensor inputs.")
        _check_autocast()
        state_before = _snapshot_registered_state(self.model)
        invocations: list[_Invocation] = []
        token = _active_capture.set(invocations)
        try:
            with torch.no_grad():
                output = self._run(*args, **kwargs)
        finally:
            _active_capture.reset(token)
        self._ran = True
        if len(invocations) > 1:
            self._multiple_graphs = True
        elif invocations:
            (invocation,) = invocations
            if self._first_graph is None:
                self._first_graph = invocation.graph
            elif self._first_graph is not invocation.graph:
                self._multiple_graphs = True
            changed = _changed_registered_state(
                state_before, _snapshot_registered_state(self.model)
            )
            output_pytree = torch.utils._pytree.tree_flatten(output)
            state_ids = {id(tensor) for tensor, _ in state_before.values()}
            signature_values = (
                *args,
                *kwargs.values(),
                *invocation.inputs,
                *(value for value in output_pytree[0] if id(value) in state_ids),
            )
            self._sample = _Sample(
                invocation,
                args,
                kwargs,
                output_pytree,
                signature_values,
                _tensor_signatures(signature_values),
                changed,
            )
        return output

    def to_exported_program(self) -> torch.export.ExportedProgram:
        """Converts the recorded FX graph to ATen without calling the original model."""
        if self._multiple_graphs:
            raise ValueError("ONNX export requires exactly one torch.compile specialization.")
        sample = self._sample
        if sample is None:
            if self._ran:
                raise ValueError("The sample did not produce an FX graph for ONNX export.")
            raise ValueError(
                "ONNX export requires a captured graph. Run the module returned by "
                "compile_for_onnx on example inputs first."
            )
        if sample.changed_state:
            raise NotImplementedError(
                f"Compile export does not support changes to registered state during capture: "
                f"{', '.join(sample.changed_state)}."
            )
        _check_autocast()
        if _tensor_signatures(sample.signature_values) != sample.tensor_signatures:
            raise ValueError("A tensor's shape, dtype, device or layout changed since capture.")
        graph = self._bind_graph(sample)
        with torch.no_grad():
            program = torch.export.export(graph, sample.args, kwargs=sample.kwargs, strict=False)
            program = program.run_decompositions({})
        if any(
            output.kind != OutputKind.USER_OUTPUT
            for output in program.graph_signature.output_specs
        ):
            raise NotImplementedError("Compile export does not support input or state mutations.")
        return program

    def _bind_graph(self, sample: _Sample) -> torch.fx.GraphModule:
        signature = inspect.signature(self.model.forward)
        positional = [
            p.name
            for p in signature.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if len(sample.args) > len(positional):
            raise NotImplementedError(
                "Compile export does not support variadic positional inputs."
            )
        inputs = dict(zip(positional[: len(sample.args)], sample.args, strict=True))
        inputs.update(sample.kwargs)
        if any(
            not name.isidentifier() or keyword.iskeyword(name) or name == "self"
            for name in inputs
        ):
            raise NotImplementedError("Compile export requires valid FX input names.")

        graph = torch.fx.Graph()
        user_inputs = {id(value): graph.placeholder(name) for name, value in inputs.items()}
        state = {
            id(value): (name, value)
            for name, value in (*self.model.named_parameters(), *self.model.named_buffers())
        }
        if len(user_inputs) != len(inputs) or user_inputs.keys() & state.keys():
            raise NotImplementedError("Compile export does not support aliased input arguments.")

        # Dynamo lifts state into FX placeholders. Bind the real arguments seen by the backend,
        # rather than inferring their roles from placeholder names or fake example inputs.
        attributes: dict[str, torch.nn.Module | torch.Tensor] = {}
        bindings = dict(user_inputs)

        def bind_tensor(key: int) -> torch.fx.Node:
            if key not in bindings:
                if key not in state:
                    raise NotImplementedError(
                        "A compiled FX input is not a user input, parameter or buffer."
                    )
                name, tensor = state[key]
                attributes[name] = tensor
                bindings[key] = graph.get_attr(name)
            return bindings[key]

        graph_name = "_captured_graph"
        used_names = {name.split(".", 1)[0] for name, _ in state.values()}
        while graph_name in used_names:
            graph_name += "_"
        attributes[graph_name] = sample.invocation.graph
        result = graph.call_module(
            graph_name, tuple(bind_tensor(id(value)) for value in sample.invocation.inputs)
        )
        if not isinstance(sample.invocation.outputs, tuple):
            raise NotImplementedError("Compile export requires a tuple of FX outputs.")
        output_indices = {id(value): i for i, value in enumerate(sample.invocation.outputs)}

        def bind_output(value: Any) -> torch.fx.Node | None:
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                key = id(value)
                if key in output_indices:
                    return graph.call_function(operator.getitem, (result, output_indices[key]))
                # Dynamo can return inputs or registered state directly from its Python wrapper.
                if key in user_inputs or key in state:
                    return bind_tensor(key)
            raise NotImplementedError(
                "A model output is not represented in the compiled FX graph."
            )

        leaves, spec = sample.output_pytree
        graph.output(
            torch.utils._pytree.tree_unflatten([bind_output(value) for value in leaves], spec)
        )
        return torch.fx.GraphModule(attributes, graph)


def compile_for_onnx(model: torch.nn.Module) -> CompiledOnnxModule:
    """Compiles an eager module for static, full-graph ONNX capture."""
    return CompiledOnnxModule(model)
