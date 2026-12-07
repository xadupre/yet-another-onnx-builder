"""Observes eager module calls and the GPU kernels they actually launch."""

import json
import sys
import warnings
from typing import Any, Optional, Self

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..container import ExportArtifact
from ._architecture_tracing import _type_name
from ._architecture_triton import TritonLaunchObserver
from .architecture import (
    ARCHITECTURE_DOMAIN,
    TORCH_TRACE_DOMAIN,
    TRITON_METADATA_KEY,
    _ArchitectureTrace,
    _RecordedNode,
    _Value,
    _operator_name,
    _target_name,
)


class _ExecutionMode(TorchDispatchMode):
    """Records dispatcher operations outside opaque leaf modules."""

    def __init__(self, observer: "ArchitectureObserver") -> None:
        super().__init__()
        self.observer = observer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        observer = self.observer
        if observer.in_leaf or func.namespace == "profiler":
            return func(*args, **kwargs)
        inputs: list[str] = []
        encoded_args = observer.builder.encode_argument(observer.resolve(args), inputs)
        encoded_kwargs = observer.builder.encode_argument(observer.resolve(kwargs), inputs)
        key = f"execution_op_{len(observer.operations)}"
        observer.operation_stack.append(key)
        try:
            with torch.profiler.record_function(key):
                result = func(*args, **kwargs)
        finally:
            observer.operation_stack.pop()
        written = []
        attributes = {
            "args_json": json.dumps(encoded_args, sort_keys=True),
            "kwargs_json": json.dumps(encoded_kwargs, sort_keys=True),
        }
        for index, argument in enumerate(func._schema.arguments):
            sample = args[index] if index < len(args) else kwargs.get(argument.name)
            if argument.alias_info is not None and argument.alias_info.is_write:
                written.append(sample)
            if func.namespace == "vllm" and argument.name == "layer_name":
                path = sample if isinstance(sample, str) else getattr(sample, "value", None)
                if isinstance(path, str) and path in observer.builder.modules:
                    module = observer.builder.modules[path]
                    attributes["module_path"] = path
                    observer.builder.used_modules.add(path)
                    backend = getattr(module, "impl", None)
                    if backend is not None:
                        attributes["backend"] = _type_name(backend)
        node = observer.record(
            _target_name(func),
            inputs,
            result,
            written,
            attributes,
            list(observer.stack),
            TORCH_TRACE_DOMAIN,
        )
        observer.annotate_triton(node, observer.operation_triton.pop(key, []))
        observer.operations[key] = node
        return result


class ArchitectureObserver:
    """Captures one actual eager forward, including opaque leaf-module kernels.

    Hooks are removed on context exit, including when a forward fails.
    Tensor operations outside leaf modules are observed through the dispatcher;
    leaf modules remain opaque so direct Triton and CUDA calls are not retraced
    or replaced. GPU kernels are correlated with module scopes by Kineto, and
    Triton launch hooks record their source when available.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        forward_index: int = 0,
        weights: str = "metadata",
        output: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if forward_index < 0:
            raise ValueError("forward_index must be nonnegative.")
        self.model = model
        self.forward_index = forward_index
        self.weights = weights
        self.output = output
        self.metadata = metadata or {}
        self.artifact: Optional[ExportArtifact] = None
        self.handles: list[Any] = []
        self.stack: list[tuple[str, str, str]] = []
        self.frames: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.operations: dict[str, _RecordedNode] = {}
        self.operation_stack: list[str] = []
        self.operation_triton: dict[str, list[dict[str, Any]]] = {}
        self.count = 0
        self.active = False
        self.in_leaf = False
        self.mode: Optional[_ExecutionMode] = None
        self.profiler: Optional[torch.profiler.profile] = None
        self.triton_observer: Optional[TritonLaunchObserver] = None
        self.tracked: dict[int, tuple[torch.Tensor, _Value]] = {}
        self.storages: dict[int, set[int]] = {}

    def __enter__(self) -> Self:
        paths = {id(module): path for path, module in self.model.named_modules()}
        for module in self.model.modules():
            path = paths[id(module)]

            def before(module, args, kwargs, path=path):
                self.before(module, args, kwargs, path)

            self.handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
            self.handles.append(
                module.register_forward_hook(self.after, with_kwargs=True, always_call=True)
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close(exc_type, exc_value, traceback)

    def close(self, exc_type=None, exc_value=None, traceback=None) -> None:
        """Removes instrumentation and releases captured runtime tensors."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.stop_triton()
        if self.mode is not None:
            self.mode.__exit__(exc_type, exc_value, traceback)
            self.mode = None
        while self.frames:
            self.frames.pop()["scope"].__exit__(exc_type, exc_value, traceback)
        if self.profiler is not None:
            self.profiler.__exit__(exc_type, exc_value, traceback)
            self.profiler = None
        self.active = False
        self.in_leaf = False
        self.stack.clear()
        self.operation_stack.clear()
        self.operation_triton.clear()
        self.tracked.clear()
        self.storages.clear()

    def stop_triton(self) -> None:
        """Removes the Triton launch observer if it was installed."""
        if self.triton_observer is not None:
            self.triton_observer.close()
            self.triton_observer = None

    def annotate_triton(self, node: _RecordedNode, kernels: list[dict[str, Any]]) -> None:
        """Stores kernel sources in node metadata and file names in attributes."""
        unique: list[dict[str, Any]] = []
        for kernel in kernels:
            if kernel not in unique:
                unique.append(kernel)
        if not unique:
            return
        node.metadata[TRITON_METADATA_KEY] = json.dumps(unique, sort_keys=True)
        node.attributes["triton_kernels_json"] = json.dumps(
            [
                {key: value for key, value in kernel.items() if key != "source"}
                for kernel in unique
            ],
            sort_keys=True,
        )

    def record_triton_launch(self, kernel: dict[str, Any], args: tuple[Any, ...]) -> None:
        """Associates a launch with its operation or creates a direct-launch node."""
        if not self.active or not self.frames:
            return
        if self.operation_stack:
            self.operation_triton.setdefault(self.operation_stack[-1], []).append(kernel)
            return
        frame = self.frames[-1]
        if frame["leaf"]:
            frame.setdefault("triton_kernels", []).append(kernel)
            return
        tensors = [
            value
            for value in torch.utils._pytree.tree_leaves(args)
            if isinstance(value, torch.Tensor)
        ]
        inputs = [self.resolve(tensor).name for tensor in tensors]
        node = self.record(
            "TritonKernel",
            inputs,
            None,
            tensors,
            {"kernel_name": kernel["name"], "opaque": 1},
            list(self.stack),
            TORCH_TRACE_DOMAIN,
        )
        self.annotate_triton(node, [kernel])

    def track(self, tensor: torch.Tensor, value: _Value) -> None:
        """Associates an observed tensor identity with its latest graph value."""
        self.tracked[id(tensor)] = (tensor, value)
        if tensor.layout == torch.strided:
            self.storages.setdefault(tensor.untyped_storage()._cdata, set()).add(id(tensor))

    def resolve(self, value: Any) -> Any:
        """Resolves tensor arguments without guessing unobserved data flow."""
        if isinstance(value, torch.Tensor):
            previous = self.tracked.get(id(value))
            if previous is not None:
                return previous[1]
            result = self.builder.add_opaque_value(
                "execution",
                value,
                "Tensor originated outside observed dispatcher operations and module outputs.",
            )
            self.track(value, result)
            return result
        if isinstance(value, tuple):
            return tuple(self.resolve(item) for item in value)
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: self.resolve(item) for key, item in value.items()}
        return value

    def record(
        self, target, inputs, result, written, attributes, stack, domain=ARCHITECTURE_DOMAIN
    ) -> _RecordedNode:
        """Records an observed operation and conservative post-call tensor values."""
        name = f"execution_{len(self.builder.nodes)}"
        outputs: list[str] = []
        produced: dict[int, _Value] = {}
        result_tensors = [
            value
            for value in torch.utils._pytree.tree_leaves(result)
            if isinstance(value, torch.Tensor)
        ]
        written_tensors = [
            value
            for value in torch.utils._pytree.tree_leaves(written)
            if isinstance(value, torch.Tensor)
        ]
        for tensor in written_tensors:
            if tensor.layout == torch.strided:
                for identity in self.storages.get(tensor.untyped_storage()._cdata, ()):
                    self.tracked.pop(identity, None)
        for tensor in [*result_tensors, *written_tensors]:
            if id(tensor) not in produced:
                value = self.builder.value(f"{name}_{len(outputs)}", tensor.dtype, tensor.shape)
                produced[id(tensor)] = value
                outputs.append(value.name)
                self.track(tensor, value)
        attributes["observed_output_count"] = len(result_tensors)
        attributes["post_call_inputs_json"] = json.dumps(
            [produced[id(tensor)].name for tensor in written_tensors]
        )
        node = _RecordedNode(target, inputs, outputs, domain, name, attributes, stack)
        self.builder.nodes.append(node)
        return node

    def before(self, module, args, kwargs, path) -> None:
        """Starts the selected forward and enters an observed module scope."""
        if module is self.model:
            index = self.count
            self.count += 1
            if index != self.forward_index or self.artifact is not None:
                return
            self.builder = _ArchitectureTrace(module, self.weights)
            self.builder.execution_info = self.metadata
            tracked = self.builder.add_compile_inputs(args, kwargs)
            self.builder.compile_unversioned_tensors = False
            for entry in tracked.values():
                self.track(entry.tensor, entry.value)
            self.input_spec = str(torch.utils._pytree.tree_flatten((args, kwargs))[1])
            activities = [torch.profiler.ProfilerActivity.CPU]
            if any(tensor.is_cuda for tensor, _ in self.tracked.values()):
                if (
                    torch.profiler.ProfilerActivity.CUDA
                    not in torch.profiler.supported_activities()
                ):
                    raise RuntimeError("CUDA kernel capture requires a CUDA-enabled profiler.")
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.profiler = torch.profiler.profile(activities=activities)
            self.profiler.__enter__()
            self.active = True
            if torch.profiler.ProfilerActivity.CUDA in activities:
                self.triton_observer = TritonLaunchObserver(self.record_triton_launch)
                status = self.triton_observer.start()
                if status == "unsupported":
                    warnings.warn(
                        "This Triton version does not expose a supported launch hook; "
                        "kernel names remain available but source capture is unavailable.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                status = "no_cuda_profiler"
            self.builder.execution_info["triton_source_capture"] = status
            self.mode = _ExecutionMode(self)
            self.mode.__enter__()
        if not self.active:
            return
        key = f"execution_call_{len(self.calls)}"
        implementation = getattr(module, "_forward_method", module.forward)
        call = {
            "key": key,
            "path": path,
            "type": _type_name(module),
            "implementation": _target_name(implementation),
            "operators": [],
            "kernels": [],
        }
        backend = getattr(module, "impl", None)
        if backend is not None:
            call["backend"] = _type_name(backend)
        self.calls.append(call)
        scope = torch.profiler.record_function(key)
        scope.__enter__()
        leaf = not any(module.children())
        inputs: list[str] = []
        attributes = {}
        if leaf:
            attributes = {
                "args_json": json.dumps(
                    self.builder.encode_argument(self.resolve(args), inputs), sort_keys=True
                ),
                "kwargs_json": json.dumps(
                    self.builder.encode_argument(self.resolve(kwargs), inputs), sort_keys=True
                ),
                "module_path": path,
                "module_type": call["type"],
                "implementation": call["implementation"],
                "opaque": 1,
            }
            if "backend" in call:
                attributes["backend"] = call["backend"]
        self.frames.append(
            {
                "scope": scope,
                "leaf": leaf,
                "inputs": inputs,
                "args": (args, kwargs),
                "attributes": attributes,
                "call": call,
                "exception": sys.exception(),
            }
        )
        if path:
            self.stack.append((key, path, call["type"]))
            self.builder.used_modules.add(path)
        self.in_leaf = leaf

    def after(self, module, args, kwargs, output) -> None:
        """Closes a module scope and finalizes the selected root invocation."""
        if not self.active:
            return
        if sys.exception() is not self.frames[-1]["exception"]:
            self.close(*sys.exc_info())
            return
        frame = self.frames.pop()
        call = frame["call"]
        if call["path"]:
            self.stack.pop()
        if frame["leaf"]:
            frame["node"] = self.record(
                _operator_name(type(module).__name__),
                frame["inputs"],
                output,
                frame["args"],
                frame["attributes"],
                list(self.stack),
            )
            self.annotate_triton(frame["node"], frame.get("triton_kernels", []))
        frame["scope"].__exit__(None, None, None)
        call["node"] = frame.get("node")
        self.in_leaf = bool(self.frames and self.frames[-1]["leaf"])
        if module is self.model:
            mode = self.mode
            profiler = self.profiler
            if mode is None or profiler is None:
                raise RuntimeError("The execution observer lost its active capture state.")
            mode.__exit__(None, None, None)
            self.mode = None
            self.stop_triton()
            self.active = False
            # Flattens registered containers, such as KV caches, before resolving tensors.
            described = [self.resolve(leaf) for leaf in torch.utils._pytree.tree_leaves(output)]
            profiler.__exit__(None, None, None)
            self.annotate_kernels(profiler.events())
            self.profiler = None
            self.builder.execution_calls = [
                {key: value for key, value in item.items() if key != "node"}
                for item in self.calls
            ]
            self.artifact = self.builder.build(
                self.builder.add_outputs(described, None),
                self.input_spec,
                str(torch.utils._pytree.tree_flatten(output)[1]),
                "execution",
                False,
                1024,
            )
            if self.output is not None:
                self.artifact.save(self.output)
            self.tracked.clear()
            self.storages.clear()

    def annotate_kernels(self, events) -> None:
        """Attributes profiler operators and actual GPU kernels to module calls."""
        by_key = {call["key"]: call for call in self.calls}
        operation_kernels: dict[str, list[str]] = {key: [] for key in self.operations}
        for event in events:
            if event.device_type != torch.autograd.DeviceType.CPU:
                continue
            parent = event.cpu_parent
            while parent is not None and parent.name not in by_key:
                if parent.name in operation_kernels:
                    names = operation_kernels[parent.name]
                    for kernel in event.kernels:
                        if kernel.name not in names:
                            names.append(kernel.name)
                parent = parent.cpu_parent
            if parent is None:
                continue
            call = by_key[parent.name]
            if "::" in event.name and event.name not in call["operators"]:
                call["operators"].append(event.name)
            for kernel in event.kernels:
                if kernel.name not in call["kernels"]:
                    call["kernels"].append(kernel.name)
        for call in self.calls:
            attributes = {
                "implementation": call["implementation"],
                "operators_json": json.dumps(call["operators"]),
                "kernels_json": json.dumps(call["kernels"]),
            }
            if call["node"] is not None:
                call["node"].attributes.update(attributes)
            self.builder.call_attributes[call["key"]] = attributes
        for key, node in self.operations.items():
            node.attributes["kernels_json"] = json.dumps(operation_kernels[key])
