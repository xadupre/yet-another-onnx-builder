"""
Declares :class:`BlockBuilder <yobx.torch.in_transformers.builders.base.BlockBuilder>`
methods producing several versions of the same subgraph and stores the
alternative versions as named onnx-light rewritings of the standard model.

A method decorated with :func:`versioned` builds the standard version of a
subgraph. Alternative implementations are registered with
:meth:`VersionedMethod.version`, for example ``"com.microsoft"`` for fused
onnxruntime operators. During the build of the standard model, a
:class:`VersionRecorder` memorizes every outermost call to a decorated method,
its arguments, the tensors it consumes and the tensors it returns.
:meth:`VersionRecorder.make_rewriting` then calls the alternative
implementations with the same arguments and replaces, for every call, the
nodes computing the returned tensors from the consumed ones. The rewriting is
therefore assembled call by call rather than inferred from two independent
models.
"""

import dataclasses
import functools
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

from onnx_light.onnx import ModelProto, NodeProto, RewritingProto, helper
from onnx_light.onnx_core.graph_builder import GraphBuilder

from ....builder.onnxlight import OnnxLightGraphBuilder


class VersionedMethod:
    """
    Method building the standard version of a subgraph, see :func:`versioned`.

    :param function: standard implementation
    """

    def __init__(self, function: Callable[..., Any]):
        self.function = function
        self.versions: Dict[str, Tuple[Callable[..., Any], Optional[Callable[..., bool]]]] = {}
        functools.update_wrapper(self, function)

    def version(
        self, name: str, available: Optional[Callable[..., bool]] = None
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """
        Registers the implementation of version *name*.

        :param name: version name, such as ``"com.microsoft"``
        :param available: optional predicate receiving the builder and the call
            arguments, the standard implementation is used when it returns False
        :return: a decorator registering the implementation and returning it unchanged
        """

        def decorator(implementation: Callable[..., Any]) -> Callable[..., Any]:
            self.versions[name] = (implementation, available)
            return implementation

        return decorator

    def implementation(self, builder: Any, version: Optional[str], *args, **kwargs):
        """Returns the implementation of *version* if available for these arguments, or None."""
        if version is None or version not in self.versions:
            return None
        implementation, available = self.versions[version]
        if available is not None and not available(builder, *args, **kwargs):
            return None
        return implementation

    def __set_name__(self, owner: type, name: str):
        self.name = name

    def __get__(self, instance: Any, owner: Optional[type] = None) -> Any:
        if instance is None:
            return self
        return functools.partial(self.__call__, instance)

    def __call__(self, builder: Any, *args, **kwargs):
        target = self.implementation(builder, builder.target_version, *args, **kwargs)
        recorder: Optional[VersionRecorder] = builder.version_recorder
        if recorder is None or recorder.depth > 0:
            if recorder is not None:
                recorder.depth += 1
            try:
                return (target or self.function)(builder, *args, **kwargs)
            finally:
                if recorder is not None:
                    recorder.depth -= 1
        # Tensors existing before the call, the call may create one named after an argument.
        inputs = list(
            dict.fromkeys(n for n in _tensor_names((args, kwargs)) if builder.builder.has_name(n))
        )
        recorder.depth += 1
        try:
            result = self.function(builder, *args, **kwargs)
        finally:
            recorder.depth -= 1
        if any(self.implementation(builder, v, *args, **kwargs) for v in recorder.versions):
            recorder.calls.append(
                VersionedCall(
                    method=self,
                    args=args,
                    kwargs=kwargs,
                    inputs=inputs,
                    outputs=list(_tensor_names(result)),
                )
            )
        return result


def versioned(function: Callable[..., Any]) -> VersionedMethod:
    """
    Decorates a :class:`~yobx.torch.in_transformers.builders.base.BlockBuilder`
    method building the standard version of a subgraph;
    :meth:`VersionedMethod.version` registers the other versions.

    Every version receives the same arguments and must return tensors with the
    same types and shapes. Tensor arguments are tensor names; weights should be
    created with
    :meth:`~yobx.torch.in_transformers.builders.base.BlockBuilder.initializer`
    so that all versions share them.
    Calls nested in a decorated method are part of the outermost call.

    .. code-block:: python

        class MyBuilder(BlockBuilder):
            @versioned
            def norm(self, x, weight, eps, name):
                ...  # standard operators

            @norm.version("com.microsoft")
            def _norm_contrib(self, x, weight, eps, name):
                ...  # fused operator
    """
    return VersionedMethod(function)


@dataclasses.dataclass
class VersionedCall:
    """Outermost call to a :class:`VersionedMethod` recorded while building the standard model."""

    method: VersionedMethod
    args: Tuple[Any, ...]
    kwargs: Dict[str, Any]
    #: tensors consumed by the call
    inputs: List[str]
    #: tensors returned by the call, in the order they appear in the result
    outputs: List[str]


def _tensor_names(value: Any) -> Iterator[str]:
    """Yields the strings in *value*, nested tuples, lists, dictionaries or dataclasses."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensor_names(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensor_names(item)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _tensor_names(getattr(value, field.name))


def _rename_tensors(value: Any, aliases: Dict[str, str]) -> Any:
    """Returns *value* with the strings renamed by *aliases*, see :func:`_tensor_names`."""
    if isinstance(value, str):
        return aliases.get(value, value)
    if isinstance(value, tuple):
        return tuple(_rename_tensors(item, aliases) for item in value)
    if isinstance(value, list):
        return [_rename_tensors(item, aliases) for item in value]
    if isinstance(value, dict):
        return {key: _rename_tensors(item, aliases) for key, item in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        changes = {
            field.name: _rename_tensors(getattr(value, field.name), aliases)
            for field in dataclasses.fields(value)
            if field.init
        }
        return dataclasses.replace(value, **changes)
    return value


class VersionRecorder:
    """
    Memorizes the calls to :class:`VersionedMethod` while the standard model
    is built and turns the other versions into rewritings.

    :param versions: names of the versions to record
    """

    def __init__(self, versions: List[str]):
        self.versions = list(versions)
        self.calls: List[VersionedCall] = []
        self.depth = 0

    def follow_identities(self, nodes: List[NodeProto], model: ModelProto):
        """
        Renames the recorded tensors removed by the export of the standard model,
        an ``Identity`` node producing a graph output is replaced by renaming its input.

        :param nodes: nodes of the builder before the export
        :param model: exported model
        """
        known = {str(o) for node in model.graph.node for o in node.output}
        aliases = {
            str(node.input[0]): str(node.output[0])
            for node in nodes
            if node.op_type == "Identity"
            and str(node.input[0]) not in known
            and str(node.output[0]) in known
        }
        for call in self.calls:
            call.inputs = [aliases.get(n, n) for n in call.inputs]
            call.outputs = [aliases.get(n, n) for n in call.outputs]
            call.args = _rename_tensors(call.args, aliases)
            call.kwargs = _rename_tensors(call.kwargs, aliases)

    def boundary_names(self) -> set[str]:
        """Returns the tensor names consumed or returned by the recorded calls."""
        return {name for call in self.calls for name in (*call.inputs, *call.outputs)}

    def check_outputs(self, model: ModelProto):
        """Raises an exception if a recorded tensor is missing from *model*."""
        known = {str(i.name) for i in model.graph.input}
        known |= {str(i.name) for i in model.graph.initializer}
        for node in model.graph.node:
            known |= {str(o) for o in node.output}
        missing = sorted(self.boundary_names() - known)
        if missing:
            raise RuntimeError(
                f"Tensors recorded by versioned methods are missing from the model: "
                f"{missing[:10]}."
            )

    def make_rewriting(
        self, block_builder: Any, model: ModelProto, version: str
    ) -> RewritingProto:
        """
        Builds the rewriting turning *model*, built by *block_builder* while this
        recorder was active, into *version*.

        :param block_builder: the :class:`BlockBuilder` which built *model*,
            its builder is temporarily replaced by a builder importing *model*
        :param model: the standard model
        :param version: version to build
        :return: the hashed rewriting, see
            :meth:`onnx_light.onnx_core.graph_builder.GraphBuilder.capture_rewritings`
        """
        self.check_outputs(model)
        scratch = OnnxLightGraphBuilder(model)
        for domain, opset in block_builder.builder.opsets.items():
            if not scratch.has_opset(domain):
                scratch.set_opset(domain, opset)
        if version == "com.microsoft" and not scratch.has_opset("com.microsoft"):
            scratch.set_opset("com.microsoft", 1)
        inner = scratch.inner_builder
        state = _GraphState(model)
        plan = RewritingProto()
        saved = (block_builder.builder, block_builder.target_version, block_builder.replaying)
        block_builder.builder, block_builder.target_version = scratch, version
        block_builder.replaying = True
        # Nested calls to decorated methods belong to the replayed call.
        self.depth += 1
        try:
            for call in self.calls:
                implementation = call.method.implementation(
                    block_builder, version, *call.args, **call.kwargs
                )
                if implementation is None:
                    continue
                n_nodes, n_inits = len(inner.nodes), len(inner.initializers)
                result = implementation(block_builder, *call.args, **call.kwargs)
                nodes = [_copy_node(inner.nodes[i]) for i in range(n_nodes, len(inner.nodes))]
                inits = [inner.initializers[i] for i in range(n_inits, len(inner.initializers))]
                _rename_outputs(
                    nodes, list(_tensor_names(result)), call.outputs, call.method.name
                )
                state.replace(plan, call, nodes, inits, call.method.name)
        finally:
            self.depth -= 1
            block_builder.builder, block_builder.target_version, block_builder.replaying = saved
        state.remove_unused(plan)
        existing = {str(o.domain) for o in model.opset_import}
        for domain, opset in scratch.opsets.items():
            if domain not in existing and any(
                str(n.domain) == domain for e in plan.rewrites for n in e.added_nodes
            ):
                plan.required_opset_imports.add().CopyFrom(helper.make_opsetid(domain, opset))
        return GraphBuilder(model).capture_rewritings(plan)


def _copy_node(node: NodeProto) -> NodeProto:
    copy = NodeProto()
    copy.CopyFrom(node)
    return copy


def _rename_outputs(nodes: List[NodeProto], produced: List[str], expected: List[str], name: str):
    """Renames the tensors returned by an alternative version after the standard ones."""
    if len(produced) != len(expected):
        raise RuntimeError(
            f"Version of {name!r} returns {len(produced)} tensors instead of {len(expected)}."
        )
    created = {str(o) for node in nodes for o in node.output}
    renaming = {}
    for new, old in zip(produced, expected):
        if new == old:
            continue
        if new not in created or new in renaming:
            identity = helper.make_node("Identity", [new], [old], name=f"{old}_version")
            nodes.append(identity)
            continue
        renaming[new] = old
    for node in nodes:
        for field in (node.input, node.output):
            values = [renaming.get(str(value), str(value)) for value in field]
            field.clear()
            field.extend(values)


class _GraphState:
    """Tracks the node and initializer order while edits are appended to a plan."""

    def __init__(self, model: ModelProto):
        self.nodes: List[NodeProto] = [_copy_node(n) for n in model.graph.node]
        self.initializers: List[str] = [str(i.name) for i in model.graph.initializer]
        self.graph_inputs = {str(i.name) for i in model.graph.input}
        self.graph_outputs = {str(o.name) for o in model.graph.output}
        self.used_initializers = {str(i) for n in self.nodes for i in n.input} & set(
            self.initializers
        )

    def _producers(self) -> Dict[str, int]:
        return {str(o): i for i, n in enumerate(self.nodes) for o in n.output if str(o)}

    def replace(
        self,
        plan: RewritingProto,
        call: VersionedCall,
        nodes: List[NodeProto],
        initializers: List[Any],
        pattern_name: str,
    ):
        """Appends the edit replacing the nodes of *call* by *nodes*."""
        producers = self._producers()
        stop = set(call.inputs) | self.graph_inputs | set(self.initializers)
        region: Set[int] = set()
        stack = [producers[o] for o in call.outputs if o in producers and o not in stop]
        while stack:
            index = stack.pop()
            if index in region:
                continue
            region.add(index)
            for value in self.nodes[index].input:
                value = str(value)
                if value and value not in stop and value in producers:
                    stack.append(producers[value])
        # Keeps the region nodes still needed by the new nodes, by nodes outside
        # the region or by graph outputs, values the new nodes compute themselves excepted.
        outputs = set(call.outputs)
        created = {str(o) for n in nodes for o in n.output if str(o)}
        needed = {str(i) for n in nodes for i in n.input} - created
        needed |= {
            str(i) for k, n in enumerate(self.nodes) if k not in region for i in n.input
        } - outputs
        needed |= self.graph_outputs - outputs
        keep = [k for k in region if {str(o) for o in self.nodes[k].output} & needed]
        while keep:
            index = keep.pop()
            if index not in region:
                continue
            region.discard(index)
            # A recreated output is read from its new producer.
            keep.extend(
                producers[str(i)]
                for i in self.nodes[index].input
                if str(i) in producers and str(i) not in outputs
            )
        replaced = {str(o) for k in region for o in self.nodes[k].output}
        if not outputs <= replaced or not outputs <= created:
            raise RuntimeError(
                f"Version of {pattern_name!r} cannot replace the nodes producing "
                f"{sorted(outputs - (replaced & created))}."
            )
        removed = sorted(region)
        remaining = [n for k, n in enumerate(self.nodes) if k not in region]
        merged, positions = self._merge(remaining, nodes, pattern_name)
        edit = plan.rewrites.add()
        edit.pattern_name = pattern_name
        edit.matched_nodes.extend(removed)
        for position in positions:
            edit.added_nodes.add().CopyFrom(merged[position])
        edit.added_nodes_positions.extend(positions)
        for tensor in initializers:
            edit.added_initializers.add().CopyFrom(tensor)
        start = len(self.initializers)
        edit.added_initializer_positions.extend(range(start, start + len(initializers)))
        self.initializers.extend(str(t.name) for t in initializers)
        self.nodes = merged

    @staticmethod
    def _merge(
        remaining: List[NodeProto], nodes: List[NodeProto], pattern_name: str
    ) -> Tuple[List[NodeProto], List[int]]:
        """
        Interleaves the new *nodes* with the *remaining* ones, keeping the order of
        the remaining nodes, a new node is placed before the first remaining node
        which cannot be computed without it.

        :return: the merged nodes and the positions of the new nodes
        """
        produced = {str(o) for n in [*remaining, *nodes] for o in n.output if str(o)}
        available: Set[str] = set()

        def ready(node: NodeProto) -> bool:
            return all(
                str(i) in available or str(i) not in produced for i in node.input if str(i)
            )

        merged: List[NodeProto] = []
        positions: List[int] = []
        pending = list(nodes)
        index = 0
        while pending or index < len(remaining):
            if index < len(remaining) and ready(remaining[index]):
                node = remaining[index]
                index += 1
            elif (new := next((n for n in pending if ready(n)), None)) is not None:
                pending.remove(new)
                positions.append(len(merged))
                node = new
            else:
                raise RuntimeError(
                    f"Version of {pattern_name!r} cannot be inserted in the graph, "
                    f"its nodes and the remaining ones depend on each other."
                )
            merged.append(node)
            available |= {str(o) for o in node.output if str(o)}
        return merged, positions

    def remove_unused(self, plan: RewritingProto):
        """Appends the edit removing nodes and initializers no longer used."""
        removed: Set[int] = set()
        changed = True
        while changed:
            changed = False
            used = set(self.graph_outputs)
            for k, node in enumerate(self.nodes):
                if k not in removed:
                    used |= {str(i) for i in node.input}
            for k, node in enumerate(self.nodes):
                if k not in removed and not ({str(o) for o in node.output if str(o)} & used):
                    removed.add(k)
                    changed = True
        used = {str(i) for k, n in enumerate(self.nodes) if k not in removed for i in n.input}
        used |= self.graph_outputs
        unused = [
            k
            for k, name in enumerate(self.initializers)
            if name in self.used_initializers and name not in used
        ]
        if not removed and not unused:
            return
        edit = plan.rewrites.add()
        edit.pattern_name = "remove_unused"
        edit.matched_nodes.extend(sorted(removed))
        edit.removed_initializers.extend(unused)
        self.nodes = [n for k, n in enumerate(self.nodes) if k not in removed]
        self.initializers = [n for k, n in enumerate(self.initializers) if k not in set(unused)]
