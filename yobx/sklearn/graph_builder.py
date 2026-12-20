"""Provides the onnx-light graph builder used by scikit-learn converters."""

from contextlib import contextmanager, nullcontext

from onnx_light import onnx

from ..builder.onnxlight import OnnxLightGraphBuilder
from ..builder.onnxlight.bridge_graph_builder import _function_identity


def converter_scope(builder, converter, estimator):
    """Returns the provenance scope, when supported by the builder."""
    scope = getattr(builder, "converter_scope", None)
    return scope(converter, estimator) if scope is not None else nullcontext()


def _output_source(node, sources):
    return next((sources[out] for out in map(str, node.output) if out in sources), None)


def _node_source(node):
    props = {str(prop.key): str(prop.value) for prop in node.metadata_props}
    return (props["converter"], props.get("estimator")) if "converter" in props else None


def _label_nodes(
    nodes, sources, fallback=None, names=None, graph_sources=None, names_by_path=None, path=()
):
    for node in nodes:
        source = _node_source(node)
        if source is None:
            source = (
                _output_source(node, sources) or (names or {}).get(str(node.name)) or fallback
            )
            if source:
                node.metadata_props.add(key="converter", value=source[0])
                if source[1] is not None and not any(
                    prop.key == "estimator" for prop in node.metadata_props
                ):
                    node.metadata_props.add(key="estimator", value=source[1])
        for attr in node.attribute:
            if attr.HasField("g"):
                child_path = (*path, str(attr.g.name))
                _label_nodes(
                    attr.g.node,
                    (graph_sources or {}).get(child_path, {}),
                    source,
                    (names_by_path or {}).get(child_path),
                    graph_sources,
                    names_by_path,
                    child_path,
                )
            for graph in attr.graphs:
                child_path = (*path, str(graph.name))
                _label_nodes(
                    graph.node,
                    (graph_sources or {}).get(child_path, {}),
                    source,
                    (names_by_path or {}).get(child_path),
                    graph_sources,
                    names_by_path,
                    child_path,
                )


def _collect_graph_sources(graph, sources, graph_sources, nodes_by_path, path=()):
    graph_sources[path] = sources
    nodes_by_path[path] = list(graph.node)
    for node in graph.node:
        source = _node_source(node)
        if source:
            for output in node.output:
                if output:
                    sources[str(output)] = source
        for attr in node.attribute:
            if attr.HasField("g"):
                child_path = (*path, str(attr.g.name))
                _collect_graph_sources(attr.g, {}, graph_sources, nodes_by_path, child_path)
            for child in attr.graphs:
                child_path = (*path, str(child.name))
                _collect_graph_sources(child, {}, graph_sources, nodes_by_path, child_path)


class SklearnOnnxLightGraphBuilder(OnnxLightGraphBuilder):
    """Adds scikit-learn converter naming compatibility to the native builder."""

    def __init__(self, target_opset_or_existing_proto=18, *args, **kwargs):
        """Initializes the builder and converts foreign ONNX model protobufs."""
        self._converter = None
        self._root_converter = None
        self._converter_by_output = {}
        self._initializer_sources = {}
        descriptor = getattr(target_opset_or_existing_proto, "DESCRIPTOR", None)
        if (
            not isinstance(target_opset_or_existing_proto, onnx.ModelProto)
            and getattr(descriptor, "full_name", None) == "onnx.ModelProto"
        ):
            model = onnx.ModelProto()
            model.ParseFromString(target_opset_or_existing_proto.SerializeToString())
            target_opset_or_existing_proto = model
        super().__init__(target_opset_or_existing_proto, *args, **kwargs)

    @contextmanager
    def converter_scope(self, converter, estimator):
        """Records provenance for nodes created in the active converter call."""
        cls = type(converter)
        qualified_name = (
            f"{getattr(converter, '__module__', cls.__module__)}."
            f"{getattr(converter, '__qualname__', cls.__qualname__)}"
        )
        previous = self._converter
        self._converter = qualified_name, type(estimator).__name__
        if self._root_converter is None:
            self._root_converter = self._converter
        try:
            yield
        finally:
            self._converter = previous

    def make_node(self, *args, **kwargs):
        """Creates a node and remembers the innermost converter for its outputs."""
        outputs = super().make_node(*args, **kwargs)
        if self._converter:
            for output in (outputs,) if isinstance(outputs, str) else outputs:
                if output:
                    self._converter_by_output[output] = self._converter
        return outputs

    def make_initializer(self, *args, **kwargs):
        """Records the active converter for each initializer."""
        name = super().make_initializer(*args, **kwargs)
        if self._converter:
            self._initializer_sources[name] = self._converter
        return name

    def _native_model(self):
        model = super()._native_model()
        if self._converter_by_output:
            _label_nodes(model.graph.node, self._converter_by_output)
        return model

    def _function_artifact(self, options, optimize, inline):
        artifact = super()._function_artifact(options, optimize, inline)
        if self._root_converter:
            _label_nodes(artifact.proto.node, self._initializer_sources, self._root_converter)
        return artifact

    def _export_native(self, optimize, inline, keep_names=()):
        original_model = self._native_model()
        model, rewrites, report = super()._export_native(optimize, inline, keep_names=keep_names)
        if self._root_converter is None:
            return model, rewrites, report

        root_sources = self._converter_by_output | self._initializer_sources
        sources_by_path = {}
        nodes_by_path = {}
        _collect_graph_sources(original_model.graph, root_sources, sources_by_path, nodes_by_path)
        names_by_path = {}
        for rewrite in rewrites.rewrites:
            path = tuple(map(str, rewrite.graph_path))
            sources = sources_by_path.setdefault(path, {})
            nodes = nodes_by_path.get(path, [])
            matched_sources = [
                _node_source(nodes[index]) or _output_source(nodes[index], sources)
                for index in rewrite.matched_nodes
                if 0 <= index < len(nodes)
            ]
            # A fusion takes the provenance of the converter producing its result.
            # Newly inserted intermediate nodes inherit the same source.
            source = next(
                (
                    origin
                    for node in rewrite.added_nodes
                    if (origin := (_node_source(node) or _output_source(node, sources)))
                ),
                next((origin for origin in matched_sources if origin), self._root_converter),
            )
            for node in rewrite.added_nodes:
                if node.name:
                    names_by_path.setdefault(path, {})[str(node.name)] = (
                        _node_source(node) or _output_source(node, sources) or source
                    )
                for output in node.output:
                    if output:
                        sources.setdefault(str(output), source)
            for index in sorted(rewrite.matched_nodes, reverse=True):
                if 0 <= index < len(nodes):
                    del nodes[index]
            for index, node in zip(rewrite.added_nodes_positions, rewrite.added_nodes):
                nodes.insert(min(index, len(nodes)), node)
        _label_nodes(
            model.graph.node,
            sources_by_path.get((), root_sources),
            fallback=self._root_converter,
            names=names_by_path.get(()),
            graph_sources=sources_by_path,
            names_by_path=names_by_path,
        )
        original_functions = {
            _function_identity(function): function for function in original_model.functions
        }
        for function in model.functions:
            original = original_functions.get(_function_identity(function))
            # The native builder can re-materialize constants without their metadata.
            function_sources = (
                {
                    str(output): source
                    for node in original.node
                    if (source := _node_source(node))
                    for output in node.output
                    if output
                }
                if original is not None
                else {}
            )
            _label_nodes(function.node, function_sources, self._root_converter)
        return model, rewrites, report

    def unique_function_name(self, prefix: str) -> str:
        """Returns a collision-free local-function name."""
        return self.unique_name(prefix)
