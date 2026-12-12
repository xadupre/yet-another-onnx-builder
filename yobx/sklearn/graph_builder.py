"""Provides the onnx-light graph builder used by scikit-learn converters."""

from contextlib import contextmanager, nullcontext

from onnx_light import onnx

from ..builder.onnxlight import OnnxLightGraphBuilder


def converter_scope(builder, converter, estimator):
    """Returns the provenance scope, when supported by the builder."""
    scope = getattr(builder, "converter_scope", None)
    return scope(converter, estimator) if scope is not None else nullcontext()


def _output_source(node, sources):
    return next((sources[out] for out in map(str, node.output) if out in sources), None)


def _node_source(node):
    props = {str(prop.key): str(prop.value) for prop in node.metadata_props}
    return (props["converter"], props.get("estimator")) if "converter" in props else None


def _label_nodes(nodes, sources, fallback=None, names=None):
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
                _label_nodes(attr.g.node, {}, source)
            for graph in attr.graphs:
                _label_nodes(graph.node, {}, source)


class SklearnOnnxLightGraphBuilder(OnnxLightGraphBuilder):
    """Adds scikit-learn converter naming compatibility to the native builder."""

    def __init__(self, target_opset_or_existing_proto=18, *args, **kwargs):
        """Initializes the builder and converts foreign ONNX model protobufs."""
        self._converter = None
        self._root_converter = None
        self._converter_by_output = {}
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

    def _native_model(self):
        model = super()._native_model()
        if self._converter_by_output:
            _label_nodes(model.graph.node, self._converter_by_output)
        return model

    def _function_artifact(self, options, optimize, inline):
        artifact = super()._function_artifact(options, optimize, inline)
        if self._root_converter:
            # Initializers lowered to Constant nodes also belong to this converter.
            _label_nodes(artifact.proto.node, {}, self._root_converter)
        return artifact

    def _export_native(self, optimize, inline):
        model, rewrites, report = super()._export_native(optimize, inline)
        if self._root_converter is None:
            return model, rewrites, report

        sources = self._converter_by_output.copy()
        names = {}
        for rewrite in rewrites.rewrites:
            if rewrite.graph_path:
                continue
            # A fusion takes the provenance of the converter producing its result.
            # Newly inserted intermediate nodes inherit the same source.
            source = next(
                (
                    origin
                    for node in rewrite.added_nodes
                    if (origin := _output_source(node, sources))
                ),
                self._root_converter,
            )
            for node in rewrite.added_nodes:
                if node.name:
                    names[str(node.name)] = _output_source(node, sources) or source
                for output in node.output:
                    if output:
                        sources.setdefault(str(output), source)
        _label_nodes(model.graph.node, sources, names=names)
        for function in model.functions:
            original = self._functions.get((str(function.domain), str(function.name)))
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

    def unique_node_name(self, prefix: str) -> str:
        """Returns a collision-free operator name."""
        return self.unique_name(prefix)

    def unique_function_name(self, prefix: str) -> str:
        """Returns a collision-free local-function name."""
        return self.unique_name(prefix)
