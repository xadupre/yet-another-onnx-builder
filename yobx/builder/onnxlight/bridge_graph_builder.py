"""Adapts the published onnx-light native builder to the converter protocol."""

import contextlib
import importlib
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any, Iterable, Optional, Sequence, Union

import numpy
from onnx_light import onnx
from onnx_light.onnx import helper, numpy_helper
from onnx_light.onnx.inliner import inline_local_functions
from onnx_light.onnx_core.expressions import parse_expression_tokens, rename_dynamic_expression
from onnx_light.onnx_core.graph_builder import ConstantFoldingOptions, GraphBuilder
from onnx_light.onnx_core.optimization import GraphGraph, standard_pattern_names
from onnx_light.onnx_core.shape_inference import ShapesContext, SymShape, SymTensor

from ...helpers.onnx_helper import compatible_ir_version, get_hidden_inputs
from ...typing import DefaultConvertOptions, ONNX_SHAPE

# Loading the native extension registers constant-folding kernels without an evaluator.
importlib.import_module("onnx_light.onnx_py._onnxpykernels")


@dataclass
class OnnxLightOptimizationOptions:
    """Configures native GraphGraph rewriting without Python optimizer semantics.

    ``patterns=None``, ``"default"``, or ``"default+onnxruntime"`` selects the
    wheel's standard patterns. An empty sequence disables pattern rewrites.
    Other strings must be exact native pattern names. ``constant_folding``
    controls native folding. GraphGraph owns cleanup and recursive rewriting,
    and unused-node removal can be controlled independently.
    """

    patterns: Optional[Union[str, Sequence[str]]] = None
    max_iter: int = -1
    verbose: int = 0
    remove_unused: bool = True
    constant_folding: bool = True
    processor: Optional[Any] = None

    def pattern_names(self):
        """Returns validated native pattern names."""
        available = set(standard_pattern_names())
        if self.patterns is None or self.patterns in ("default", "default+onnxruntime"):
            # Moving a floating-point operation out of a lower-precision cast changes
            # rounding semantics (for example FLOAT -> BFLOAT16 -> Add -> FLOAT).
            available.discard("CastOpCast")
            # 0.2.0 can merge reshapes whose expanded operands cannot broadcast.
            available.discard("Reshape2Of3")
            # 0.2.1 reads nonexistent Constant inputs while matching local-function Divs.
            available.discard("SoftmaxCrossEntropyLossCast")
            return sorted(available)
        names = [self.patterns] if isinstance(self.patterns, str) else list(self.patterns)
        if any(not isinstance(name, str) or name not in available for name in names):
            raise ValueError(
                f"Unsupported native patterns {names!r}; expected exact onnx-light "
                "standard pattern names, not Python pattern groups or instances."
            )
        return names

    def __post_init__(self):
        if not isinstance(self.max_iter, int) or self.max_iter < -1:
            raise ValueError("max_iter must be an integer greater than or equal to -1.")
        if not isinstance(self.remove_unused, bool):
            raise ValueError("OptimizationOptions.remove_unused must be a boolean.")
        if not isinstance(self.constant_folding, bool):
            raise ValueError("constant_folding must be a boolean for the native builder.")
        if self.verbose != 0:
            raise ValueError("OptimizationOptions.verbose is not supported by GraphGraph.")
        if self.processor is not None:
            raise ValueError("OptimizationOptions.processor is not supported by GraphGraph.")
        self.pattern_names()


def _native_proto(value, proto_type):
    """Copies a native protobuf without accepting foreign implementations."""
    if not isinstance(value, proto_type):
        raise TypeError(f"Expected native {proto_type.__name__}, not {type(value)!r}.")
    result = proto_type()
    result.ParseFromString(value.SerializeToString())
    return result


def _native_attribute_value(value):
    """Converts array attributes without copying native protobufs."""
    if isinstance(value, numpy.ndarray):
        return numpy_helper.from_array(value)
    if isinstance(value, tuple | list):
        return [_native_attribute_value(item) for item in value]
    return value


def _native_shape(shape):
    """Normalizes unknown dimensions for the wheel's SymTensor constructor."""
    return ["" if dimension is None else dimension for dimension in shape]


def _contains_custom_domain_node(graph):
    """Returns whether a graph contains a node outside native inference domains."""
    native_domains = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training", "ai.onnx.training"}
    for node in graph.node:
        if str(node.domain) not in native_domains:
            return True
        for attribute in node.attribute:
            if attribute.HasField("g") and _contains_custom_domain_node(attribute.g):
                return True
            if any(_contains_custom_domain_node(child) for child in attribute.graphs):
                return True
    return False


def _contains_registered_call(graph, shapes):
    """Returns whether a graph or a nested graph calls a registered operator."""
    for node in graph.node:
        if shapes.has_custom_shape_inference_function(str(node.domain), str(node.op_type)):
            return True
        for attribute in node.attribute:
            if attribute.HasField("g") and _contains_registered_call(attribute.g, shapes):
                return True
            if any(_contains_registered_call(child, shapes) for child in attribute.graphs):
                return True
    return False


_FunctionKey = tuple[str, str] | tuple[str, str, str]


def _function_key(domain, name, overload="") -> _FunctionKey:
    key = (str(domain), str(name))
    return (*key, str(overload)) if overload else key


def _function_identity(function) -> _FunctionKey:
    return _function_key(function.domain, function.name, function.overload)


class _LocalFunctionMapping(Mapping[_FunctionKey, onnx.FunctionProto]):
    def __init__(self, builders):
        self.builders = {_function_identity(builder): builder for builder in builders}

    def __getitem__(self, key):
        builder = self.builders[key]
        return builder.to_function(str(builder.domain))

    def __contains__(self, key):
        return key in self.builders

    def __iter__(self):
        return iter(self.builders)

    def __len__(self):
        return len(self.builders)


def _rename_function_calls(graph, renaming):
    """Renames local-function calls, including calls inside nested subgraphs."""
    for node in graph.node:
        key = _function_key(node.domain, node.op_type, node.overload)
        if key in renaming:
            node.op_type = renaming[key]
        for attribute in node.attribute:
            if attribute.HasField("g"):
                _rename_function_calls(attribute.g, renaming)
            for child in attribute.graphs:
                _rename_function_calls(child, renaming)


def _contains_untyped_tensor_annotation(graph, inputs_only=False):
    """Returns whether graph inputs lack types or tensor annotations lack dtypes."""
    if any(value.type.WhichOneof("value") is None for value in graph.input):
        return True
    annotations = graph.input if inputs_only else [*graph.input, *graph.output, *graph.value_info]
    if any(
        value.type.HasField("tensor_type") and not value.type.tensor_type.elem_type
        for value in annotations
    ):
        return True
    return any(
        (
            attribute.HasField("g")
            and _contains_untyped_tensor_annotation(attribute.g, inputs_only)
        )
        or any(
            _contains_untyped_tensor_annotation(child, inputs_only) for child in attribute.graphs
        )
        for node in graph.node
        for attribute in node.attribute
    )


def _remove_execution_metadata(graph):
    """Drops lifetime hints invalidated by rewrites, inlining and output renaming."""
    execution_keys = {
        "onnx_light.release_after",
        "onnx_light.release_after_shape_tag",
        "onnx_light.inplace_reuse",
    }
    for node in graph.node:
        metadata = [
            (str(prop.key), str(prop.value))
            for prop in node.metadata_props
            if str(prop.key) not in execution_keys
        ]
        if len(metadata) != len(node.metadata_props):
            node.ClearField("metadata_props")
            for key, value in metadata:
                node.metadata_props.add(key=key, value=value)
        for attribute in node.attribute:
            if attribute.HasField("g"):
                _remove_execution_metadata(attribute.g)
            for child in attribute.graphs:
                _remove_execution_metadata(child)


def _remove_float_bounds_metadata(graph):
    """Drops rounded native bounds that can contradict folded floating constants."""
    floating_types = {
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.DOUBLE,
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.BFLOAT16,
    }
    for value in [*graph.input, *graph.output, *graph.value_info]:
        if (
            value.type.HasField("tensor_type")
            and value.type.tensor_type.HasField("elem_type")
            and value.type.tensor_type.elem_type in floating_types
        ):
            metadata = [
                (str(prop.key), str(prop.value))
                for prop in value.metadata_props
                if str(prop.key) not in ("min", "max")
            ]
            if len(metadata) != len(value.metadata_props):
                value.ClearField("metadata_props")
                for key, entry in metadata:
                    value.metadata_props.add(key=key, value=entry)
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("g"):
                _remove_float_bounds_metadata(attribute.g)
            for child in attribute.graphs:
                _remove_float_bounds_metadata(child)


def _remove_output_identities(graph):
    """Removes terminal identities without changing exported output names."""
    output_names = {str(output.name) for output in graph.output}
    consumers = {}
    producers = {}
    for node in graph.node:
        for input_name in node.input:
            consumers[str(input_name)] = consumers.get(str(input_name), 0) + 1
        for output_name in node.output:
            producers[str(output_name)] = node
    removed_outputs = set()
    for node in graph.node:
        if (
            str(node.domain) in ("", "ai.onnx")
            and str(node.op_type) == "Identity"
            and len(node.input) == 1
            and len(node.output) == 1
            and str(node.output[0]) in output_names
            and str(node.input[0]) not in output_names
            and consumers.get(str(node.input[0]), 0) == 1
            and str(node.input[0]) in producers
            and str(producers[str(node.input[0])].op_type) != "Identity"
        ):
            producer = producers[str(node.input[0])]
            producer_outputs = [
                str(node.output[0]) if str(name) == str(node.input[0]) else str(name)
                for name in producer.output
            ]
            if producer_outputs != [str(name) for name in producer.output]:
                producer.ClearField("output")
                producer.output.extend(producer_outputs)
                removed_outputs.add(str(node.output[0]))
    if removed_outputs:
        nodes = [
            node
            for node in graph.node
            if not (
                str(node.op_type) == "Identity"
                and len(node.output) == 1
                and str(node.output[0]) in removed_outputs
            )
        ]
        graph.ClearField("node")
        graph.node.extend(nodes)


class OnnxLightGraphBuilderOpset:
    """Normalizes operator convenience calls and historical axes signatures."""

    _multiple_outputs = {"TopK": 2, "Dropout": 2, "MaxPool": 2, "Unique": 4}
    _axes_versions = {
        "Squeeze": 13,
        "Unsqueeze": 13,
        "ReduceSum": 13,
        "ReduceMax": 18,
        "ReduceMin": 18,
        "ReduceMean": 18,
        "ReduceProd": 18,
        "ReduceLogSum": 18,
        "ReduceLogSumExp": 18,
        "ReduceL1": 18,
        "ReduceL2": 18,
        "ReduceSumSquare": 18,
    }

    def __init__(self, builder):
        self.builder = builder

    def __getattr__(self, op_type):
        if op_type == "DFTAnyOpset":
            return self._dft_any_opset
        if op_type.endswith("AnyOpset"):
            base = op_type[:-8]
            if base not in self._axes_versions:
                raise NotImplementedError(f"Native opset adapter does not support {op_type}.")
            return partial(self._any_opset, base)
        return partial(self.make_node, op_type)

    def _dft_any_opset(self, data, dft_length="", axis=None, **kwargs):
        if self.builder.main_opset < 17:
            raise ValueError("DFT requires opset 17 or newer.")
        if self.builder.main_opset < 20:
            if axis is not None:
                if isinstance(axis, str):
                    axis = self.builder.get_constant(axis)
                kwargs["axis"] = int(numpy.asarray(axis).item())
            return self.make_node("DFT", data, dft_length, **kwargs)
        if axis is None:
            return self.make_node("DFT", data, dft_length, **kwargs)
        if not isinstance(axis, str):
            axis = numpy.asarray(axis, dtype=numpy.int64).reshape(())
        return self.make_node("DFT", data, dft_length, axis, **kwargs)

    def _any_opset(self, op_type, *inputs, **kwargs):
        if len(inputs) not in (1, 2):
            raise ValueError(f"{op_type} expects one tensor and optional axes.")
        if len(inputs) == 2 and self.builder.main_opset < self._axes_versions[op_type]:
            axes = inputs[1]
            if isinstance(axes, str):
                axes = self.builder.get_constant(axes)
            kwargs["axes"] = numpy.asarray(axes, dtype=numpy.int64).reshape(-1).tolist()
            inputs = inputs[:1]
        return self.make_node(op_type, *inputs, **kwargs)

    def make_node(self, op_type, *inputs, outputs=None, **kwargs):
        """Creates an operator with optional inputs and array initializers."""
        if op_type in self._axes_versions and "axes" in kwargs:
            axes = kwargs.pop("axes")
            if self.builder.main_opset >= self._axes_versions[op_type]:
                inputs = (*inputs, numpy.asarray(axes, dtype=numpy.int64))
            else:
                kwargs["axes"] = numpy.asarray(axes, dtype=numpy.int64).reshape(-1).tolist()
        is_split = op_type == "Split" and self.builder._domain(kwargs.get("domain", "")) == ""
        if outputs is None:
            if is_split:
                if "num_outputs" not in kwargs:
                    raise ValueError("Split requires outputs or a num_outputs attribute.")
                outputs = kwargs["num_outputs"]
            else:
                outputs = self._multiple_outputs.get(op_type, 1)
        if is_split and "num_outputs" in kwargs:
            count = (
                outputs
                if isinstance(outputs, int)
                else 1 if isinstance(outputs, str) else len(outputs)
            )
            if count != kwargs["num_outputs"]:
                raise ValueError("Split outputs count must match its num_outputs attribute.")
        normalized_inputs = []
        for value in inputs:
            name = getattr(value, "name", None)
            normalized_inputs.append(
                name if isinstance(name, str) and self.builder.has_name(name) else value
            )
        return self.builder.make_node(op_type, normalized_inputs, outputs=outputs, **kwargs)


class OnnxLightGraphBuilder:
    """Implements converter graph construction using native onnx-light engines.

    The C++ builder owns graph construction, symbolic inference and explicit
    annotations. :attr:`shapes_context` exposes its mutable native context;
    converter annotations update it directly. Graph input annotations must be
    changed before adding consumers.
    Python only adapts the converter protocol; it does not implement graph
    construction, optimization, shape inference or evaluation.

    Import, graph construction, optimization, inference and both export methods
    use only native protos. :meth:`to_onnx` wraps a native model in
    ``ExportArtifact`` and optionally stores large tensors in a native container.
    Sequence metadata, Torch exporter state and Python
    optimization/inference options are deliberately unsupported. Tensor ranks
    must be declared before inference because the wheel cannot distinguish an
    unknown rank from a scalar in ``SymTensor``.
    """

    supports_optimization_report = True

    def __init__(
        self,
        target_opset_or_existing_proto=18,
        ir_version=None,
        *,
        optimization_options=None,
        convert_options=None,
        verbose=0,
    ):
        if optimization_options is not None and not isinstance(
            optimization_options, OnnxLightOptimizationOptions
        ):
            raise TypeError(
                "The native backend requires OnnxLightOptimizationOptions, not "
                "Python OptimizationOptions."
            )
        self.optimization_options = optimization_options or OnnxLightOptimizationOptions()
        self.convert_options = convert_options or DefaultConvertOptions()
        self.verbose = verbose
        self._devices = {}
        self._shape_names = set()
        self._function_descriptors = {}
        self._retained_function_keys: set[_FunctionKey] = set()
        self.op = OnnxLightGraphBuilderOpset(self)
        self.anyop = self.op
        if isinstance(target_opset_or_existing_proto, int | dict):
            opsets = (
                {"": target_opset_or_existing_proto}
                if isinstance(target_opset_or_existing_proto, int)
                else dict(target_opset_or_existing_proto)
            )
            self._inner = GraphBuilder("graph")
            self.opsets = {}
            for domain, version in opsets.items():
                self.set_opset(domain, version)
            if "" not in self.opsets:
                raise ValueError("A standard ONNX opset must be specified.")
            self.ir_version = ir_version or 0
        elif isinstance(target_opset_or_existing_proto, onnx.ModelProto):
            model = _native_proto(target_opset_or_existing_proto, onnx.ModelProto)
            for value in [*model.graph.input, *model.graph.output, *model.graph.value_info]:
                if not value.type.HasField("tensor_type") or not value.type.tensor_type.HasField(
                    "shape"
                ):
                    continue
                for index, dim in enumerate(value.type.tensor_type.shape.dim):
                    if not dim.HasField("dim_value") and not dim.HasField("dim_param"):
                        dim.dim_param = f"{value.name}_dim_{index}"
            for value in model.graph.input:
                if value.type.HasField("tensor_type") and not value.type.tensor_type.HasField(
                    "shape"
                ):
                    raise NotImplementedError(
                        "Native inference requires a declared rank for input "
                        f"{str(value.name)!r}."
                    )
            self.ir_version = ir_version or model.ir_version
            self._inner = GraphBuilder(model)
            self.opsets = {}
            for opset in model.opset_import:
                self.set_opset(str(opset.domain), opset.version)
            self._shape_names.update(self.shapes_context.names())
        else:
            raise TypeError(
                "The native builder expects an opset integer, dictionary or ModelProto."
            )

    @staticmethod
    def _domain(domain):
        return "" if domain == "ai.onnx" else domain

    @property
    def inner_builder(self):
        """Returns the underlying native GraphBuilder."""
        return self._inner

    @property
    def shapes_context(self):
        """Returns the C++ builder's mutable shape context."""
        return self._inner.shapes

    @property
    def main_opset(self):
        """Returns the standard ONNX opset."""
        return self.opsets[""]

    @property
    def inputs(self):
        """Returns native input value infos, which callers must not modify."""
        return list(self._inner.inputs)

    @property
    def outputs(self):
        """Returns native output value infos, which callers must not modify."""
        return list(self._inner.outputs)

    @property
    def input_names(self):
        """Returns declared input names."""
        return [str(value.name) for value in self._inner.inputs]

    @property
    def output_names(self):
        """Returns declared output names."""
        return [str(value.name) for value in self._inner.outputs]

    @property
    def nodes(self):
        """Returns the read-only native node view; subgraphs may appear as references."""
        return self._inner.nodes

    @property
    def initializers(self):
        """Returns the read-only native initializer view."""
        return self._inner.initializers

    @property
    def initializers_dict(self):
        """Returns a read-only mapping of the current native initializers by name."""
        return MappingProxyType({str(tensor.name): tensor for tensor in self.initializers})

    @property
    def functions(self):
        """Returns native function snapshots, keyed by domain, name and optional overload."""
        return _LocalFunctionMapping(self._inner.local_functions)

    def empty_copy(self):
        """Creates an independent native builder with the same converter options."""
        return type(self)(
            self.opsets,
            ir_version=self.ir_version,
            optimization_options=self.optimization_options,
            convert_options=self.convert_options,
            verbose=self.verbose,
        )

    def make_subset_builder(self, input_names, name="", domain="", add_local_functions=False):
        """Creates an independent native function builder from selected input descriptors."""
        builder = self.empty_copy()
        self._populate_subset_builder(builder, input_names, add_local_functions)
        return builder

    def _populate_subset_builder(
        self,
        builder: "OnnxLightGraphBuilder",
        input_names: Iterable[str],
        add_local_functions: bool,
    ) -> None:
        for input_name in input_names:
            builder.make_tensor_input(
                input_name,
                self.get_type(input_name) if self.has_type(input_name) else None,
                self.get_shape(input_name) if self.has_shape(input_name) else None,
                device=self.get_device(input_name) if self.has_device(input_name) else None,
            )
        if add_local_functions:
            for key, function in self.functions.items():
                builder._import_local_function(
                    function, retain=key in self._retained_function_keys
                )

    def _import_local_function(self, function, *, retain=False):
        domain, name, overload = self._inner.make_local_function(function)
        key = _function_key(domain, name, overload)
        if retain:
            self._retained_function_keys.add(key)
        else:
            self._retained_function_keys.discard(key)
        if domain and not self.has_opset(domain):
            self.set_opset(domain, self._inner.opset_version(domain))

    def make_tensor_value_info_from_name(self, name):
        """Returns a native value-info using the context's explicit metadata."""
        if not self.has_type(name) and not self.has_rank(name):
            value = onnx.ValueInfoProto()
            value.name = name
            return value
        return helper.make_tensor_value_info(
            name,
            self.get_type(name) if self.has_type(name) else 0,
            self.get_shape(name) if self.has_shape(name) else None,
        )

    @property
    def last_added_node(self):
        """Returns the most recently added native node."""
        nodes = self.nodes
        return nodes[-1] if nodes else None

    def get_opset(self, domain, exc=True):
        """Returns the registered domain version."""
        domain = self._domain(domain)
        if exc and domain not in self.opsets:
            raise KeyError(f"Unknown domain {domain!r}.")
        return self.opsets.get(domain, 0)

    def has_opset(self, domain):
        """Returns the domain version or zero."""
        return self.get_opset(domain, exc=False)

    def set_opset(self, domain, version=1):
        """Registers an opset with both native engines."""
        domain = self._domain(domain)
        if domain in self.opsets and self.opsets[domain] != version:
            raise ValueError(f"Conflicting opset for {domain!r}: {version}.")
        self.opsets[domain] = version
        self._inner.set_opset_version(domain, version)

    add_domain = set_opset

    def unique_name(self, prefix="value"):
        """Returns a collision-free name in the current prefix scope."""
        name = self._inner.unique_name(prefix or "value", reserve_only=True)
        # Native value and node names use separate namespaces.
        while self._inner.has_node_name(name):
            name = self._inner.unique_name(prefix or "value", reserve_only=True)
        return name

    def unique_node_name(self, prefix: str = "node") -> str:
        """Returns a fresh native node name for explicit use."""
        return self._inner.unique_node_name(prefix or "node")

    def reserve_preferred_names(self, names: Sequence[str]) -> list[str]:
        """Reserves explicit names when available, replacing empty or conflicting names."""
        outputs = []
        seen = set()
        for name in names:
            if not name or name in seen or self.has_name(name) or self._inner.has_node_name(name):
                name = self.unique_name(name)
            else:
                self._inner.reserve_name(name)
            outputs.append(name)
            seen.add(name)
        return outputs

    def unique_dimension_name(self, prefix="dim"):
        """Returns a symbolic dimension name absent from native descriptors."""
        return self._inner.unique_dimension_name(prefix or "dim")

    @contextlib.contextmanager
    def prefix_name_context(self, prefix):
        """Scopes generated names to a nested converter prefix."""
        self._inner.push_name_prefix(prefix)
        try:
            yield
        finally:
            self._inner.pop_name_prefix()

    def has_name(self, name):
        """Returns whether the native builder knows a value."""
        return self._inner.has_name(name)

    def has_type(self, name):
        """Returns whether the native shape context knows a tensor dtype."""
        return bool(self._tensor_dtype(name))

    def get_type(self, name):
        """Returns a tensor dtype from the native context."""
        dtype = self._tensor_dtype(name)
        if not dtype:
            raise KeyError(f"No tensor type is known for {name!r}.")
        return dtype

    def _tensor_dtype(self, name):
        shapes = self.shapes_context
        if shapes.has(name):
            return shapes.get(name).dtype
        if shapes.has_type(name):
            value_type = shapes.get_type(name)
            if value_type.HasField("tensor_type"):
                return value_type.tensor_type.elem_type
        return 0

    def has_shape(self, name):
        """Returns whether the tensor shape, including its rank, is known."""
        return name in self._shape_names and self.shapes_context.has(name)

    def get_shape(self, name: str) -> "ONNX_SHAPE":
        """Returns native symbolic dimensions as a tuple."""
        if not self.has_shape(name):
            raise KeyError(f"No tensor shape is known for {name!r}.")
        return tuple(
            None if dimension == "" else dimension
            for dimension in self.shapes_context.get(name).shape.dims()
        )

    def _set_tensor(self, name, dtype, shape):
        if not self.has_name(name):
            raise KeyError(f"Unknown tensor {name!r}.")
        previous = self.shapes_context.get(name) if self.shapes_context.has(name) else None
        if any(str(value.name) == name for value in self._inner.inputs):
            if self.nodes and any(
                name in node.input
                or any(
                    (attribute.HasField("g") and name in get_hidden_inputs(attribute.g))
                    or any(name in get_hidden_inputs(graph) for graph in attribute.graphs)
                    for attribute in node.attribute
                )
                for node in self._inner.build_graph().node
            ):
                raise ValueError(
                    f"Cannot change the annotation of input {name!r} with consumers."
                )
            self._inner.update_input(helper.make_tensor_value_info(name, dtype, shape))
            if (
                previous is not None
                and previous.has_value_as_shape()
                and self.shapes_context.has(name)
            ):
                self.set_value_shape(name, previous.value_as_shape().dims())
            return
        tensor = SymTensor(dtype, _native_shape(shape if shape is not None else ()))
        if previous is not None and previous.has_value_as_shape():
            tensor.set_value_as_shape(previous.value_as_shape())
        self.shapes_context.set(name, tensor)

    def set_type(self, name, itype):
        """Sets an explicit dtype in the native context."""
        if self.has_type(name) and self.get_type(name) == itype:
            return
        shape = self.get_shape(name) if self.has_shape(name) else None
        self._set_tensor(name, int(itype), shape)

    def set_shape(self, name, shape, allow_zero=False, set_if_more_precise=False):
        """Sets an explicit shape in the native context."""
        if shape is None or (not allow_zero and 0 in shape):
            raise ValueError(f"Invalid shape for {name!r}: {shape!r}.")
        if set_if_more_precise and self.has_shape(name):
            current = self.get_shape(name)
            if len(current) == len(shape):
                shape = tuple(
                    old if new is None and old is not None else new
                    for old, new in zip(current, shape)
                )
        if self.has_shape(name) and self.get_shape(name) == tuple(shape):
            return
        self._set_tensor(name, self.get_type(name) if self.has_type(name) else 0, list(shape))
        self._shape_names.add(name)

    def has_rank(self, name):
        """Returns whether the tensor rank is known."""
        return self.has_shape(name)

    def get_rank(self, name):
        """Returns the tensor rank."""
        return len(self.get_shape(name))

    def set_rank(self, name, value):
        """Records a rank using unknown native symbolic dimensions."""
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"Invalid rank {value!r}.")
        if self.has_rank(name):
            if self.get_rank(name) != value:
                raise ValueError(f"Conflicting rank for {name!r}.")
            return
        self.set_shape(name, (None,) * value)

    def register_constraint_dimension(self, dimension, value):
        """Registers a symbolic dimension equality in the native context."""
        values = value if isinstance(value, set) else {value}
        for item in values:
            self.shapes_context.add_constraint(str(dimension), str(item))

    def set_type_shape_unary_op(self, name, input_name, itype=None):
        """Copies a tensor annotation entirely within the native context."""
        if itype is not None or self.has_type(input_name):
            self.set_type(name, itype if itype is not None else self.get_type(input_name))
        if self.has_shape(input_name):
            self.set_shape(name, self.get_shape(input_name), allow_zero=True)
            return True
        return False

    def set_type_shape_or_rank(self, name, like):
        """Copies native tensor descriptors and explicit device metadata."""
        self.set_type_shape_unary_op(name, like)
        if self.has_device(like):
            self.set_device(name, self.get_device(like))

    def make_tensor_input(self, name, elem_type=None, shape=None, device=None):
        """Declares a tensor input with a native value-info proto."""
        if device is not None and not isinstance(device, int):
            raise TypeError(f"Expected an integer device index, not {type(device)!r}.")
        if self.has_name(name):
            raise ValueError(f"Input name {name!r} already exists.")
        self._inner.make_input(helper.make_tensor_value_info(name, elem_type or 0, shape))
        if shape is not None:
            self._shape_names.add(name)
        if device is not None:
            self.set_device(name, device)
        return name

    def make_tensor_output(
        self,
        name: Union[str, list[str], tuple[str, ...]],
        elem_type=None,
        shape=None,
        indexed=False,
        allow_untyped_output=False,
    ) -> Union[str, list[str]]:
        """Declares one or more native tensor outputs."""
        if indexed:
            raise NotImplementedError("Indexed output renaming is not supported.")
        if isinstance(name, tuple | list):
            for output in name:
                self.make_tensor_output(output, elem_type, shape, False, allow_untyped_output)
            return list(name)
        if not self.has_name(name):
            raise KeyError(f"Unknown output {name!r}.")
        if elem_type is not None:
            self.set_type(name, elem_type)
        if shape is not None:
            self.set_shape(name, shape, allow_zero=True)
        if not allow_untyped_output and not self.has_type(name):
            raise ValueError(f"Output {name!r} has no tensor dtype.")
        value = helper.make_tensor_value_info(
            name,
            self.get_type(name) if self.has_type(name) else 0,
            self.get_shape(name) if self.has_shape(name) else None,
        )
        self._inner.make_output(value)
        return name

    def make_initializer(
        self,
        name,
        value,
        give_unique_name=True,
        source=None,
        *,
        allow_empty=False,
        msg=None,
        parameter_name=None,
    ):
        """Adds an initializer, borrowing supported NumPy and PyTorch storage."""
        if parameter_name:
            name = parameter_name
        if not name or (self.has_name(name) and give_unique_name):
            name = self.unique_name(name or "init")
        elif self.has_name(name):
            raise ValueError(f"Initializer name {name!r} already exists.")
        if type(value).__module__.startswith("torch") and hasattr(value, "detach"):
            fake_tensor_type = importlib.import_module("torch._subclasses.fake_tensor").FakeTensor
            if isinstance(value, fake_tensor_type) or value.is_meta:
                raise NotImplementedError("Native initializers require concrete tensor storage.")
            torch = importlib.import_module("torch")
            if (
                value.device.type != "cpu"
                or value.layout != torch.strided
                or not value.is_contiguous()
            ):
                raise ValueError(
                    "Native PyTorch initializers require a contiguous, strided CPU tensor."
                )
            tensor = onnx.TensorProto.from_dlpack(
                value.detach() if value.requires_grad else value, name=name
            )
            # Native inference and folding require owned raw_data for small shape constants.
            if (
                not tensor.dims or (len(tensor.dims) == 1 and tensor.dims[0] <= 64)
            ) and tensor.data_type in {
                onnx.TensorProto.INT8,
                onnx.TensorProto.INT16,
                onnx.TensorProto.INT32,
                onnx.TensorProto.INT64,
                onnx.TensorProto.UINT8,
                onnx.TensorProto.UINT16,
                onnx.TensorProto.UINT32,
                onnx.TensorProto.UINT64,
            }:
                tensor = numpy_helper.from_array(numpy.from_dlpack(tensor), name=name)
        elif isinstance(value, onnx.TensorProto):
            tensor = _native_proto(value, onnx.TensorProto)
            tensor.name = name
        else:
            if isinstance(value, numpy.generic):
                value = numpy.asarray(value)
            elif isinstance(value, int):
                value = numpy.array(value, dtype=numpy.int64)
            elif isinstance(value, float):
                value = numpy.array(value, dtype=numpy.float32)
            if not isinstance(value, numpy.ndarray):
                raise TypeError(f"Unsupported initializer value {type(value)!r}.")
            if not value.dtype.isnative:
                value = value.astype(value.dtype.newbyteorder("="))
            borrow = (
                value.flags.c_contiguous
                and value.flags.aligned
                and sys.byteorder == "little"
                and value.dtype.isnative
                and value.dtype.name
                in {
                    "bool",
                    "int8",
                    "int16",
                    "int32",
                    "int64",
                    "uint8",
                    "uint16",
                    "uint32",
                    "uint64",
                    "float16",
                    "float32",
                    "float64",
                    "complex64",
                    "complex128",
                }
                and not (value.ndim <= 1 and value.size <= 64 and value.dtype.kind in "iu")
            )
            if borrow:
                tensor = onnx.TensorProto(
                    name=name,
                    dims=value.shape,
                    data_type=helper.np_dtype_to_tensor_dtype(value.dtype),
                )
                tensor._set_raw_data_from_buffer(value)
            else:
                tensor = numpy_helper.from_array(value, name=name)
        name = self._inner.make_initializer_move(tensor)
        self._shape_names.add(name)
        return name

    def make_node(
        self,
        op_type,
        inputs,
        outputs=1,
        domain="",
        attributes=None,
        name=None,
        _infer_shapes=True,
        _check_output_names=True,
        *,
        overload="",
        **kwargs,
    ):
        """Adapts converter arguments and delegates node creation and inference to C++."""
        domain = self._domain(domain)
        if not self.has_opset(domain):
            raise ValueError(f"Register the opset for domain {domain!r} before creating nodes.")
        if isinstance(inputs, str):
            inputs = [inputs]
        normalized_inputs = [
            (
                value
                if isinstance(value, str)
                else "" if value is None else self.make_initializer("", value)
            )
            for value in inputs
        ]
        for value in normalized_inputs:
            if _infer_shapes and value and self.has_name(value) and not self.has_shape(value):
                raise NotImplementedError(
                    f"Native inference requires a declared rank for {value!r}; "
                    "use set_shape or set_rank before creating nodes."
                )
        if outputs is None:
            outputs = 1
        if isinstance(outputs, int):
            if outputs < 0:
                raise ValueError("The number of outputs cannot be negative.")
            outputs = [self.unique_name(op_type.lower()) for _ in range(outputs)]
        elif isinstance(outputs, str):
            outputs = [outputs]
        else:
            outputs = list(outputs)
        if _check_output_names:
            for output in outputs:
                if output and self.has_name(output):
                    raise ValueError(f"Output name {output!r} already exists.")
        native_attributes = []
        if isinstance(attributes, dict):
            kwargs = {**attributes, **kwargs}
        elif attributes:
            native_attributes.extend(attributes)
        native_attributes.extend(
            helper.make_attribute(key, _native_attribute_value(value))
            for key, value in kwargs.items()
            if value is not None
        )
        node_name = str(name) if name else self.unique_name(op_type)
        self._inner.make_node(
            op_type, normalized_inputs, outputs, domain, node_name, native_attributes, overload
        )
        if domain == "com.microsoft" and op_type == "CDist":
            output = outputs[0]
            if self.has_type(normalized_inputs[0]):
                self.set_type(output, self.get_type(normalized_inputs[0]))
            if all(self.has_shape(value) for value in normalized_inputs[:2]):
                left_shape = self.get_shape(normalized_inputs[0])
                right_shape = self.get_shape(normalized_inputs[1])
                self.set_shape(output, (left_shape[0], right_shape[0]))
            else:
                self.set_rank(output, 2)
        self._shape_names.update(output for output in outputs if self.shapes_context.has(output))
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def _native_model(self):
        model = self._inner.to_onnx(ir_version=self.ir_version)
        self._apply_node_metadata(model.graph)
        annotated = {
            str(value.name)
            for value in [*model.graph.input, *model.graph.output, *model.graph.value_info]
        }
        for name in self.shapes_context.names():
            if name not in annotated and self.shapes_context.has(name):
                tensor = self.shapes_context.get(name)
                model.graph.value_info.append(
                    helper.make_tensor_value_info(
                        name, tensor.dtype, self.get_shape(name) if self.has_shape(name) else None
                    )
                )
        self._replace_model_annotations(model)
        return model

    def _replace_model_annotations(self, model):
        """Restores explicit annotations on exported tensor values other than inputs."""
        for field in ("output", "value_info"):
            for value in getattr(model.graph, field):
                name = str(value.name)
                if self.shapes_context.has(name) and value.type.HasField("tensor_type"):
                    info = helper.make_tensor_value_info(
                        name,
                        self.shapes_context.get(name).dtype,
                        self.get_shape(name) if self.has_shape(name) else None,
                    )
                    value.type.CopyFrom(info.type)

    def _apply_node_metadata(self, graph):
        """Adds frontend metadata to an exported graph when the adapter tracks it."""

    def _function_artifact(self, options, optimize, inline):
        """Exports a native function with constants or explicit parameter inputs."""
        from ...container import ExportArtifact, FunctionPieces

        model, _, _ = self._export_native(optimize, inline)
        graph = model.graph
        graph.name = options.name
        promoted = {}
        constants = []
        for tensor in graph.initializer:
            value = numpy_helper.to_array(tensor)
            if options.return_initializer and (
                not options.move_initializer_to_constant
                or value.nbytes >= options.external_threshold
            ):
                promoted[str(tensor.name)] = value
                graph.input.append(
                    helper.make_tensor_value_info(
                        str(tensor.name), tensor.data_type, list(tensor.dims)
                    )
                )
            else:
                constants.append(tensor)
        if promoted:
            graph.ClearField("initializer")
            graph.initializer.extend(constants)
        if not any(str(opset.domain) == options.domain for opset in model.opset_import):
            model.opset_import.append(
                helper.make_opsetid(options.domain, self.opsets.get(options.domain, 1))
            )
        function = GraphBuilder(model).to_function(options.domain)
        # Promoted parameters may stand for shape constants. Keep the converter's
        # annotations and avoid specializing the formal inputs during native import.
        value_info = {str(value.name): value for value in [*graph.value_info, *graph.output]}
        function.ClearField("value_info")
        function.value_info.extend(value_info.values())
        _remove_execution_metadata(function)
        return ExportArtifact(
            proto=function,
            builder=self,
            function=FunctionPieces(
                initializers_name=list(promoted),
                initializers_dict=promoted,
                initializers_renaming={name: name for name in promoted},
                nested_functions=list(model.functions),
            ),
        )

    def make_local_function(
        self,
        builder,
        function_options,
        optimize=False,
        metadata_props=None,
        *,
        infer_shapes=True,
        prepare_function: Callable[[onnx.FunctionProto], None] | None = None,
    ):
        """Registers a converter function and its dependencies with the native builder.

        ``infer_shapes=False`` omits the local-function shape callback, leaving
        call output annotations to native inference and the caller. ``prepare_function``
        supplies attributes or annotations before registration.
        """
        options = function_options
        if not options.name or not options.domain:
            raise ValueError("A local function requires a name and a nonempty domain.")
        source_keys = set(builder.functions) - builder._retained_function_keys
        artifact = builder._function_artifact(options, optimize, options.inline)
        function = artifact.proto
        key = (str(function.domain), str(function.name))
        if prepare_function is not None:
            prepare_function(function)
            if _function_identity(function) != key:
                raise ValueError("Function preparation must preserve its identity.")
        if metadata_props:
            self._add_function_metadata(function, metadata_props)
        descriptor_signature = self._function_descriptor_signature(builder)
        functions = self.functions
        nested_functions = {
            _function_identity(nested): nested for nested in artifact.function.nested_functions
        }
        retained = set(nested_functions) - source_keys
        renaming: dict[_FunctionKey, str] = {}
        occupied = set(functions) | set(nested_functions) | {key}
        while True:
            added = False
            for nested_key, nested in nested_functions.items():
                if (
                    nested_key[0] != "onnx.light.rewriting"
                    or nested_key not in functions
                    or nested_key in renaming
                ):
                    continue
                if self._function_signature(functions[nested_key]) != self._function_signature(
                    nested, renaming
                ):
                    overload = nested_key[2] if len(nested_key) == 3 else ""
                    index = 2
                    while (
                        renamed_key := _function_key(
                            nested_key[0], f"{nested_key[1]}_{index}", overload
                        )
                    ) in occupied:
                        index += 1
                    renaming[nested_key] = renamed_key[1]
                    occupied.add(renamed_key)
                    added = True
            if not added:
                break
        if renaming:
            _rename_function_calls(function, renaming)
            for nested_key, nested in nested_functions.items():
                _rename_function_calls(nested, renaming)
                if nested_key in renaming:
                    nested.name = renaming[nested_key]
                    if nested_key in retained:
                        retained.remove(nested_key)
                        retained.add(_function_identity(nested))
            nested_functions = {
                _function_identity(nested): nested for nested in nested_functions.values()
            }
        for nested_key, nested in nested_functions.items():
            if nested_key in functions and self._function_signature(
                functions[nested_key]
            ) != self._function_signature(nested):
                raise ValueError(f"Conflicting nested local function {nested_key!r}.")
        if key in functions:
            existing = functions[key]
            if (
                options.merge_allowed
                and self._function_signature(existing) == self._function_signature(function)
                and self._function_descriptors.get(key) == descriptor_signature
                and {str(prop.key) for prop in function.metadata_props}.issubset(
                    str(prop.key) for prop in existing.metadata_props
                )
            ):
                if infer_shapes != self.shapes_context.has_custom_shape_inference_function(*key):
                    raise ValueError(
                        f"Local function {key!r} already has a different shape inference mode."
                    )
                return self._add_function_initializers(artifact), key
            if not options.rename_allowed:
                raise ValueError(f"Local function {key!r} already exists.")
            index = 2
            while (key[0], f"{key[1]}_{index}") in functions:
                index += 1
            key = (key[0], f"{key[1]}_{index}")
            function.name = key[1]
        occupied_names = {identity[1] for identity in functions} | {
            identity[1] for identity in nested_functions
        }
        if key[1] in occupied_names:
            if not options.rename_allowed:
                raise ValueError(f"Local function name {key[1]!r} already exists.")
            base_name = key[1]
            index = 2
            while f"{base_name}_{index}" in occupied_names:
                index += 1
            key = (key[0], f"{base_name}_{index}")
            function.name = key[1]
        for nested_key, nested in nested_functions.items():
            if nested_key not in functions:
                self._import_local_function(nested, retain=nested_key in retained)
        self._import_local_function(function)
        self._function_descriptors[key] = descriptor_signature
        if not infer_shapes:
            return self._add_function_initializers(artifact), key
        input_names = builder.input_names
        input_shapes = {
            name: builder.get_shape(name) for name in input_names if builder.has_shape(name)
        }
        output_descriptors: list[tuple[int, ONNX_SHAPE | None] | None] = []
        for name in builder.output_names:
            if not builder.has_type(name):
                output_descriptors.append(None)
                continue
            shape = builder.get_shape(name) if builder.has_shape(name) else None
            output_descriptors.append((builder.get_type(name), shape))

        def infer_local_function(context, node):
            replacements = {}
            for formal_name, actual_name in zip(input_names, node.input):
                if formal_name not in input_shapes or not actual_name:
                    continue
                actual = context.get(str(actual_name))
                for formal_dim, actual_dim in zip(input_shapes[formal_name], actual.shape.dims()):
                    if isinstance(formal_dim, str):
                        replacements[formal_dim] = actual_dim
            expression_replacements = {}
            for name, value in replacements.items():
                text = str(value)
                # The native renamer inserts replacements verbatim, so group compounds.
                expression_replacements[name] = (
                    text
                    if text.lstrip("-").isdigit() or parse_expression_tokens(text) == {text}
                    else f"({text})"
                )
            for output_name, descriptor in zip(node.output, output_descriptors):
                if descriptor is None:
                    continue
                dtype, shape = descriptor
                if shape is None:
                    continue
                resolved_shape = []
                for dimension in shape:
                    if dimension in replacements:
                        resolved_shape.append(replacements[dimension])
                    elif isinstance(dimension, str) and expression_replacements:
                        resolved_shape.append(
                            rename_dynamic_expression(dimension, expression_replacements)
                        )
                    else:
                        resolved_shape.append(dimension)
                context.set(
                    str(output_name), SymTensor(int(dtype), _native_shape(resolved_shape))
                )

        self.shapes_context.set_custom_shape_inference_function(*key, infer_local_function)
        return self._add_function_initializers(artifact), key

    @staticmethod
    def _add_function_metadata(function, metadata_props):
        keys = {str(prop.key) for prop in function.metadata_props}
        function.metadata_props.extend(
            onnx.StringStringEntryProto(key=str(key), value=str(value))
            for key, value in metadata_props.items()
            if str(key) not in keys
        )

    def _add_function_initializers(self, artifact):
        return [
            name if self.constant_is_equal_to(name, value) else self.make_initializer(name, value)
            for name, value in artifact.function.initializers_dict.items()
        ]

    @staticmethod
    def _function_signature(function, renaming=None):
        def clear_node_metadata(node):
            node.ClearField("metadata_props")
            for attr in node.attribute:
                if attr.HasField("g"):
                    for child in attr.g.node:
                        clear_node_metadata(child)
                for graph in attr.graphs:
                    for child in graph.node:
                        clear_node_metadata(child)

        normalized = _native_proto(function, onnx.FunctionProto)
        if renaming:
            _rename_function_calls(normalized, renaming)
        normalized.name = ""
        normalized.doc_string = ""
        normalized.ClearField("metadata_props")
        normalized.ClearField("value_info")
        value_names = {str(name): f"input_{index}" for index, name in enumerate(normalized.input)}
        inputs = [value_names[str(name)] for name in normalized.input]
        normalized.ClearField("input")
        normalized.input.extend(inputs)
        next_value = 0
        for node in normalized.node:
            node.name = ""
            node.doc_string = ""
            clear_node_metadata(node)
            node_inputs = []
            for name in node.input:
                if name and str(name) not in value_names:
                    value_names[str(name)] = f"value_{next_value}"
                    next_value += 1
                node_inputs.append(value_names[str(name)] if name else "")
            node_outputs = []
            for name in node.output:
                if name and str(name) not in value_names:
                    value_names[str(name)] = f"value_{next_value}"
                    next_value += 1
                node_outputs.append(value_names[str(name)] if name else "")
            node.ClearField("input")
            node.input.extend(node_inputs)
            node.ClearField("output")
            node.output.extend(node_outputs)
        outputs = [value_names[str(name)] for name in normalized.output]
        normalized.ClearField("output")
        normalized.output.extend(outputs)
        opsets = sorted((str(opset.domain), opset.version) for opset in normalized.opset_import)
        normalized.ClearField("opset_import")
        normalized.opset_import.extend(
            helper.make_opsetid(domain, version) for domain, version in opsets
        )
        return normalized.SerializeToString()

    @staticmethod
    def _function_descriptor_signature(builder):
        """Returns the positional input and output type/shape contract."""

        def descriptor(name):
            dtype = int(builder.get_type(name)) if builder.has_type(name) else None
            shape = tuple(builder.get_shape(name)) if builder.has_shape(name) else None
            return dtype, shape

        return (
            tuple(descriptor(name) for name in builder.input_names),
            tuple(descriptor(name) for name in builder.output_names),
        )

    def inline_functions(self, verbose=0):
        """Inlines local functions using the native graph operation."""
        count = self._inner.inline_local_functions()
        remaining = set(self.functions)
        self._retained_function_keys.intersection_update(remaining)
        for key in self._function_descriptors.keys() - remaining:
            del self._function_descriptors[key]
            if self.shapes_context.has_custom_shape_inference_function(*key):
                self.shapes_context.remove_custom_shape_inference_function(*key)
        return count

    def remove_unused(self):
        """Removes unused nodes with the native cleanup pass."""
        return self.inner_builder.remove_unused_nodes()

    def remove_identity_nodes(self):
        """Removes internal identities while preserving native graph output names."""
        return self.inner_builder.remove_identity_nodes()

    def is_constant(self, name):
        """Queries constant ownership through native GraphGraph."""
        return GraphGraph(self.inner_builder, False).is_constant(name)

    def get_constant(
        self, name, exc=True, computed_value=False, as_shape=False, multiple_outputs=False
    ):
        """Returns a constant using only the native constant runtime."""
        if multiple_outputs:
            raise NotImplementedError("Multiple-output constant evaluation is not supported.")
        graph = GraphGraph(self.inner_builder, False)
        if not graph.is_constant(name):
            if exc:
                raise ValueError(f"{name!r} is not a native constant.")
            return None
        tensor = graph.get_computed_constant(name)
        if tensor is None:
            producer = graph.node_before(name)
            if (
                producer is not None
                and str(producer.domain) in ("", "ai.onnx")
                and str(producer.op_type) == "Identity"
            ):
                return self.get_constant(
                    str(producer.input[0]),
                    exc=exc,
                    computed_value=computed_value,
                    as_shape=as_shape,
                )
            if exc:
                raise ValueError(f"No native runtime value is available for {name!r}.")
            return None
        value = numpy_helper.to_array(tensor)
        return tuple(value.reshape(-1).tolist()) if as_shape else value

    def constant_is_equal_to(self, name, value):
        """Compares a native computed constant without size-dependent shortcuts."""
        actual = self.get_constant(name, exc=False)
        if actual is None:
            return False
        assert isinstance(actual, numpy.ndarray), "Native tensor constants must be ndarrays."
        if isinstance(value, onnx.TensorProto):
            value = numpy_helper.to_array(value)
        value = numpy.asarray(value)
        return (
            actual.dtype == value.dtype
            and actual.shape == value.shape
            and numpy.array_equal(actual, value)
        )

    def get_dynamic_dimension(self, dimension, keep_const=False):
        """Builds a rank-one dimension tensor with native ONNX operators."""
        if isinstance(dimension, int):
            value = numpy.array([dimension], dtype=numpy.int64)
            return value if keep_const else self.make_initializer("", value)
        name = self.get_dimension_as_result(dimension)
        return (
            self.op.UnsqueezeAnyOpset(name, numpy.array([0], dtype=numpy.int64))
            if self.get_rank(name) == 0
            else name
        )

    def get_dimension_as_result(self, dimension):
        """Materializes a named dimension from native input shape descriptors."""
        if self.has_name(dimension):
            return dimension
        for name in self.input_names:
            if self.has_shape(name) and dimension in self.get_shape(name):
                return self.op.Gather(
                    self.op.Shape(name),
                    numpy.array(self.get_shape(name).index(dimension), dtype=numpy.int64),
                    outputs=[dimension],
                )
        raise ValueError(f"No input shape defines dimension {dimension!r}.")

    def value_as_shape(self, name):
        """Returns a shape value recorded by the native inference engine."""
        if not self.shapes_context.has(name):
            return None
        tensor = self.shapes_context.get(name)
        return tuple(tensor.value_as_shape().dims()) if tensor.has_value_as_shape() else None

    def set_value_shape(self, name, value):
        """Records a symbolic shape value in the native inference engine."""
        if not self.shapes_context.has(name):
            raise KeyError(f"No tensor descriptor is known for {name!r}.")
        tensor = self.shapes_context.get(name)
        tensor.set_value_as_shape(SymShape(value))
        self.shapes_context.set(name, tensor)

    def is_sequence(self, name):
        """Returns whether the native context identifies a sequence."""
        return self.shapes_context.has_sequence(name)

    def get_sequence(self, name):
        """Rejects unsupported sequence metadata conversion."""
        raise NotImplementedError(
            "The native converter bridge does not expose sequence metadata."
        )

    def set_sequence(self, name, dtype, shapes=None, ranks=None, unknown=False):
        """Rejects unsupported sequence metadata conversion."""
        raise NotImplementedError(
            "The native converter bridge does not expose sequence metadata."
        )

    def has_device(self, name):
        """Returns whether explicit converter device metadata is available."""
        return name in self._devices

    def get_device(self, name):
        """Returns explicit converter device metadata."""
        return self._devices[name]

    def set_device(self, name, device):
        """Records device metadata without changing native inference or execution."""
        if not isinstance(device, int):
            raise TypeError(f"Expected an integer device index, not {type(device)!r}.")
        self._devices[name] = device

    def onnx_dtype_to_np_dtype(self, itype):
        """Returns the NumPy dtype through the native ONNX helper."""
        return helper.tensor_dtype_to_np_dtype(itype)

    def get_debug_msg(self):
        """Returns native builder diagnostics."""
        return f"\nOnnxLightGraphBuilder(opsets={self.opsets}, inputs={self.input_names})"

    def pretty_text(self):
        """Returns the native builder's graph diagnostics."""
        return self._inner.to_string()

    def _export_native(self, optimize, inline):
        """Exports a native model and optional native rewrite statistics."""
        model = self._native_model()
        shapes = self.shapes_context
        inline_with_callbacks = (
            inline
            and bool(shapes.custom_shape_inference_keys())
            and _contains_registered_call(model.graph, shapes)
        )
        function_keys = {_function_identity(function) for function in model.functions}
        # A temporary native builder keeps ordinary export non-destructive, but it
        # cannot inherit registered callbacks from the live shape context.
        builder = (
            self._inner
            if inline_with_callbacks or not (optimize or inline)
            else GraphBuilder(model)
        )
        if inline and not inline_with_callbacks:
            builder.inline_local_functions(
                exclude=sorted({key[:2] for key in self._retained_function_keys})
            )
        rewrites = onnx.RewritingProto()
        native_report = None
        if optimize:
            optimizer = GraphGraph(builder, self.optimization_options.pattern_names())
            folding_options = ConstantFoldingOptions()
            folding_options.enabled = self.optimization_options.constant_folding
            if folding_options.enabled and any(
                builder.shapes.get(name).dtype == onnx.TensorProto.BFLOAT16
                for name in builder.shapes.names()
            ):
                # onnx-light 0.2.0's Where kernel cannot evaluate BFLOAT16.
                folding_options.excluded_ops = {("", "Where")}
            if folding_options.enabled and any(
                node.op_type == "ReduceProd"
                and node.domain in ("", "ai.onnx")
                and builder.shapes.has(str(node.input[0]))
                and builder.shapes.get(str(node.input[0])).dtype != onnx.TensorProto.FLOAT
                for node in builder.to_graph().node
            ):
                # onnx-light 0.2.0's ReduceProd kernel only accepts FLOAT.
                folding_options.excluded_ops |= {("", "ReduceProd")}
            rewrites, native_report = optimizer.optimize(
                self.optimization_options.max_iter,
                report=True,
                folding_options=folding_options,
                remove_unused=self.optimization_options.remove_unused,
            )
            if self.optimization_options.constant_folding:
                builder.constant_fold(folding_options)
            builder.remove_identity_nodes()
            if self.optimization_options.remove_unused:
                builder.remove_unused_nodes()
        if builder is not self._inner:
            model = builder.to_onnx(ir_version=self.ir_version)
        elif optimize:
            model = self._inner.to_onnx(ir_version=self.ir_version)
            self._apply_node_metadata(model.graph)
            self._retained_function_keys.update(
                _function_identity(function)
                for function in model.functions
                if _function_identity(function) not in function_keys
            )
        _remove_float_bounds_metadata(model.graph)
        if inline_with_callbacks:
            # Run on the exported copy so callbacks stay on the live builder.
            retained, source = [], []
            for function in model.functions:
                if _function_identity(function) in self._retained_function_keys:
                    retained.append(function)
                else:
                    source.append(function)
            model.ClearField("functions")
            model.functions.extend(source)
            model = inline_local_functions(model)
            model.functions.extend(retained)
        # Expanding a copy infers local-function outputs without undoing native fusions.
        expand_for_inference = bool(model.functions) or inline_with_callbacks
        inference_model = inline_local_functions(model) if optimize and model.functions else model
        if (
            optimize
            and not _contains_custom_domain_node(inference_model.graph)
            and not _contains_untyped_tensor_annotation(
                inference_model.graph, inputs_only=expand_for_inference
            )
        ):
            inferred_shapes = ShapesContext()
            inferred_shapes.compute_shape_model(inference_model, not expand_for_inference)
            inferred_shapes.apply_inferred_shapes_to_model(model)
        self._replace_model_annotations(model)
        _remove_float_bounds_metadata(model.graph)
        _remove_output_identities(model.graph)
        _remove_execution_metadata(model.graph)
        for function in model.functions:
            _remove_execution_metadata(function)
        self._canonical_domains(model)
        # Native rewrites may reuse a source name for several inserted nodes.
        self._normalize_node_names(model)
        return model, rewrites, native_report

    def to_native(self, optimize=True, inline=True):
        """Returns a native model without importing reference ONNX or its runtime.

        Construction, shape inference, optional optimization and serialization
        remain in onnx-light. The exported model preserves imported metadata
        and the explicitly requested or imported IR version. Otherwise it uses
        the native wheel's default IR version, unlike :meth:`to_onnx`, which
        selects a compatible IR version for the declared opsets.

        Inlining expands converter functions but preserves functions introduced
        by native optimization.

        Returns:
            An ``onnx_light.onnx.ModelProto``.
        """
        return self._export_native(optimize, inline)[0]

    def to_onnx(
        self,
        optimize=True,
        large_model=False,
        external_threshold=1024,
        return_optimize_report=False,
        inline=True,
        function_options=None,
        mask_outputs=None,
        as_graph_proto=False,
    ):
        """Exports an artifact after optional native GraphGraph optimization."""
        if large_model and as_graph_proto:
            raise NotImplementedError("Large-model containers require a ModelProto export.")
        if function_options is not None and function_options.export_as_function:
            if (
                large_model
                or as_graph_proto
                or return_optimize_report
                or mask_outputs is not None
            ):
                raise ValueError("Function export cannot be combined with model export options.")
            return self._function_artifact(function_options, optimize, inline)
        from ...container import ExportArtifact, ExportReport, ExtendedModelContainer

        native_model, rewrites, native_report = self._export_native(optimize, inline)
        if mask_outputs is not None:
            outputs = list(native_model.graph.output)
            if len(mask_outputs) != len(outputs):
                raise ValueError(
                    f"Output mask has length {len(mask_outputs)}, expected {len(outputs)}."
                )
            native_model.graph.ClearField("output")
            native_model.graph.output.extend(
                output for output, keep in zip(outputs, mask_outputs) if keep
            )
        report = None
        if native_report is not None:
            if return_optimize_report:
                stats: dict[str, dict[str, int | float]] = {}
                for rewrite in rewrites.rewrites:
                    name = str(rewrite.pattern_name)
                    row = stats.setdefault(name, {"added": 0, "removed": 0, "time_in": 0.0})
                    row["added"] += len(rewrite.added_nodes)
                    row["removed"] += len(rewrite.matched_nodes)
                for pattern in native_report.patterns:
                    if pattern.pattern_name in stats:
                        stats[pattern.pattern_name]["time_in"] += (
                            pattern.match_time_ns + pattern.apply_time_ns
                        ) / 1e9
                report = ExportReport(
                    stats=[{"pattern": name, **row} for name, row in stats.items()],
                    extra={
                        "backend": "onnx-light",
                        **{
                            key: getattr(native_report, key)
                            for key in (
                                "iterations",
                                "rewrites",
                                "total_time_ns",
                                "matching_time_ns",
                                "rewriting_time_ns",
                                "cleanup_time_ns",
                                "constant_folding_time_ns",
                                "subgraph_optimization_time_ns",
                            )
                        },
                    },
                )
        elif return_optimize_report:
            report = ExportReport(extra={"backend": "onnx-light", "rewrites": 0})
        model = native_model
        if not self.ir_version:
            model.ir_version = compatible_ir_version(model.opset_import)
        container = None
        if large_model:
            container = ExtendedModelContainer(model)
            container.externalize_initializers(external_threshold)
        return ExportArtifact(
            proto=model.graph if as_graph_proto else model,
            report=report,
            builder=self,
            container=container,
        )

    @classmethod
    def _canonical_domains(cls, model):
        """Normalizes the standard ONNX domain in native protobufs."""

        def graph_domains(graph):
            for node in graph.node:
                node.domain = cls._domain(node.domain)
                for attribute in node.attribute:
                    if attribute.HasField("g"):
                        graph_domains(attribute.g)
                    for subgraph in attribute.graphs:
                        graph_domains(subgraph)

        for opset in model.opset_import:
            opset.domain = cls._domain(opset.domain)
        graph_domains(model.graph)
        for function in model.functions:
            for opset in function.opset_import:
                opset.domain = cls._domain(opset.domain)
            graph_domains(function)

    @staticmethod
    def _normalize_node_names(model):
        """Deduplicates node names per scope without changing existing unique names."""

        def normalize(nodes):
            occupied = {str(node.name) for node in nodes if node.name}
            seen = set()
            for node in nodes:
                if node.name:
                    base = str(node.name)
                    name = base
                    if name in seen:
                        index = 2
                        name = f"{base}_{index}"
                        while name in occupied:
                            index += 1
                            name = f"{base}_{index}"
                        node.name = name
                        occupied.add(name)
                    seen.add(name)
                for attribute in node.attribute:
                    if attribute.HasField("g"):
                        normalize(attribute.g.node)
                    for graph in attribute.graphs:
                        normalize(graph.node)

        normalize(model.graph.node)
        for function in model.functions:
            normalize(function.node)
