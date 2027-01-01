import inspect
import operator
import os
import pprint
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
from onnx_light.onnx import ModelProto, ValueInfoProto
from yobx.container.model_container import ModelContainer
from ...container import ExportArtifact, ExportReport
from ...helpers import string_type
from ...builder.onnxlight import (
    OnnxLightOptimizationOptions as OptimizationOptions,
    OnnxLightGraphBuilder,
    FunctionOptions,
)
from ..compile import CompiledOnnxModule, compile_for_onnx
from ..export_options import ConvertingLibrary, ExportOptions, TracingMode
from .graph_builder import TorchOnnxLightGraphBuilder
from ...helpers.to_onnx_helper import record_conversion


def match_input_parameters(
    model: Any, names: List[str], args: Optional[Tuple[Any, ...]] = None
) -> Dict[str, Any]:
    """
    Maps the given names with the parameter names in the model.

    :param model: model
    :param names: names to retrieve
    :param args: available inputs
    :return: dictionary with values

    Example:

    .. runpython::
        :showcode:
        :process:

        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        from yobx.reference import ExtendedReferenceEvaluator
        from yobx.torch.interpreter import to_onnx, match_input_parameters

        class Neuron(torch.nn.Module):
            def __init__(self, n_dims: int, n_targets: int):
                super(Neuron, self).__init__()
                self.linear = torch.nn.Linear(n_dims, n_targets)

            def forward(self, x):
                return torch.relu(self.linear(x))

        fake_mode = FakeTensorMode()
        converter = fake_mode.fake_tensor_converter

        fake_x = converter.from_real_tensor(fake_mode, torch.rand(2, 5))
        with fake_mode:
            model = Neuron(5, 3)
            onx = to_onnx(model, (fake_x,))

        # expected values with a different model
        not_fake_model = Neuron(5, 3)
        x = torch.rand(2, 5)
        expected = not_fake_model(x)
        print(expected)

        # converts the model, fill inputs with the weights
        names = [i.name for i in onx.proto.graph.input]
        pfeeds = match_input_parameters(not_fake_model, names, (x,))
        nfeeds = {k:v.detach().numpy() for k,v in pfeeds.items()}
        ref = ExtendedReferenceEvaluator(onx)
        got = ref.run(None, nfeeds)
        print(got)
    """

    def cl(s):
        s = s.replace(".", "_")
        return s

    weights = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    constants = model.state_dict(keep_vars=True)
    mapping = {}
    for k in weights:
        mapping[f"p_{cl(k)}"] = (k, weights[k], 0)
    for k in buffers:
        mapping[f"L__self__{cl(k)}"] = (k, buffers[k], 1)
    for k in constants:
        mapping[k] = (k, constants[k], 2)
    feeds = {}
    pos = 0
    for name in names:
        if name in mapping:
            t = mapping[name]
            feeds[name] = t[1]
        elif args is not None:
            # We assume it is an input.
            assert pos < len(
                args
            ), f"Unable to find argument at position {pos} in args (len(args)={len(args)}"
            feeds[name] = args[pos]
            pos += 1
    assert len(names) == 0 or len(feeds) > 0, (
        f"Unable to retrieve any name from {names!r}, "
        f"len(args)={len(args) if args else 0}, "
        f"mapping={sorted(mapping)}"
    )
    return feeds


def _retrieve(
    name: str,
    value: Any,
    weights: Dict[str, "torch.Tensor"],  # noqa: F821
    buffers: Dict[str, "torch.Tensor"],  # noqa: F821
    constants: Dict[str, "torch.Tensor"],  # noqa: F821
    mapping: Dict[str, Tuple[str, bool]],
    graph_builder: TorchOnnxLightGraphBuilder,
    debug: Optional[Any] = None,
    exc: bool = True,
) -> "torch.Tensor":  # noqa: F821
    """
    Sent to the :class:`FxGraphInterpreter
    <yobx.torch.interpreter.interpreter.FxGraphInterpreter>`.
    It retrieves the weights.

    :param name: name to retrieve
    :param value: value
    :param weights: mapping name, weights
    :param buffers: mapping name, buffer
    :param constants: mapping name, constants
    :param mapping: mapping name, (new_name, is_weight)
    :param graph_builder: graph builder
    :param debug: any debug information when an issue is raised
    :param exc: raises an exception if not found
    """
    if name not in mapping:
        import torch

        from ..new_tracing.tensor import TracingTensor

        # For any placeholder node produced by GraphTracer (both pre-registered
        # parameters and auto-named param_N nodes), the actual weight tensor is
        # stored in node.meta["torch_value"].  The debug dict carries the FX node
        # so we can retrieve it without mutating node.meta["val"].
        # Input placeholders have no "torch_value" entry → return None so the
        # caller creates a proper ONNX graph input.
        if isinstance(value, TracingTensor):
            if isinstance(debug, dict) and "node" in debug:
                torch_value = debug["node"].meta.get("torch_value")
                if torch_value is not None:
                    return torch_value
            return None

        # This is not a weight but a constant.
        # FakeTensor is excluded: it represents a symbolic tensor and _retrieve
        # should return None so the caller creates a proper graph input.
        if isinstance(value, torch.Tensor) and not isinstance(
            value, torch._subclasses.fake_tensor.FakeTensor
        ):
            return value
        if len(weights) == 0 and len(buffers) == 0 and len(constants) == 0:
            # It has to be an input.
            return None
        if exc:
            raise RuntimeError(
                f"Unable to find {name!r}."
                f"\nAvailable weights: {list(sorted(weights))}. "
                f"\nAvailable buffers: {list(sorted(buffers))}. "
                f"\nAvailable constants: {list(sorted(constants))}. "
                f"\nmapping={mapping}"
                f"{graph_builder.get_debug_msg() if graph_builder else ''}"
                f"\nvalue={value.dtype}:{value.shape}\n{value}"
            )
        return None

    new_name, is_weight = mapping[name]
    if is_weight:
        # weights
        if new_name not in weights:
            if new_name.startswith("L__self___") and new_name[len("L__self___") :] in weights:
                new_name = new_name[len("L__self___") :]
        assert new_name in weights, (
            f"Unexpected name {name!r} for input "
            f"{name!r} mapped to weight {new_name!r}, "
            f"cannot be found in {', '.join(sorted(weights))}."
        )
        import torch

        value = weights[new_name]
        assert isinstance(
            value, torch.Tensor
        ), f"Unexpected type {type(value)} for input {name!r} mapped to weight {new_name!r}."
        return value

    # buffers and constants or lieft tensors
    if new_name in buffers:
        value = buffers[new_name]
        import torch

        assert isinstance(value, torch.Tensor), (
            f"Unexpected type {type(value)} for buffer "
            f"{name!r} mapped to buffer {new_name!r}."
        )
        return value

    if new_name in constants:
        value = constants[new_name]
        import torch

        assert isinstance(value, torch.Tensor), (
            f"Unexpected type {type(value)} for constant "
            f"{name!r} mapped to constant {new_name!r}."
        )
        return value

    if new_name.startswith("L__self___") and new_name[len("L__self___") :] in buffers:
        new_name = new_name[len("L__self___") :]
        value = buffers[new_name]
        import torch

        assert isinstance(value, torch.Tensor), (
            f"Unexpected type {type(value)} for buffer "
            f"{name!r} mapped to buffer {new_name!r}."
        )
        return value

    if new_name.startswith("c_") and new_name[len("c_") :] in constants:
        new_name = new_name[len("c_") :]
        value = constants[new_name]
        import torch

        assert isinstance(value, torch.Tensor), (
            f"Unexpected type {type(value)} for constant "
            f"{name!r} mapped to constant {new_name!r}."
        )
        return value

    if exc:
        raise ValueError(
            f"Unexpected name {name!r} for input "
            f"{name!r} mapped to buffer or constant {new_name!r}, "
            f"cannot be found in {', '.join(sorted(buffers))} or "
            f"{', '.join(sorted(constants))}"
        )
    return None


class SubModuleNaming:
    """
    A class which maps class submodule name and local functions in order to give
    short but unique names.
    """

    def __init__(self, mod: "torch.nn.Module"):  # noqa: F821
        self.mod = mod
        self._memo = {}
        self._names = {}

    def __call__(self, name: str, submod: "torch.nn.Module") -> str:  # noqa: F821
        if type(submod) in self._memo:
            self._names[type(submod)].append(name)
            return self._memo[type(submod)]
        type_name = submod.__class__.__name__
        ends = f"<locals>.{type_name}'>"
        if str(type(submod)).endswith(ends):
            type_name = ends[:-2]
        ends = f"__main__.{type_name}'>"
        if str(type(submod)).endswith(ends):
            type_name = ends[:-2]
        if type_name not in self._memo:
            self._memo[type(submod)] = type_name
            self._memo[type_name] = type(submod)
            self._names[type(submod)] = [name]
            return type_name

        raise NotImplementedError(
            f"Unable to give a unique name to submodule {name!r}, "
            f"module={submod.__module__!r}, "
            f"type_name={type_name!r}, type(submod)={type(submod)}, "
            f"already given:\n{pprint.pformat(self._memo)}"
            f"\nnames:\n{pprint.pformat(self._names)}"
        )


class ParameterNaming:
    """
    A class which maps parameters name in the original module and the different
    they have in the fx.graph.

    The exported program and the original model may have different parameter names.
    """

    @classmethod
    def _local_rendering(cls, diff):
        return "\n".join([", ".join(map(str, _)) for _ in diff])

    def __init__(
        self,
        mod: "torch.nn.Module",  # noqa: F821
        exported_program: Optional["torch.export.ExportedProgram"] = None,  # noqa: F821
    ):
        self.mod = mod
        self._idmap = {}
        self._id_modules = {}
        self.display = {}
        self._unable_to_map = set()

        use_mod = mod
        add_names = {}
        if exported_program is not None:
            mod_names = dict(mod.named_parameters())
            exp_names = dict(exported_program.named_parameters())
            if mod_names != exp_names:
                mod_ptr = set(m.data_ptr() for m in mod_names.values())
                exp_ptr = set(m.data_ptr() for m in exp_names.values())
                if mod_ptr != exp_ptr and None in exp_ptr:
                    # If names and pointers are different, it is more difficult
                    # to map parameters after exporting the model.
                    union = mod_names | exp_names
                    diff = []
                    for k in sorted(union):
                        if k in mod_names and k in exp_names:
                            continue
                        diff.append(
                            (
                                1 if k in mod_names else 0,
                                1 if k in exp_names else 0,
                                k,
                                string_type(mod_names.get(k, None), with_shape=True),
                                mod_names[k].data_ptr() if k in mod_names else None,
                                string_type(exp_names.get(k, None), with_shape=True),
                                exp_names[k].data_ptr() if k in exp_names else None,
                            )
                        )
                    assert all(_[1] == 1 for _ in diff), (
                        f"ExportedProgram and module do not have the same parameters\n"
                        f"{self._local_rendering(diff)}\n----\n{exported_program.graph}"
                    )
                    use_mod = exported_program
                else:
                    # It means we probably needs to add an alias.
                    # We assume all used parameters in the exported program
                    # are part of the exported program.
                    # Maybe the conversion had to add a name.
                    for m in exp_names:
                        if m not in mod_names:
                            add_names[m] = exp_names[m]

        # parameter names
        def _chain(use_mod, add_names):
            yield from use_mod.named_parameters()
            yield from add_names.items()

        for name, p in _chain(use_mod, add_names):
            self._idmap[name] = p
            self.display[name] = name
            new_key = name.replace(".", "_")
            if new_key != name:
                assert (
                    new_key not in self._id_modules
                ), f"Two parameters have similar names {name!r} mapped into {new_key!r}"
                self._idmap[new_key] = name
                self.display[new_key] = name
            else:
                self._idmap[new_key] = name

        # modules names
        if hasattr(mod, "named_modules"):
            for name, submod in mod.named_modules():
                if not name:
                    continue
                self._id_modules[name] = submod
                new_key = name.replace(".", "_")
                if new_key != name:
                    assert (
                        new_key not in self._id_modules
                    ), f"Two modules have similar names {name!r} mapped into {new_key!r}"
                    self._id_modules[new_key] = name
                else:
                    self._id_modules[new_key] = name
        updates = {}

        # final step
        for k in self._idmap:
            kl = k.lower()
            if kl == k:
                continue
            assert (
                kl not in self._idmap
            ), f"Ambiguities for weights {kl!r} and {k!r} in {pprint.pformat(self._idmap)}"
            updates[kl] = self._idmap[k]
        self._idmap.update(updates)

    def __call__(
        self,
        name: str,
        value: "torch.nn.Parameter",  # noqa: F821
        node: "torch.fx.Node",  # noqa: F821
        prefix: Optional[str] = None,
        msg: Optional[Callable] = None,
    ) -> str:
        assert isinstance(
            name, str
        ), f"Unexpected type {type(name)} for name{self.get_debug_msg()}"
        from_node = None
        if "from_node" in node.meta:
            from_node = node.meta["from_node"]
            assert (
                len(from_node) == 1
            ), f"Parameter {name!r} seems shared across multiple objects{from_node}"
        key = None
        if name.startswith("p_") and name[2:] in self._idmap:
            key = name[2:]
        elif name.startswith("p_fn_"):
            key = name[len("p_fn_") :]
        elif from_node is not None:
            # Only valid for pytorch >= 2.6
            parent_name = from_node[0].node_info.target
            key = f"{parent_name}_{name}"
            if key.startswith("L__self___"):
                key = key[len("L__self___") :]
        elif name in self._idmap:
            key = name
        if key is None:
            assert prefix is not None, (
                f"Unable to find parameter {name!r} from node {node!r} "
                f"with a null prefix, "
                f"with node.meta={pprint.pformat(node.meta)}\n--display--\n"
                f"{pprint.pformat(self.display)}{msg() if msg else ''}"
            )

            key = f"{prefix}.{name}"

        if key not in self._idmap:
            # There may be unknown name if the module dynamically creates name.
            self._unable_to_map.add(name)
            return name

        res = self._idmap[key]
        if not isinstance(res, str):
            return key
        assert isinstance(
            res, str
        ), f"Unexpected type for key={key!r}, name={name!r}, type(res)={type(res)!r}"
        return res


def get_default_aten_as_function(target_opset: Optional[int] = None) -> Tuple[str]:
    """
    Returns the list of aten functions to export as local functions
    depending on this opset. If the opset is not specified,
    it returns a minimum of functions to keep.

    .. runpython::
        :showcode:

        import pprint
        from yobx.torch.interpreter.onnx_export import (
            get_default_aten_as_function,
        )
        pprint.pprint(get_default_aten_as_function(23))
    """
    return (
        "aten.histc.default",
        "aten.index_copy.default",
        "aten.index_put.default",
        "aten._grouped_mm.default",
        # "aten.scaled_dot_product_attention.default",
        "aten.setitem",
        operator.setitem,
    )


def _make_builder_interpreter(
    mod: Union["torch.nn.Module", "torch.export.ExportedProgram"],  # noqa: F821
    args: Optional[Sequence["torch.Tensor"]] = None,  # noqa: F821
    kwargs: Optional[Dict[str, "torch.Tensor"]] = None,  # noqa: F821
    input_names: Optional[Sequence[str]] = None,
    # from . import DEFAULT_TARGET_OPSET, circular import
    target_opset: Union[int, Dict[str, int]] = 18,
    as_function: bool = False,
    optimization_options: Optional[OptimizationOptions] = None,
    verbose: int = 0,
    raise_list: Optional[Set[str]] = None,
    dynamic_shapes: Optional[Union[Dict[str, Any], Tuple[Any]]] = None,
    tracing_mode: str = "symbolic",
    same_signature: bool = True,
    dispatcher: Optional["Dispatcher"] = None,  # noqa: F821
    export_options: Optional[Union[str, ExportOptions]] = None,
    optimize_submodules: bool = False,
    function_options: Optional[FunctionOptions] = None,
    local_domain: str = "local_functions",
    submodule_naming: Optional[Callable] = None,
    parameter_naming: Optional[Callable] = None,
    module_name: Optional[str] = None,
    output_names: Optional[List[str]] = None,
    output_dynamic_shapes: Optional[Union[Dict[str, Any], Tuple[Any]]] = None,
) -> Tuple[
    Union["torch.export.ExportedProgram", "torch.fx.GraphModule"],  # noqa: F821
    TorchOnnxLightGraphBuilder,
    "FxGraphInterpreter",  # noqa: F821
    Optional[List[bool]],
]:
    """
    Retains interpreter setup for legacy tracing integrations.
    The public :func:`to_onnx` entry point does not use this helper. Its legacy
    constructor state is adapted by :class:`TorchOnnxLightGraphBuilder`.

    :param mod: torch module
    :param args: input arguments
    :param kwargs: keyword attributes
    :param input_names: input names
    :param target_opset: targeted opset or targeted opsets as a dictionary
    :param as_function: export as a native ModelProto or standalone FunctionProto
    :param optimization_options: optimization options
    :param verbose: verbosity level
    :param raise_list: the builder stops any time a name falls into that list,
        this is a debugging tool
    :param dynamic_shapes: see :epkg:`torch.export.export` or ``torch._dynamo.export``
    :param same_signature: same signature
    :param tracing_mode: tracing model
    :param dispatcher: see :class:`yobx.torch.interpreter.Dispatcher`
    :param export_options: Optional[Union[str, ExportOptions]] = None,
    :param optimize_submodules: optimizes submodules, this is done while building the model,
        and not at the end
    :param function_options: how to deal with local functions
    :param local_domain: domain name to use for local functions if not specified
    :param submodule_naming: a function which returns a submodule name in the onnx graph
    :param parameter_naming: a function which returns a parameter name in the onnx graph
    :param module_name: name of the module, to help retrieve the parameter name
    :param output_names: output names
    :param output_dynamic_shapes: same as dynamic shapes but for the outputs
    :return: interpreter, graph builder, mask_outputs
    """

    def _get(x, att=None):
        if att is None:
            if isinstance(x, dict):
                return list(sorted(x))
            if isinstance(x, list):
                return x
            return [x]
        if hasattr(x, att):
            return _get(getattr(x, att))
        return ["?"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import torch
        import torch.export

    if export_options is None:
        from ... import DEFAULT_TARGET_OPSET

        opset = target_opset or DEFAULT_TARGET_OPSET
        aten_as_function = get_default_aten_as_function(
            opset if isinstance(opset, int) else opset.get("", DEFAULT_TARGET_OPSET)
        )
        export_options = ExportOptions(aten_as_function=aten_as_function)

    stat_time_export = 0
    begin = time.perf_counter()
    mask_outputs = None
    if isinstance(mod, torch.fx.GraphModule):
        exe_path = "exising-torch.fx.GraphModule"
        if verbose > 0:
            print(f"[_make_builder_interpreter] use existing {type(mod)}")
        if export_options.remove_inplace:
            export_options.remove_inplace_nodes(mod.graph, verbose=verbose)
        graph_module = mod
        weights = dict(graph_module.named_parameters())
        buffers = dict(graph_module.named_buffers())
        constants = mod.state_dict(keep_vars=True)
        mapping = {}
        if os.environ.get("PRINT_GRAPH_MODULE", "0") in (1, "1"):
            print("-- GIVEN GRAPH MODULE")
            print(graph_module.graph)
        exported_program = None
    elif isinstance(mod, torch.nn.Module) and mod.__class__.__name__ == "InterpreterModule":
        # comes from unflatten function
        exe_path = "exising-InterpreterModule"
        if verbose > 0:
            print(f"[_make_builder_interpreter] use existing submodule {type(mod)}")
        if export_options.remove_inplace:
            export_options.remove_inplace_nodes(mod.graph, verbose=verbose)
        graph_module = mod
        weights = dict(graph_module.named_parameters())
        buffers = dict(graph_module.named_buffers())
        constants = mod.state_dict(keep_vars=True)
        mapping = {}
        if os.environ.get("PRINT_GRAPH_MODULE", "0") in (1, "1"):
            print("-- GIVEN GRAPH MODULE")
            print(graph_module.graph)
        exported_program = None
    elif isinstance(mod, torch.nn.Module) and dispatcher and dispatcher.find_function(type(mod)):
        graph_module = mod
        exported_program = None
        exe_path = mod.__class__.__name__
        weights = None
        buffers = None
        mapping = None
        constants = None
    else:
        if not isinstance(mod, torch.export.ExportedProgram):
            exe_path = "export"
            if verbose > 0:
                print(f"[_make_builder_interpreter] export_options={export_options!r}")
                print(f"[_make_builder_interpreter] input args={string_type(args, limit=20)}")
                print(f"[_make_builder_interpreter] input kwargs={string_type(kwargs, limit=20)}")
                print(f"[_make_builder_interpreter] dynamic_shapes={dynamic_shapes}")
                print(
                    f"[_make_builder_interpreter] same_signature={same_signature}, "
                    f"tracing_mode={tracing_mode}"
                )

            # Let's rewrite the dynamic shapes in case string replaced
            # torch.export.Dim.
            # If this step fails, try torch_export_patches.
            exported_program = export_options.export(
                mod,
                args if isinstance(args, tuple) else (tuple() if args is None else args),
                kwargs,
                tracing_mode=tracing_mode,
                dynamic_shapes=dynamic_shapes,
                same_signature=same_signature,
                input_names=input_names,
                verbose=verbose,
            )
        else:
            exported_program = export_options.post_process_exported_program(mod, verbose=verbose)
            exe_path = "exising-torch.export.ExportProgram"

        debug_ep = os.environ.get("PRINT_EXPORTED_PROGRAM", "0")
        if debug_ep in (1, "1"):
            print("-- EXPORTED PROGRAM --")
            print(f"-- export_options={export_options}")
            print(exported_program)
        elif debug_ep not in ("0", "False", "false") and "." in debug_ep:
            # We save it in this file.
            print(f"-- EXPORTED PROGRAM SAVED in {debug_ep!r} --")
            print(f"-- export_options={export_options}")
            with open(debug_ep, "w") as f:
                f.write(str(exported_program))

        graph_module = (
            exported_program
            if isinstance(exported_program, torch.fx.GraphModule)
            else exported_program.graph_module
        )

        debug_gm = os.environ.get("PRINT_GRAPH_MODULE", "0")
        if debug_gm in (1, "1"):
            print("-- EXPORTED GRAPH MODULE --")
            print(f"-- export_options={export_options}")
            print(graph_module.graph)
        elif debug_gm not in ("0", "False", "false") and "." in debug_gm:
            # We save it in this file.
            print(f"-- EXPORTED GRAPH MODULE SAVED in {debug_gm!r} --")
            print(f"-- export_options={export_options}")
            with open(debug_ep, "w") as f:
                f.write(str(graph_module.graph))

        try:
            weights = dict(exported_program.named_parameters())
        except AttributeError:
            weights = dict(mod.named_parameters())
        try:
            buffers = dict(exported_program.named_buffers())
        except AttributeError:
            buffers = dict(mod.named_buffers())
        if hasattr(exported_program, "tensor_constants"):
            constants = exported_program.tensor_constants or {}
        else:
            # A bug may appear later.
            constants = {}

        if hasattr(exported_program, "graph_signature"):
            sig_mismatch_constants = set(k.replace(".", "_") for k in constants)
            signature = exported_program.graph_signature
            mapping = {}
            for k, v in signature.inputs_to_parameters.items():
                mapping[k] = v, True
            for k, v in signature.inputs_to_buffers.items():
                mapping[k] = v, False
            for k, v in signature.inputs_to_lifted_tensor_constants.items():
                mapping[k] = v, False
                assert (
                    k in constants
                    or k[2:] in constants
                    or k[2:] in sig_mismatch_constants
                    or k[2:].replace("getattr_l__self", "getattr_L__self") in constants
                ), (
                    f"export_options={export_options!r}"
                    f"A constant {k!r}, k[2:]={k[2:]!r}, v={v!r} was detected "
                    f"in the signature was not retrieved from the model. "
                    f"k in constants={k in constants}, "
                    f"k[2:] in constants={k[2:] in constants}, "
                    f"type(constants)={type(constants)}, "
                    f"\nlist(constants)={pprint.pformat(list(sorted(constants)))}"
                    f"\nexported_mod.tensor_constants="
                    f"{pprint.pformat(_get(exported_program, 'tensor_constants'))}"
                    f"\nexported_mod._constants="
                    f"{pprint.pformat(_get(exported_program, '_constants'))}"
                    f"\nsig_mismatch_constants="
                    f"{pprint.pformat(_get(sig_mismatch_constants))}"
                    f"\ndir(export_mod)={dir(exported_program)}"
                    f"\ndir(mod)={dir(mod)}"
                )
            mask_outputs = [
                spec.kind == torch.export.graph_signature.OutputKind.USER_OUTPUT
                for spec in exported_program.graph_signature.output_specs
            ]
        else:
            mapping = {}
            for k in weights:
                mapping[k] = k, True
            for k in buffers:
                mapping[k] = k, False
            for k in constants:
                mapping[k] = k, False

    stat_time_export = time.perf_counter() - begin
    builder = TorchOnnxLightGraphBuilder(
        target_opset,
        input_names=input_names,
        output_names=output_names,
        as_function=as_function,
        optimization_options=optimization_options,
        args=args,
        kwargs=kwargs,
        verbose=verbose,
        raise_list=raise_list,
        dynamic_shapes=dynamic_shapes,
        local_domain=local_domain,
        signature=inspect.signature(mod.forward) if hasattr(mod, "forward") else None,
        check_empty_source=True,
        graph_module=graph_module,
        exe_path=f"{exe_path}\nexport_options={export_options}\nfunction_options={function_options}",
        output_dynamic_shapes=output_dynamic_shapes,
    )

    def retrieve(
        name,
        value,
        debug=None,
        weights=weights,
        buffers=buffers,
        mapping=mapping,
        constants=constants,
        builder=builder,
        exc=True,
    ):
        return _retrieve(
            name, value, weights, buffers, constants, mapping, builder, debug, exc=exc
        )

    from .interpreter import FxGraphInterpreter

    if not submodule_naming:
        submodule_naming = SubModuleNaming(mod)
    if not parameter_naming:
        parameter_naming = ParameterNaming(mod, exported_program=exported_program)
    interpreter = FxGraphInterpreter(
        builder,
        retrieve,
        dispatcher=dispatcher,
        example_inputs=args,
        export_options=export_options,
        optimize_submodules=optimize_submodules,
        function_options=function_options,
        submodule_naming=submodule_naming,
        parameter_naming=parameter_naming,
        module_name=module_name,
        default_values=_default_values_from_sig(mod),
        exe_path=f"{exe_path}\nexport_options={export_options}\nfunction_options={function_options}",
    )

    # hidden trick to get some information about time processing
    interpreter._stat_time_export_and_post_processing = stat_time_export
    if export_options is not None:
        for k in dir(export_options):
            if k.startswith("_stat_time"):
                setattr(interpreter, k, getattr(export_options, k))
    attr = getattr(export_options, "_last_working", None)

    if attr:
        # Tweak to retrieve that information
        interpreter._working_export_options = attr
    return (exported_program or graph_module), builder, interpreter, mask_outputs


def _model_signature(
    model: Union["torch.nn.Module", Callable],  # noqa: F821
) -> inspect.Signature:
    import torch

    return inspect.signature(model.forward if isinstance(model, torch.nn.Module) else model)


def _default_values_from_sig(mod: "torch.nn.Module") -> Dict[str, Any]:  # noqa: F821
    sig = _model_signature(mod)
    res = {}
    for name, p in sig.parameters.items():
        if p.default not in (None, inspect.Parameter.empty):
            res[name] = p.default
    return res


def is_wrapped(model: Any, dynamic_shapes: Optional[Any] = None) -> bool:
    """
    Tells if a model is wrapped.
    """
    if len(dynamic_shapes) != 1 or not isinstance(dynamic_shapes[0], tuple):
        return False
    raise AssertionError(f"Unable to tell for type {type(model)}")


def build_source_lines(
    model: "torch.nn.Module",  # noqa: F821
) -> Dict[str, Tuple[str, Tuple[int, int]]]:
    """
    Extracts source file and line number for method of the model and submodules.

    :param model: model to investigate
    :return: source files and lines
    """
    if not hasattr(model, "named_modules"):
        return None
    import torch

    sub_modules = 0
    sources = {}
    skip_methods = (set(dir(torch.nn.Module)) - {"forward", "backward"}) | {"_wrapped_call"}
    for name, mod in model.named_modules():
        sub_modules += 1
        if not name:
            continue
        for meth in dir(mod.__class__):
            if (meth.startswith("__") and meth.endswith("__")) or meth in skip_methods:
                continue
            m = getattr(mod, meth)
            if hasattr(m, "forward"):
                continue
            if callable(m):
                try:
                    source = inspect.getsourcefile(m)
                except TypeError as e:
                    raise AssertionError(
                        f"Unable to get source for module {name!r}, "
                        f"type {type(mod)}, method={meth!r}, "
                        f"m={m}, already captured={len(sources)}"
                    ) from e
                source = source.replace("\\", "/")
                try:
                    lines, lineno = inspect.getsourcelines(m)
                except OSError:
                    continue
                interval = lineno, lineno + len(lines)
                if source not in sources:
                    sources[source] = []
                sources[source].append((f"{name}.{meth}", interval))
    assert (
        sub_modules <= 1 or sources
    ), f"Module type {type(mod)} has no known sources, sub_modules={sub_modules}"
    return sources


def _contains_value_info_proto(x: Any) -> bool:
    """Return ``True`` if *x* or any element of the nested structure *x* is a
    :class:`~onnx.ValueInfoProto`."""
    if isinstance(x, ValueInfoProto):
        return True
    if isinstance(x, dict):
        return any(_contains_value_info_proto(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return any(_contains_value_info_proto(item) for item in x)
    return False


def _replace_value_info_protos(x: Any, context: Any) -> Tuple[Any, Any]:
    """Recursively replace :class:`~onnx.ValueInfoProto` objects in *x* with
    fake :class:`torch.Tensor` objects.

    The function mirrors the nested structure of *x* (lists, tuples, and dicts)
    and returns a pair ``(converted, dynamic_shapes)`` where *dynamic_shapes*
    has the same nesting as *x*:

    * A ``Dict[int, str]`` for each replaced :class:`~onnx.ValueInfoProto`,
      mapping each dynamic axis index to its symbolic name.
    * ``None`` for elements that were not :class:`~onnx.ValueInfoProto`
      instances and therefore left unchanged.

    :param x: an element, or a (possibly nested) list/tuple/dict of elements,
        that may contain :class:`~onnx.ValueInfoProto` objects
    :param context: a :class:`~yobx.torch.fake_tensor_helper.FakeTensorContext`
        used to create the fake tensors
    :return: ``(converted_x, dynamic_shapes_x)``
    """
    if isinstance(x, ValueInfoProto):
        fake_tensor, dyn_axes = context.value_info_proto_to_torch(x)
        return fake_tensor, dyn_axes or None

    if isinstance(x, dict):
        converted = {}
        shapes: Any = {}
        has_dynamic = False
        for k, v in x.items():
            t, s = _replace_value_info_protos(v, context)
            converted[k] = t
            shapes[k] = s
            if s is not None:
                has_dynamic = True
        return converted, (shapes if has_dynamic else None)

    if isinstance(x, (list, tuple)):
        items = [_replace_value_info_protos(item, context) for item in x]
        if isinstance(x, tuple):
            tensors: Any = tuple(t for t, _ in items)
            list_shapes: Any = tuple(s for _, s in items)
        else:
            tensors = [t for t, _ in items]
            list_shapes = [s for _, s in items]
        has_dynamic = any(s is not None for s in list_shapes)
        return tensors, (list_shapes if has_dynamic else None)

    return x, None


def _to_onnx_via_onnxscript(
    mod: "torch.nn.Module",  # noqa: F821
    args: Optional[Sequence["torch.Tensor"]],  # noqa: F821
    kwargs: Optional[Dict[str, "torch.Tensor"]],  # noqa: F821
    input_names: Optional[Sequence[str]],
    target_opset: Optional[Union[int, Dict[str, int]]],
    dynamic_shapes: Optional[Any],
    verbose: int,
    filename: Optional[str],
    export_options: Optional[ExportOptions] = None,
) -> "ExportArtifact":
    """Rejects the retired exporter that requires reference ONNX."""
    raise NotImplementedError(
        "The onnxscript exporter requires the removed reference ONNX dependency. "
        "Use yobx's default conversion pipeline."
    )


def _to_onnx_via_transformers(
    mod: "torch.nn.Module",  # noqa: F821
    args: Optional[Sequence["torch.Tensor"]],  # noqa: F821
    kwargs: Optional[Dict[str, "torch.Tensor"]],  # noqa: F821
    target_opset: Optional[Union[int, Dict[str, int]]],
    dynamic_shapes: Optional[Any],
    verbose: int,
    filename: Optional[str],
    export_options: Optional[ExportOptions] = None,
) -> "ExportArtifact":
    """
    Converts *mod* to ONNX via :class:`~yobx.torch.in_transformers.YobxOnnxExporter`.

    This helper is called by :func:`to_onnx` when
    ``export_options.strategy == "transformers"``.  *mod* must be a
    :class:`~transformers.PreTrainedModel` and ``transformers`` must be installed.

    :param mod: the :class:`~transformers.PreTrainedModel` to export.
    :param args: positional arguments; expected to be empty or ``None`` for
        transformer models (all inputs should be passed via *kwargs*).
    :param kwargs: keyword arguments forwarded verbatim to the model's ``forward``.
    :param target_opset: ONNX opset version to target.
    :param dynamic_shapes: dynamic-shape specification passed to
        :class:`~transformers.exporters.configs.OnnxConfig`.
    :param verbose: verbosity level.
    :param filename: if provided, the ONNX model is saved to this path.
    :param export_options: the caller's :class:`~yobx.torch.ExportOptions`
        (used to forward ``strict`` and
        ``prefer_deferred_runtime_asserts_over_guards``).
    :return: :class:`~yobx.container.ExportArtifact` wrapping the exported
        ONNX proto.
    """
    from ..in_transformers.exporter import YobxOnnxExporter

    # Build sample_inputs: transformer models use keyword-only forward calls.
    # If the caller passed positional args, map them to parameter names.
    if kwargs:
        sample_inputs: Dict[str, Any] = dict(kwargs)
    elif args:
        import inspect

        params = list(inspect.signature(mod.forward).parameters.keys())
        sample_inputs = {params[i]: v for i, v in enumerate(args) if i < len(params)}
    else:
        sample_inputs = {}

    if verbose:
        from ...helpers import string_type

        print(
            f"[to_onnx/transformers] exporting via YobxOnnxExporter, "
            f"sample_inputs={string_type(sample_inputs, with_shape=True)}"
        )

    exporter = YobxOnnxExporter(
        target_opset=target_opset if isinstance(target_opset, int) else None
    )

    config_dict: Dict[str, Any] = {"dynamic": dynamic_shapes is not None}
    if dynamic_shapes is not None:
        config_dict["dynamic_shapes"] = dynamic_shapes
    if export_options is not None:
        config_dict["strict"] = export_options.strict
        config_dict["prefer_deferred_runtime_asserts_over_guards"] = (
            export_options.prefer_deferred_runtime_asserts_over_guards
        )
    if filename is not None:
        config_dict["output_path"] = filename

    return exporter.export(mod, sample_inputs, config=config_dict)


def _to_onnx_via_blocks(
    mod: Any,
    builder: OnnxLightGraphBuilder,
    export_options: ExportOptions,
    *,
    optimize: bool,
    inline: bool,
    large_model: bool,
    external_threshold: int,
    return_optimize_report: bool,
) -> ExportArtifact:
    """Builds and exports a supported Transformer model without tracing."""
    from ..in_transformers.builders import build_block_model

    return build_block_model(
        mod,
        builder,
        quantization=export_options.block_quantization,
        block_size=export_options.block_quantization_block_size,
        quantization_method=export_options.block_quantization_method,
        contrib_ops=export_options.block_contrib_ops,
        component=export_options.block_component,
        optimize=optimize,
        inline=inline,
        large_model=large_model,
        external_threshold=external_threshold,
        return_optimize_report=return_optimize_report,
    )


def _check_compile_export_options(export_options: ExportOptions) -> None:
    """Reports which export options are incompatible with compile capture."""
    validate_ep = export_options.validate_ep
    incompatible = {
        "tracing": export_options.tracing not in (TracingMode.DEFAULT, TracingMode.COMPILE),
        "converting_library": export_options.converting_library != ConvertingLibrary.DEFAULT,
        "strategy": export_options.strategy in {"transformers", "block"},
        "strict": export_options.strict,
        "dynamo": export_options.dynamo,
        "jit": export_options.jit,
        "fake": export_options.fake,
        "save_ep": export_options.save_ep,
        "validate_ep": isinstance(validate_ep, float) or validate_ep,
        "tracing_module_leaves": export_options.tracing_module_leaves,
        "backed_size_oblivious": export_options.backed_size_oblivious is True,
    }
    active = [name for name, enabled in incompatible.items() if enabled]
    if active:
        raise NotImplementedError(
            f"Compile export does not support these ExportOptions: {', '.join(active)}."
        )


@record_conversion("torch")
def to_onnx(
    mod: Union["torch.nn.Module", "torch.export.ExportedProgram"],  # noqa: F821
    args: Optional[Sequence["torch.Tensor"]] = None,  # noqa: F821
    kwargs: Optional[Dict[str, "torch.Tensor"]] = None,  # noqa: F821
    input_names: Optional[Sequence[str]] = None,
    target_opset: Optional[Union[int, Dict[str, int]]] = None,
    as_function: bool = False,
    options: Optional[OptimizationOptions] = None,
    verbose: int = 0,
    return_builder: bool = False,
    raise_list: Optional[Set[str]] = None,
    dynamic_shapes: Optional[Union[Dict[str, Any], Tuple[Any]]] = None,
    optimize: bool = True,
    dispatcher: Optional["Dispatcher"] = None,  # noqa: F821
    large_model: bool = False,
    external_threshold: int = 1024,
    export_options: Optional[Union[str, ExportOptions]] = None,
    return_optimize_report: bool = False,
    filename: Optional[str] = None,
    inline: bool = True,
    export_modules_as_functions: Union[bool, Set[type["torch.nn.Module"]]] = False,  # noqa: F821
    function_options: Optional[FunctionOptions] = None,
    output_names: Optional[List[str]] = None,
    output_dynamic_shapes: Optional[Union[Dict[str, Any], Tuple[Any]]] = None,
    validate_onnx: Union[bool, float] = False,
    return_ep: bool = False,
) -> ExportArtifact:
    """
    Exports a torch model through ``torch.export`` and the native onnx-light
    builder, shape context and pattern optimizer. There is no legacy graph
    engine fallback. Supported ATen operations, conditional branches and
    standalone functions are implemented by
    :mod:`yobx.torch.interpreter.native_export`; unsupported requests raise
    ``NotImplementedError`` at the relevant option or FX node.

    :param mod: torch module, exported program, or a module captured by
        :func:`~yobx.torch.compile_for_onnx`
    :param args: input arguments
    :param kwargs: keyword attributes
    :param input_names: input names
    :param target_opset: targeted opset or targeted opsets as a dictionary
    :param as_function: export as a native ModelProto or standalone FunctionProto
    :param options: optimization options
    :param verbose: verbosity level
    :param return_builder: retains the native builder on the artifact
    :param return_ep: retains the ExportedProgram on ``artifact.ep``
    :param raise_list: the builder stops any time a name falls into that list,
        this is a debugging tool
    :param dynamic_shapes: see :epkg:`torch.export.export`
    :param optimize: optimize the model before exporting into onnx
    :param dispatcher: see :class:`yobx.torch.interpreter.Dispatcher`
    :param large_model: stores weights in a native
        :class:`~yobx.container.ExtendedModelContainer` on the returned artifact
    :param external_threshold: if large_model is True, every tensor above this limit
        is stored as external
    :param return_optimize_report: returns statistics on the optimization as well;
        statistics are also available via ``artifact.report``
        on the returned :class:`~yobx.container.ExportArtifact`
    :param filename: if specified, stores the model into that file
    :param inline: inline the model before converting to onnx, this is done before
            any optimization takes place
    :param export_options: options for producing the exported program; the ``"compile"``
        strategy runs one sample with ``torch.compile`` and requires static shapes;
        ``"block"`` constructs a Llama decoder with dynamic cache inputs without any sample
    :param export_modules_as_functions: currently unsupported; module-boundary
        preservation raises explicitly
    :param function_options: standalone function name, domain and whether to
        promote initializer values to additional function inputs
    :param output_names: to rename the output names
    :param output_dynamic_shapes: currently unsupported; output shapes are inferred natively
    :param validate_onnx: if a float or True, validates the onnx model
        against the model with the input used to export,
        if True, the tolerance is 1e-5
    :return: :class:`~yobx.container.ExportArtifact` wrapping the exported ONNX
        proto and an :class:`~yobx.container.ExportReport`. The native builder is
        retained on ``artifact.builder`` rather than returned in a tuple.

    Example::

        import torch
        from yobx.torch.interpreter import to_onnx

        class Neuron(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 2)

            def forward(self, x):
                return torch.relu(self.linear(x))

        x = torch.randn(3, 4)
        artifact = to_onnx(Neuron(), (x,))
        artifact.save("model.onnx")
    """
    if kwargs is None and isinstance(args, dict):
        kwargs = args
        args = tuple()
    if export_options is not None and not isinstance(export_options, ExportOptions):
        raise TypeError(f"Unexpected type {type(export_options)} for export_options")
    if options is not None and not isinstance(options, OptimizationOptions):
        raise TypeError(f"Unexpected type {type(options)} for options")
    from ... import DEFAULT_TARGET_OPSET

    if target_opset is None:
        target_opset = DEFAULT_TARGET_OPSET
    if options is None:
        options = (
            OptimizationOptions(patterns="default+onnxruntime")
            if isinstance(target_opset, dict) and "com.microsoft" in target_opset
            else OptimizationOptions()
        )
    begin = time.perf_counter()

    if export_options is not None and export_options.strategy == "block":
        unsupported = {
            "args": bool(args),
            "kwargs": bool(kwargs),
            "input_names": input_names is not None,
            "output_names": output_names is not None,
            "dynamic_shapes": dynamic_shapes is not None,
            "output_dynamic_shapes": output_dynamic_shapes is not None,
            "as_function": as_function,
            "function_options": function_options is not None,
            "export_modules_as_functions": bool(export_modules_as_functions),
            "dispatcher": dispatcher is not None,
            "raise_list": raise_list is not None,
            "validate_onnx": validate_onnx is not False,
            "return_ep": return_ep,
            "graph capture options": (
                export_options.strict
                or export_options.tracing != TracingMode.DEFAULT
                or export_options.converting_library != ConvertingLibrary.DEFAULT
                or export_options.dynamo
                or export_options.jit
                or export_options.fake
                or bool(export_options.decomposition_table)
                or bool(export_options.save_ep)
                or export_options.validate_ep is not False
            ),
        }
        active = [name for name, enabled in unsupported.items() if enabled]
        if active:
            raise NotImplementedError(f"Block export does not support: {', '.join(active)}.")
        artifact = _to_onnx_via_blocks(
            mod,
            OnnxLightGraphBuilder(target_opset, optimization_options=options, verbose=verbose),
            export_options,
            optimize=optimize,
            inline=inline,
            large_model=large_model,
            external_threshold=external_threshold,
            return_optimize_report=return_optimize_report,
        )
        if not return_builder:
            artifact.builder = None
        if filename is not None:
            artifact.save(filename)
        return artifact

    if isinstance(mod, CompiledOnnxModule) or (
        export_options is not None and export_options.tracing == TracingMode.COMPILE
    ):
        if dynamic_shapes is not None or output_dynamic_shapes is not None:
            raise NotImplementedError("Compile export supports only static shapes.")
        if export_modules_as_functions or isinstance(validate_onnx, float) or validate_onnx:
            raise NotImplementedError(
                "Compile export does not support submodule functions or automatic validation."
            )
        if export_options is not None:
            _check_compile_export_options(export_options)
        if isinstance(mod, CompiledOnnxModule):
            if args is not None or kwargs is not None:
                raise ValueError("Compile export uses the inputs already captured by the module.")
            captured = mod
        else:
            captured = compile_for_onnx(mod)
            captured(*(args if args is not None else ()), **(kwargs or {}))
        program = captured.to_exported_program()
        if program.example_inputs is None:
            raise RuntimeError("The compiled export program is missing its example inputs.")
        args, kwargs = program.example_inputs
        mod = program

    if args is not None and _contains_value_info_proto(args):
        from ..fake_tensor_helper import FakeTensorContext

        context = FakeTensorContext()
        args, derived_dynamic_shapes = _replace_value_info_protos(args, context)
        if dynamic_shapes is None and derived_dynamic_shapes is not None:
            dynamic_shapes = derived_dynamic_shapes

    verbose = max(verbose, int(os.environ.get("ONNXVERBOSE", verbose)))
    if (
        export_options is not None
        and export_options.converting_library == ConvertingLibrary.ONNXSCRIPT
    ):
        return _to_onnx_via_onnxscript(
            mod=mod,
            args=args,
            kwargs=kwargs,
            input_names=input_names,
            target_opset=target_opset,
            dynamic_shapes=dynamic_shapes,
            verbose=verbose,
            filename=filename,
            export_options=export_options,
        )
    if export_options is not None and export_options.strategy == "transformers":
        return _to_onnx_via_transformers(
            mod=mod,
            args=args,
            kwargs=kwargs,
            target_opset=target_opset,
            dynamic_shapes=dynamic_shapes,
            verbose=verbose,
            filename=filename,
            export_options=export_options,
        )

    graph_module, builder, interpreter, mask_outputs = _make_builder_interpreter(
        mod=mod,
        args=args,
        kwargs=kwargs,
        input_names=input_names,
        output_names=output_names,
        target_opset=target_opset,
        as_function=as_function,
        optimization_options=options,
        verbose=verbose,
        raise_list=raise_list,
        dynamic_shapes=dynamic_shapes,
        dispatcher=dispatcher,
        export_options=export_options,
        optimize_submodules=optimize,
        function_options=function_options,
        module_name="",
        output_dynamic_shapes=output_dynamic_shapes,
    )

    stats = {}
    current = time.perf_counter()
    stats["time_export_graph_module"] = current - begin
    for key in dir(interpreter):
        if key.startswith("_stat_time"):
            stats[key[1:]] = getattr(interpreter, key)

    if export_modules_as_functions:
        if export_modules_as_functions is True:
            export_modules_as_functions = {type(module) for module in mod.modules()}
        interpreter.register_named_modules(
            None, export_modules_as_functions, dict(mod.named_modules())
        )
        if (
            graph_module.__class__.__name__ == "ExportedProgram"
            and builder._has_torch
            and isinstance(graph_module, builder.torch.export.ExportedProgram)
        ):
            unflatten_begin = time.perf_counter()
            graph_module = builder.torch.export.unflatten(graph_module)
            stats["time_export_unflatten"] = time.perf_counter() - unflatten_begin

    if filename:
        filename_root = os.path.splitext(filename)[0]
        if (
            graph_module.__class__.__name__ == "ExportedProgram"
            and builder._has_torch
            and isinstance(graph_module, builder.torch.export.ExportedProgram)
        ):
            with open(f"{filename_root}.txt.ep", "w") as file:
                file.write(str(graph_module))
            with open(f"{filename_root}.txt.ep.graph", "w") as file:
                file.write(str(graph_module.graph))
        elif (
            graph_module.__class__.__name__ == "UnflattenedModule"
            and builder._has_torch
            and isinstance(graph_module, builder.torch.export.UnflattenedModule)
        ):
            with open(f"{filename_root}.txt.ep.unflat.graph", "w") as file:
                file.write(str(graph_module.graph))

    source_lines = build_source_lines(mod)
    process_begin = time.perf_counter()
    builder.process(graph_module, interpreter, source_lines)
    stats["time_export_builder_process"] = time.perf_counter() - process_begin

    export_begin = time.perf_counter()
    if mask_outputs is not None and all(mask_outputs):
        mask_outputs = None
    artifact = builder.to_onnx(
        optimize=optimize,
        large_model=large_model,
        external_threshold=external_threshold,
        return_optimize_report=return_optimize_report,
        inline=inline,
        function_options=function_options,
        mask_outputs=mask_outputs,
    )
    if return_builder:
        artifact.builder = builder
    if return_ep:
        artifact.ep = graph_module
    stats["time_export_to_onnx"] = time.perf_counter() - export_begin
    artifact.update(ExportReport(extra={"builder": builder.statistics_, **stats}))

    if filename:
        artifact.compute_node_stats()
        artifact.save(filename)
    if isinstance(validate_onnx, float) or validate_onnx:
        if not filename:
            raise ValueError("validate_onnx requires filename.")
        validate_exported_onnx(
            mod,
            args,
            kwargs,
            filename,
            verbose=verbose,
            atol=validate_onnx if isinstance(validate_onnx, float) else 1e-5,
        )
    return artifact


def validate_exported_onnx(
    model: "torch.nn.Module",  # noqa: F821
    args,
    kwargs,
    filename,
    atol: float = 1e-5,
    verbose: int = 0,
):
    """Validates the exported model with :epkg:`onnxruntime`."""
    import onnxruntime
    from yobx.helpers import max_diff, string_diff, string_type, flatten_object
    from yobx.helpers.rt_helper import make_feeds
    from yobx.helpers.torch_helper import torch_deepcopy

    ar, kws = torch_deepcopy((args, kwargs))
    if verbose:
        print(
            f"[validate_exported_onnx] run model with "
            f"args={string_type(args, with_shape=True)} and "
            f"kwargs={string_type(kwargs, with_shape=True)}"
        )
    expected = model(*(ar or []), **(kws or {}))
    ar, kws = torch_deepcopy((args, kwargs))

    if verbose:
        print(f"[validate_exported_onnx] create onnxruntime session with {filename!r}")
    providers = ["CUDAExecutionProvider"] if str(model.device).startswith("cuda") else []
    providers.append("CPUExecutionProvider")
    sess = onnxruntime.InferenceSession(filename, providers=providers)
    feeds = make_feeds([i.name for i in sess.get_inputs()], (ar, kws), use_numpy=True)
    if verbose:
        print(
            f"[validate_exported_onnx] run onnx model with "
            f"feeds={string_type(feeds, with_shape=True)}"
        )
        print(f"[validate_exported_onnx] device={model.device}, providers={providers}")

    got = sess.run(None, feeds)
    diff = max_diff(expected, got, flatten=True)
    if verbose:
        print(
            f"[validate_exported_onnx] expected="
            f"{string_type(expected, with_shape=True, with_min_max=True)}"
        )
        print(
            f"[validate_exported_onnx] got="
            f"{string_type(got, with_shape=True, with_min_max=True)}"
        )
        print(f"[validate_exported_onnx] discrepancies: {string_diff(diff)}")
    if diff["abs"] > atol:
        msg = (
            f"Discrepancies oberseved between the model and the exported program "
            f"(atol={atol}) diff={string_diff(diff)}"
            f"\nexpected={string_type(expected, with_shape=True, with_min_max=True)}"
            f"\ngot={string_type(expected, with_shape=True, with_min_max=True)}"
        )
        flattened_expected = flatten_object(expected)
        assert len(flattened_expected) == len(got), (
            f"Not the same number of outputs, expected {len(flattened_expected)}, "
            f"got {len(got)}\n{msg}"
        )
        msgs = []
        for i, (a, b) in enumerate(zip(flattened_expected, got)):
            mx = max_diff(a, b)
            if verbose:
                print(f"[validate_exported_onnx] output {i}: diff={string_diff(mx)}")
            if mx["abs"] > atol:
                msgs.append(
                    f"diff={string_diff(mx)} for output {i}"
                    f"\nexpected={string_type(a, with_shape=True, with_min_max=True)}"
                    f"\ngot={string_type(b, with_shape=True, with_min_max=True)}"
                )
        assert not msgs, "\n".join(msgs)

    assert diff["abs"] <= atol, msg


def check_model_weights(
    model: "torch.nn.Module", proto: Union[ModelProto, ModelContainer]  # noqa: F821
) -> List[Tuple[str, str, Optional[Tuple[int, ...]]]]:
    """
    After a model is exported to ONNX, checks that every initializer name in
    the ONNX model can be traced back to a parameter or buffer of the original
    PyTorch model.  When a name is found but the shape differs only by a
    transposition (reversed dimension order), the initializer is reported as
    ``"transposed"`` rather than ``"unknown"``.

    :param model: original torch model
    :param proto: exported ONNX model (``ModelProto`` or ``ModelContainer``);
        the check results are also written to ``proto.metadata_props`` under
        the key ``"check_model_weights"`` as a JSON string
    :return: list of 3-tuples
        ``(initializer_name, status, onnx_shape, original_shape)`` where
        *status* is one of:

        * ``"match"`` – name found in the original model and shape is
          identical
        * ``"status"`` – name found in the original model but the
          ONNX shape is the reverse of the original shape (e.g. weight
          that was folded with a ``Transpose`` node during optimization)
        * ``"torch_shape"`` – name not found among the original parameters or
          buffers at all

    Example::

        import torch
        from yobx.torch.interpreter import to_onnx, check_model_weights

        class Neuron(torch.nn.Module):
            def __init__(self, n_dims: int, n_targets: int):
                super().__init__()
                self.linear = torch.nn.Linear(n_dims, n_targets)

            def forward(self, x):
                return torch.relu(self.linear(x))

        model = Neuron(5, 3)
        x = torch.rand(2, 5)
        onx = to_onnx(model, (x,))
        issues = check_model_weights(model, onx)
        for name, status, onnx_shape, orig_shape in issues:
            print(name, status, onnx_shape, orig_shape)
    """
    # Collect original parameter/buffer names and shapes.
    original: Dict[str, Tuple[int, ...]] = {}
    for name, param in model.named_parameters():
        original[name] = tuple(param.shape)
    for name, buf in model.named_buffers():
        if name not in original:
            original[name] = tuple(buf.shape)

    # Retrieve the graph proto.
    if isinstance(proto, (ModelProto, ExportArtifact)):
        graph = proto.graph
    else:
        # ModelContainer
        graph = proto.model_proto.graph

    inits = {init.name: init for init in graph.initializer}
    results = []
    for weight_name, weight in model.named_parameters():
        if weight_name in inits:
            onnx_name = weight_name
        else:
            raise ValueError(f"Unable to find {weight_name!r} in {sorted(inits)}")

        init = inits[onnx_name]

        onnx_shape = tuple(init.dims)
        orig_shape = tuple(weight.shape)
        if onnx_shape == orig_shape:
            status = "match"
        elif len(onnx_shape) > 1 and len(orig_shape) > 1 and onnx_shape == orig_shape[::-1]:
            status = "transposed"
        else:
            status = "shape_mismatch"

        data = init.metadata_props.add()
        data.key = "status"
        data.value = status
        data = init.metadata_props.add()
        data.key = "torch_name"
        data.value = weight_name
        data = init.metadata_props.add()
        data.key = "torch_shape"
        data.value = str(orig_shape)
        results.append((weight_name, status, orig_shape))
    return results
