"""Generates random models to fuzz graph building and optimization."""

from typing import Dict, List, Optional

import numpy

UNARY_OPERATORS = ("Neg", "Abs", "Relu", "Sigmoid", "Tanh", "Identity")
BINARY_OPERATORS = ("Add", "Sub", "Mul", "Max", "Min")


def _output_difference(
    expected: numpy.ndarray, got: numpy.ndarray, seed: int, index: int
) -> float:
    if expected.shape != got.shape or expected.dtype != got.dtype:
        raise AssertionError(
            f"seed={seed}, output={index}: expected {expected.shape}/{expected.dtype}, "
            f"got {got.shape}/{got.dtype}."
        )
    return float(numpy.abs(expected - got).max(initial=0))


def fuzz_model(seed: int = 0, n_nodes: int = 8, n_inputs: int = 2, opset: int = 21, shape=(3, 4)):
    """
    Builds a random float32 model made of elementwise operators.

    :param seed: seed of the random generator, the same seed always produces the same model
    :param n_nodes: number of random nodes
    :param n_inputs: number of inputs
    :param opset: target opset
    :param shape: static shape of every input
    :return: a tuple ``(model, feeds)``, the model is the exported ONNX model without
        optimization, *feeds* is a dictionary of random inputs

    Returns:
        The model and random inputs.
    """
    from onnx_light import onnx
    from ..builder.onnxlight import OnnxLightGraphBuilder

    if n_nodes < 1 or n_inputs < 1:
        raise ValueError(f"n_nodes={n_nodes} and n_inputs={n_inputs} must be positive.")
    rnd = numpy.random.RandomState(seed)
    builder = OnnxLightGraphBuilder(opset)
    names: List[str] = [
        builder.make_tensor_input(f"X{i}", onnx.TensorProto.FLOAT, list(shape))
        for i in range(n_inputs)
    ]
    for _ in range(n_nodes):
        if rnd.randint(2) == 0:
            op_type = UNARY_OPERATORS[rnd.randint(len(UNARY_OPERATORS))]
            args = [names[rnd.randint(len(names))]]
        else:
            op_type = BINARY_OPERATORS[rnd.randint(len(BINARY_OPERATORS))]
            args = [names[rnd.randint(len(names))], names[rnd.randint(len(names))]]
        names.append(getattr(builder.op, op_type)(*args))
    builder.make_tensor_output(names[-1], onnx.TensorProto.FLOAT, list(shape))
    model = builder.to_onnx(optimize=False).proto
    feeds = {
        f"X{i}": numpy.asarray(rnd.randn(*shape), dtype=numpy.float32) for i in range(n_inputs)
    }
    return model, feeds


def fuzz_optimization(
    seeds: Optional[List[int]] = None, atol: float = 1e-5, **kwargs
) -> Dict[int, float]:
    """
    Checks that optimizing random models does not change their outputs.

    :param seeds: seeds to try, ``range(10)`` by default
    :param atol: absolute tolerance
    :param kwargs: forwarded to :func:`fuzz_model`
    :return: maximum absolute discrepancy for every seed

    Returns:
        The maximum absolute discrepancy for every seed.
    """
    from onnx_light.onnx.reference import ReferenceEvaluator
    from ..builder.onnxlight import OnnxLightGraphBuilder

    results: Dict[int, float] = {}
    for seed in seeds if seeds is not None else range(10):
        model, feeds = fuzz_model(seed, **kwargs)
        expected = ReferenceEvaluator(model).run(None, feeds)
        builder = OnnxLightGraphBuilder(model)
        optimized = builder.to_onnx(optimize=True).proto
        got = ReferenceEvaluator(optimized).run(None, feeds)
        if len(got) != len(expected):
            raise AssertionError(f"seed={seed}: unexpected number of outputs.")
        diff = max(
            _output_difference(e, g, seed, i) for i, (e, g) in enumerate(zip(expected, got))
        )
        if not diff <= atol:
            raise AssertionError(f"seed={seed}: discrepancies {diff} > {atol}.")
        results[seed] = diff
    return results


def fuzz_function(seed: int = 0, n_nodes: int = 8, n_inputs: int = 2):
    """
    Builds a random numpy function made of elementwise operators.

    :param seed: seed of the random generator
    :param n_nodes: number of random operations
    :param n_inputs: number of inputs
    :return: a function taking *n_inputs* arrays, it works on numpy arrays
        and on the tracing proxies used by :func:`yobx.to_onnx`

    Returns:
        The random function.
    """
    if n_nodes < 1 or n_inputs < 1:
        raise ValueError(f"n_nodes={n_nodes} and n_inputs={n_inputs} must be positive.")
    rnd = numpy.random.RandomState(seed)
    unary = (numpy.negative, numpy.absolute, numpy.tanh)
    binary = (numpy.add, numpy.subtract, numpy.multiply, numpy.maximum, numpy.minimum)
    steps: list[tuple[numpy.ufunc, tuple[int, ...]]] = []
    for i in range(n_nodes):
        available = n_inputs + i
        if rnd.randint(2) == 0:
            steps.append((unary[rnd.randint(len(unary))], (rnd.randint(available),)))
        else:
            function = binary[rnd.randint(len(binary))]
            steps.append((function, (rnd.randint(available), rnd.randint(available))))

    def fuzzed(*inputs):
        values = list(inputs)
        for function, indices in steps:
            values.append(function(*[values[i] for i in indices]))
        return values[-1]

    return fuzzed


def fuzz_to_onnx(
    seeds: Optional[List[int]] = None,
    atol: float = 1e-5,
    n_nodes: int = 8,
    n_inputs: int = 2,
    shape=(3, 4),
    **to_onnx_kwargs,
) -> Dict[int, float]:
    """
    Checks that :func:`yobx.to_onnx` converts random numpy functions correctly.

    :param seeds: seeds to try, ``range(10)`` by default
    :param atol: absolute tolerance
    :param n_nodes: number of random operations
    :param n_inputs: number of inputs
    :param shape: shape of every input
    :param to_onnx_kwargs: options forwarded to :func:`yobx.to_onnx`
        (``target_opset``, ``dynamic_shapes``, ``large_model``,
        ``return_optimize_report``, ...)
    :return: maximum absolute discrepancy for every seed

    Returns:
        The maximum absolute discrepancy for every seed.
    """
    from onnx_light.onnx.reference import ReferenceEvaluator
    from ..convert import to_onnx

    results: Dict[int, float] = {}
    for seed in seeds if seeds is not None else range(10):
        function = fuzz_function(seed, n_nodes=n_nodes, n_inputs=n_inputs)
        rnd = numpy.random.RandomState(seed)
        inputs = tuple(
            numpy.asarray(rnd.randn(*shape), dtype=numpy.float32) for _ in range(n_inputs)
        )
        artifact = to_onnx(function, inputs, **to_onnx_kwargs)
        feeds = {i.name: x for i, x in zip(artifact.proto.graph.input, inputs)}
        got = ReferenceEvaluator(artifact.proto).run(None, feeds)
        if len(got) != 1:
            raise AssertionError(f"seed={seed}: expected one output, got {len(got)}.")
        diff = _output_difference(numpy.asarray(function(*inputs)), got[0], seed, 0)
        if not diff <= atol:
            raise AssertionError(f"seed={seed}: discrepancies {diff} > {atol}.")
        results[seed] = diff
    return results
