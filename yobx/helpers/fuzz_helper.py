"""Generates random models to fuzz graph building and optimization."""

from typing import Dict, List, Optional

import numpy

UNARY_OPERATORS = ("Neg", "Abs", "Relu", "Sigmoid", "Tanh", "Identity")
BINARY_OPERATORS = ("Add", "Sub", "Mul", "Max", "Min")


def fuzz_model(
    seed: int = 0, n_nodes: int = 8, n_inputs: int = 2, opset: int = 21, shape=(3, 4)
):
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
    feeds = {f"X{i}": rnd.randn(*shape).astype(numpy.float32) for i in range(n_inputs)}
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
        diff = max(float(numpy.abs(e - g).max()) for e, g in zip(expected, got))
        if not diff <= atol:
            raise AssertionError(f"seed={seed}: discrepancies {diff} > {atol}.")
        results[seed] = diff
    return results
