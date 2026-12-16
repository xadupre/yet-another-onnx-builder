"""
.. _l-plot-sklearn-compare-builders:

Comparing ONNX graph builders for scikit-learn
==============================================

:func:`yobx.sklearn.to_onnx` uses :epkg:`onnx-light` by default. The
``builder_cls`` argument lets the same converters build a graph with
:epkg:`onnxscript` or :epkg:`spox` instead.

The native builder needs no extra packages beyond the scikit-learn setup.
To run all three exports, install the optional backends as well:

.. code-block:: bash

    python -m pip install onnx onnxscript spox

This example skips an optional backend if its packages are not installed.
"""

from importlib.util import find_spec

import numpy as np
import onnxruntime
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from yobx.builder.onnxscript import OnnxScriptGraphBuilder
from yobx.builder.spox import SpoxGraphBuilder
from yobx.sklearn import SklearnOnnxLightGraphBuilder, to_onnx

# %%
# Train one pipeline
# ------------------
#
# Fit the pipeline once, then use the same sample input, opset, and test data
# for every export.

rng = np.random.default_rng(0)
X_train = rng.standard_normal((80, 4)).astype(np.float32)
y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(np.int64)
pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)

X_test = rng.standard_normal((20, 4)).astype(np.float32)
expected_labels = pipeline.predict(X_test)
expected_probabilities = pipeline.predict_proba(X_test)

# %%
# Export and compare predictions
# -----------------------------
#
# Passing ``SklearnOnnxLightGraphBuilder`` explicitly is equivalent to leaving
# ``builder_cls`` unspecified. The optional builders change how the graph is
# constructed, not how the exported model is run. The operator lists need not
# be identical: compare the labels and probabilities rather than the graphs.

for backend, builder_cls in (
    ("onnx-light", SklearnOnnxLightGraphBuilder),
    ("onnxscript", OnnxScriptGraphBuilder),
    ("spox", SpoxGraphBuilder),
):
    if backend != "onnx-light" and (find_spec("onnx") is None or find_spec(backend) is None):
        print(f"{backend}: skipped (install onnx and {backend} to enable it)")
        continue

    artifact = to_onnx(
        pipeline, (X_train[:1],), input_names=["X"], target_opset=21, builder_cls=builder_cls
    )
    model = artifact.get_proto()
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    labels, probabilities = session.run(None, {"X": X_test})
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-5, atol=1e-6)
    print(f"{backend}: {[node.op_type for node in model.graph.node]}")
    print("  Labels and probabilities match scikit-learn.")
