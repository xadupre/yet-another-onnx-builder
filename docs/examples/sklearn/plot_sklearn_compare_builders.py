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

from collections import Counter
from importlib.util import find_spec

import numpy as np
import onnxruntime
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import Normalizer, StandardScaler

from yobx.builder.onnxscript import OnnxScriptGraphBuilder
from yobx.builder.spox import SpoxGraphBuilder
from yobx.sklearn import SklearnOnnxLightGraphBuilder, to_onnx

# %%
# Train a branching pipeline
# --------------------------
#
# A :class:`~sklearn.pipeline.FeatureUnion` sends the same input down two
# branches: one standardizes the features and projects them with PCA, while
# the other normalizes each row. Logistic regression uses the concatenated
# features from both branches.

rng = np.random.default_rng(0)
X_train = rng.standard_normal((80, 4)).astype(np.float32)
y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(np.int64)
features = make_union(make_pipeline(StandardScaler(), PCA(n_components=2)), Normalizer())
pipeline = make_pipeline(features, LogisticRegression()).fit(X_train, y_train)

X_test = rng.standard_normal((20, 4)).astype(np.float32)
expected_labels = pipeline.predict(X_test)
expected_probabilities = pipeline.predict_proba(X_test)

# %%
# Compare node counts and predictions
# -----------------------------------
#
# Passing ``SklearnOnnxLightGraphBuilder`` explicitly is equivalent to leaving
# ``builder_cls`` unspecified. Each export uses the same fitted pipeline,
# sample input, and opset. Count nodes by operator in each exported graph, then
# check that the different graphs produce the same labels and probabilities.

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
    node_counts = Counter((node.domain or "ai.onnx", node.op_type) for node in model.graph.node)
    print(f"\n{backend}: {sum(node_counts.values())} nodes")
    for (domain, op_type), count in sorted(node_counts.items()):
        print(f"  {domain}::{op_type}: {count}")
    print("  Labels and probabilities match scikit-learn.")
