"""
.. _l-plot-mermaid-graph:

ONNX Graph Visualization with to_mermaid
==========================================

:func:`to_mermaid <yobx.helpers.mermaid_helper.to_mermaid>` converts an
:class:`onnx.ModelProto` into a `Mermaid <https://mermaid.js.org/>`_
``flowchart TD`` string that can be rendered by any Mermaid-compatible viewer
(e.g. GitHub Markdown, the Mermaid live editor, or Sphinx with the
``sphinxcontrib-mermaid`` extension).

The function:

* assigns different CSS classes to different node kinds:

  .. mermaid::

      flowchart LR
          i(["input"]):::onnxInput --> o["operator"]:::onnxOp
          w[("initializer")]:::onnxInitializer --> o
          o --> r(["output"]):::onnxOutput
          classDef onnxInput fill:#cde4ff,stroke:#3a6ea5,color:#000;
          classDef onnxOutput fill:#ffe1b3,stroke:#a35a00,color:#000;
          classDef onnxInitializer fill:#eeeeee,stroke:#888,color:#000;
          classDef onnxOp fill:#d4ecd4,stroke:#3a8c3a,color:#000;

* inlines small scalar constants and 1-D initializers whose length is ≤ 9
  directly onto the node label so the graph stays compact,
* uses onnx-light's native shape inference
  to annotate every edge with its inferred dtype and shape (when available),
* handles ``Scan`` / ``Loop`` / ``If`` sub-graphs by drawing dotted edges for
  outer-scope values consumed by the sub-graph.

The output is a plain Mermaid string; it can be embedded directly in Markdown
or saved to a ``.mmd`` file.
"""

import html
import numpy as np
from yobx._onnx_shim import onnx
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from IPython.display import HTML
from yobx.helpers.mermaid_helper import to_mermaid

TFLOAT = onnx.TensorProto.FLOAT

# %%
# Build a small model
# --------------------
#
# The graph performs the following operations:
#
# 1. ``Add(X, Y)``  — element-wise sum with shape ``(batch, seq, d)``.
# 2. ``MatMul(added, W)``  — project the last dimension to ``d//2``.
# 3. ``Relu(Z)``  — element-wise ReLU activation.

model = oh.make_model(
    oh.make_graph(
        [
            oh.make_node("Add", ["X", "Y"], ["added"]),
            oh.make_node("MatMul", ["added", "W"], ["mm"]),
            oh.make_node("Relu", ["mm"], ["Z"]),
        ],
        "add_matmul_relu",
        [
            oh.make_tensor_value_info("X", TFLOAT, ["batch", "seq", 4]),
            oh.make_tensor_value_info("Y", TFLOAT, ["batch", "seq", 4]),
        ],
        [oh.make_tensor_value_info("Z", TFLOAT, ["batch", "seq", 2])],
        [onh.from_array(np.random.randn(4, 2).astype(np.float32), name="W")],
    ),
    opset_imports=[oh.make_opsetid("", 18)],
    ir_version=10,
)

# %%
# Convert to Mermaid
# -------------------
#

mermaid_src = to_mermaid(model)
print(mermaid_src)

# %%
# Display the graph
# ------------------
#
# The Mermaid source is embedded in an element with the class ``mermaid``,
# the documentation renders it in the browser with Mermaid.js.
# :func:`yobx.doc.draw_graph_mermaid` converts it into an SVG or PNG file
# through the ``mermaid.ink`` online service.

HTML(f'<pre class="mermaid">{html.escape(mermaid_src)}</pre>')
