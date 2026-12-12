"""
.. _l-plot-shape-expressions:

Expressions in Shape Computation
=================================

When an ONNX model contains dynamic (unknown) input dimensions,
``onnx_light.onnx_core.shape_inference.ShapesContext``
represents every output dimension as either a plain integer or a symbolic
string expression built from the names of the input dimensions.

This example walks through several common patterns:

* **Concat** — adds dimension names to produce ``"seq1+seq2"``
* **Reshape with -1** — uses exact division to produce ``"c/:2"``
* **Split** — introduces ceiling-division via ``(dim+n-1)//n``
* **Automatic simplification** — ``d + f - f`` → ``d``, ``2*x//2`` → ``x``
* **Evaluation** — resolving symbolic shapes to concrete integers once the
  actual dimension values are known

How it works
------------

``ShapesContext``
uses the native onnx-light shape inference engine. When a dimension cannot be
expressed as a plain integer, it is stored as a symbolic expression
(e.g. ``"seq1+seq2"``, ``"c/:2"``). The onnx-light expression engine
cancels identical sub-expressions (``d + f - f`` → ``d``) and folds constants
(``2 * seq // 2`` → ``seq``).
Once the actual input sizes are available at runtime, every symbolic
dimension can be resolved to an integer by
``onnx_light.onnx_core.expressions.evaluate_expression``.

For a deeper description of the design, see the
:ref:`native shape inference design page <l-design-shape>`.

See also
--------

* ``onnx_light.onnx_core.shape_inference`` — native inference implementation
* ``onnx_light.onnx_core.expressions`` — expression simplification and evaluation
"""

# %%
# Concat: summing two dynamic dimensions
# ----------------------------------------
#
# When two tensors are concatenated along a dynamic axis, the output
# dimension is the sum of the two input dimensions.  Because both
# ``seq1`` and ``seq2`` are unknown at graph-construction time, the result
# is the symbolic expression ``"seq1+seq2"``.

from yobx._onnx_shim import onnx
import numpy as np
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx_core.expressions import evaluate_expression, simplify_expression
from onnx_light.onnx_core.shape_inference import ShapesContext

TFLOAT = onnx.TensorProto.FLOAT

model = oh.make_model(
    oh.make_graph(
        [oh.make_node("Concat", ["X", "Y"], ["Z"], axis=1)],
        "concat_graph",
        [
            oh.make_tensor_value_info("X", TFLOAT, ["batch", "seq1"]),
            oh.make_tensor_value_info("Y", TFLOAT, ["batch", "seq2"]),
        ],
        [oh.make_tensor_value_info("Z", TFLOAT, [None, None])],
    ),
    opset_imports=[oh.make_opsetid("", 18)],
    ir_version=10,
)

builder = ShapesContext()
builder.compute_shape_model(model)

print("shape of X :", builder.get("X").shape.dims())
print("shape of Y :", builder.get("Y").shape.dims())
print("shape of Z :", builder.get("Z").shape.dims())

# %%
# Evaluating symbolic shapes with concrete values
# ------------------------------------------------
#
# Once we know the actual sizes of the input dimensions we can resolve
# every symbolic dimension to an integer with ``evaluate_expression``.

context = dict(batch=2, seq1=5, seq2=7)
print(
    "concrete shape of Z:",
    tuple(
        evaluate_expression(dim, context) if isinstance(dim, str) else dim
        for dim in builder.get("Z").shape.dims()
    ),
)

# %%
# Reshape: exact division expressions
# -------------------------------------
#
# A ``Reshape`` node that halves a dynamic dimension produces the
# symbolic expression ``"c/:2"``. The ``-1`` sentinel in the target
# shape is resolved to an exact quotient: ``c`` must be divisible by 2.


model_reshape = oh.make_model(
    oh.make_graph(
        [oh.make_node("Reshape", ["X", "shape"], ["Xr"])],
        "reshape_graph",
        [oh.make_tensor_value_info("X", TFLOAT, ["a", "b", "c"])],
        [oh.make_tensor_value_info("Xr", TFLOAT, [None, None, None, None])],
        [onh.from_array(np.array([0, 0, 2, -1], dtype=np.int64), name="shape")],
    ),
    opset_imports=[oh.make_opsetid("", 18)],
    ir_version=10,
)

builder_reshape = ShapesContext()
builder_reshape.compute_shape_model(model_reshape)

print("shape of X  :", builder_reshape.get("X").shape.dims())
print("shape of Xr :", builder_reshape.get("Xr").shape.dims())

# %%
# Split: ceiling-division expressions
# -------------------------------------
#
# ``Split`` with ``num_outputs=2`` and no explicit ``split`` attribute
# divides the axis dimension as evenly as possible.  When the dimension is
# odd the two halves differ by one, which is captured by the expression
# ``(1+b+c)//2`` for the first output and ``(b+c)//2`` for the second.

model_split = oh.make_model(
    oh.make_graph(
        [
            oh.make_node("Concat", ["X", "Y"], ["xy"], axis=1),
            oh.make_node("Split", ["xy"], ["S1", "S2"], axis=1, num_outputs=2),
        ],
        "split_graph",
        [
            oh.make_tensor_value_info("X", TFLOAT, ["a", "b"]),
            oh.make_tensor_value_info("Y", TFLOAT, ["a", "c"]),
        ],
        [
            oh.make_tensor_value_info("S1", TFLOAT, [None, None]),
            oh.make_tensor_value_info("S2", TFLOAT, [None, None]),
        ],
    ),
    opset_imports=[oh.make_opsetid("", 18)],
    ir_version=10,
)

builder_split = ShapesContext()
builder_split.compute_shape_model(model_split)

print("shape of xy :", builder_split.get("xy").shape.dims())
print("shape of S1 :", builder_split.get("S1").shape.dims())
print("shape of S2 :", builder_split.get("S2").shape.dims())

context_split = dict(a=3, b=4, c=6)
for name in ("S1", "S2"):
    print(
        f"concrete shape of {name}:",
        tuple(
            evaluate_expression(dim, context_split) if isinstance(dim, str) else dim
            for dim in builder_split.get(name).shape.dims()
        ),
    )

# %%
# Automatic expression simplification
# -------------------------------------
#
# Before storing a symbolic dimension,
# ``onnx_light.onnx_core.expressions.simplify_expression``
# reduces the expression to its simplest equivalent form.


examples = [
    "d + f - f",  # cancellation → d
    "2 * seq // 2",  # multiplication and floor-division cancel → seq
    "1024 * a // 2",  # partial fold → 512*a
    "b + a",  # terms are sorted → a+b
]

for expr in examples:
    print(f"  simplify({expr!r:20s}) = {simplify_expression(expr)!r}")

# %%
# Plot: symbolic shape expressions summary
# -----------------------------------------
#
# The table below collects all of the symbolic shape expressions computed in
# this example and their simplified forms side-by-side.

import matplotlib.pyplot as plt  # noqa: E402

rows = [
    ["Concat (Z, axis=1)", "('batch', 'seq1+seq2')"],
    ["Reshape (Xr)", "('a', 'b', 2, 'c/:2')"],
    ["Split S1", "('a', '(1+b+c)//2')"],
    ["Split S2", "('a', '(b+c)//2')"],
]
simplify_rows = [[expr, simplify_expression(expr)] for expr in examples]

fig, axes = plt.subplots(1, 2, figsize=(10, 3))

# Left table: symbolic shapes per operation
ax = axes[0]
ax.axis("off")
tbl = ax.table(
    cellText=rows,
    colLabels=["Operation / output", "Symbolic shape"],
    loc="center",
    cellLoc="left",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.auto_set_column_width([0, 1])
for col in range(2):
    tbl[0, col].set_facecolor("#4c72b0")
    tbl[0, col].set_text_props(color="white", fontweight="bold")
ax.set_title("Symbolic shapes by operation", fontsize=9, pad=6)

# Right table: simplification examples
ax2 = axes[1]
ax2.axis("off")
tbl2 = ax2.table(
    cellText=simplify_rows,
    colLabels=["Input expression", "Simplified"],
    loc="center",
    cellLoc="left",
)
tbl2.auto_set_font_size(False)
tbl2.set_fontsize(8)
tbl2.auto_set_column_width([0, 1])
for col in range(2):
    tbl2[0, col].set_facecolor("#dd8452")
    tbl2[0, col].set_text_props(color="white", fontweight="bold")
ax2.set_title("Expression simplification", fontsize=9, pad=6)

plt.suptitle("Shape expression examples", fontsize=10)
plt.tight_layout()
plt.show()
