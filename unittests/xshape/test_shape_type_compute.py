import unittest
import numpy as np
from onnx_light import onnx
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from yobx.ext_test_case import ExtTestCase
from yobx.xshape import ShapeBuilder, NativeShapeInference
from yobx.xshape.shape_type_compute import (
    broadcast_shape,
    set_type_shape_binary_op,
    set_type_shape_matmul,
    set_type_shape_reduce_op,
    set_type_shape_reshape,
    set_type_shape_unary_op,
)

TFLOAT = onnx.TensorProto.FLOAT
TFLOAT16 = onnx.TensorProto.FLOAT16
TDOUBLE = onnx.TensorProto.DOUBLE
TINT64 = onnx.TensorProto.INT64
TBOOL = onnx.TensorProto.BOOL
TCOMPLEX64 = onnx.TensorProto.COMPLEX64
TCOMPLEX128 = onnx.TensorProto.COMPLEX128

_mkv_ = oh.make_tensor_value_info


def _make_model(nodes, inputs, outputs, initializers=None, opset=18):
    return oh.make_model(
        oh.make_graph(nodes, "test", inputs, outputs, initializers or []),
        opset_imports=[oh.make_opsetid("", opset)],
        ir_version=10,
    )


class _MockShapeBuilder(ShapeBuilder):
    """Minimal ShapeBuilder for unit-testing shape functions without torch."""

    def __init__(self):
        self._types = {}
        self._shapes = {}
        self._ranks = {}
        self._devices = {}
        self._debug_shape_missing = False

    def get_type(self, name):
        return self._types[name]

    def set_type(self, name, t):
        self._types[name] = t

    def has_type(self, name):
        return name in self._types

    def get_shape(self, name):
        return self._shapes[name]

    def set_shape(self, name, shape, allow_zero=False):
        self._shapes[name] = shape

    def has_shape(self, name):
        return name in self._shapes

    def get_rank(self, name):
        return self._ranks.get(name, len(self._shapes[name]) if name in self._shapes else None)

    def set_rank(self, name, rank):
        self._ranks[name] = rank

    def has_rank(self, name):
        return name in self._ranks or name in self._shapes

    def has_device(self, name):
        return name in self._devices

    def get_device(self, name):
        return self._devices[name]

    def set_device(self, name, d):
        self._devices[name] = d

    def get_debug_msg(self):
        return ""

    def register_constraint_dimension(self, d, v):
        pass

    @property
    def input_names(self):
        return []

    @property
    def output_names(self):
        return []


class TestShapeTypeCompute(ExtTestCase):
    # ------------------------------------------------------------------
    # broadcast_shape (already tested, kept for completeness)
    # ------------------------------------------------------------------

    def test_broadcast_shape_equal(self):
        self.assertEqual(broadcast_shape((3, 4), (3, 4)), (3, 4))

    def test_broadcast_shape_empty_first(self):
        self.assertEqual(broadcast_shape((), (3, 4)), (3, 4))

    def test_broadcast_shape_empty_second(self):
        self.assertEqual(broadcast_shape((3, 4), ()), (3, 4))

    def test_broadcast_shape_scalar_first(self):
        self.assertEqual(broadcast_shape((1,), (3, 4)), (3, 4))

    def test_broadcast_shape_scalar_second(self):
        self.assertEqual(broadcast_shape((3, 4), (1,)), (3, 4))

    def test_broadcast_shape_extend_rank(self):
        # (4,) broadcasts to (3, 4)
        self.assertEqual(broadcast_shape((4,), (3, 4)), (3, 4))

    def test_broadcast_shape_with_ones(self):
        self.assertEqual(broadcast_shape((1, 4), (3, 1)), (3, 4))

    def test_broadcast_shape_dynamic(self):
        result = broadcast_shape((1, "seq"), ("batch", "seq"))
        self.assertEqual(result, ("batch", "seq"))

    def test_broadcast_shape_zero(self):
        result = broadcast_shape((0, 4), (3, 4))
        self.assertEqual(result, (0, 4))

    def test_broadcast_shape_dynamic_both(self):
        result = broadcast_shape(("a", "b"), ("a", "b"))
        self.assertEqual(result, ("a", "b"))

    def test_broadcast_shape_int_overrides_one(self):
        # int=5 vs int=1 => 5
        self.assertEqual(broadcast_shape((5,), (1,)), (5,))
        self.assertEqual(broadcast_shape((1,), (5,)), (5,))

    def test_broadcast_shape_registers_constraint_str_vs_int(self):
        # When a symbolic dimension meets a non-1 integer, the integer wins
        # and a constraint is registered: symbolic_dim = concrete_int.
        # Here (64,) is right-aligned with ("batch", "d_model"):
        #   batch vs 1  -> batch (1 broadcasts to anything)
        #   d_model vs 64 -> 64 (concrete int wins), constraint d_model=64 recorded
        b = NativeShapeInference()
        result = broadcast_shape(("batch", "d_model"), (64,), graph_builder=b)
        self.assertEqual(result, ("batch", 64))
        constraints = b.get_registered_constraints()
        self.assertIn("d_model", constraints)
        self.assertIn(64, constraints["d_model"])

    def test_broadcast_shape_registers_constraint_int_vs_str(self):
        # Same scenario but concrete integer is in the first shape.
        b = NativeShapeInference()
        result = broadcast_shape((64,), ("batch", "d_model"), graph_builder=b)
        self.assertEqual(result, ("batch", 64))
        constraints = b.get_registered_constraints()
        self.assertIn("d_model", constraints)
        self.assertIn(64, constraints["d_model"])

    def test_broadcast_shape_no_constraint_when_int_is_one(self):
        # A concrete dimension of 1 broadcasts to the symbolic dimension;
        # no constraint should be registered in this case.
        b = NativeShapeInference()
        result = broadcast_shape(("batch", "seq"), (1, 1), graph_builder=b)
        self.assertEqual(result, ("batch", "seq"))
        self.assertEqual(b.get_registered_constraints(), {})

    def test_broadcast_shape_without_graph_builder_no_constraint_stored(self):
        # When no graph_builder is provided, the result is still correct but
        # no constraint object is available for inspection.
        result = broadcast_shape(("batch", "d_model"), (64,))
        self.assertEqual(result, ("batch", 64))

    def test_broadcast_shape_constraint_propagated_through_model(self):
        # Full end-to-end: broadcast a symbolic-shaped input against a
        # constant bias; verify both the output shape and the constraint.
        import onnx_light.onnx.numpy_helper as onh

        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Add", ["X", "bias"], ["Z"])],
                "graph",
                [oh.make_tensor_value_info("X", TFLOAT, ["batch", "d_model"])],
                [oh.make_tensor_value_info("Z", TFLOAT, [None, None])],
                [onh.from_array(np.zeros((64,), dtype=np.float32), name="bias")],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )
        b = NativeShapeInference()
        b.run_model(model)
        # The concrete size 64 wins over the symbolic "d_model".
        self.assertEqual(b.get_shape("Z"), ("batch", 64))
        # Broadcasting also allows d_model=1, so equality must not be invented.
        constraints = b.get_registered_constraints()
        self.assertEqual(constraints, {})
        self.assertEqual(b.get_shape("X"), ("batch", "d_model"))

    # ------------------------------------------------------------------
    # set_type_shape_reshape
    # ------------------------------------------------------------------

    def test_set_type_shape_reshape_static(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        set_type_shape_reshape(b, "Y", "X", (2, 6))
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (2, 6))

    def test_set_type_shape_reshape_with_neg1(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        set_type_shape_reshape(b, "Y", "X", (6, -1))
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (6, 2))

    def test_set_type_shape_reshape_dynamic(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", ("a", "b"))
        # new_shape with string dimensions — only rank is set
        set_type_shape_reshape(b, "Y", "X", ("a", "b", 1))
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_rank("Y"), 3)

    def test_set_type_shape_reshape_new_shape_string_with_known_shape(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        # new_shape is a string and its shape is known: shape=(3,) → rank set to 3
        b.set_shape("shape_tensor", (3,))
        set_type_shape_reshape(b, "Y", "X", "shape_tensor")
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_rank("Y"), 3)

    def test_set_type_shape_reshape_new_shape_string_without_known_shape(self):
        b = _MockShapeBuilder()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        # new_shape is a string but its shape is not registered → no rank/shape set
        set_type_shape_reshape(b, "Y", "X", "unknown_shape_tensor")
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertFalse(b.has_shape("Y"))
        self.assertFalse(b.has_rank("Y"))

    def test_set_type_shape_reshape_dynamic_input_neg1(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", ("N",))
        # 1-D input with one dynamic dim; reshape(-1, 1) → the -1 should be propagated
        set_type_shape_reshape(b, "Y", "X", (-1, 1))
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), ("N", 1))

    def test_set_type_shape_reshape_dynamic_input_neg1_fallback(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", ("N", "M"))
        # 2-D input with two dynamic dims; cannot resolve -1 → only rank set
        set_type_shape_reshape(b, "Y", "X", (-1, 3))
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_rank("Y"), 2)

    # ------------------------------------------------------------------
    # set_type_shape_unary_op
    # ------------------------------------------------------------------

    def test_set_type_shape_unary_op_with_shape(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        set_type_shape_unary_op(b, "Y", "X")
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_set_type_shape_unary_op_rank_only(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_rank("X", 2)
        set_type_shape_unary_op(b, "Y", "X")
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_rank("Y"), 2)

    def test_set_type_shape_unary_op_explicit_itype(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        set_type_shape_unary_op(b, "Y", "X", itype=TINT64)
        self.assertEqual(b.get_type("Y"), TINT64)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    # ------------------------------------------------------------------
    # set_type_shape_unary_op_abs
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # LogSoftmax shape compute
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_binary_op
    # ------------------------------------------------------------------

    def test_set_type_shape_binary_op_same_shape(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        b.set_type("Y", TFLOAT)
        b.set_shape("Y", (3, 4))
        set_type_shape_binary_op(b, "Z", "X", "Y")
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 4))

    def test_set_type_shape_binary_op_broadcast(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        b.set_type("Y", TFLOAT)
        b.set_shape("Y", (1, 4))
        set_type_shape_binary_op(b, "Z", "X", "Y")
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 4))

    def test_set_type_shape_binary_op_cmp(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        b.set_type("Y", TFLOAT)
        b.set_shape("Y", (3, 4))
        set_type_shape_binary_op(b, "Z", "X", "Y", cmp_op=True)
        self.assertEqual(b.get_type("Z"), TBOOL)
        self.assertEqual(b.get_shape("Z"), (3, 4))

    def test_set_type_shape_binary_op_explicit_itype(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        b.set_type("Y", TFLOAT)
        b.set_shape("Y", (3, 4))
        set_type_shape_binary_op(b, "Z", "X", "Y", itype=TINT64)
        self.assertEqual(b.get_type("Z"), TINT64)

    def test_set_type_shape_binary_op_rank_only(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_rank("X", 3)
        b.set_type("Y", TFLOAT)
        b.set_rank("Y", 2)
        set_type_shape_binary_op(b, "Z", "X", "Y")
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_rank("Z"), 3)

    # ------------------------------------------------------------------
    # set_type_shape_matmul
    # ------------------------------------------------------------------

    def test_set_type_shape_matmul_2d(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4))
        b.set_type("Y", TFLOAT)
        b.set_shape("Y", (4, 5))
        result = set_type_shape_matmul(b, "Z", "X", "Y")
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 5))
        self.assertEqual(result, (3, 5))

    def test_set_type_shape_matmul_batched(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (2, 3, 4))
        b.set_type("Y", TFLOAT)
        b.set_shape("Y", (2, 4, 5))
        set_type_shape_matmul(b, "Z", "X", "Y")
        self.assertEqual(b.get_shape("Z"), (2, 3, 5))

    def test_set_type_shape_matmul_1d(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (4,))
        b.set_type("Y", TFLOAT)
        b.set_shape("Y", (4,))
        set_type_shape_matmul(b, "Z", "X", "Y")
        self.assertEqual(b.get_shape("Z"), tuple())

    def test_set_type_shape_matmul_rank_only(self):
        b = _MockShapeBuilder()
        b.set_type("X", TFLOAT)
        b.set_rank("X", 3)
        b.set_type("Y", TFLOAT)
        b.set_rank("Y", 3)
        set_type_shape_matmul(b, "Z", "X", "Y")
        self.assertEqual(b.get_rank("Z"), 3)

    # ------------------------------------------------------------------
    # set_type_shape_gemm
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_reduce_op
    # ------------------------------------------------------------------

    def test_set_type_shape_reduce_op_keepdim(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4, 5))
        set_type_shape_reduce_op(b, "Y", "X", keepdim=1, axes=(1,))
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 1, 5))

    def test_set_type_shape_reduce_op_no_keepdim(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4, 5))
        set_type_shape_reduce_op(b, "Y", "X", keepdim=0, axes=(1,))
        self.assertEqual(b.get_shape("Y"), (3, 5))

    def test_set_type_shape_reduce_op_no_axes(self):
        b = NativeShapeInference()
        b.set_type("X", TFLOAT)
        b.set_shape("X", (3, 4, 5))
        set_type_shape_reduce_op(b, "Y", "X", keepdim=1, axes=None)
        self.assertEqual(b.get_shape("Y"), (1, 1, 1))

    def test_set_type_shape_reduce_op_rank_only(self):
        b = _MockShapeBuilder()
        b.set_type("X", TFLOAT)
        b.set_rank("X", 3)
        set_type_shape_reduce_op(b, "Y", "X", keepdim=1, axes=(0,))
        self.assertEqual(b.get_rank("Y"), 3)

    # ------------------------------------------------------------------
    # set_shape_type_op_any_* via ONNX models
    # ------------------------------------------------------------------

    def test_op_batch_normalization(self):
        model = _make_model(
            [oh.make_node("BatchNormalization", ["X", "sc", "bi", "mn", "vr"], ["Y"])],
            [_mkv_("X", TFLOAT, [2, 3, 4])],
            [_mkv_("Y", TFLOAT, [2, 3, 4])],
            [
                onh.from_array(np.ones(3, dtype=np.float32), name="sc"),
                onh.from_array(np.zeros(3, dtype=np.float32), name="bi"),
                onh.from_array(np.zeros(3, dtype=np.float32), name="mn"),
                onh.from_array(np.ones(3, dtype=np.float32), name="vr"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (2, 3, 4))

    def test_op_layer_normalization(self):
        model = _make_model(
            [oh.make_node("LayerNormalization", ["X", "sc", "bi"], ["Y"])],
            [_mkv_("X", TFLOAT, [2, 3, 4])],
            [_mkv_("Y", TFLOAT, [2, 3, 4])],
            [
                onh.from_array(np.ones(4, dtype=np.float32), name="sc"),
                onh.from_array(np.zeros(4, dtype=np.float32), name="bi"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (2, 3, 4))

    def test_op_instance_normalization(self):
        model = _make_model(
            [oh.make_node("InstanceNormalization", ["X", "sc", "bi"], ["Y"])],
            [_mkv_("X", TFLOAT, [2, 3, 4])],
            [_mkv_("Y", TFLOAT, [2, 3, 4])],
            [
                onh.from_array(np.ones(3, dtype=np.float32), name="sc"),
                onh.from_array(np.zeros(3, dtype=np.float32), name="bi"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (2, 3, 4))

    def test_op_lp_normalization(self):
        model = _make_model(
            [oh.make_node("LpNormalization", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [2, 3, 4])],
            [_mkv_("Y", TFLOAT, [2, 3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (2, 3, 4))

    def test_op_cast(self):
        model = _make_model(
            [oh.make_node("Cast", ["X"], ["Y"], to=TINT64)],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TINT64, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TINT64)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_compress(self):
        model = _make_model(
            [oh.make_node("Compress", ["X", "cond"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("cond", TBOOL, [3])],
            [_mkv_("Y", TFLOAT, [None, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        # No axis: input is flattened, output is 1-D with unknown size
        self.assertEqual(b.get_rank("Y"), 1)

    def test_op_compress_axis0(self):
        model = _make_model(
            [oh.make_node("Compress", ["X", "cond"], ["Y"], axis=0)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("cond", TBOOL, [3])],
            [_mkv_("Y", TFLOAT, [None, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        # axis=0: same rank, axis dim is unknown, other dims preserved
        self.assertEqual(b.get_rank("Y"), 2)
        shape = b.get_shape("Y")
        self.assertIsInstance(shape[0], str)
        self.assertEqual(shape[1], 4)

    def test_op_compress_axis1(self):
        model = _make_model(
            [oh.make_node("Compress", ["X", "cond"], ["Y"], axis=1)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("cond", TBOOL, [4])],
            [_mkv_("Y", TFLOAT, [3, None])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        # axis=1: same rank, axis dim is unknown, other dims preserved
        self.assertEqual(b.get_rank("Y"), 2)
        shape = b.get_shape("Y")
        self.assertEqual(shape[0], 3)
        self.assertIsInstance(shape[1], str)

    def test_op_concat(self):
        model = _make_model(
            [oh.make_node("Concat", ["X", "Y"], ["Z"], axis=0)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [2, 4])],
            [_mkv_("Z", TFLOAT, [5, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (5, 4))

    def test_op_conv(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 6, 6])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 6, 6))

    def test_op_max_pool(self):
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 6, 6])],
            [_mkv_("Y", TFLOAT, [1, 1, 5, 5])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 5, 5))

    def test_op_conv_stride2(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 3, 3])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 3, 3))

    def test_op_max_pool_stride2(self):
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 4, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 4, 4))

    def test_op_conv_auto_pad_same_upper(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2], auto_pad="SAME_UPPER")],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 4, 4])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 4, 4))

    def test_op_conv_auto_pad_same_lower(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2], auto_pad="SAME_LOWER")],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 4, 4])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 4, 4))

    def test_op_max_pool_ceil_mode(self):
        model = _make_model(
            [
                oh.make_node(
                    "MaxPool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1
                )
            ],
            [_mkv_("X", TFLOAT, [1, 1, 7, 7])],
            [_mkv_("Y", TFLOAT, [1, 1, 4, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 4, 4))

    def test_op_max_pool_two_outputs(self):
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y", "I"], kernel_shape=[2, 2], strides=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 6, 6])],
            [_mkv_("Y", TFLOAT, [1, 1, 3, 3]), _mkv_("I", TINT64, [1, 1, 3, 3])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, 3, 3))
        self.assertEqual(b.get_type("I"), TINT64)
        self.assertEqual(b.get_shape("I"), (1, 1, 3, 3))

    def test_op_conv_dynamic_auto_pad(self):
        # Dynamic input dimension with auto_pad triggers symbolic (conv_f3) output
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2], auto_pad="SAME_UPPER")],
            [_mkv_("X", TFLOAT, [1, 1, "N", 8])],
            [_mkv_("Y", TFLOAT, None)],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 1, "(1+N)//2", 4))
        self.assertEqual(b.evaluate_shape("Y", {"N": 7}), (1, 1, 4, 4))

    def test_op_max_pool_kernel_1_dynamic(self):
        # kernel_shape=1 with dynamic spatial dims triggers simplified formula branch
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[1, 1])],
            [_mkv_("X", TFLOAT, ["N", 1, "H", 8])],
            [_mkv_("Y", TFLOAT, None)],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), ("N", 1, "MaxPool(H,k=1,s=1,d=1,p=0+0,ceil=0)", 8))

    def test_op_gather(self):
        model = _make_model(
            [oh.make_node("Gather", ["X", "idx"], ["Y"], axis=0)],
            [_mkv_("X", TFLOAT, [5, 4]), _mkv_("idx", TINT64, [3])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_rank("Y"), 2)

    def test_op_gather_elements(self):
        model = _make_model(
            [oh.make_node("GatherElements", ["X", "idx"], ["Y"], axis=0)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("idx", TINT64, [2, 4])],
            [_mkv_("Y", TFLOAT, [2, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (2, 4))

    def test_op_gemm(self):
        model = _make_model(
            [oh.make_node("Gemm", ["X", "W"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 5])],
            [onh.from_array(np.ones((4, 5), dtype=np.float32), name="W")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 5))

    def test_op_einsum_matmul(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X", "Y"], ["Z"], equation="ij,jk->ik")],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [4, 5])],
            [_mkv_("Z", TFLOAT, [3, 5])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 5))

    def test_op_einsum_outer_product(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X", "Y"], ["Z"], equation="i,j->ij")],
            [_mkv_("X", TFLOAT, [3]), _mkv_("Y", TFLOAT, [4])],
            [_mkv_("Z", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 4))

    def test_op_einsum_reduce(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X"], ["Z"], equation="ij->i")],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Z", TFLOAT, [3])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3,))

    def test_op_einsum_batched_matmul(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X", "Y"], ["Z"], equation="...ij,...jk->...ik")],
            [_mkv_("X", TFLOAT, [2, 3, 4]), _mkv_("Y", TFLOAT, [2, 4, 5])],
            [_mkv_("Z", TFLOAT, [2, 3, 5])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (2, 3, 5))

    def test_op_matmul(self):
        model = _make_model(
            [oh.make_node("MatMul", ["X", "Y"], ["Z"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [4, 5])],
            [_mkv_("Z", TFLOAT, [3, 5])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 5))

    def test_op_non_zero(self):
        model = _make_model(
            [oh.make_node("NonZero", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TINT64, [2, None])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TINT64)
        # NonZero output shape: (rank_of_input, num_nonzero)
        self.assertEqual(b.get_shape("Y")[0], 2)

    def test_op_non_zero_no_rank(self):
        # When input rank is unknown, output is still always 2D
        model = _make_model(
            [oh.make_node("NonZero", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, None)],
            [_mkv_("Y", TINT64, None)],
        )
        b = NativeShapeInference()
        with self.assertRaisesRegex(ValueError, "unknown rank"):
            b.run_model(model)

    def test_op_pad(self):
        model = _make_model(
            [oh.make_node("Pad", ["X", "pads"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [5, 6])],
            [onh.from_array(np.array([1, 1, 1, 1], dtype=np.int64), name="pads")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (5, 6))

    def test_op_pad_with_axes(self):
        # Pad only axis 1 with [2, 3] using the optional axes input.
        model = _make_model(
            [oh.make_node("Pad", ["X", "pads", "", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 9])],
            [
                onh.from_array(np.array([2, 3], dtype=np.int64), name="pads"),
                onh.from_array(np.array([1], dtype=np.int64), name="axes"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 9))

    def test_op_range(self):
        model = _make_model(
            [oh.make_node("Range", ["start", "limit", "delta"], ["Y"])],
            [],
            [_mkv_("Y", TINT64, [None])],
            [
                onh.from_array(np.array(0, dtype=np.int64), name="start"),
                onh.from_array(np.array(5, dtype=np.int64), name="limit"),
                onh.from_array(np.array(1, dtype=np.int64), name="delta"),
            ],
        )
        # Use NativeShapeInference (which has unique_dimension_name) because
        # scalar INT64 constants are not treated as known shape values so
        # the dim is dynamic.
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TINT64)
        self.assertEqual(b.get_rank("Y"), 1)

    def test_op_range_known_values(self):
        """Range with known value shapes computes the exact output size."""
        model = _make_model(
            [oh.make_node("Range", ["start", "limit", "delta"], ["Y"])],
            [],
            [_mkv_("Y", TINT64, [None])],
            [
                onh.from_array(np.array(0, dtype=np.int64), name="start"),
                onh.from_array(np.array(5, dtype=np.int64), name="limit"),
                onh.from_array(np.array(1, dtype=np.int64), name="delta"),
            ],
        )
        b = NativeShapeInference()
        # Manually register value shapes so the range size can be computed.
        b._known_value_shape["start"] = 0
        b._known_value_shape["limit"] = 5
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TINT64)
        self.assertEqual(b.get_shape("Y"), (5,))

    def test_op_reduce_sum(self):
        model = _make_model(
            [oh.make_node("ReduceSum", ["X", "axes"], ["Y"], keepdims=1)],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 1])],
            [onh.from_array(np.array([1], dtype=np.int64), name="axes")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 1))

    def test_op_reshape(self):
        model = _make_model(
            [oh.make_node("Reshape", ["X", "shape"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [2, 6])],
            [onh.from_array(np.array([2, 6], dtype=np.int64), name="shape")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (2, 6))

    def test_op_expand(self):
        model = _make_model(
            [oh.make_node("Expand", ["X", "shape"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 1])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([3, 4], dtype=np.int64), name="shape")],
        )
        # NativeShapeInference has a 'torch' property needed by _make_node_set_type_shape_constant
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_expand_with_one(self):
        # value is not None and cst contains 1, so _apply_expand_to_shape is called
        model = _make_model(
            [oh.make_node("Expand", ["X", "shape"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 1])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([1, 4], dtype=np.int64), name="shape")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_resize_with_sizes(self):
        model = _make_model(
            [oh.make_node("Resize", ["X", "", "", "sizes"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 4, 5])],
            [_mkv_("Y", TFLOAT, [1, 3, 8, 10])],
            [onh.from_array(np.array([1, 3, 8, 10], dtype=np.int64), name="sizes")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 3, 8, 10))

    def test_op_resize_with_scales(self):
        model = _make_model(
            [oh.make_node("Resize", ["X", "", "scales"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 4, 5])],
            [_mkv_("Y", TFLOAT, [1, 3, 8, 10])],
            [onh.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name="scales")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 3, 8, 10))

    def test_op_sign(self):
        model = _make_model(
            [oh.make_node("Sign", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_slice(self):
        model = _make_model(
            [oh.make_node("Slice", ["X", "starts", "ends", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [5, 6])],
            [_mkv_("Y", TFLOAT, [None, None])],
            [
                onh.from_array(np.array([1], dtype=np.int64), name="starts"),
                onh.from_array(np.array([4], dtype=np.int64), name="ends"),
                onh.from_array(np.array([0], dtype=np.int64), name="axes"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 6))

    def test_op_slice_no_axes(self):
        # No axes input: default axis order applied
        model = _make_model(
            [oh.make_node("Slice", ["X", "starts", "ends"], ["Y"])],
            [_mkv_("X", TFLOAT, [10, 8])],
            [_mkv_("Y", TFLOAT, [None, None])],
            [
                onh.from_array(np.array([2, 1], dtype=np.int64), name="starts"),
                onh.from_array(np.array([7, 5], dtype=np.int64), name="ends"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_shape("Y"), (5, 4))

    def test_op_slice_with_step(self):
        # step=2 on axis 0
        model = _make_model(
            [oh.make_node("Slice", ["X", "starts", "ends", "axes", "steps"], ["Y"])],
            [_mkv_("X", TFLOAT, [10, 4])],
            [_mkv_("Y", TFLOAT, [None, None])],
            [
                onh.from_array(np.array([0], dtype=np.int64), name="starts"),
                onh.from_array(np.array([10], dtype=np.int64), name="ends"),
                onh.from_array(np.array([0], dtype=np.int64), name="axes"),
                onh.from_array(np.array([2], dtype=np.int64), name="steps"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_shape("Y"), (5, 4))

    def test_op_slice_int64max_end(self):
        # INT64_MAX as end means "slice to the end of the dimension"
        model = _make_model(
            [oh.make_node("Slice", ["X", "starts", "ends", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [5, 6])],
            [_mkv_("Y", TFLOAT, [None, None])],
            [
                onh.from_array(np.array([0], dtype=np.int64), name="starts"),
                onh.from_array(np.array([9223372036854775807], dtype=np.int64), name="ends"),
                onh.from_array(np.array([0], dtype=np.int64), name="axes"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_shape("Y"), (5, 6))

    def test_op_slice_negative_start(self):
        # negative start wraps around: start=-2 on dim=5 → start=3
        model = _make_model(
            [oh.make_node("Slice", ["X", "starts", "ends", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [5, 6])],
            [_mkv_("Y", TFLOAT, [None, None])],
            [
                onh.from_array(np.array([-2], dtype=np.int64), name="starts"),
                onh.from_array(np.array([9223372036854775807], dtype=np.int64), name="ends"),
                onh.from_array(np.array([0], dtype=np.int64), name="axes"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_shape("Y"), (2, 6))

    def test_op_slice_symbolic_dim_preserved(self):
        # When the sliced dimension is symbolic, it cannot be computed; keep as-is
        model = _make_model(
            [oh.make_node("Slice", ["X", "starts", "ends", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, ["batch", 6])],
            [_mkv_("Y", TFLOAT, [None, None])],
            [
                onh.from_array(np.array([0], dtype=np.int64), name="starts"),
                onh.from_array(np.array([3], dtype=np.int64), name="ends"),
                onh.from_array(np.array([1], dtype=np.int64), name="axes"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        # axis 1 (integer 6) is sliced: output[1] = 3; axis 0 is "batch" (symbolic)
        self.assertEqual(b.get_shape("Y"), ("batch", 3))

    def test_op_slice_symbolic_dim_gets_newdim(self):
        # When the sliced axis itself is symbolic, a fresh NEWDIM_slice dim is created.
        model = _make_model(
            [oh.make_node("Slice", ["X", "starts", "ends", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, ["batch", 6])],
            [_mkv_("Y", TFLOAT, [None, None])],
            [
                onh.from_array(np.array([0], dtype=np.int64), name="starts"),
                onh.from_array(np.array([3], dtype=np.int64), name="ends"),
                onh.from_array(np.array([0], dtype=np.int64), name="axes"),
            ],
        )
        b = NativeShapeInference()
        b.run_model(model)
        result_shape = b.get_shape("Y")
        # axis 0 ("batch") is sliced → fresh symbolic NEWDIM_slice; axis 1 stays 6
        self.assertEqual(len(result_shape), 2)
        self.assertEqual(result_shape[0], 3)
        self.assertEqual(result_shape[1], 6)

    def test_op_split(self):
        model = _make_model(
            [oh.make_node("Split", ["X", "sp"], ["A", "B"], axis=0)],
            [_mkv_("X", TFLOAT, [6, 4])],
            [_mkv_("A", TFLOAT, [3, 4]), _mkv_("B", TFLOAT, [3, 4])],
            [onh.from_array(np.array([3, 3], dtype=np.int64), name="sp")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("A"), TFLOAT)
        self.assertEqual(b.get_shape("A"), (3, 4))
        self.assertEqual(b.get_shape("B"), (3, 4))

    def test_op_scatternd(self):
        model = _make_model(
            [oh.make_node("ScatterND", ["X", "idx", "upd"], ["Y"])],
            [
                _mkv_("X", TFLOAT, [4, 4]),
                _mkv_("idx", TINT64, [2, 1]),
                _mkv_("upd", TFLOAT, [2, 4]),
            ],
            [_mkv_("Y", TFLOAT, [4, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (4, 4))

    def test_op_transpose(self):
        model = _make_model(
            [oh.make_node("Transpose", ["X"], ["Y"], perm=[1, 0, 2])],
            [_mkv_("X", TFLOAT, [2, 3, 4])],
            [_mkv_("Y", TFLOAT, [3, 2, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 2, 4))

    def test_op_tile(self):
        model = _make_model(
            [oh.make_node("Tile", ["X", "reps"], ["Y"])],
            [_mkv_("X", TFLOAT, [2, 3])],
            [_mkv_("Y", TFLOAT, [4, 9])],
            [onh.from_array(np.array([2, 3], dtype=np.int64), name="reps")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_rank("Y"), 2)

    def test_op_topk(self):
        model = _make_model(
            [oh.make_node("TopK", ["X", "k"], ["vals", "idx"])],
            [_mkv_("X", TFLOAT, [3, 10])],
            [_mkv_("vals", TFLOAT, [3, 5]), _mkv_("idx", TINT64, [3, 5])],
            [onh.from_array(np.array([5], dtype=np.int64), name="k")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("vals"), TFLOAT)
        self.assertEqual(b.get_shape("vals"), (3, 5))
        self.assertEqual(b.get_type("idx"), TINT64)
        self.assertEqual(b.get_shape("idx"), (3, 5))

    def test_op_topk_axis0(self):
        # TopK with axis=0: reduces the first dimension to k.
        model = _make_model(
            [oh.make_node("TopK", ["X", "k"], ["vals", "idx"], axis=0)],
            [_mkv_("X", TFLOAT, [10, 4])],
            [_mkv_("vals", TFLOAT, [3, 4]), _mkv_("idx", TINT64, [3, 4])],
            [onh.from_array(np.array([3], dtype=np.int64), name="k")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_shape("vals"), (3, 4))
        self.assertEqual(b.get_type("vals"), TFLOAT)
        self.assertEqual(b.get_shape("idx"), (3, 4))
        self.assertEqual(b.get_type("idx"), TINT64)

    def test_op_topk_dynamic_k(self):
        # When k is a model input (not a constant), only rank can be inferred.
        model = _make_model(
            [oh.make_node("TopK", ["X", "k"], ["vals", "idx"])],
            [_mkv_("X", TFLOAT, [3, 10]), _mkv_("k", TINT64, [1])],
            [_mkv_("vals", TFLOAT, [3, 5]), _mkv_("idx", TINT64, [3, 5])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("vals"), TFLOAT)
        self.assertEqual(b.get_type("idx"), TINT64)
        self.assertEqual(b.get_rank("vals"), 2)
        self.assertEqual(b.get_rank("idx"), 2)

    def test_op_unsqueeze(self):
        model = _make_model(
            [oh.make_node("Unsqueeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [1, 3, 4])],
            [onh.from_array(np.array([0], dtype=np.int64), name="axes")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 3, 4))

    def test_op_squeeze(self):
        model = _make_model(
            [oh.make_node("Squeeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([0], dtype=np.int64), name="axes")],
        )
        # NativeShapeInference has is_constant_or_attribute used by value-shape tracking
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_squeeze_no_axes(self):
        # No axes input and no attribute - all size-1 dimensions are removed.
        model = _make_model(
            [oh.make_node("Squeeze", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 1, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_squeeze_axes_attribute(self):
        # Pre-opset-13 style: axes given as an attribute rather than an input.
        model = _make_model(
            [oh.make_node("Squeeze", ["X"], ["Y"], axes=[0])],
            [_mkv_("X", TFLOAT, [1, 3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            opset=12,
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_squeeze_negative_axes(self):
        # Negative axis value: axis -2 on shape [3, 1, 4] refers to dim 1.
        model = _make_model(
            [oh.make_node("Squeeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 1, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([-2], dtype=np.int64), name="axes")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_unsqueeze_negative_axes(self):
        # Negative axis: axis -1 on shape [3, 4] inserts dim at the end -> [3, 4, 1].
        model = _make_model(
            [oh.make_node("Unsqueeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4, 1])],
            [onh.from_array(np.array([-1], dtype=np.int64), name="axes")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4, 1))

    def test_op_unsqueeze_axes_attribute(self):
        # Pre-opset-13 style: axes given as an attribute rather than an input.
        model = _make_model(
            [oh.make_node("Unsqueeze", ["X"], ["Y"], axes=[0])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [1, 3, 4])],
            opset=12,
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (1, 3, 4))

    def test_op_gelu(self):
        model = _make_model(
            [oh.make_node("Gelu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_log(self):
        model = _make_model(
            [oh.make_node("Log", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_thresholdedrelu(self):
        model = _make_model(
            [oh.make_node("ThresholdedRelu", ["X"], ["Y"], alpha=1.0)],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_add_element_wise(self):
        model = _make_model(
            [oh.make_node("Add", ["X", "Y"], ["Z"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [3, 4])],
            [_mkv_("Z", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 4))

    def test_op_equal_cmp(self):
        model = _make_model(
            [oh.make_node("Equal", ["X", "Y"], ["Z"])],
            [_mkv_("X", TINT64, [3, 4]), _mkv_("Y", TINT64, [3, 4])],
            [_mkv_("Z", TBOOL, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TBOOL)
        self.assertEqual(b.get_shape("Z"), (3, 4))

    def test_op_pow(self):
        model = _make_model(
            [oh.make_node("Pow", ["X", "Y"], ["Z"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [3, 4])],
            [_mkv_("Z", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Z"), TFLOAT)
        self.assertEqual(b.get_shape("Z"), (3, 4))

    def test_op_abs(self):
        model = _make_model(
            [oh.make_node("Abs", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_relu(self):
        model = _make_model(
            [oh.make_node("Relu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_is_nan(self):
        model = _make_model(
            [oh.make_node("IsNaN", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TBOOL, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TBOOL)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    def test_op_is_inf(self):
        model = _make_model(
            [oh.make_node("IsInf", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TBOOL, [3, 4])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TBOOL)
        self.assertEqual(b.get_shape("Y"), (3, 4))

    # ------------------------------------------------------------------
    # set_type_shape_fused_matmul
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_tree_ensemble
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_to_complex / set_type_shape_complex_module
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_shared_input
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_scatter_nd_of_shape
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_tri_matrix
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_transpose_2d_cast_fp16 / fp32
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_type_shape_multi_head_attention
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_shape_type_custom
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_shape_type_op_any_gather
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # set_shape_type_op_any_attention
    # ------------------------------------------------------------------

    def test_blackman_window_known_size(self):
        """BlackmanWindow with constant size sets exact output shape."""
        model = _make_model(
            [oh.make_node("BlackmanWindow", ["size"], ["Y"])],
            [],
            [_mkv_("Y", TFLOAT, [None])],
            [onh.from_array(np.array(16, dtype=np.int64), name="size")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (16,))

    def test_blackman_window_with_dtype(self):
        """BlackmanWindow with output_datatype attribute sets correct output type."""
        model = _make_model(
            [oh.make_node("BlackmanWindow", ["size"], ["Y"], output_datatype=TDOUBLE)],
            [],
            [_mkv_("Y", TDOUBLE, [None])],
            [onh.from_array(np.array(8, dtype=np.int64), name="size")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TDOUBLE)
        self.assertEqual(b.get_shape("Y"), (8,))

    def test_hamming_window_known_size(self):
        """HammingWindow with constant size sets exact output shape."""
        model = _make_model(
            [oh.make_node("HammingWindow", ["size"], ["Y"])],
            [],
            [_mkv_("Y", TFLOAT, [None])],
            [onh.from_array(np.array(32, dtype=np.int64), name="size")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (32,))

    def test_hann_window_known_size(self):
        """HannWindow with constant size sets exact output shape."""
        model = _make_model(
            [oh.make_node("HannWindow", ["size"], ["Y"])],
            [],
            [_mkv_("Y", TFLOAT, [None])],
            [onh.from_array(np.array(64, dtype=np.int64), name="size")],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_shape("Y"), (64,))

    def test_hann_window_dynamic_size(self):
        """HannWindow with dynamic (non-constant) size sets rank=1."""
        model = _make_model(
            [oh.make_node("HannWindow", ["size"], ["Y"])],
            [_mkv_("size", TINT64, [])],
            [_mkv_("Y", TFLOAT, [None])],
        )
        b = NativeShapeInference()
        b.run_model(model)
        self.assertEqual(b.get_type("Y"), TFLOAT)
        self.assertEqual(b.get_rank("Y"), 1)


class TestDevicePropagation(ExtTestCase):
    """Tests that device is propagated correctly through each operator."""

    # ------------------------------------------------------------------
    # Einsum
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # NonZero
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # ArgMax / ArgMin
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # GlobalAveragePool / GlobalMaxPool
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Flatten
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # EyeLike
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # DepthToSpace
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # GridSample
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # SpaceToDepth
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # FusedMatMul (transA/transB != 0 case)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # TreeEnsemble
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # ToComplex
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # ComplexModule
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # ScatterNDOfShape
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # TriMatrix
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Transpose2DCastFP16 / Transpose2DCastFP32
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # MultiHeadAttention
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Reduce (early-return paths)
    # ------------------------------------------------------------------


class TestComputeReshapeShape(ExtTestCase):
    """Unit tests for the compute_reshape_shape helper."""

    # ------------------------------------------------------------------
    # Early-exit: no -1 in shape2
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # All-integer shapes with a single -1
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Zero dimension in shape1
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Symbolic dimensions
    # ------------------------------------------------------------------


class TestLoopShapeInference(ExtTestCase):
    """Tests for set_shape_type_op_any_loop."""

    def _make_loop_node(self, n_loop_carried, n_scan_outputs, body_shape=(3, 4)):
        """Helper to build a Loop node with a minimal body."""
        v_inputs = [f"v{i}" for i in range(n_loop_carried)]
        v_outs = [f"v_out{i}" for i in range(n_loop_carried)]
        scan_outs = [f"scan{i}" for i in range(n_scan_outputs)]

        body_inputs = [
            oh.make_tensor_value_info("iter", TINT64, []),
            oh.make_tensor_value_info("cond_in", TBOOL, []),
        ] + [oh.make_tensor_value_info(n, TFLOAT, list(body_shape)) for n in v_inputs]

        body_outputs = (
            [oh.make_tensor_value_info("cond_out", TBOOL, [])]
            + [oh.make_tensor_value_info(n, TFLOAT, list(body_shape)) for n in v_outs]
            + [oh.make_tensor_value_info(n, TFLOAT, list(body_shape)) for n in scan_outs]
        )

        # Build minimal body nodes: always use a Constant as a source so the
        # body is valid even when there are no loop-carried variables.
        nodes = [oh.make_node("Identity", ["cond_in"], ["cond_out"])]
        if v_inputs:
            nodes.append(oh.make_node("Identity", [v_inputs[0]], [v_outs[0]]))
            for s in scan_outs:
                nodes.append(oh.make_node("Identity", [v_inputs[0]], [s]))
        else:
            # scan-only body: use ConstantOfShape for every scan output
            for s in scan_outs:
                nodes.append(oh.make_node("ConstantOfShape", inputs=["iter"], outputs=[s]))

        body = oh.make_graph(nodes, "body", body_inputs, body_outputs)
        node = oh.make_node(
            "Loop",
            inputs=["max_iter", "cond", *v_inputs],
            outputs=v_outs + [f"stacked_{s}" for s in scan_outs],
            body=body,
        )
        return node

    def test_loop_type_inference_loop_carried_only(self):
        node = self._make_loop_node(1, 0)
        b = NativeShapeInference()
        b.set_type("max_iter", TINT64)
        b.set_type("cond", TBOOL)
        b.set_shape("max_iter", ())
        b.set_shape("cond", ())
        b.set_type("v0", TFLOAT)
        b.set_shape("v0", (3, 4))
        b.run_node(node)
        self.assertEqual(b.get_type("v_out0"), TFLOAT)
        self.assertEqual(b.get_shape("v_out0"), (3, 4))

    def test_loop_type_inference_with_scan_output(self):
        node = self._make_loop_node(1, 1)
        b = NativeShapeInference()
        b.set_type("max_iter", TINT64)
        b.set_type("cond", TBOOL)
        b.set_shape("max_iter", ())
        b.set_shape("cond", ())
        b.set_type("v0", TFLOAT)
        b.set_shape("v0", (3, 4))
        b.run_node(node)
        # loop-carried output
        self.assertEqual(b.get_type("v_out0"), TFLOAT)
        self.assertEqual(b.get_shape("v_out0"), (3, 4))
        # scan output has an extra leading dimension
        self.assertEqual(b.get_type("stacked_scan0"), TFLOAT)
        scan_shape = b.get_shape("stacked_scan0")
        self.assertEqual(len(scan_shape), 3)  # (iters, 3, 4)
        self.assertIsInstance(scan_shape[0], str)  # symbolic iter dim
        self.assertEqual(scan_shape[1:], (3, 4))

    def test_loop_requires_declared_body_output_types(self):
        """Rejects Loop body outputs without declared element types."""
        body = oh.make_graph(
            [
                oh.make_node("Identity", ["cond_in"], ["cond_out"]),
                oh.make_node("Add", ["v", "v"], ["v_out"]),
                oh.make_node("Identity", ["v"], ["scan_out"]),
            ],
            "loop_body",
            [
                oh.make_tensor_value_info("iter", TINT64, []),
                oh.make_tensor_value_info("cond_in", TBOOL, []),
                # input type declared as FLOAT
                oh.make_tensor_value_info("v", TFLOAT, [3, 4]),
            ],
            [
                oh.make_tensor_value_info("cond_out", TBOOL, []),
                # output types intentionally undeclared (0)
                oh.make_tensor_value_info("v_out", 0, None),
                oh.make_tensor_value_info("scan_out", 0, None),
            ],
        )
        node = oh.make_node(
            "Loop", inputs=["max_iter", "cond", "v_in"], outputs=["v_final", "scan"], body=body
        )
        b = NativeShapeInference()
        b.set_type("max_iter", TINT64)
        b.set_type("cond", TBOOL)
        b.set_shape("max_iter", ())
        b.set_shape("cond", ())
        b.set_type("v_in", TFLOAT)
        b.set_shape("v_in", (3, 4))
        with self.assertRaisesRegex(ValueError, "missing a defined 'elem_type'"):
            b.run_node(node)


if __name__ == "__main__":
    unittest.main(verbosity=2)
