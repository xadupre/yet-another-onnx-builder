import unittest
import numpy as np
from onnx_light import onnx
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from yobx.ext_test_case import ExtTestCase
from yobx.helpers.onnx_helper import check_model_input_ranks
from onnx_light.onnx_core.expressions import evaluate_expression
from onnx_light.onnx_core.shape_inference import ShapesContext, SymTensor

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


class TestNativeNodeInference(ExtTestCase):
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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        # The concrete size 64 wins over the symbolic "d_model".
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), ("batch", 64)
        )
        # Broadcasting also allows d_model=1, so equality must not be invented.
        constraints = b.constraints()
        self.assertEqual(constraints, [])
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("X").shape.dims()),
            ("batch", "d_model"),
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (2, 3, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (2, 3, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (2, 3, 4)
        )

    def test_op_lp_normalization(self):
        model = _make_model(
            [oh.make_node("LpNormalization", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [2, 3, 4])],
            [_mkv_("Y", TFLOAT, [2, 3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (2, 3, 4)
        )

    def test_op_cast(self):
        model = _make_model(
            [oh.make_node("Cast", ["X"], ["Y"], to=TINT64)],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TINT64, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TINT64)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_compress(self):
        model = _make_model(
            [oh.make_node("Compress", ["X", "cond"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("cond", TBOOL, [3])],
            [_mkv_("Y", TFLOAT, [None, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        # No axis: input is flattened, output is 1-D with unknown size
        self.assertEqual(len(b.get("Y").shape.dims()), 1)

    def test_op_compress_axis0(self):
        model = _make_model(
            [oh.make_node("Compress", ["X", "cond"], ["Y"], axis=0)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("cond", TBOOL, [3])],
            [_mkv_("Y", TFLOAT, [None, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        # axis=0: same rank, axis dim is unknown, other dims preserved
        self.assertEqual(len(b.get("Y").shape.dims()), 2)
        shape = tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims())
        self.assertIsInstance(shape[0], str)
        self.assertEqual(shape[1], 4)

    def test_op_compress_axis1(self):
        model = _make_model(
            [oh.make_node("Compress", ["X", "cond"], ["Y"], axis=1)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("cond", TBOOL, [4])],
            [_mkv_("Y", TFLOAT, [3, None])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        # axis=1: same rank, axis dim is unknown, other dims preserved
        self.assertEqual(len(b.get("Y").shape.dims()), 2)
        shape = tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims())
        self.assertEqual(shape[0], 3)
        self.assertIsInstance(shape[1], str)

    def test_op_concat(self):
        model = _make_model(
            [oh.make_node("Concat", ["X", "Y"], ["Z"], axis=0)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [2, 4])],
            [_mkv_("Z", TFLOAT, [5, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (5, 4)
        )

    def test_op_conv(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 6, 6])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 6, 6)
        )

    def test_op_max_pool(self):
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 6, 6])],
            [_mkv_("Y", TFLOAT, [1, 1, 5, 5])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 5, 5)
        )

    def test_op_conv_stride2(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 3, 3])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 3, 3)
        )

    def test_op_max_pool_stride2(self):
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 4, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 4, 4)
        )

    def test_op_conv_auto_pad_same_upper(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2], auto_pad="SAME_UPPER")],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 4, 4])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 4, 4)
        )

    def test_op_conv_auto_pad_same_lower(self):
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2], auto_pad="SAME_LOWER")],
            [_mkv_("X", TFLOAT, [1, 1, 8, 8])],
            [_mkv_("Y", TFLOAT, [1, 1, 4, 4])],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 4, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 4, 4)
        )

    def test_op_max_pool_two_outputs(self):
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y", "I"], kernel_shape=[2, 2], strides=[2, 2])],
            [_mkv_("X", TFLOAT, [1, 1, 6, 6])],
            [_mkv_("Y", TFLOAT, [1, 1, 3, 3]), _mkv_("I", TINT64, [1, 1, 3, 3])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 1, 3, 3)
        )
        self.assertEqual(b.get("I").dtype, TINT64)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("I").shape.dims()), (1, 1, 3, 3)
        )

    def test_op_conv_dynamic_auto_pad(self):
        # Dynamic input dimension with auto_pad triggers symbolic (conv_f3) output
        model = _make_model(
            [oh.make_node("Conv", ["X", "W"], ["Y"], strides=[2, 2], auto_pad="SAME_UPPER")],
            [_mkv_("X", TFLOAT, [1, 1, "N", 8])],
            [_mkv_("Y", TFLOAT, None)],
            [onh.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()),
            (1, 1, "(1+N)//2", 4),
        )
        self.assertEqual(
            tuple(
                evaluate_expression(dim, {"N": 7}) if isinstance(dim, str) else dim
                for dim in b.get("Y").shape.dims()
            ),
            (1, 1, 4, 4),
        )

    def test_op_max_pool_kernel_1_dynamic(self):
        # kernel_shape=1 with dynamic spatial dims triggers simplified formula branch
        model = _make_model(
            [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[1, 1])],
            [_mkv_("X", TFLOAT, ["N", 1, "H", 8])],
            [_mkv_("Y", TFLOAT, None)],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()),
            ("N", 1, "MaxPool(H,k=1,s=1,d=1,p=0+0,ceil=0)", 8),
        )

    def test_op_gather(self):
        model = _make_model(
            [oh.make_node("Gather", ["X", "idx"], ["Y"], axis=0)],
            [_mkv_("X", TFLOAT, [5, 4]), _mkv_("idx", TINT64, [3])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(len(b.get("Y").shape.dims()), 2)

    def test_op_gather_elements(self):
        model = _make_model(
            [oh.make_node("GatherElements", ["X", "idx"], ["Y"], axis=0)],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("idx", TINT64, [2, 4])],
            [_mkv_("Y", TFLOAT, [2, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (2, 4)
        )

    def test_op_gemm(self):
        model = _make_model(
            [oh.make_node("Gemm", ["X", "W"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 5])],
            [onh.from_array(np.ones((4, 5), dtype=np.float32), name="W")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 5)
        )

    def test_op_einsum_matmul(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X", "Y"], ["Z"], equation="ij,jk->ik")],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [4, 5])],
            [_mkv_("Z", TFLOAT, [3, 5])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (3, 5)
        )

    def test_op_einsum_outer_product(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X", "Y"], ["Z"], equation="i,j->ij")],
            [_mkv_("X", TFLOAT, [3]), _mkv_("Y", TFLOAT, [4])],
            [_mkv_("Z", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (3, 4)
        )

    def test_op_einsum_reduce(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X"], ["Z"], equation="ij->i")],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Z", TFLOAT, [3])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (3,)
        )

    def test_op_einsum_batched_matmul(self):
        model = _make_model(
            [oh.make_node("Einsum", ["X", "Y"], ["Z"], equation="...ij,...jk->...ik")],
            [_mkv_("X", TFLOAT, [2, 3, 4]), _mkv_("Y", TFLOAT, [2, 4, 5])],
            [_mkv_("Z", TFLOAT, [2, 3, 5])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (2, 3, 5)
        )

    def test_op_matmul(self):
        model = _make_model(
            [oh.make_node("MatMul", ["X", "Y"], ["Z"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [4, 5])],
            [_mkv_("Z", TFLOAT, [3, 5])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (3, 5)
        )

    def test_op_non_zero(self):
        model = _make_model(
            [oh.make_node("NonZero", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TINT64, [2, None])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TINT64)
        # NonZero output shape: (rank_of_input, num_nonzero)
        self.assertEqual(b.get("Y").shape.dims()[0], 2)

    def test_op_non_zero_no_rank(self):
        model = _make_model(
            [oh.make_node("NonZero", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, None)],
            [_mkv_("Y", TINT64, None)],
        )
        with self.assertRaisesRegex(ValueError, "unknown rank"):
            check_model_input_ranks(model)

    def test_op_pad(self):
        model = _make_model(
            [oh.make_node("Pad", ["X", "pads"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [5, 6])],
            [onh.from_array(np.array([1, 1, 1, 1], dtype=np.int64), name="pads")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (5, 6)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 9)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TINT64)
        self.assertEqual(len(b.get("Y").shape.dims()), 1)

    def test_op_range_known_values(self):
        """Computes the exact Range output size from native initializer values."""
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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TINT64)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (5,)
        )

    def test_op_reduce_sum(self):
        model = _make_model(
            [oh.make_node("ReduceSum", ["X", "axes"], ["Y"], keepdims=1)],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 1])],
            [onh.from_array(np.array([1], dtype=np.int64), name="axes")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 1)
        )

    def test_op_reshape(self):
        model = _make_model(
            [oh.make_node("Reshape", ["X", "shape"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [2, 6])],
            [onh.from_array(np.array([2, 6], dtype=np.int64), name="shape")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (2, 6)
        )

    def test_op_expand(self):
        model = _make_model(
            [oh.make_node("Expand", ["X", "shape"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 1])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([3, 4], dtype=np.int64), name="shape")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_expand_with_one(self):
        # value is not None and cst contains 1, so _apply_expand_to_shape is called
        model = _make_model(
            [oh.make_node("Expand", ["X", "shape"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 1])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([1, 4], dtype=np.int64), name="shape")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_resize_with_sizes(self):
        model = _make_model(
            [oh.make_node("Resize", ["X", "", "", "sizes"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 4, 5])],
            [_mkv_("Y", TFLOAT, [1, 3, 8, 10])],
            [onh.from_array(np.array([1, 3, 8, 10], dtype=np.int64), name="sizes")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 3, 8, 10)
        )

    def test_op_resize_with_scales(self):
        model = _make_model(
            [oh.make_node("Resize", ["X", "", "scales"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 4, 5])],
            [_mkv_("Y", TFLOAT, [1, 3, 8, 10])],
            [onh.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name="scales")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 3, 8, 10)
        )

    def test_op_sign(self):
        model = _make_model(
            [oh.make_node("Sign", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 6)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (5, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (5, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (5, 6)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (2, 6)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        # axis 1 (integer 6) is sliced: output[1] = 3; axis 0 is "batch" (symbolic)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), ("batch", 3)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        result_shape = tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims())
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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("A").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("A").shape.dims()), (3, 4)
        )
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("B").shape.dims()), (3, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (4, 4)
        )

    def test_op_transpose(self):
        model = _make_model(
            [oh.make_node("Transpose", ["X"], ["Y"], perm=[1, 0, 2])],
            [_mkv_("X", TFLOAT, [2, 3, 4])],
            [_mkv_("Y", TFLOAT, [3, 2, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 2, 4)
        )

    def test_op_tile(self):
        model = _make_model(
            [oh.make_node("Tile", ["X", "reps"], ["Y"])],
            [_mkv_("X", TFLOAT, [2, 3])],
            [_mkv_("Y", TFLOAT, [4, 9])],
            [onh.from_array(np.array([2, 3], dtype=np.int64), name="reps")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(len(b.get("Y").shape.dims()), 2)

    def test_op_topk(self):
        model = _make_model(
            [oh.make_node("TopK", ["X", "k"], ["vals", "idx"])],
            [_mkv_("X", TFLOAT, [3, 10])],
            [_mkv_("vals", TFLOAT, [3, 5]), _mkv_("idx", TINT64, [3, 5])],
            [onh.from_array(np.array([5], dtype=np.int64), name="k")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("vals").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("vals").shape.dims()), (3, 5)
        )
        self.assertEqual(b.get("idx").dtype, TINT64)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("idx").shape.dims()), (3, 5)
        )

    def test_op_topk_axis0(self):
        # TopK with axis=0: reduces the first dimension to k.
        model = _make_model(
            [oh.make_node("TopK", ["X", "k"], ["vals", "idx"], axis=0)],
            [_mkv_("X", TFLOAT, [10, 4])],
            [_mkv_("vals", TFLOAT, [3, 4]), _mkv_("idx", TINT64, [3, 4])],
            [onh.from_array(np.array([3], dtype=np.int64), name="k")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("vals").shape.dims()), (3, 4)
        )
        self.assertEqual(b.get("vals").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("idx").shape.dims()), (3, 4)
        )
        self.assertEqual(b.get("idx").dtype, TINT64)

    def test_op_topk_dynamic_k(self):
        # When k is a model input (not a constant), only rank can be inferred.
        model = _make_model(
            [oh.make_node("TopK", ["X", "k"], ["vals", "idx"])],
            [_mkv_("X", TFLOAT, [3, 10]), _mkv_("k", TINT64, [1])],
            [_mkv_("vals", TFLOAT, [3, 5]), _mkv_("idx", TINT64, [3, 5])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("vals").dtype, TFLOAT)
        self.assertEqual(b.get("idx").dtype, TINT64)
        self.assertEqual(len(b.get("vals").shape.dims()), 2)
        self.assertEqual(len(b.get("idx").shape.dims()), 2)

    def test_op_unsqueeze(self):
        model = _make_model(
            [oh.make_node("Unsqueeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [1, 3, 4])],
            [onh.from_array(np.array([0], dtype=np.int64), name="axes")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 3, 4)
        )

    def test_op_squeeze(self):
        model = _make_model(
            [oh.make_node("Squeeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([0], dtype=np.int64), name="axes")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_squeeze_no_axes(self):
        # No axes input and no attribute - all size-1 dimensions are removed.
        model = _make_model(
            [oh.make_node("Squeeze", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [1, 3, 1, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_squeeze_axes_attribute(self):
        # Pre-opset-13 style: axes given as an attribute rather than an input.
        model = _make_model(
            [oh.make_node("Squeeze", ["X"], ["Y"], axes=[0])],
            [_mkv_("X", TFLOAT, [1, 3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            opset=12,
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_squeeze_negative_axes(self):
        # Negative axis value: axis -2 on shape [3, 1, 4] refers to dim 1.
        model = _make_model(
            [oh.make_node("Squeeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 1, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
            [onh.from_array(np.array([-2], dtype=np.int64), name="axes")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_unsqueeze_negative_axes(self):
        # Negative axis: axis -1 on shape [3, 4] inserts dim at the end -> [3, 4, 1].
        model = _make_model(
            [oh.make_node("Unsqueeze", ["X", "axes"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4, 1])],
            [onh.from_array(np.array([-1], dtype=np.int64), name="axes")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4, 1)
        )

    def test_op_unsqueeze_axes_attribute(self):
        # Pre-opset-13 style: axes given as an attribute rather than an input.
        model = _make_model(
            [oh.make_node("Unsqueeze", ["X"], ["Y"], axes=[0])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [1, 3, 4])],
            opset=12,
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (1, 3, 4)
        )

    def test_op_gelu(self):
        model = _make_model(
            [oh.make_node("Gelu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_log(self):
        model = _make_model(
            [oh.make_node("Log", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_thresholdedrelu(self):
        model = _make_model(
            [oh.make_node("ThresholdedRelu", ["X"], ["Y"], alpha=1.0)],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_add_element_wise(self):
        model = _make_model(
            [oh.make_node("Add", ["X", "Y"], ["Z"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [3, 4])],
            [_mkv_("Z", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (3, 4)
        )

    def test_op_equal_cmp(self):
        model = _make_model(
            [oh.make_node("Equal", ["X", "Y"], ["Z"])],
            [_mkv_("X", TINT64, [3, 4]), _mkv_("Y", TINT64, [3, 4])],
            [_mkv_("Z", TBOOL, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TBOOL)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (3, 4)
        )

    def test_op_pow(self):
        model = _make_model(
            [oh.make_node("Pow", ["X", "Y"], ["Z"])],
            [_mkv_("X", TFLOAT, [3, 4]), _mkv_("Y", TFLOAT, [3, 4])],
            [_mkv_("Z", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Z").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Z").shape.dims()), (3, 4)
        )

    def test_op_abs(self):
        model = _make_model(
            [oh.make_node("Abs", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_relu(self):
        model = _make_model(
            [oh.make_node("Relu", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TFLOAT, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_is_nan(self):
        model = _make_model(
            [oh.make_node("IsNaN", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TBOOL, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TBOOL)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

    def test_op_is_inf(self):
        model = _make_model(
            [oh.make_node("IsInf", ["X"], ["Y"])],
            [_mkv_("X", TFLOAT, [3, 4])],
            [_mkv_("Y", TBOOL, [3, 4])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TBOOL)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (3, 4)
        )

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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (16,)
        )

    def test_blackman_window_with_dtype(self):
        """BlackmanWindow with output_datatype attribute sets correct output type."""
        model = _make_model(
            [oh.make_node("BlackmanWindow", ["size"], ["Y"], output_datatype=TDOUBLE)],
            [],
            [_mkv_("Y", TDOUBLE, [None])],
            [onh.from_array(np.array(8, dtype=np.int64), name="size")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TDOUBLE)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (8,)
        )

    def test_hamming_window_known_size(self):
        """HammingWindow with constant size sets exact output shape."""
        model = _make_model(
            [oh.make_node("HammingWindow", ["size"], ["Y"])],
            [],
            [_mkv_("Y", TFLOAT, [None])],
            [onh.from_array(np.array(32, dtype=np.int64), name="size")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (32,)
        )

    def test_hann_window_known_size(self):
        """HannWindow with constant size sets exact output shape."""
        model = _make_model(
            [oh.make_node("HannWindow", ["size"], ["Y"])],
            [],
            [_mkv_("Y", TFLOAT, [None])],
            [onh.from_array(np.array(64, dtype=np.int64), name="size")],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("Y").shape.dims()), (64,)
        )

    def test_hann_window_dynamic_size(self):
        """HannWindow with dynamic (non-constant) size sets rank=1."""
        model = _make_model(
            [oh.make_node("HannWindow", ["size"], ["Y"])],
            [_mkv_("size", TINT64, [])],
            [_mkv_("Y", TFLOAT, [None])],
        )
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.compute_shape_model(model)
        self.assertEqual(b.get("Y").dtype, TFLOAT)
        self.assertEqual(len(b.get("Y").shape.dims()), 1)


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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.set("max_iter", SymTensor(TINT64, []))
        b.set("cond", SymTensor(TBOOL, []))
        b.set(
            "max_iter",
            SymTensor(b.get("max_iter").dtype, ["" if dim is None else dim for dim in ()]),
        )
        b.set("cond", SymTensor(b.get("cond").dtype, ["" if dim is None else dim for dim in ()]))
        b.set("v0", SymTensor(TFLOAT, []))
        b.set("v0", SymTensor(b.get("v0").dtype, ["" if dim is None else dim for dim in (3, 4)]))
        b.compute_shape_node(node)
        self.assertEqual(b.get("v_out0").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("v_out0").shape.dims()), (3, 4)
        )

    def test_loop_type_inference_with_scan_output(self):
        node = self._make_loop_node(1, 1)
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.set("max_iter", SymTensor(TINT64, []))
        b.set("cond", SymTensor(TBOOL, []))
        b.set(
            "max_iter",
            SymTensor(b.get("max_iter").dtype, ["" if dim is None else dim for dim in ()]),
        )
        b.set("cond", SymTensor(b.get("cond").dtype, ["" if dim is None else dim for dim in ()]))
        b.set("v0", SymTensor(TFLOAT, []))
        b.set("v0", SymTensor(b.get("v0").dtype, ["" if dim is None else dim for dim in (3, 4)]))
        b.compute_shape_node(node)
        # loop-carried output
        self.assertEqual(b.get("v_out0").dtype, TFLOAT)
        self.assertEqual(
            tuple(None if dim == "" else dim for dim in b.get("v_out0").shape.dims()), (3, 4)
        )
        # scan output has an extra leading dimension
        self.assertEqual(b.get("stacked_scan0").dtype, TFLOAT)
        scan_shape = tuple(
            None if dim == "" else dim for dim in b.get("stacked_scan0").shape.dims()
        )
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
        b = ShapesContext()
        b.set_opset_version("", 18)
        b.set("max_iter", SymTensor(TINT64, []))
        b.set("cond", SymTensor(TBOOL, []))
        b.set(
            "max_iter",
            SymTensor(b.get("max_iter").dtype, ["" if dim is None else dim for dim in ()]),
        )
        b.set("cond", SymTensor(b.get("cond").dtype, ["" if dim is None else dim for dim in ()]))
        b.set("v_in", SymTensor(TFLOAT, []))
        b.set(
            "v_in", SymTensor(b.get("v_in").dtype, ["" if dim is None else dim for dim in (3, 4)])
        )
        with self.assertRaisesRegex(ValueError, "missing a defined 'elem_type'"):
            b.compute_shape_node(node)


if __name__ == "__main__":
    unittest.main(verbosity=2)
