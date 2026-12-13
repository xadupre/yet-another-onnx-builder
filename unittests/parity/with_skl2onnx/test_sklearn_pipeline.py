import unittest
import numpy as np
from onnx_light.onnx import TensorProto, helper
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler
from yobx.builder.onnxlight import FunctionOptions
from yobx.ext_test_case import ExtTestCase
from yobx.sklearn import to_onnx
from yobx.sklearn.register import get_sklearn_converter
from unittests.parity.with_skl2onnx._common import TARGET_OPSET


class TestSklearnPipeline(ExtTestCase):
    def assert_converter(self, nodes, estimator):
        self.assertTrue(nodes)
        converter = get_sklearn_converter(estimator)
        for node in nodes:
            metadata = {prop.key: prop.value for prop in node.metadata_props}
            self.assertEqual(
                metadata.get("converter"), f"{converter.__module__}.{converter.__qualname__}"
            )
            self.assertEqual(metadata.get("estimator"), estimator.__name__)

    def test_node_converter_metadata(self):
        x = np.arange(8, dtype=np.float32).reshape(4, 2)
        estimator = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, [0, 0, 1, 1])
        for options in (None, FunctionOptions(name="steps", domain="local")):
            with self.subTest(function_options=options):
                model = to_onnx(
                    estimator, (x[:1],), target_opset=TARGET_OPSET, function_options=options
                ).proto
                self.assertEqual(bool(model.functions), options is not None)
                for graph in [model.graph, *model.functions]:
                    for node in graph.node:
                        self.assertTrue(
                            any(p.key == "converter" and p.value for p in node.metadata_props)
                        )
                if options is None:
                    groups = [
                        [node for node in model.graph.node if "standardscaler" in node.name],
                        [node for node in model.graph.node if "logisticregression" in node.name],
                    ]
                    self.assertEqual(sum(map(len, groups)), len(model.graph.node))
                else:
                    functions = {
                        f.name: list(f.node) for f in model.functions if f.domain == "local"
                    }
                    groups = [
                        functions[cls]
                        + [node for node in model.graph.node if node.op_type == cls]
                        for cls in ("StandardScaler", "LogisticRegression")
                    ]
                self.assert_converter(groups[0], StandardScaler)
                self.assert_converter(groups[1], LogisticRegression)

    def test_knn_converter_metadata_after_fusion(self):
        x = np.arange(8, dtype=np.float32).reshape(4, 2)
        estimator = make_pipeline(KNNImputer(), StandardScaler()).fit(x)
        model = to_onnx(estimator, (x[:1],), target_opset=TARGET_OPSET).proto
        self.assert_converter(
            [node for node in model.graph.node if node.op_type == "Relu"], KNNImputer
        )
        local_model = to_onnx(
            estimator,
            (x[:1],),
            target_opset=TARGET_OPSET,
            function_options=FunctionOptions(name="steps", domain="local"),
        ).proto
        imputer = next(f for f in local_model.functions if f.name == "KNNImputer")
        self.assert_converter(imputer.node, KNNImputer)

    def test_identical_local_functions_share_definition(self):
        x = np.arange(8, dtype=np.float32).reshape(4, 2)
        estimator = make_union(StandardScaler(), StandardScaler()).fit(x)
        options = FunctionOptions(name="steps", domain="local", merge_allowed=True)
        model = to_onnx(
            estimator, (x[:1],), target_opset=TARGET_OPSET, function_options=options
        ).proto
        functions = [f for f in model.functions if f.domain == "local"]
        self.assertEqual([f.name for f in functions], ["StandardScaler"])
        self.assert_converter(functions[0].node, StandardScaler)

    def test_nested_estimator_initializer_metadata(self):
        x = np.arange(12, dtype=np.float32).reshape(6, 2)
        y = np.column_stack((x[:, 0] + x[:, 1], x[:, 0] - x[:, 1]))
        estimator = MultiOutputRegressor(LinearRegression()).fit(x, y)
        options = FunctionOptions(name="steps", domain="local")
        model = to_onnx(
            estimator, (x[:1],), target_opset=TARGET_OPSET, function_options=options
        ).proto
        function = next(f for f in model.functions if f.domain == "local")
        weight_constants = [
            node
            for node in function.node
            if node.op_type == "Constant"
            and any(
                prop.key == "onnx_light.node_tag" and prop.value == "weight"
                for prop in node.metadata_props
            )
        ]
        self.assertEqual(len(weight_constants), 4)
        self.assert_converter(weight_constants, LinearRegression)

    def test_custom_converter_preserves_subgraph_documentation(self):
        def convert(g, sts, outputs, estimator, x, *, name):
            def branch(op_type):
                node = helper.make_node(op_type, [x], ["y"], doc_string="Branch documentation.")
                if op_type == "Neg":
                    node.metadata_props.add(key="converter", value="custom.inner")
                return helper.make_graph(
                    [node],
                    op_type,
                    [],
                    [helper.make_tensor_value_info("y", TensorProto.FLOAT, ("batch", 2))],
                )

            cond = g.op.Greater(g.op.ReduceSumAnyOpset(x, keepdims=0), np.float32(0))
            return g.op.If(
                cond, then_branch=branch("Abs"), else_branch=branch("Neg"), outputs=outputs
            )

        x = np.arange(8, dtype=np.float32).reshape(4, 2)
        model = to_onnx(
            StandardScaler().fit(x),
            (x[:1],),
            target_opset=TARGET_OPSET,
            extra_converters={StandardScaler: convert},
        ).proto
        if_node = next(node for node in model.graph.node if node.op_type == "If")
        sources = {}
        for attr in if_node.attribute:
            for node in attr.g.node:
                self.assertEqual(node.doc_string, "Branch documentation.")
                sources[node.op_type] = next(
                    p.value for p in node.metadata_props if p.key == "converter"
                )
        self.assertEqual(
            sources,
            {"Abs": f"{convert.__module__}.{convert.__qualname__}", "Neg": "custom.inner"},
        )

    def test_nested_rewrite_preserves_branch_converter_metadata(self):
        def convert(g, sts, outputs, estimator, x, *, name):
            max_node = helper.make_node("Max", [x, "zero"], ["M"])
            max_node.metadata_props.add(key="converter", value="custom.branch")
            then_branch = helper.make_graph(
                [max_node, helper.make_node("Relu", ["M"], ["Y"])],
                "then",
                [],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ("batch", 2))],
                [helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])],
            )
            else_branch = helper.make_graph(
                [helper.make_node("Identity", [x], ["Y"])],
                "else",
                [],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ("batch", 2))],
            )
            cond = g.op.Greater(g.op.ReduceSumAnyOpset(x, keepdims=0), np.float32(0))
            return g.op.If(
                cond, then_branch=then_branch, else_branch=else_branch, outputs=outputs
            )

        x = np.arange(8, dtype=np.float32).reshape(4, 2)
        model = to_onnx(
            StandardScaler().fit(x),
            (x[:1],),
            target_opset=TARGET_OPSET,
            extra_converters={StandardScaler: convert},
        ).proto
        then_branch = next(
            attr.g
            for node in model.graph.node
            if node.op_type == "If"
            for attr in node.attribute
            if attr.name == "then_branch"
        )
        rewritten = next(node for node in then_branch.node if "M" in node.output)
        self.assertEqual(rewritten.op_type, "Relu")
        self.assertEqual(
            next(prop.value for prop in rewritten.metadata_props if prop.key == "converter"),
            "custom.branch",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
