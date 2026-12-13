from typing import Tuple, Dict, List
import numpy as np
from yobx._onnx_shim import onnx
import onnx_light.onnx.helper as oh
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from ..register import register_sklearn_converter
from ...typing import GraphBuilderExtendedProtocol
from ...helpers.onnx_helper import tensor_dtype_to_np_dtype
from ._categorical import (
    NODE_MODE_MEMBER,
    categorical_memberships,
    encode_categorical_input,
    membership_attribute,
)

_LEAF = -1  # sklearn's TREE_LEAF constant

# Mode encoding for the TreeEnsemble operator (ai.onnx.ml opset 5)
_NODE_MODE_LEQ = np.uint8(0)


def _tree_thresholds(tree, dtype):
    """Preserves sklearn's float32 split boundaries when rounding thresholds."""
    thresholds = tree.threshold.astype(dtype)
    if np.dtype(dtype) == np.dtype(np.float32):
        rounded_up = thresholds.astype(np.float64) > tree.threshold
        thresholds[rounded_up] = np.nextafter(thresholds[rounded_up], np.float32(-np.inf))
    return thresholds


def _extract_tree_attributes(tree, n_classes: int, is_classifier: bool, allow_multioutput=False):
    """
    Extracts the attributes needed by the legacy ONNX ``TreeEnsembleClassifier``
    / ``TreeEnsembleRegressor`` operators (``ai.onnx.ml`` opset <= 4).

    :param tree: ``estimator.tree_`` attribute
    :param n_classes: number of classes (for classifiers) or targets
    :param is_classifier: True for classification, False for regression
    :return: dict of ONNX attribute arrays

    .. note::
        Only single-output trees are supported (``tree.n_outputs == 1``).
        Multi-output trees would require multiple TreeEnsemble nodes.
    """
    assert (
        tree.n_outputs == 1 or allow_multioutput
    ), f"Only single-output decision trees are supported, got n_outputs={tree.n_outputs}."
    n_nodes = tree.node_count
    feature = tree.feature
    threshold = _tree_thresholds(tree, np.float32)
    missing_go_to_left = getattr(tree, "missing_go_to_left", np.zeros(n_nodes, dtype=np.uint8))
    children_left = tree.children_left
    children_right = tree.children_right
    value = tree.value  # shape: (n_nodes, n_outputs, max_n_classes)

    nodes_featureids = []
    nodes_values = []
    nodes_modes = []
    nodes_truenodeids = []
    nodes_falsenodeids = []
    nodes_nodeids = []
    nodes_treeids = []
    nodes_hitrates = []
    nodes_missing_value_tracks_true = []

    target_nodeids = []
    target_treeids = []
    target_ids = []
    target_weights = []

    for node_id in range(n_nodes):
        nodes_nodeids.append(node_id)
        nodes_treeids.append(0)
        nodes_hitrates.append(1.0)
        nodes_missing_value_tracks_true.append(int(missing_go_to_left[node_id]))

        left = children_left[node_id]
        right = children_right[node_id]

        if left == _LEAF:
            # Leaf node
            nodes_featureids.append(0)
            nodes_values.append(0.0)
            nodes_modes.append("LEAF")
            nodes_truenodeids.append(0)
            nodes_falsenodeids.append(0)

            node_value = value[
                node_id, 0
            ]  # shape: (max_n_classes,); index 0 = first (only) output
            if is_classifier:
                total = node_value.sum()
                # total > 0 for all valid fitted nodes; guard against degenerate cases
                for class_idx in range(n_classes):
                    prob = float(node_value[class_idx]) / float(total) if total > 0 else 0.0
                    target_nodeids.append(node_id)
                    target_treeids.append(0)
                    target_ids.append(class_idx)
                    target_weights.append(prob)
            else:
                target_nodeids.append(node_id)
                target_treeids.append(0)
                target_ids.append(0)
                target_weights.append(float(node_value[0]))
        else:
            # Internal node
            nodes_featureids.append(int(feature[node_id]))
            nodes_values.append(float(threshold[node_id]))
            nodes_modes.append("BRANCH_LEQ")
            nodes_truenodeids.append(int(left))
            nodes_falsenodeids.append(int(right))

    if is_classifier:
        return dict(
            nodes_featureids=nodes_featureids,
            nodes_values=nodes_values,
            nodes_modes=nodes_modes,
            nodes_truenodeids=nodes_truenodeids,
            nodes_falsenodeids=nodes_falsenodeids,
            nodes_nodeids=nodes_nodeids,
            nodes_treeids=nodes_treeids,
            nodes_hitrates=nodes_hitrates,
            nodes_missing_value_tracks_true=nodes_missing_value_tracks_true,
            class_nodeids=target_nodeids,
            class_treeids=target_treeids,
            class_ids=target_ids,
            class_weights=target_weights,
        )
    return dict(
        nodes_featureids=nodes_featureids,
        nodes_values=nodes_values,
        nodes_modes=nodes_modes,
        nodes_truenodeids=nodes_truenodeids,
        nodes_falsenodeids=nodes_falsenodeids,
        nodes_nodeids=nodes_nodeids,
        nodes_treeids=nodes_treeids,
        nodes_hitrates=nodes_hitrates,
        nodes_missing_value_tracks_true=nodes_missing_value_tracks_true,
        target_nodeids=target_nodeids,
        target_treeids=target_treeids,
        target_ids=target_ids,
        target_weights=target_weights,
    )


def _extract_tree_attributes_v5(
    tree, n_classes: int, is_classifier: bool, itype: int, allow_multioutput=False
):
    """
    Extracts the attributes needed by the unified ``TreeEnsemble`` operator
    introduced in ``ai.onnx.ml`` opset 5.

    The new operator separates *interior* nodes (stored in ``nodes_*``
    arrays) from *leaf* nodes (stored in ``leaf_*`` arrays).  For
    classification, ``n_classes`` independent trees are emitted — one per
    class — each outputting the probability for that class.  Aggregation
    (SUM) over all trees then yields the full ``[N, n_classes]`` score
    matrix.  For regression a single tree with one target is emitted.

    :param tree: ``estimator.tree_`` attribute
    :param n_classes: number of classes (classifiers) or 1 (regressors)
    :param is_classifier: True for classification, False for regression
    :param dtype: numpy dtype to use for thresholds and leaf weights
        (``np.float32`` or ``np.float64``); defaults to ``np.float32``
    :return: dict of ONNX attributes ready to be passed to ``make_node``

    .. note::
        Only single-output trees are supported (``tree.n_outputs == 1``).
    """
    assert (
        tree.n_outputs == 1 or allow_multioutput
    ), f"Only single-output decision trees are supported, got n_outputs={tree.n_outputs}."

    dtype = tensor_dtype_to_np_dtype(itype)
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = _tree_thresholds(tree, dtype)
    memberships = categorical_memberships(tree)
    value = tree.value  # shape: (n_nodes, n_outputs, max_n_classes)
    n_nodes = tree.node_count
    missing_go_to_left = getattr(tree, "missing_go_to_left", np.zeros(n_nodes, dtype=np.uint8))

    # Partition nodes into internal (has children) vs leaf (no children).
    internal_nodes: List[int] = []
    leaf_nodes: List[int] = []
    for nid in range(n_nodes):
        if children_left[nid] == _LEAF:
            leaf_nodes.append(nid)
        else:
            internal_nodes.append(nid)

    internal_node_to_idx = {nid: idx for idx, nid in enumerate(internal_nodes)}
    leaf_node_to_idx = {nid: idx for idx, nid in enumerate(leaf_nodes)}

    n_internal = len(internal_nodes)
    n_leaves = len(leaf_nodes)

    # ------------------------------------------------------------------ #
    # Build nodes_* arrays.                                               #
    # For classification: n_classes copies of the internal-node structure #
    # (one per class / virtual tree).                                     #
    # For regression: a single copy.                                      #
    # ------------------------------------------------------------------ #
    n_trees = n_classes if is_classifier else 1

    nodes_featureids_: List[int] = []
    nodes_splits_: List[float] = []
    nodes_modes_: List[int] = []
    nodes_truenodeids_: List[int] = []
    nodes_trueleafs_: List[int] = []
    nodes_falsenodeids_: List[int] = []
    nodes_falseleafs_: List[int] = []
    nodes_missing_value_tracks_true_: List[int] = []
    membership_values: List[float] = []

    for tree_idx in range(n_trees):
        node_offset = tree_idx * n_internal
        leaf_offset = tree_idx * n_leaves

        if not internal_nodes:
            # Degenerate tree: root is the only node and is a leaf.
            # Represent it as a single dummy internal node where both branches
            # point to the same leaf (index 0 in this tree's leaf block).
            # The leaf entry at `leaf_offset` is populated in the leaf-building
            # loop below, which runs immediately after this node-building loop.
            nodes_featureids_.append(0)
            nodes_splits_.append(0.0)
            nodes_modes_.append(int(_NODE_MODE_LEQ))
            nodes_truenodeids_.append(leaf_offset)
            nodes_trueleafs_.append(1)
            nodes_falsenodeids_.append(leaf_offset)
            nodes_falseleafs_.append(1)
            nodes_missing_value_tracks_true_.append(0)
        else:
            for nid in internal_nodes:
                left = int(children_left[nid])
                right = int(children_right[nid])

                nodes_featureids_.append(int(feature[nid]))
                if nid in memberships:
                    nodes_splits_.append(0.0)
                    nodes_modes_.append(NODE_MODE_MEMBER)
                    membership_values.extend(memberships[nid])
                else:
                    nodes_splits_.append(float(threshold[nid]))
                    nodes_modes_.append(int(_NODE_MODE_LEQ))
                nodes_missing_value_tracks_true_.append(int(missing_go_to_left[nid]))

                # True branch → left child.
                left_is_leaf = children_left[left] == _LEAF
                if left_is_leaf:
                    nodes_truenodeids_.append(leaf_offset + leaf_node_to_idx[left])
                else:
                    nodes_truenodeids_.append(node_offset + internal_node_to_idx[left])
                nodes_trueleafs_.append(1 if left_is_leaf else 0)

                # False branch → right child (sklearn: feature > threshold)
                right_is_leaf = children_left[right] == _LEAF
                if right_is_leaf:
                    nodes_falsenodeids_.append(leaf_offset + leaf_node_to_idx[right])
                else:
                    nodes_falsenodeids_.append(node_offset + internal_node_to_idx[right])
                nodes_falseleafs_.append(1 if right_is_leaf else 0)

    # tree_roots: index of each tree's root in the nodes_* arrays.
    # For a degenerate tree (no internal nodes) we still create one dummy
    # node per tree, so the offsets are identical to the regular case.
    effective_n_internal = max(n_internal, 1)  # 1 dummy node when degenerate
    tree_roots = [tree_idx * effective_n_internal for tree_idx in range(n_trees)]

    # ------------------------------------------------------------------ #
    # Build leaf_* arrays.                                                #
    # ------------------------------------------------------------------ #
    leaf_targetids_: List[int] = []
    leaf_weights_: List[float] = []

    for tree_idx in range(n_trees):
        for nid in leaf_nodes:
            node_value = value[nid, 0]  # shape: (max_n_classes,)
            if is_classifier:
                total = float(node_value.sum())
                prob = float(node_value[tree_idx]) / total if total > 0.0 else 0.0
                leaf_targetids_.append(tree_idx)
                leaf_weights_.append(prob)
            else:
                leaf_targetids_.append(0)
                leaf_weights_.append(float(node_value[0]))

        if not leaf_nodes:
            # Degenerate tree: single leaf derived from the root node.
            node_value = value[0, 0]
            if is_classifier:
                total = float(node_value.sum())
                prob = float(node_value[tree_idx]) / total if total > 0.0 else 0.0
                leaf_targetids_.append(tree_idx)
                leaf_weights_.append(prob)
            else:
                leaf_targetids_.append(0)
                leaf_weights_.append(float(node_value[0]))

    # Pack tensor attributes (nodes_splits, nodes_modes, leaf_weights must
    # be ONNX tensors in the opset-5 encoding).
    # nodes_splits and leaf_weights use the same float type as the input.
    nodes_splits_tensor = oh.make_tensor(
        "nodes_splits", itype, (len(nodes_splits_),), np.array(nodes_splits_, dtype=dtype)
    )
    nodes_modes_tensor = oh.make_tensor(
        "nodes_modes",
        onnx.TensorProto.UINT8,
        (len(nodes_modes_),),
        np.array(nodes_modes_, dtype=np.uint8),
    )
    leaf_weights_tensor = oh.make_tensor(
        "leaf_weights", itype, (len(leaf_weights_),), np.array(leaf_weights_, dtype=dtype)
    )

    return dict(
        tree_roots=tree_roots,
        n_targets=n_classes if is_classifier else 1,
        nodes_featureids=nodes_featureids_,
        nodes_splits=nodes_splits_tensor,
        nodes_modes=nodes_modes_tensor,
        nodes_truenodeids=nodes_truenodeids_,
        nodes_trueleafs=nodes_trueleafs_,
        nodes_falsenodeids=nodes_falsenodeids_,
        nodes_falseleafs=nodes_falseleafs_,
        nodes_missing_value_tracks_true=nodes_missing_value_tracks_true_,
        leaf_targetids=leaf_targetids_,
        leaf_weights=leaf_weights_tensor,
        **membership_attribute(membership_values, itype),
    )


def _build_path_map(tree) -> Dict[int, str]:
    """Build a mapping from leaf node id to the binary path string for that leaf.

    For each leaf node the returned string has length ``tree.node_count``
    and encodes the nodes visited on the root-to-leaf path as ``'1'``,
    all other positions as ``'0'``.

    :param tree: sklearn ``tree_`` attribute of a fitted estimator
    :return: dict mapping leaf_node_id (int) -> path_string (str)
    """
    result: Dict[int, str] = {}

    # Iterative DFS using an explicit stack to avoid hitting Python's recursion limit
    # on very deep trees.
    stack: List[Tuple[int, List[int]]] = [(0, [])]

    while stack:
        node_id, path = stack.pop()
        current_path = [*path, node_id]

        if tree.children_left[node_id] == _LEAF:
            spath = ["0"] * tree.node_count
            for nid in current_path:
                spath[nid] = "1"
            result[node_id] = "".join(spath)
        else:
            left_child = int(tree.children_left[node_id])
            right_child = int(tree.children_right[node_id])
            # Push right child first so that left subtree is processed first,
            # matching the original recursive traversal order.
            stack.append((right_child, current_path))
            stack.append((left_child, current_path))

    return result


def _make_leaf_id_node(g: GraphBuilderExtendedProtocol, tree, X: str, name: str) -> str:
    """Emits a tree ensemble node that outputs the leaf node id for each sample.

    Chooses between ``TreeEnsemble`` (``ai.onnx.ml`` opset >= 5) and the
    legacy ``TreeEnsembleRegressor`` (opset <= 4) based on the graph's
    registered opset.

    :param g: graph builder
    :param tree: sklearn ``tree_`` attribute
    :param X: input tensor name
    :param name: prefix for the internal node name
    :return: output tensor name; shape ``(N, 1)``, dtype float32
    """
    ml_opset = g.get_opset("ai.onnx.ml")
    itype = g.get_type(X)
    if itype != onnx.TensorProto.FLOAT:
        X = g.op.Cast(X, to=onnx.TensorProto.FLOAT, name=f"{name}_cast_input")
        itype = onnx.TensorProto.FLOAT

    if ml_opset >= 5:
        # Build v5 attributes and override leaf_weights with leaf node IDs.
        attrs = _extract_tree_attributes_v5(
            tree, n_classes=1, is_classifier=False, itype=itype, allow_multioutput=True
        )
        dtype = tensor_dtype_to_np_dtype(itype)
        leaf_nodes = [nid for nid in range(tree.node_count) if tree.children_left[nid] == _LEAF]
        # Any valid fitted tree has at least one leaf, so leaf_nodes is always non-empty.
        lw = np.array([float(nid) for nid in leaf_nodes], dtype=dtype)
        attrs["leaf_weights"] = oh.make_tensor("leaf_weights", itype, (len(lw),), lw)
        return g.make_node(
            "TreeEnsemble",
            [X],
            outputs=1,
            domain="ai.onnx.ml",
            name=f"{name}_leaf_te",
            post_transform=0,  # NONE
            aggregate_function=1,  # SUM
            **attrs,  # type: ignore
        )

    # Legacy path: TreeEnsembleRegressor (ai.onnx.ml opset <= 4).
    attrs = _extract_tree_attributes(
        tree, n_classes=1, is_classifier=False, allow_multioutput=True
    )
    attrs["target_weights"] = [float(nid) for nid in attrs["target_nodeids"]]
    return g.make_node(
        "TreeEnsembleRegressor",
        [X],
        outputs=1,
        domain="ai.onnx.ml",
        name=f"{name}_leaf_reg",
        n_targets=1,
        post_transform="NONE",
        **attrs,  # type: ignore
    )


def _emit_multioutput_classifier(
    g: GraphBuilderExtendedProtocol,
    outputs: List[str],
    trees: list,
    classes: list,
    X: str,
    name: str,
) -> Tuple[str, ...]:
    """Emits labels and padded per-target probabilities for multi-output trees."""
    itype = g.get_type(X)
    if itype not in (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE):
        X = g.op.Cast(X, to=onnx.TensorProto.FLOAT, name=f"{name}_cast_input")
        itype = onnx.TensorProto.FLOAT
    dtype = tensor_dtype_to_np_dtype(itype)
    n_classes = [len(c) for c in classes]
    max_classes = max(n_classes)
    total = None
    for i, tree in enumerate(trees):
        leaf = _make_leaf_id_node(g, tree, X, f"{name}_tree{i}")
        leaf = g.op.Cast(leaf, to=onnx.TensorProto.INT64, name=f"{name}_leaf{i}")
        leaf = g.op.Reshape(leaf, np.array([-1], dtype=np.int64), name=f"{name}_flat{i}")
        values = np.asarray(tree.value, dtype=np.float64)
        sums = values.sum(axis=2, keepdims=True)
        probabilities = np.divide(values, sums, out=np.zeros_like(values), where=sums != 0)
        if probabilities.shape[2] < max_classes:
            probabilities = np.pad(
                probabilities, ((0, 0), (0, 0), (0, max_classes - probabilities.shape[2]))
            )
        probabilities = (probabilities / len(trees)).astype(dtype)
        tree_probs = g.op.Gather(probabilities, leaf, axis=0, name=f"{name}_probs{i}")
        total = (
            tree_probs if total is None else g.op.Add(total, tree_probs, name=f"{name}_sum{i}")
        )

    labels = []
    for i, class_values in enumerate(classes):
        scores = g.op.Gather(
            total, np.array([i], dtype=np.int64), axis=1, name=f"{name}_target{i}"
        )
        indices = g.op.ArgMax(scores, axis=2, keepdims=0, name=f"{name}_argmax{i}")
        if np.issubdtype(class_values.dtype, np.integer) or class_values.dtype == np.bool_:
            label = g.op.Gather(
                class_values.astype(np.int64), indices, axis=0, name=f"{name}_label{i}"
            )
        elif np.issubdtype(class_values.dtype, np.floating):
            label = g.op.Gather(
                class_values.astype(np.float64), indices, axis=0, name=f"{name}_label{i}"
            )
        else:
            label = g.make_node(
                "LabelEncoder",
                [indices],
                domain="ai.onnx.ml",
                name=f"{name}_label{i}",
                keys_int64s=list(range(len(class_values))),
                values_strings=class_values.astype(str).tolist(),
                default_string="",
            )
        labels.append(label)
    g.op.Concat(*labels, axis=1, name=f"{name}_labels", outputs=outputs[:1])
    if len(outputs) > 1:
        g.op.Transpose(total, perm=[1, 0, 2], name=f"{name}_probabilities", outputs=outputs[1:2])
    return tuple(outputs[:2])


def _emit_decision_path_for_tree(
    g: GraphBuilderExtendedProtocol, tree, X: str, output_name: str, name: str
) -> str:
    """Emit ONNX nodes to compute the ``decision_path`` output for a single tree.

    Uses :func:`_make_leaf_id_node` to obtain the float leaf node id, then
    maps it to a binary path string via a ``LabelEncoder`` (``ai.onnx.ml``),
    and reshapes to ``(N, 1)``.

    :param g: graph builder
    :param tree: sklearn ``tree_`` attribute
    :param X: input tensor name
    :param output_name: desired output tensor name; shape ``(N, 1)``, dtype string
    :param name: prefix for the internal node names
    :return: *output_name*
    """
    leaf_id = _make_leaf_id_node(g, tree, X, name)

    path_map = _build_path_map(tree)
    sorted_items = sorted(path_map.items())
    keys_floats = [float(k) for k, _ in sorted_items]
    values_strings = [v for _, v in sorted_items]

    encoded = g.make_node(
        "LabelEncoder",
        [leaf_id],
        outputs=1,
        domain="ai.onnx.ml",
        name=f"{name}_path_enc",
        default_string="0" * tree.node_count,
        keys_floats=keys_floats,
        values_strings=values_strings,
    )

    g.op.Reshape(
        encoded,
        np.array([-1, 1], dtype=np.int64),
        name=f"{name}_path_reshape",
        outputs=[output_name],
    )
    return output_name


def _emit_decision_leaf_for_tree(
    g: GraphBuilderExtendedProtocol, tree, X: str, output_name: str, name: str
) -> str:
    """Emit ONNX nodes to compute the ``decision_leaf`` output for a single tree.

    Uses :func:`_make_leaf_id_node` to obtain the float leaf node id, casts
    the result to int64, and reshapes to ``(N, 1)``.

    :param g: graph builder
    :param tree: sklearn ``tree_`` attribute
    :param X: input tensor name
    :param output_name: desired output tensor name; shape ``(N, 1)``, dtype int64
    :param name: prefix for the internal node names
    :return: *output_name*
    """
    leaf_id_f32 = _make_leaf_id_node(g, tree, X, name)

    leaf_id = g.op.Cast(leaf_id_f32, to=onnx.TensorProto.INT64, name=f"{name}_leaf_cast")

    g.op.Reshape(
        leaf_id,
        np.array([-1, 1], dtype=np.int64),
        name=f"{name}_leaf_reshape",
        outputs=[output_name],
    )
    return output_name


@register_sklearn_converter((DecisionTreeClassifier,))
def sklearn_decision_tree_classifier(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: DecisionTreeClassifier,
    X: str,
    *columns: str,
    name: str = "decision_tree_classifier",
) -> Tuple[str, str]:
    """
    Converts a :class:`sklearn.tree.DecisionTreeClassifier` into ONNX.

    When ``ai.onnx.ml`` opset 5 (or later) is active in the graph builder
    the unified ``TreeEnsemble`` operator is used; otherwise the legacy
    ``TreeEnsembleClassifier`` operator is emitted.

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param estimator: a fitted ``DecisionTreeClassifier``
    :param outputs: desired names (label, probabilities)
    :param X: input matrix or first feature column
    :param columns: additional feature columns for categorical input
    :param name: prefix names for the added nodes
    :return: tuple ``(label_result_name, proba_result_name)``
    """
    assert isinstance(
        estimator, DecisionTreeClassifier
    ), f"Unexpected type {type(estimator)} for estimator."

    X = encode_categorical_input(g, estimator, X, *columns, name=name)
    ml_opset = g.get_opset("ai.onnx.ml")
    classes = estimator.classes_
    n_classes = len(classes)
    tree = estimator.tree_
    itype = g.get_type(X)
    dtype = tensor_dtype_to_np_dtype(itype)

    if estimator.n_outputs_ > 1:
        _emit_multioutput_classifier(g, outputs, [tree], classes, X, name)
        extra_idx = 2
        if g.convert_options.has("decision_path", estimator, name):
            _emit_decision_path_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dp")
            extra_idx += 1
        if g.convert_options.has("decision_leaf", estimator, name):
            _emit_decision_leaf_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dl")
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    if ml_opset >= 5:
        return _sklearn_decision_tree_classifier_v5(
            g, sts, outputs, estimator, X, name, classes, n_classes, tree, dtype=dtype
        )

    # Legacy path: TreeEnsembleClassifier (ai.onnx.ml opset <= 4)
    attrs = _extract_tree_attributes(tree, n_classes, is_classifier=True)

    if np.issubdtype(classes.dtype, np.integer):  # type: ignore
        classlabels = classes.astype(np.int64).tolist()  # type: ignore
        label_kwargs = {"classlabels_int64s": classlabels}
    else:
        classlabels = classes.astype(str).tolist()  # type: ignore
        label_kwargs = {"classlabels_strings": classlabels}

    # TreeEnsembleClassifier always produces exactly 2 outputs (label, probabilities).
    g.make_node(
        "TreeEnsembleClassifier",
        [X],
        outputs=outputs[:2],
        domain="ai.onnx.ml",
        name=name,
        post_transform="NONE",
        **attrs,  # type: ignore
        **label_kwargs,
    )

    # Emit optional extra outputs requested via sts["options"].
    extra_idx = 2
    if g.convert_options.has("decision_path", estimator, name):
        assert len(outputs) > extra_idx, f"Missing output for decision_path in {outputs}"
        _emit_decision_path_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dp")
        extra_idx += 1
    if g.convert_options.has("decision_leaf", estimator, name):
        assert len(outputs) > extra_idx, f"Missing output for decision_leaf in {outputs}"
        _emit_decision_leaf_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dl")
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


def _sklearn_decision_tree_classifier_v5(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: DecisionTreeClassifier,
    X: str,
    name: str,
    classes,
    n_classes: int,
    tree,
    dtype=None,
) -> Tuple[str, str]:
    """
    Emits a ``TreeEnsemble`` node (``ai.onnx.ml`` opset 5) for a classifier.

    The ``TreeEnsemble`` output is a float ``[N, n_classes]`` score matrix.
    An ``ArgMax`` + ``Gather`` post-processing step derives the integer (or
    string) class label, mirroring the pattern used by the logistic-regression
    converter.

    :param dtype: numpy float dtype for ``nodes_splits`` / ``leaf_weights``
        tensors; uses input element type when ``None``
    :return: tuple ``(label_result_name, proba_result_name)``
    """
    assert "name" not in name
    attrs = _extract_tree_attributes_v5(tree, n_classes, is_classifier=True, itype=g.get_type(X))

    # scores: [N, n_classes] float32 - class probabilities
    scores = g.make_node(
        "TreeEnsemble",
        [X],
        outputs=1,
        domain="ai.onnx.ml",
        name=f"{name}_te",
        post_transform=0,  # NONE
        aggregate_function=1,  # SUM
        **attrs,  # type: ignore
    )

    # Rename scores to the desired probabilities output name.
    g.op.Identity(scores, name=f"{name}_proba", outputs=outputs[1:2])

    # Derive the predicted label via ArgMax over the class axis.
    label_idx = g.op.ArgMax(scores, axis=1, keepdims=0, name=f"{name}_argmax")
    label_idx_cast = g.op.Cast(label_idx, to=onnx.TensorProto.INT64, name=f"{name}_cast")

    if np.issubdtype(classes.dtype, np.integer):  # type: ignore
        classes_arr = classes.astype(np.int64)
        label = g.op.Gather(
            classes_arr, label_idx_cast, axis=0, name=f"{name}_label", outputs=outputs[:1]
        )
        g.set_type(label, onnx.TensorProto.INT64)
    else:
        classes_arr = np.array(classes.astype(str))
        label = g.op.Gather(
            classes_arr, label_idx_cast, axis=0, name=f"{name}_label_string", outputs=outputs[:1]
        )
        g.set_type(label, onnx.TensorProto.STRING)

    # Emit optional extra outputs requested via sts["options"].
    extra_idx = 2
    if g.convert_options.has("decision_path", estimator, name):
        assert len(outputs) > extra_idx, f"Missing output for decision_path in {outputs}"
        _emit_decision_path_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dp")
        extra_idx += 1
    if g.convert_options.has("decision_leaf", estimator, name):
        assert len(outputs) > extra_idx, f"Missing output for decision_leaf in {outputs}"
        _emit_decision_leaf_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dl")
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


@register_sklearn_converter((DecisionTreeRegressor,))
def sklearn_decision_tree_regressor(
    g: GraphBuilderExtendedProtocol,
    sts: Dict,
    outputs: List[str],
    estimator: DecisionTreeRegressor,
    X: str,
    *columns: str,
    name: str = "decision_tree_regressor",
) -> str:
    """
    Converts a :class:`sklearn.tree.DecisionTreeRegressor` into ONNX.

    When ``ai.onnx.ml`` opset 5 (or later) is active in the graph builder
    the unified ``TreeEnsemble`` operator is used; otherwise the legacy
    ``TreeEnsembleRegressor`` operator is emitted.

    When the input tensor is double (``float64``), a ``Cast`` node is appended
    after the tree operator to ensure the output dtype matches the input dtype,
    since both ``TreeEnsembleRegressor`` and ``TreeEnsemble`` always produce
    ``float32`` predictions per the ONNX ML spec.

    :param g: the graph builder to add nodes to
    :param sts: shapes defined by :epkg:`scikit-learn`
    :param estimator: a fitted ``DecisionTreeRegressor``
    :param outputs: desired output names (predictions)
    :param X: input matrix or first feature column
    :param columns: additional feature columns for categorical input
    :param name: prefix names for the added nodes
    :return: output tensor name
    """
    assert isinstance(
        estimator, DecisionTreeRegressor
    ), f"Unexpected type {type(estimator)} for estimator."

    X = encode_categorical_input(g, estimator, X, *columns, name=name)
    ml_opset = g.get_opset("ai.onnx.ml")
    tree = estimator.tree_

    if ml_opset >= 5:
        attrs = _extract_tree_attributes_v5(
            tree, n_classes=1, is_classifier=False, itype=g.get_type(X)
        )
        g.make_node(
            "TreeEnsemble",
            [X],
            outputs=outputs[:1],
            domain="ai.onnx.ml",
            name=f"{name}_te",
            post_transform=0,  # NONE
            aggregate_function=1,  # SUM
            **attrs,  # type: ignore
        )
        # Emit optional extra outputs.
        extra_idx = 1
        if g.convert_options.has("decision_path", estimator, name):
            assert len(outputs) > extra_idx, f"Missing output for decision_path in {outputs}"
            _emit_decision_path_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dp")
            extra_idx += 1
        if g.convert_options.has("decision_leaf", estimator, name):
            assert len(outputs) > extra_idx, f"Missing output for decision_leaf in {outputs}"
            _emit_decision_leaf_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dl")
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    # Legacy path: TreeEnsembleRegressor (ai.onnx.ml opset <= 4)
    attrs = _extract_tree_attributes(tree, n_classes=1, is_classifier=False)
    tree_outputs = [f"{outputs[0]}_cast"]
    tree_result = g.make_node(
        "TreeEnsembleRegressor",
        [X],
        outputs=tree_outputs,
        domain="ai.onnx.ml",
        name=name,
        n_targets=1,
        post_transform="NONE",
        **attrs,  # type: ignore
    )
    g.make_node(
        "Cast", [tree_result], outputs=outputs[:1], name=f"{name}_cast_f64", to=g.get_type(X)
    )
    # Emit optional extra outputs.
    extra_idx = 1
    if g.convert_options.has("decision_path", estimator, name):
        assert len(outputs) > extra_idx, f"Missing output for decision_path in {outputs}"
        _emit_decision_path_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dp")
        extra_idx += 1
    if g.convert_options.has("decision_leaf", estimator, name):
        assert len(outputs) > extra_idx, f"Missing output for decision_leaf in {outputs}"
        _emit_decision_leaf_for_tree(g, tree, X, outputs[extra_idx], f"{name}_dl")
    return outputs[0] if len(outputs) == 1 else tuple(outputs)
