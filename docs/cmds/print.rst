-m yobx print ... display an ONNX model
======================================

The command displays an ONNX model as text, Graphviz DOT, or Mermaid.
It writes to standard output unless ``-o`` names an output file.

Description
+++++++++++

See :func:`yobx.helpers.onnx_helper.pretty_onnx` and
``onnx_light.onnx_core.shape_inference.ShapesContext``.

.. runpython::

    from yobx._command_lines_parser import get_parser_print

    get_parser_print().print_help()

Examples
++++++++

Print a model in the *pretty* format:

.. code-block:: bash

    python -m yobx print pretty model.onnx

Print every node with its inferred input/output shapes:

.. code-block:: bash

    python -m yobx print shape model.onnx

Print the raw protobuf representation:

.. code-block:: bash

    python -m yobx print raw model.onnx

Print the onnx-native text representation:

.. code-block:: bash

    python -m yobx print printer model.onnx

Write Mermaid flowchart source to a file:

.. code-block:: bash

    python -m yobx print mermaid model.onnx -o model.mmd

Write DOT source and render it to ``model.dot.svg`` with Graphviz:

.. code-block:: bash

    python -m yobx print dot model.onnx -o model.dot --run svg

Output on a Dummy Model
+++++++++++++++++++++++

The following block builds a small ``Add + Relu`` model on the fly and runs
the command to show what the output actually looks like.

.. runpython::

    import os
    import tempfile
    from yobx._onnx_shim import onnx
    import onnx_light.onnx.helper as oh
    from yobx._command_lines_parser import _cmd_print

    TFLOAT = onnx.TensorProto.FLOAT
    model = oh.make_model(
        oh.make_graph(
            [
                oh.make_node("Add", ["X", "Y"], ["added"]),
                oh.make_node("Relu", ["added"], ["Z"]),
            ],
            "add_relu",
            [
                oh.make_tensor_value_info("X", TFLOAT, [2, 3]),
                oh.make_tensor_value_info("Y", TFLOAT, [2, 3]),
            ],
            [oh.make_tensor_value_info("Z", TFLOAT, [2, 3])],
        ),
        opset_imports=[oh.make_opsetid("", 18)],
        ir_version=10,
    )
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.onnx")
        onnx.save(model, path)

        print("--- pretty ---")
        _cmd_print(["print", "pretty", path])
        print()
        print("--- printer ---")
        _cmd_print(["print", "printer", path])
