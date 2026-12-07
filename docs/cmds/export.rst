-m yobx export ... export a model to ONNX
=========================================

The command exports trusted scikit-learn estimators and PyTorch modules.
It accepts Python pickle files (``.pkl``, ``.pickle``), joblib files
(``.joblib``), complete PyTorch models saved with ``torch.save`` (``.pt``,
``.pth``), and Python files that define a model and example inputs.
Use ``--format`` when the serialization format does not match the extension.
The relevant framework and all classes used by the model must be importable.
PyTorch modules are switched to evaluation mode; serialized modules are loaded
on the CPU.

.. warning::

    Pickle, joblib, PyTorch and Python files can execute arbitrary code when
    loaded. Only export files from a trusted source. PyTorch checkpoints that
    contain only a ``state_dict`` do not include the model architecture; a
    complete module or a Python file recreating it is required.

Description
+++++++++++

.. runpython::

    from yobx._command_lines_parser import get_parser_export

    get_parser_export().print_help()

Examples
++++++++

Export a scikit-learn pickle with four float32 features and a dynamic batch:

.. code-block:: bash

    python -m yobx export model.pkl -o model.onnx \
        --shape batch,4 --dtype float32 --opset 18

The same input specification works for a complete PyTorch module saved with
``torch.save(model, "model.pt")``:

.. code-block:: bash

    python -m yobx export model.pt -o model.onnx --shape batch,4 --opset 18

Shapes contain comma-separated non-negative sizes or symbolic names; ``2,4``
fixes the batch size at two, while ``batch,4`` makes it dynamic. ``()`` denotes
a scalar. With no example file, PyTorch uses zero-filled tensors and substitutes
size two for symbolic dimensions during tracing. The default dtype is
``float32``. Supply a real ``.npy`` array when the model needs specific input
values. Its shape and dtype are used unless ``--shape`` supplies symbolic
dimensions:

.. code-block:: bash

    python -m yobx export model.pt -o model.onnx \
        --example features.npy --shape batch,4 --opset 18

For multiple positional inputs, repeat ``--example`` or ``--shape`` in model
argument order. If both are given, provide one shape per example. Repeat
``--input-name`` to name each ONNX input. Without examples, give one ``--dtype``
for all inputs or one per input. The same symbolic name denotes the same
dimension across inputs.

A joblib file named ``model.pkl`` can be exported using ``--format joblib``.
For a Python file, the existing :func:`yobx.guess_export` discovers the model
and inputs:

.. code-block:: bash

    python -m yobx export model.py -o model.onnx --opset 18

Use ``--model-name`` or ``--args-name`` if discovery is ambiguous. Python files
are executed outside a package context and must create their model and inputs
outside an ``if __name__ == "__main__"`` block.
