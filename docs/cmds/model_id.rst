-m yobx model-id ... save a Transformers checkpoint
===================================================

Saves a Transformers checkpoint from a Hugging Face model ID or a local
directory. It uses pretrained weights by default (``--no-random-weights``).
With ``--random-weights``, it reads only the configuration and initializes
new weights without downloading pretrained weights. Neither mode copies the
tokenizer.

Use ``--num-hidden-layers`` to limit the number of layers. Without it, the
model keeps its configured depth, so large models can still take substantial
memory and disk space.

.. runpython::

    from yobx._command_lines_parser import get_parser_model_id

    get_parser_model_id().print_help()

Create a two-layer checkpoint with random weights and export it to ONNX:

.. code-block:: bash

    python -m yobx model-id -m arnir0/Tiny-LLM --random-weights --num-hidden-layers 2 -o ./tiny-llm-dummy
    python -m yobx export ./tiny-llm-dummy --format transformers -o dummy.onnx

See :doc:`export` for supported Transformers decoders and export options.
