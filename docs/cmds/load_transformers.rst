-m yobx load-transformers ... load or download a Transformers model
==================================================================

Loads a Hugging Face model without exporting it to ONNX. The default loads
pretrained weights; ``--random-weights`` instantiates the model from its config
without reading any checkpoint weights.

.. runpython::

    from yobx._command_lines_parser import get_parser_load_transformers

    get_parser_load_transformers().print_help()

.. code-block:: bash

    python -m yobx load-transformers -m arnir0/Tiny-LLM --num-hidden-layers 2
    python -m yobx load-transformers -m arnir0/Tiny-LLM --num-hidden-layers 2 --random-weights
    python -m yobx load-transformers -m arnir0/Tiny-LLM --download-only ./checkpoints/tiny-llm
    python -m yobx load-transformers -m ./checkpoints/tiny-llm --num-hidden-layers 2

``--download-only`` saves the original repository, including the config and
any sharded weights, without importing Transformers or instantiating the model.
Apply the depth override when loading the checkpoint, not when downloading it.
If the model stores an explicit mixed attention or MLP layer schedule, the
override can reduce the depth but cannot infer the types of additional layers.

The corresponding Python functions are
:func:`yobx.transformers_model.load_transformers_model` (returns the model) and
:func:`yobx.transformers_model.download_transformers_model` (returns the directory).
