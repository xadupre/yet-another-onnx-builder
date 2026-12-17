-m yobx export-transformers ... export a Transformers decoder to ONNX
=======================================================================

Exports a supported Transformers decoder with the block strategy. This command
currently supports Llama causal language models such as ``arnir0/Tiny-LLM``.
The model ID may also be a local Transformers checkpoint directory.

.. runpython::

    from yobx._command_lines_parser import get_parser_export_transformers

    get_parser_export_transformers().print_help()

.. code-block:: bash

    # Export float16 weights, activations, and KV cache.
    python -m yobx export-transformers -m arnir0/Tiny-LLM \
        --dtype float16 -o decoder-fp16.onnx

    # Quantize linear weights to int4 with standard ONNX operators.
    python -m yobx export-transformers -m arnir0/Tiny-LLM \
        --block-quantization int4 --no-block-contrib-ops -o decoder-int4.onnx

``--block-quantization`` also accepts ``int2`` and ``int8``. Quantization
changes only the linear weights; ``--dtype`` selects the activation and
KV-cache type. The default uses ``com.microsoft.MatMulNBits`` for quantized
exports. ``--no-block-contrib-ops`` instead emits a local function made of
standard operators, preserving dequantization scales in float32.
