-m yobx export ... export a model to ONNX
=========================================

The command exports trusted scikit-learn estimators, PyTorch modules, and
supported Transformers decoders.
The default is ``--format auto``: the file extension selects the format.
Use ``.pkl`` or ``.pickle`` for pickle, ``.joblib`` for joblib, ``.pt`` or
``.pth`` for a complete model saved with ``torch.save``, and ``.py`` for a
Python file defining a model and example inputs. Specify ``--format`` if the
extension does not match the file format, or use ``--format transformers``
for a Hub model ID or checkpoint directory.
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

    from yobx._command_lines_export import get_parser_export

    get_parser_export().print_help()

Examples
++++++++

Export a scikit-learn pickle with four float32 features and a dynamic batch:

.. code-block:: bash

    python -m yobx export model.pkl -o model.onnx --shape batch,4 --dtype float32 --opset 18

The same input specification works for a complete PyTorch module saved with
``torch.save(model, "model.pt")``:

.. code-block:: bash

    python -m yobx export model.pt -o model.onnx --shape batch,4 --opset 18

To name the ONNX input ``features`` and make it float64, first save a PyTorch
model in double precision:

.. code-block:: python

    import torch

    torch.save(torch.nn.Linear(4, 2).double().eval(), "linear.pt")

.. code-block:: bash

    python -m yobx export linear.pt -o linear.onnx --shape batch,4 --input-name features --dtype float64

``--dtype`` sets the input dtype, not the dtype of the model weights.

Shapes contain comma-separated non-negative sizes or symbolic names; ``2,4``
fixes the batch size at two, while ``batch,4`` makes it dynamic. ``()`` denotes
a scalar. With no example file, PyTorch uses zero-filled tensors and substitutes
size two for symbolic dimensions during tracing. The default dtype is
``float32``. Supply a real ``.npy`` array when the model needs specific input
values. Its shape and dtype are used unless ``--shape`` supplies symbolic
dimensions:

.. code-block:: bash

    python -m yobx export model.pt -o model.onnx --example features.npy --shape batch,4 --opset 18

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

Use ``--args-name`` to select the variable containing the sample inputs.
For example, save this as ``named_model.py``:

.. code-block:: python

    import torch

    net = torch.nn.Linear(4, 2).eval()
    samples = (torch.ones(2, 4),)

.. code-block:: bash

    python -m yobx export named_model.py -o named_model.onnx --model-name net --args-name samples

With Python files, the sample tensors supply the input dtypes. To name the
ONNX inputs, define ``input_names = ["features"]`` in the Python file instead
of using ``--input-name``. Keep the model and inputs at module scope, outside
an ``if __name__ == "__main__"`` block.

PyTorch strategies
++++++++++++++++++

Save this minimal model definition as ``torch_model.py``:

.. code-block:: python

    import torch

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x + 1)

    model = Model().eval()
    args = (torch.ones(2, 4),)

Use the same file to compare graph capture strategies. These examples use
static inputs so that the same sample works with ``compile`` and the tracers:

.. code-block:: bash

    python -m yobx export torch_model.py -o nostrict.onnx --strategy nostrict
    python -m yobx export torch_model.py -o strict.onnx --strategy strict
    python -m yobx export torch_model.py -o tracing.onnx --strategy tracing
    python -m yobx export torch_model.py -o new-tracing.onnx --strategy new-tracing
    python -m yobx export torch_model.py -o compile.onnx --strategy compile

``nostrict`` (the default) and ``strict`` use :func:`torch.export.export`.
``tracing`` uses symbolic tracing, ``new-tracing`` uses dispatch-based tracing,
and ``compile`` captures one execution with :func:`torch.compile`.

The additional presets use the same file:

.. code-block:: bash

    python -m yobx export torch_model.py -o none.onnx --strategy none
    python -m yobx export torch_model.py -o nostrict-dec.onnx --strategy nostrict-dec
    python -m yobx export torch_model.py -o nostrict-decall.onnx --strategy nostrict-decall
    python -m yobx export torch_model.py -o strict-dec.onnx --strategy strict-dec
    python -m yobx export torch_model.py -o strict-decall.onnx --strategy strict-decall
    python -m yobx export torch_model.py -o dec.onnx --strategy dec
    python -m yobx export torch_model.py -o decall.onnx --strategy decall
    python -m yobx export torch_model.py -o jit.onnx --strategy jit
    python -m yobx export torch_model.py -o jit-dec.onnx --strategy jit-dec
    python -m yobx export torch_model.py -o jit-decall.onnx --strategy jit-decall
    python -m yobx export torch_model.py -o fake.onnx --strategy fake

``none`` leaves the export options at their defaults; ``dec`` and ``decall``
enable the default or full decomposition table. The ``jit`` variants require
a PyTorch build that supports :func:`torch.jit.trace`; ``fake`` captures with
fake tensors. The LLM examples below cover ``block`` and ``transformers``.

Other backends from Python files
++++++++++++++++++++++++++++++++

Each example below defines both the model and its inputs at module scope.

**TensorFlow / Keras** (``keras_model.py``):

.. code-block:: python

    import tensorflow as tf

    class Model(tf.Module):
        def __call__(self, x):
            return tf.nn.relu(x + 1)

    model = Model()
    args = (tf.ones((2, 4)),)

.. code-block:: bash

    python -m yobx export keras_model.py -o keras.onnx

**LiteRT / TensorFlow Lite** (``litert_model.py``), given a ``model.tflite`` file:

.. code-block:: python

    model = "model.tflite"
    args = ()

.. code-block:: bash

    python -m yobx export litert_model.py -o litert.onnx

**NumPy callable** (``numpy_model.py``):

.. code-block:: python

    import numpy as np

    def model(x):
        return np.maximum(x, 0)

    args = (np.array([-1, 2], dtype=np.float32),)

.. code-block:: bash

    python -m yobx export numpy_model.py -o numpy.onnx

**SQL** (``query.py``):

.. code-block:: python

    import numpy as np

    model = "SELECT a + b AS total FROM t"
    args = {"a": np.float32, "b": np.float32}

.. code-block:: bash

    python -m yobx export query.py -o query.onnx

**Polars** (``polars_model.py``):

.. code-block:: python

    import numpy as np
    import polars as pl

    model = pl.LazyFrame(schema={"a": pl.Float32, "b": pl.Float32}).select(
        (pl.col("a") + pl.col("b")).alias("total")
    )
    args = {"a": np.float32, "b": np.float32}

.. code-block:: bash

    python -m yobx export polars_model.py -o polars.onnx

Transformers checkpoints
++++++++++++++++++++++++

**With a KV cache**: pass ``--format transformers`` with a Hugging Face model
ID or a local checkpoint directory for Llama, Qwen2 or Qwen3. This selects
``--strategy block`` by default. It builds the decoder directly and adds past
keys and values as inputs and present keys and values as outputs. For the first pass, feed
zero-length past tensors; on subsequent passes, feed back the present tensors.

The decoder is saved as an onnx-light ``PipelineProto``: the output must end
with ``.pipeline`` or ``.pipe-onnx``. The pipeline stores ``config.json`` and
``generation_config.json`` in its ``metadata_props``, takes the end-of-sequence
and padding tokens from the generation configuration, and copies both files
next to the output unless they already exist. The export fails if an existing
file differs. onnx-light runs the pipeline with ``LoadedRuntimePipeline``.
Use ``onnx_light.onnx.load(path, load_external_data=True)`` to load the
pipeline and resolve external weights in all its stages. The Python block
export of Whisper and Gemma3 includes their encoder or vision tower as the
pipeline's ``encoder`` stage.

Without quantization, the ONNX initializers reference byte ranges in the
original Safetensors files without loading the weight tensors into memory.
The graph applies transposes and any ``--dtype`` conversion at runtime. For a
local checkpoint, put the ONNX file in the checkpoint directory or a parent
directory: ONNX external data must use relative paths within that directory.
For a Hub model ID, the export downloads weights into ``.yobx-checkpoints``
under the ONNX output directory if the usual Hub cache is outside it. Keep the
referenced files with the ONNX model:

.. code-block:: bash

    python -m yobx export Qwen/Qwen3-0.6B --format transformers --dtype bfloat16 -o decoder.pipeline

If you already have a complete Llama module saved with ``torch.save(model, "decoder.pt")``,
``block`` derives the input names and shapes from that module. Omit sample-input options:

.. code-block:: bash

    python -m yobx export decoder.pt --strategy block -o decoder.pipeline

To export a small model with random weights, first create a two-layer
checkpoint with :doc:`model_id`. This does not download the original weights:

.. code-block:: bash

    python -m yobx model-id -m arnir0/Tiny-LLM --random-weights --num-hidden-layers 2 -o ./random-llm
    python -m yobx export ./random-llm --format transformers -o random-llm.pipeline

To quantize the linear weights while keeping float32 activations and KV cache,
use ``--block-quantization`` with ``int2``, ``int4``, ``int8``, ``fp8`` or ``fp4``.
``--block-quantization-block-size`` (default 32) sets the number of weights
sharing a scale and ``--block-quantization-method`` (default ``absmax``) the
data-free method computing the scales with onnx-light. Add
``--block-contrib-ops no`` to emit standard ONNX operators instead of
``com.microsoft.MatMulNBits``. This explicit mode writes derived weights:
packed weights cannot reference the original floating-point bytes.

``--block-contrib-ops`` selects the operators of the decoder:

* ``yes`` (default): operators from domain ``com.microsoft`` run by onnxruntime,
  ``GroupQueryAttention``, ``RotaryEmbedding``, ``SkipSimplifiedLayerNormalization``
  and ``MatMulNBits`` for quantized weights;
* ``no``: standard ONNX operators only (``Attention`` for opset 23 or newer),
  the model runs with onnx-light;
* ``both``: the pipeline's ``prefill`` stage holds the standard model and,
  as the rewriting named ``com.microsoft``, the changes producing the
  ``com.microsoft`` model.
  Optimization of the standard model preserves the tensor boundaries needed
  by the rewriting. See :ref:`l-block-rewritings` for the design and a
  complete export-to-generation example.

Use :func:`yobx.container.make_generation_evaluator` to select the decoder
variant from the same file. The ``com.microsoft`` variant executes model steps
with ONNX Runtime on CPU, so export it with an opset your ONNX Runtime supports
(for example, ``--opset 23``).

.. code-block:: python

    from onnx_light import onnx
    from yobx.container import make_generation_evaluator

    decoder = onnx.load("decoder.pipeline", load_external_data=True).prefill
    standard = make_generation_evaluator(decoder)
    contrib = make_generation_evaluator(decoder, rewriting="com.microsoft")
    tokens = contrib.generate(feeds, max_new_tokens=8)  # feeds include an empty KV cache

.. code-block:: bash

    python -m yobx export ./checkpoint --format transformers --block-quantization int4 --block-contrib-ops no -o decoder-int4.pipeline

**Without a KV cache**: disable caching before exporting and supply an example
of the token IDs. Save this as ``no_cache.py``:

.. code-block:: python

    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("arnir0/Tiny-LLM").eval()
    model.config.use_cache = False
    args = (torch.tensor([[1, 2, 3]], dtype=torch.long),)

.. code-block:: bash

    python -m yobx export no_cache.py -o decoder-no-cache.onnx --strategy transformers

This uses Transformers' export preprocessing and captures the example input
shape. The graph takes token IDs and returns logits, not cache tensors.
