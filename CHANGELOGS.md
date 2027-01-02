# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.3.0] - 2027-01-01

- Dependabot no longer bumps the minimum versions in `pyproject.toml`, it updates the pins
  of `.github/requirements/ci-requirements.txt` used by the CI. The minimum versions of the
  optional extras are back to the oldest supported releases (`scikit-learn>=1.8.0`,
  `scikit-survival>=0.27.0`, `torch>=2.15.0`, `ai-edge-litert>=2.4.1`, ...). The CI of every
  converter library (scikit-learn and its ecosystem, perpetual, tensorflow/jax, litert, polars,
  torch, transformers) runs with these minimum versions and with the Dependabot pins.
  scikit-learn is pinned to 1.10.0; the jobs installing scikit-survival or sktime, which
  require `scikit-learn<1.10`, use scikit-learn 1.9.1.
- The distributions ship `LICENSES-KRONOS.txt` for `yobx.kronos_predictor` and declare
  `MIT AND BSD-3-Clause`. Removed the unused `GatherElements` and `ScatterElements` reference
  kernels adapted from the ONNX reference implementation.
- `ExtendedReferenceEvaluator` no longer overrides `Compress`, `Where`, `LogSoftmax`,
  `SoftmaxCrossEntropyLoss`, `ReduceMax` and `ReduceMin`: the native onnx-light kernels are used.
  Removed the unused `Gather` reference kernel.
- Added `SECURITY.md` describing how to report a vulnerability.
- Switched BlockBuilder weight quantization to onnx-light's `quantize_weight`, added `fp8` and
  `fp4` formats, block size and scale method options (`block_quantization_block_size`,
  `block_quantization_method`, CLI `--block-quantization-block-size`, `--block-quantization-method`)
  and `build_block_model(..., quantization_rewriting=True)` storing the quantization as a
  rewriting of the float model; removed `quantize_matmul_nbits` and `dequantize_matmul_nbits`.
- Added `KronosOnnxPredictor` (`yobx.kronos_predictor`), a numpy
  reimplementation of `KronosPredictor.predict` (normalization, time features, sliding window,
  top-k/top-p sampling) running the four exported Kronos graphs.
- Added block export of Kronos (`Kronos` components `decode_s1` and `decode_s2`, `KronosTokenizer`
  components `encode` and `decode`).
- Added `yobx.helpers.fuzz_helper` (`fuzz_model`, `fuzz_optimization`, `fuzz_to_onnx`) which builds random
  elementwise models and checks optimization preserves their outputs.
- Bumped the release version to `0.3.0`.
- Added the `cq - asan-ubsan` workflow. It builds onnx-light from source with
  AddressSanitizer and UndefinedBehaviorSanitizer and runs the native-backend tests against it.
- `ExportOptions(strategy="block")` and `build_block_checkpoint` export the text
  decoder of `Qwen3_5ForCausalLM` and `Qwen3_5ForConditionalGeneration` (Qwen3.5,
  Qwen3.6 and Qwen3.8 dense checkpoints such as `Qwen/Qwen3.5-27B`) with the new
  `Qwen3_5BlockBuilder`: Gated DeltaNet layers use `CausalConvWithState` and
  `LinearAttention` from opset 27 (`v_num_heads` from opset 29), a depthwise `Conv`
  and a `Scan` over the tokens before, full-attention layers apply the output gate (`output_gate_type`
  `sigmoid` or `swish`). Linear-attention layers keep their convolution and recurrent
  states in `past_key_values.<i>.key` and `past_key_values.<i>.value`. With
  `contrib_ops=True` (default, opset >= 23) or `"both"`, the model uses the onnxruntime
  `com.microsoft` operators `LinearAttention`, `LinearAttentionGate`,
  `CausalConvWithState`, `GatedRMSNorm`, `GroupQueryAttention`, `RotaryEmbedding` and
  `SkipSimplifiedLayerNormalization`. Equivalent local ONNX functions let
  onnx-light 0.3.0 or later run the contrib model without those operators.
- Requires `onnx-light>=0.3.1`; CI installs the published `0.3.1` wheel.
- Added `benchmarks/benchmark_block_models.sh`, which benchmarks the float, int4 and
  int8 models of the BlockBuilder architectures with `python -m onnx_light benchmark`
  (run it with `--help` for the options, or with `--dry-run` to print the commands
  without running them).
- Breaking: decoders built with `ExportOptions(strategy="block")` and
  `export --format transformers` are saved as an onnx-light `PipelineProto`,
  the output must end with `.pipeline` or `.pipe-onnx`. The pipeline stores
  `config.json` and `generation_config.json` in `metadata_props`, its end-of-sequence
  and padding tokens, and both files are copied next to the output if missing.
  New `yobx.container.GenerationPipeline`; load all stage weights with native
  `onnx_light.onnx.load(..., load_external_data=True)`.
- `ExportOptions(strategy="block")` emits the ONNX `Attention` operator
  (grouped key/value heads, float32 softmax) when the opset is 23 or newer.
- `yobx export -v 1` prints the number of nodes per operator type.
- `block_contrib_ops` (CLI `--block-contrib-ops {yes,no,both}`) also emits
  `com.microsoft` `GroupQueryAttention`, `RotaryEmbedding` and
  `SkipSimplifiedLayerNormalization` for Llama and Qwen decoders; `"both"` saves
  the optimized standard model with the `com.microsoft` model stored as a named
  rewriting, built from the preserved boundaries of calls to `versioned` methods.
  `yobx.container.make_generation_evaluator` selects a variant for generation.
  The CLI option replaces `--no-block-contrib-ops` with `--block-contrib-ops no`.
- `ExportOptions(strategy="block")` builds Transformers
  `WhisperForConditionalGeneration` as a pipeline with encoder and decoder stages
  (export either stage with `block_component`); the encoder accepts audio shorter than
  30 seconds and also returns the cross-attention keys and values consumed by
  the decoder.
- `ExportOptions(strategy="block")` and `export --format transformers` build
  Transformers `Qwen2ForCausalLM` checkpoints with full attention.
- `ExportOptions(strategy="block")` builds Transformers
  `Gemma3ForConditionalGeneration` as a pipeline with vision and decoder stages
  (export either stage with `block_component`); the vision graph returns the projected
  image embeddings that the decoder merges into the image tokens.
- Added support for exporting `sktime` `MLPRegressor` models to ONNX.
- Added locked Pixi environments, a core CI workflow and weekly dependency updates.
- CI uploads the pytest CSV reports as optional artifacts and aggregates the coverage
  of all CI jobs.
- The precision tables report the operator mode (standard or `com.microsoft`) of block
  exports.
- Added generated documentation of the BlockBuilder architectures and model ids, and of
  the block exporter rewritings and generation pipelines.

## [0.2.15] - 2026-12-18

### New Features

- `ExtTestCase` appends the status of tests to a CSV report (date, commit,
  library, model id, scenario, dtype, provider, options) when
  `YOBX_PRECISION_REPORT` is set. Pytest writes it by default in
  `precision_report.csv`, option `--precision-report=` disables it.
  Conversions made with the `to_onnx` functions of every library are recorded
  through `yobx.helpers.to_onnx_helper.record_conversion`.
- PyTorch ONNX export can capture a full graph from a static inference sample
  with `ExportOptions(strategy="compile")` or `yobx.torch.compile_for_onnx`.
- `ExportOptions(strategy="block")` builds a Transformers `LlamaForCausalLM`
  (such as `arnir0/Tiny-LLM`) layer by layer with the onnx-light builder,
  without tracing, with a key/value cache bound for native generation.
  `block_quantization` supports int2, int4, and int8 linear weights without
  changing the activation or cache dtype. Quantized exports use `MatMulNBits`
  by default; `block_contrib_ops=False` uses an equivalent local function
  built from standard ONNX operators.
- `python -m yobx export` converts trusted serialized scikit-learn estimators
  and PyTorch modules, or models defined in Python files, to ONNX.
  `python -m yobx architecture` produces descriptive, non-executable ONNX graphs
  for Transformers decoder-only models, including prefill and KV-cache decoding.
- Scikit-learn export supports deterministic `IterativeImputer` and native
  categorical splits in trees and forests, and records converter provenance
  on ONNX nodes.
- Scikit-learn export can opt into `OnnxScriptGraphBuilder` or
  `SpoxGraphBuilder` via `builder_cls`. The default builder and returned
  onnx-light artifacts are unchanged.
- TensorFlow export adds Keras 3 operator coverage and supports sliding-window
  Keras attention.

### Improvements

- Unquantized Transformers block exports reference the original Safetensors
  shards directly. Quantized exports write derived weights once.
- Exports default to ONNX opset 28.
- `OnnxLightGraphBuilder` delegates node creation, initializers, and shape
  inference to the native builder. It reads graph inputs and outputs through
  native views without copying them. Graph input annotations cannot be
  changed after an input has been consumed.
- Supports scikit-learn 1.10.0 alongside 1.9.1.
- Renamed `yobx agg` to `yobx bench-report`. Graph rendering now uses
  `yobx print dot` and `yobx print mermaid`. Transformers decoder exports now
  use `yobx export MODEL --format transformers -o MODEL.onnx`.
- `yobx model-id` saves a Transformers checkpoint for later export, with
  pretrained weights by default or random weights with `--random-weights`.
  The Python API `yobx.transformers_model.download_transformers_model`
  downloads an unchanged Hub snapshot, including sharded weights, without
  loading the model.

### Removed

- Removed the standalone CLI commands `dot`, `mermaid`, `export-transformers`,
  `partition`, `validate`, `render-gallery`, and
  `run-doc-examples`. The Python loading and validation APIs remain available.
- Removed FLOPs estimation, including `yobx.xshape.cost_inference`,
  `InferenceMode.COST`, the `run_node(cost=...)` option, and symbolic FLOPs
  report APIs and Excel sheets. Model statistics retain node counts and shapes.
- Removed the Python shape and type inference engines from `yobx.xshape`
  (`_builder_runtime`, `_inference_runtime`, `_shape_runtime`, `type_inference`
  and the node-based `set_shape_type_op_any_*` functions) and dead
  `yobx.xbuilder` modules (`builder_stats_helper`, `_initializer_info`,
  `_function_options`, `_infer_shapes_options`); onnx-light performs this work.
- Removed the `yobx.xbuilder` compatibility exports and modules. Import
  `OnnxLightGraphBuilder`, `OnnxLightGraphBuilderOpset`,
  `OnnxLightOptimizationOptions`, and `FunctionOptions` from
  `yobx.builder.onnxlight`; removed the unused `InferShapesOptions`.
  The remaining internal wrappers moved to `yobx.torch.interpreter`, and
  `yobx.xbuilder` was removed.
- Removed `yobx.xshape.shape_type_compute`: Torch converters now use native
  onnx-light shape and type inference, with device metadata tracked by the Torch builder.
- Removed `yobx.xshape`, including `NativeShapeInference`, the `ShapeBuilder`
  compatibility alias, and `InferenceMode`. Model inspection and examples use
  onnx-light's `ShapesContext` and `infer_shapes_model` directly.
- Removed unused Python shape compatibility and reshape utilities from
  `yobx.xshape`; Torch-specific shape predicates now live under `yobx.torch`.
- Removed `OnnxLightGraphBuilder.move_initializers_to_constant`; function
  export lowers initializers according to `FunctionOptions` without rebuilding
  the graph.

### Documentation & CI

- Bumped the release version to `0.2.15`.
- Requires `onnx-light>=0.2.15`; CI installs the published `0.2.15` wheel.
- Adds a CI job running `unittests/parity/with_skl2onnx` against skl2onnx and onnxmltools `main`,
  and ports the skl2onnx unit tests added since September 2026.
- The scikit-learn gallery compares the onnx-light, ONNXScript, and Spox
  builders, and CI tests both optional builders.

### Bug Fixes

- Detects outer-scope input captures in nested ONNX graph lists.
- PyTorch export fixes slice assignment and scatter, bilinear resize sizing
  and scales, mixed-precision and empty-batch GroupNorm, and `embedding_bag`
  padding.
- Scikit-learn export fixes `KernelPCA` with a cosine kernel and `Normalizer`
  for near-zero rows, and respects `OrdinalEncoder` output dtypes for boolean
  and string inputs.
- `StackingClassifier` maps the final estimator's encoded labels back to
  `classes_`; XGBoost converters keep only the rounds up to `best_iteration`
  after early stopping; `PolynomialFeatures` converts with opsets below 13.
- Fixes scikit-learn converters to match skl2onnx's recent tests: Pipeline subclasses,
  `SGDClassifier(loss='modified_huber')`, log-link `HistGradientBoostingRegressor`,
  voting with dropped estimators, OvO string labels, `Normalizer`, `OrdinalEncoder`,
  `KNNImputer`, and `CalibratedClassifierCV` (temperature scaling, exact decision
  functions, `FrozenEstimator`).
- Ports the skl2onnx and onnxmltools tests merged on 2026-12-02 and fixes `SimpleImputer`
  (drops empty training features), hard-vote `BaggingClassifier`, and
  `LGBMRegressor(reg_sqrt=True)`.
- Ports December 15 skl2onnx parity tests and fixes `OneHotEncoder` category
  handling, `IsolationForest` single-sample conversion, voting and
  one-vs-rest classifier outputs, sublinear TF-IDF at older opsets, integer
  Gaussian projection, exponential-loss probabilities, and
  `FixedThresholdClassifier` conversion.

## [0.2.0]

### New Features

- Uses `onnx-light==0.2.0` for native graph building, pattern optimization,
  and symbolic shape inference. The reference `onnx` package is no longer
  a required dependency.

### Improvements

- Requires Python 3.12 or newer and NumPy 2.2 or newer.
- Updates optional dependencies to scikit-learn 1.9.1 or newer, pandas 3.1.0
  or newer, and polars 2.0.0 or newer.
- Updates optional deep-learning dependencies to PyTorch 2.14.1 or newer,
  Transformers 5.20.2 or newer, TensorFlow 2.21 or newer, and JAX 0.12.0.1
  or newer.

### Documentation & CI

- Bumped the release version to `0.2.0`.
- Builds a universal Python wheel and source distribution on tag pushes or
  manual runs, and creates or updates the corresponding GitHub Release assets.
- Drops legacy PyTorch, Transformers, TensorFlow, and JAX release coverage
  from CI, retaining latest-version coverage.
- Runs documentation builds weekly and on manual dispatch, and opens an issue
  when a documentation build fails.
