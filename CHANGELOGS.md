# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.2.4] - Unreleased

### Removed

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

### Documentation & CI

- Bumped the release version to `0.2.4`.
- Requires `onnx-light==0.2.13` and installs its published wheel in CI.
- Adds a CI job running `unittests/parity/with_skl2onnx` against skl2onnx and onnxmltools `main`,
  and ports the skl2onnx unit tests added since September 2026.

### Bug Fixes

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
