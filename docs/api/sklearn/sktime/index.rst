yobx.sklearn.sktime
===================

Use :func:`yobx.to_onnx` to export fitted sktime estimators with a
three-dimensional NumPy input of shape ``(batch, channels, timepoints)``.
``TimeSeriesForestRegressor`` accepts one channel and is also supported by
:func:`yobx.sklearn.to_onnx`. ``MLPRegressor`` uses the TensorFlow exporter.

.. automodule:: yobx.sklearn.sktime.time_series_forest
    :members:

.. automodule:: yobx.sklearn.sktime.mlp
    :members:
