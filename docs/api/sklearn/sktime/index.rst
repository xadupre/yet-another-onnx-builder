.. _l-sktime-converters:

yobx.sklearn.sktime
===================

Install the ``sktime`` extra (see :ref:`l-install`) and use :func:`yobx.to_onnx`
to export fitted sktime estimators with a
three-dimensional NumPy input of shape ``(batch, channels, timepoints)``.
``TimeSeriesForestRegressor`` accepts one channel and is also supported by
:func:`yobx.sklearn.to_onnx` without TensorFlow. ``MLPRegressor`` also requires
the ``tensorflow`` extra for export. Neither exported ONNX model requires
TensorFlow to run.

.. automodule:: yobx.sklearn.sktime.time_series_forest
    :members:

.. automodule:: yobx.sklearn.sktime.mlp
    :members:
