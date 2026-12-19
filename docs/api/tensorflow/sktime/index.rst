.. _l-tensorflow-sktime:

yobx.tensorflow.sktime
======================

Install the ``sktime`` and ``tensorflow`` extras (see :ref:`l-install`) to
export a fitted ``sktime.regression.deep_learning.mlp.MLPRegressor`` with
:func:`yobx.to_onnx`. The ONNX graph accepts a three-dimensional NumPy input
with shape ``(batch, channels, timepoints)`` and returns a one-dimensional
prediction array, matching ``predict``. TensorFlow is needed only for export,
not to run the resulting ONNX model.

.. automodule:: yobx.tensorflow.sktime.mlp
    :members:
