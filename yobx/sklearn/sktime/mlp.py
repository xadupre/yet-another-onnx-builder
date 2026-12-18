def export_mlp_regressor(model, args, **kwargs):
    """Exports a fitted sktime MLPRegressor through the TensorFlow converter."""
    model.check_is_fitted()
    if not isinstance(args, (tuple, list)) or len(args) != 1:
        raise ValueError("sktime MLPRegressor export expects one input in args, e.g. (X,).")

    import tensorflow as tf

    from ...tensorflow import to_onnx

    fitted_model = model.model_

    def predict(x):
        """Matches sktime's channel-first input and one-dimensional output."""
        return tf.squeeze(fitted_model(tf.transpose(x, (0, 2, 1)), training=False), axis=-1)

    return to_onnx(predict, args, **kwargs)
