from .. import traceable_converter


def register():
    from . import (
        binarizer,
        function_transformer,
        kbins_discretizer,
        kernel_centerer,
        label_binarizer,
        max_abs_scaler,
        min_max_scaler,
        normalizer,
        one_hot_encoder,
        ordinal_encoder,
        polynomial_features,
        power_transformer,
        quantile_transformer,
        robust_scaler,
        spline_transformer,
        standard_scaler,
    )
