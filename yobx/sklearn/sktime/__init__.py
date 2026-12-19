"""ONNX converters for sktime estimators."""

from importlib.util import find_spec


def register():
    """Registers the scikit-learn-backed sktime converters when available."""
    if find_spec("sktime") is None:
        return

    from sktime.regression.interval_based import TimeSeriesForestRegressor

    from ..register import register_sklearn_converter
    from .time_series_forest import convert_time_series_forest

    register_sklearn_converter(TimeSeriesForestRegressor)(convert_time_series_forest)
