def register():
    try:  # noqa: SIM105
        from . import frozen_estimator  # noqa: F401
    except ImportError:
        # sklearn.frozen was introduced in scikit-learn==1.6
        pass
