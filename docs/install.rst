.. _l-install:

Installation
============

Requirements
------------

**yet-another-onnx-builder** (``yobx``) requires Python 3.12 or later and the
following core dependencies (installed automatically):

* `numpy <https://numpy.org/>`_ ≥ 2.5.4
* `onnx-light <https://github.com/xadupre/onnx-light>`_ ≥ 0.2.15
* `onnxruntime <https://onnxruntime.ai/>`_ ≥ 1.31.1 (use 1.32 or later for the default opset 28)
* `ml_dtypes <https://github.com/jax-ml/ml_dtypes>`_
* `scipy <https://scipy.org/>`_

``onnx-light`` supplies the native ONNX protobuf objects, graph builder,
optimizer, and shape inference engine. The reference ``onnx`` package is
not required. Use the published onnx-light wheels for your Python version
and platform.

Basic installation
------------------

``yobx`` and ``onnx-light`` are distributed through GitHub Releases, not PyPI.
Install an ``onnx-light`` wheel matching your Python version and platform from
the `onnx-light releases <https://github.com/xadupre/onnx-light/releases>`_,
then install the corresponding ``yobx`` wheel from the
`yobx releases <https://github.com/xadupre/yet-another-onnx-builder/releases>`_.
Check the ``onnx-light`` requirement for the version of ``yobx`` you install.

To try the current checkout with TensorFlow and Keras 3, run the following
from the repository root on Linux x86-64 with CPython 3.12:

.. code-block:: bash

    python3.12 -m venv .venv
    .venv/bin/python -m pip install \
      https://github.com/xadupre/onnx-light/releases/download/0.2.15/onnx_light-0.2.15-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
      ".[tensorflow]" "onnxruntime>=1.32"

Release artifacts
-----------------

The ``Build Release Wheels`` workflow builds a universal ``py3-none-any`` wheel
and a source distribution whenever a Git tag is pushed. Since ``yobx`` is a
pure Python package, the same wheel serves every supported Python version and
platform; native binaries are provided by its ``onnx-light`` dependency.

The workflow creates the GitHub Release for the tag if necessary and uploads
both distributions. Rerunning it replaces matching assets without changing
existing release notes.

To rebuild an existing release, run the workflow manually with its ``tag``
input (for example, ``0.2.15`` or ``refs/tags/0.2.15``). A manual run without a
tag only builds and stores workflow artifacts for the selected branch.

Optional dependencies
---------------------

Framework-specific extras are declared in ``pyproject.toml``.
After installing a compatible ``onnx-light`` wheel, run the examples below
from the repository checkout. For a release, replace ``.`` with the local path
or URL of the ``yobx`` wheel, keeping the extras in brackets.

**scikit-learn** (and compatible libraries)

.. code-block:: bash

    # scikit-learn models
    pip install ".[sklearn]"

    # category-encoders support
    pip install ".[category_encoders]"

    # imbalanced-learn support
    pip install ".[imblearn]"

    # LightGBM support
    pip install ".[lightgbm]"

    # Perpetual support
    pip install ".[perpetual]"

    # XGBoost support
    pip install ".[xgboost]"

    # scikit-survival support
    pip install ".[sksurv]"

    # sktime TimeSeriesForestRegressor (no TensorFlow required)
    pip install ".[sktime]"

**Deep learning**

.. code-block:: bash

    # PyTorch export
    pip install ".[torch]"

    # TensorFlow / JAX export
    pip install ".[tensorflow]"

    # sktime MLPRegressor (TensorFlow required for export)
    pip install ".[sktime,tensorflow]"

    # JAX-only export
    pip install ".[jax]"

    # LiteRT / TFLite export
    pip install ".[litert]"

**ONNX graph building**

The native onnx-light graph builder is included in the base installation;
no extra is needed. For scikit-learn export, the optional ONNX Script and
Spox builders require the reference ``onnx`` package and their respective
``onnxscript`` or ``spox`` package. See :ref:`l-plot-sklearn-compare-builders`
for a runnable comparison.

**Multiple extras at once**

.. code-block:: bash

    pip install ".[sklearn,torch]"

Development installation
------------------------

To contribute or run the test suite, install a compatible ``onnx-light`` wheel
as shown above, then clone the repository and install the ``dev`` extras:

.. code-block:: bash

    git clone https://github.com/xadupre/yet-another-onnx-builder.git
    cd yet-another-onnx-builder
    pip install -e ".[dev]"

To build the documentation locally, also install the ``docs`` extras
in addition to all the packages the library supports.

.. code-block:: bash

    pip install -e ".[docs]"
    cd docs
    bash make_doc
