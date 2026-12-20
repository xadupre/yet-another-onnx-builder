.. _l-howto-test-report:

Test report
===========

This page answers common *"how do I…"* questions about the CSV or Markdown report
produced by the unit tests. Every test inheriting from
:class:`yobx.ext_test_case.ExtTestCase` appends one row to the report
for every model converted with one of the ``to_onnx`` functions
(:func:`yobx.sklearn.to_onnx`, :func:`yobx.torch.to_onnx`,
:func:`yobx.tensorflow.to_onnx`, :func:`yobx.litert.to_onnx`,
:func:`yobx.sql.to_onnx`, ...).

The report has the following columns:

* ``date``: start of the test process
* ``commit``: commit hash of the repository the test file belongs to
* ``library``: converted library, ``torch-<strategy>`` for :epkg:`pytorch`
  when a strategy is specified
* ``model-id``: model class, module attribute ``MODEL_NAME`` if it exists
* ``scenario``: test name without prefix ``test_``
* ``dtype``: precision of the inputs (``fp32``, ``fp16``, ``int4``, ...)
* ``provider``: ``cpu``, ``cuda``, ...
* ``options``: options given to the conversion function
* ``status``: ``passed``, ``failed`` or ``skipped``
* ``test-name``: full test identifier (module, class and method), including
  the ``test_`` prefix when present
* ``block-contrib-ops``: requested ``com.microsoft`` operator mode for a block
  conversion: ``yes`` (enabled), ``no`` (standard operators only), or ``both``
  (standard model with a ``com.microsoft`` rewriting). Empty when no block
  conversion was recorded.

----

How to produce the report with pytest
-------------------------------------

The report is enabled by default and written in ``precision_report.csv``
at the root of the repository. Rows are appended. Remove the file or choose
a new path to start a new report, including when switching from an older
report without the ``block-contrib-ops`` column. Use a ``.md`` filename to
write a Markdown table instead of CSV.

When a GitHub Actions pytest job generates ``precision_report.csv``, download
it from the workflow run's **Artifacts** section. Reports are uploaded even
when tests fail; jobs that do not generate a report have no report artifact.

.. code-block:: bash

    # default file precision_report.csv
    pytest unittests/sklearn/linear_model
    # another file
    pytest unittests/torch/in_transformers/builders/ --precision-report=report.csv
    # Markdown table
    pytest unittests/torch/in_transformers/builders/ --precision-report=report.md
    # disabled
    pytest unittests/sklearn --precision-report=

How to produce the report without pytest
----------------------------------------

Set the environment variable ``YOBX_PRECISION_REPORT``.

.. code-block:: bash

    YOBX_PRECISION_REPORT=report.csv python -m unittest discover unittests/sklearn/linear_model

How to add information to the report
------------------------------------

A test may override the inferred values with
:meth:`yobx.ext_test_case.ExtTestCase.add_report_info`. Class attribute
``report_info`` defines default values, they are also used when a test is skipped
before it converts anything. A test whose name contains ``<dtype>_<provider>``
(for example ``test_discrepancy_int4_cuda``) gets both values from its name.

.. runpython::
    :showcode:

    import io
    import os
    import tempfile
    import unittest

    import numpy as np
    from sklearn.linear_model import LinearRegression

    from yobx.ext_test_case import PRECISION_REPORT_ENV, ExtTestCase
    from yobx.sklearn import to_onnx


    class TestLinearRegression(ExtTestCase):
        def test_linear_regression(self):
            for dtype in (np.float32, np.float64):
                X = np.random.randn(10, 3).astype(dtype)
                model = LinearRegression().fit(X, X.sum(axis=1))
                to_onnx(model, (X,), target_opset=21)

        def test_custom_fp16_cuda(self):
            self.add_report_info(library="custom", model_id="my/model", options={"opt": 1})
            self.skipTest("no GPU in this example")


    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "report.csv")
        os.environ[PRECISION_REPORT_ENV] = filename
        suite = unittest.TestLoader().loadTestsFromTestCase(TestLinearRegression)
        unittest.TextTestRunner(stream=io.StringIO()).run(suite)
        del os.environ[PRECISION_REPORT_ENV]
        with open(filename) as f:
            print(f.read())

How to record conversions made by a new library
-----------------------------------------------

Decorate its conversion function with
:func:`yobx.helpers.to_onnx_helper.record_conversion`. Its first two parameters
must be the model and the dummy inputs. Nested conversions are recorded once.

.. code-block:: python

    from yobx.helpers.to_onnx_helper import record_conversion


    @record_conversion("mylibrary")
    def to_onnx(model, args, target_opset=21):
        ...
