"""
Adds option ``--precision-report=<file.csv>`` to pytest. It sets the
environment variable :data:`yobx.ext_test_case.PRECISION_REPORT_ENV`,
:class:`yobx.ext_test_case.ExtTestCase` appends one row per test which
calls ``add_report_info`` or whose name contains ``<dtype>_<provider>``.
Without pytest, set the environment variable::

    YOBX_PRECISION_REPORT=report.csv python -m unittest discover unittests/torch/in_transformers
"""

import os

from yobx.ext_test_case import PRECISION_REPORT_ENV


def pytest_addoption(parser):
    parser.addoption(
        "--precision-report",
        default=None,
        metavar="PATH",
        help="Appends to a CSV file the status of tests by model id, dtype and provider.",
    )


def pytest_configure(config):
    path = config.getoption("--precision-report")
    if path:
        os.environ[PRECISION_REPORT_ENV] = os.path.abspath(path)
