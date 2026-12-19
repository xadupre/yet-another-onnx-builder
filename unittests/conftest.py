"""
Adds option ``--precision-report=<file.csv or file.md>`` to pytest. It sets the
environment variable :data:`yobx.ext_test_case.PRECISION_REPORT_ENV`,
:class:`yobx.ext_test_case.ExtTestCase` appends one row per test which
calls ``add_report_info`` or whose name contains ``<dtype>_<provider>``.
The report is enabled by default and written in ``precision_report.csv``
at the root of the repository unless the environment variable is already set.
``--precision-report=`` disables it.
Without pytest, set the environment variable::

    YOBX_PRECISION_REPORT=report.csv python -m unittest discover unittests/torch/in_transformers
"""

import os

from yobx.ext_test_case import PRECISION_REPORT_ENV

DEFAULT_PRECISION_REPORT = "precision_report.csv"


def pytest_addoption(parser):
    parser.addoption(
        "--precision-report",
        default=None,
        metavar="PATH",
        help=(
            "Appends test status by model id, dtype and provider as CSV or Markdown (.md), "
            f"defaults to {DEFAULT_PRECISION_REPORT!r} at the repository root, "
            "an empty value disables it."
        ),
    )


def pytest_configure(config):
    path = config.getoption("--precision-report")
    if path is None:
        path = os.environ.get(PRECISION_REPORT_ENV) or os.path.join(
            str(config.rootpath), DEFAULT_PRECISION_REPORT
        )
    if path:
        os.environ[PRECISION_REPORT_ENV] = os.path.abspath(path)
    else:
        os.environ.pop(PRECISION_REPORT_ENV, None)
