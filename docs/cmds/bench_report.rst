-m yobx bench-report ... combine benchmark results
==================================================

The command aggregates statistics produced by benchmarks.
It reads one or more CSV files (or ZIP archives containing CSV files),
combines them into a single dataset, and writes an Excel workbook with
multiple tabs – one per *view*.

Description
+++++++++++

See :class:`yobx.helpers.cube_helper.CubeLogsPerformance`.

.. runpython::

    from yobx._command_lines_parser import get_parser_bench_report

    get_parser_bench_report().print_help()

Examples
++++++++

Basic aggregation from a set of ZIP archives:

.. code-block:: bash

    python -m yobx bench-report results.xlsx raw/*.zip -v 1

Drop the raw-data sheet, keep only the most recent run per key set, and
filter out a specific exporter:

.. code-block:: bash

    python -m yobx bench-report results.xlsx raw/*.zip raw/*.csv -v 1 \
        --no-raw --keep-last-date --filter-out "exporter:test-exporter"

Create a time-series view (no recent-only filtering):

.. code-block:: bash

    python -m yobx bench-report history.xlsx raw/*.csv -v 1 --no-raw \
        --no-recent
