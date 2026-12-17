CMDs
====

The library implements a couple of command lines.

.. code-block:: bash

    python -m yobx

.. runpython::

    from yobx._command_lines_parser import get_main_parser

    get_main_parser().print_help()

.. toctree::
    :maxdepth: 1

    bench_report
    export
    find
    model_id
    print
    stats

The ``architecture`` command is documented in :doc:`../api/torch/architecture`.
