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

    agg
    dot
    export
    export_transformers
    find
    load_transformers
    mermaid
    partition
    print
    render_gallery
    run_doc_examples
    stats
    validate
