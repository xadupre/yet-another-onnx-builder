.. _l-block-builder-coverage:

BlockBuilder coverage
=====================

Registered architectures
------------------------

These Transformers model classes have a registered builder for
``ExportOptions(strategy="block")``. Multi-graph architectures require
``block_component`` to select a graph. Registration does not imply support
for every configuration or checkpoint of an architecture.

.. runpython::
   :rst:

   from yobx.torch.in_transformers.builders import BLOCK_BUILDERS, BLOCK_COMPONENT_BUILDERS

   def builder_link(cls):
       return f":class:`{cls.__name__} <{cls.__module__}.{cls.__name__}>`"

   for name in sorted(BLOCK_BUILDERS.keys() | BLOCK_COMPONENT_BUILDERS.keys()):
       if name in BLOCK_COMPONENT_BUILDERS:
           components = ", ".join(
               f"``{component}`` ({builder_link(cls)})"
               for component, cls in sorted(BLOCK_COMPONENT_BUILDERS[name].items())
           )
           print(f"* ``{name}``: {components}")
       else:
           print(f"* ``{name}``: {builder_link(BLOCK_BUILDERS[name])}")

Model IDs covered by tests
--------------------------

This list is generated from ``BLOCK_MODEL_*`` fixture declarations in the
BlockBuilder unit tests. It records the kind of coverage for each Hugging Face
model ID; synthetic fixtures do not validate the published weights.
The tests also cover locally constructed models that have no Hub ID.

.. runpython::
   :rst:

   import ast
   from pathlib import Path

   root = Path(__WD__).resolve().parents[2] if "__WD__" in locals() else Path.cwd()
   tests = root / "unittests" / "torch" / "in_transformers" / "builders"
   models = set()
   for path in tests.glob("test_*.py"):
       for node in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
           if isinstance(node, ast.Assign) and any(
               isinstance(target, ast.Name) and target.id.startswith("BLOCK_MODEL_")
               for target in node.targets
           ):
               models.add(ast.literal_eval(node.value))

   if not models:
       raise RuntimeError(f"No BlockBuilder model ID fixtures found in {tests}")
   for model_id, architecture, coverage in sorted(models):
       print(f"* `{model_id} <https://huggingface.co/{model_id}>`__ "
             f"(``{architecture}``): {coverage}")
