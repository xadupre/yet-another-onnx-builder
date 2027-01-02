"""Tests optional dependency version requirements."""

import pathlib
import tomllib
import unittest

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


class TestOptionalDependencies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = pathlib.Path(__file__).resolve().parents[2]
        project = tomllib.loads((root / "pyproject.toml").read_text())
        cls.dependencies = project["project"]["dependencies"]
        cls.extras = project["project"]["optional-dependencies"]

    def assert_minimum_version(self, dependencies, name, minimum, extras=()):
        """Checks a requirement has an unconditional minimum version."""
        requirements = [Requirement(dep) for dep in dependencies]
        matches = [
            req for req in requirements if canonicalize_name(req.name) == canonicalize_name(name)
        ]
        self.assertEqual(len(matches), 1, f"Expected exactly one {name} requirement: {matches}")
        requirement = matches[0]
        self.assertIsNone(requirement.marker, str(requirement))
        self.assertIsNone(requirement.url, str(requirement))
        self.assertEqual(requirement.extras, set(extras), str(requirement))
        lower_bounds = [spec for spec in requirement.specifier if spec.operator == ">="]
        self.assertEqual(len(lower_bounds), 1, str(requirement))
        bound = Version(lower_bounds[0].version)
        self.assertGreaterEqual(bound, Version(minimum), str(requirement))
        self.assertTrue(requirement.specifier.contains(bound, prereleases=True), str(requirement))

    def test_openpyxl_is_optional(self):
        """Keeps Excel support out of the mandatory dependencies."""
        self.assertFalse(any(dep.startswith("openpyxl") for dep in self.dependencies))
        for extra in ("dev", "docs"):
            with self.subTest(extra=extra):
                self.assertIn("openpyxl", self.extras[extra])

    def test_pandas_versions(self):
        """Requires a supported pandas release in development and documentation extras."""
        for extra in ("dev", "docs"):
            with self.subTest(extra=extra):
                self.assert_minimum_version(self.extras[extra], "pandas", "3.1.2")

    def test_polars_version(self):
        """Requires a supported polars release in its optional extra."""
        self.assert_minimum_version(self.extras["polars"], "polars", "2.2.0")

    def test_sktime_version(self):
        """Keeps sktime optional and does not require TensorFlow for its forest converter."""
        self.assert_minimum_version(self.extras["sktime"], "sktime", "1.3.0")
        for dependencies in (self.dependencies, self.extras["sktime"]):
            self.assertNotIn("tensorflow", {Requirement(dep).name for dep in dependencies})
        self.assertNotIn("sktime", {Requirement(dep).name for dep in self.dependencies})

    def test_torch_version(self):
        """Requires a supported PyTorch release."""
        self.assert_minimum_version(self.extras["torch"], "torch", "2.16.0")

    def test_transformers_version(self):
        """Requires a supported Transformers release."""
        self.assert_minimum_version(self.extras["transformers"], "transformers", "5.27.1")

    def test_core_versions(self):
        """Requires supported versions of core dependencies."""
        for name, minimum in (("numpy", "2.5.5"), ("onnxruntime", "1.32.0")):
            with self.subTest(name=name):
                self.assert_minimum_version(self.dependencies, name, minimum)

    def test_jax_versions(self):
        """Requires supported JAX versions in both extras."""
        for extra, required_extras in (("jax", ("cpu",)), ("tensorflow", ())):
            with self.subTest(extra=extra):
                self.assert_minimum_version(self.extras[extra], "jax", "0.12.2", required_extras)

    def test_scikit_learn_versions(self):
        """Requires a supported scikit-learn release in every relevant extra."""
        for extra in (
            "category_encoders",
            "imblearn",
            "lightgbm",
            "perpetual",
            "sklearn",
            "sktime",
            "statsmodels",
            "transformers",
            "xgboost",
        ):
            with self.subTest(extra=extra):
                self.assert_minimum_version(self.extras[extra], "scikit-learn", "1.9.1")
                # scikit-survival 0.28 requires scikit-learn<1.10 and the extras
                # must be installable together.
                requirement = next(
                    Requirement(dep)
                    for dep in self.extras[extra]
                    if canonicalize_name(Requirement(dep).name) == "scikit-learn"
                )
                self.assertIn("1.9.1", requirement.specifier, str(requirement))

    def test_sksurv_scikit_learn_version(self):
        """Keeps scikit-survival on its supported scikit-learn versions."""
        self.assert_minimum_version(self.extras["sksurv"], "scikit-learn", "1.9.1")

    def test_minimum_version_check(self):
        """Checks version ordering, requirement names, and rejected constraints."""
        self.assert_minimum_version(
            ["other", "Example_Package >= 2.10"], "example-package", "2.9"
        )
        self.assert_minimum_version(["jax[cpu]>=0.13,<1"], "jax", "0.12.1", ("cpu",))
        for dependencies in (
            ["example-package>=2.8"],
            ["example-package>=2.9rc1"],
            ["example-package==2.9"],
            ["example-package>=2.9,!=2.9"],
            ["example-package>=2.9,<2.9"],
            ["example-package>=2.9; python_version >= '3.12'"],
            ["example-package[cpu]>=2.9"],
            ["example-package-extra>=2.9"],
            ["example-package>=2.9", "example_package>=2.10"],
        ):
            with self.subTest(dependencies=dependencies), self.assertRaises(AssertionError):
                self.assert_minimum_version(dependencies, "example-package", "2.9")


if __name__ == "__main__":
    unittest.main(verbosity=2)
