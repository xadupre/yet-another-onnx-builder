"""Tests the pip constraints written for the CI jobs."""

import importlib.util
import pathlib
import unittest

from packaging.version import Version

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_script():
    """Returns the module ``.github/scripts/ci_constraints.py``."""
    path = ROOT / ".github" / "scripts" / "ci_constraints.py"
    spec = importlib.util.spec_from_file_location("ci_constraints", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCiConstraints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = load_script()
        cls.floors = cls.script.converter_floors()
        cls.pins = {}
        for line in cls.script.PINS.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                name, version = line.split("==")
                cls.pins[cls.script.canonical_name(name)] = version.strip()

    def test_floors(self):
        """Reads the minimum versions of the converter libraries, not the dev tools."""
        self.assertEqual(self.floors["scikit-learn"], "1.8.0")
        self.assertIn("torch", self.floors)
        self.assertNotIn("pandas", self.floors)

    def test_pins_cover_floors(self):
        """Pins every converter library at or above its minimum version."""
        for name, floor in self.floors.items():
            with self.subTest(name=name):
                self.assertIn(name, self.pins)
                self.assertGreaterEqual(Version(self.pins[name]), Version(floor))

    def test_modes(self):
        """Pins the minimum versions (oldest) or keeps the Dependabot pins (latest)."""
        latest = self.script.make_constraints("latest")
        oldest = self.script.make_constraints("oldest")
        self.assertEqual(latest, self.script.PINS.read_text().rstrip("\n") + "\n")
        self.assertIn("scikit-learn==1.8.0\n", oldest)
        self.assertIn(f"numpy=={self.pins['numpy']}\n", oldest)
        with self.assertRaises(ValueError):
            self.script.make_constraints("unknown")

    def test_survival(self):
        """Caps scikit-learn for scikit-survival and sktime, keeps lower versions."""
        cap = self.script.SURVIVAL_CAPS["scikit-learn"]
        latest = self.script.make_constraints("latest", survival=True)
        oldest = self.script.make_constraints("oldest", survival=True)
        expected = min(self.pins["scikit-learn"], cap, key=Version)
        self.assertIn(f"scikit-learn=={expected}\n", latest)
        self.assertIn("scikit-learn==1.8.0\n", oldest)
        self.assertGreater(self.script.version_key("1.10.0"), self.script.version_key("1.9.1"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
