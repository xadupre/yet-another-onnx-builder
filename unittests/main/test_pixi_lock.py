"""Tests coverage of the Pixi lockfile."""

import pathlib
import tomllib
import unittest

import yaml


class TestPixiLock(unittest.TestCase):
    def test_lockfile_covers_environments(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        manifest = tomllib.loads((root / "pixi.toml").read_text(encoding="utf-8"))
        lock_path = root / "pixi.lock"
        self.assertTrue(lock_path.is_file(), "Generate pixi.lock with `pixi lock`.")
        lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(set(lock["environments"]), set(manifest["environments"]) | {"default"})
        platforms = set(manifest["workspace"]["platforms"])
        subdirs = {p["name"]: p.get("subdir", p["name"]) for p in lock["platforms"]}
        for name, environment in lock["environments"].items():
            with self.subTest(environment=name):
                packages = environment["packages"]
                self.assertEqual({subdirs[platform] for platform in packages}, platforms)
                for platform, locked in packages.items():
                    self.assertTrue(locked, f"{name}/{platform} has no locked packages")


if __name__ == "__main__":
    unittest.main(verbosity=2)
