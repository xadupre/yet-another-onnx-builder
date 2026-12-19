"""Tests coverage of the Pixi lockfile."""

import pathlib
import tomllib
import unittest

import yaml


class TestPixiLock(unittest.TestCase):
    def test_update_dispatches_validation(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        workflow_dir = root / ".github" / "workflows"
        update = yaml.load(
            (workflow_dir / "update_pixi_lock.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        validation = yaml.load(
            (workflow_dir / "cq_pixi.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader
        )
        self.assertIn("workflow_dispatch", validation["on"])
        self.assertEqual(update["permissions"]["actions"], "write")
        steps = update["jobs"]["update"]["steps"]
        create = next(step for step in steps if step.get("id") == "pull-request")
        dispatch = next(step for step in steps if step.get("name") == "Dispatch Pixi validation")
        self.assertLess(steps.index(create), steps.index(dispatch))
        self.assertEqual(
            dispatch["if"],
            "steps.pull-request.outputs.pull-request-operation == 'created' || "
            "steps.pull-request.outputs.pull-request-operation == 'updated'",
        )
        self.assertEqual(
            dispatch["env"]["PR_BRANCH"], "${{ steps.pull-request.outputs.pull-request-branch }}"
        )
        self.assertEqual(dispatch["env"]["GH_TOKEN"], "${{ github.token }}")
        self.assertEqual(dispatch["env"]["GH_REPO"], "${{ github.repository }}")
        self.assertEqual(dispatch["run"], 'gh workflow run cq_pixi.yml --ref "$PR_BRANCH"')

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
