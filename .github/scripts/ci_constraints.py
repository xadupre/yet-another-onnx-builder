"""
Writes the pip constraints used by a CI job.

``.github/requirements/ci-requirements.txt`` pins every package installed by the CI,
Dependabot keeps these pins up to date. The converter libraries are the packages with
a minimum version in the optional extras of ``pyproject.toml`` (the development and
documentation extras excepted). Two sets of versions are available:

* ``latest``: the Dependabot pins,
* ``oldest``: the Dependabot pins, the converter libraries are pinned to their
  minimum version in ``pyproject.toml``.

``--survival`` caps scikit-learn for the jobs installing scikit-survival or sktime,
their latest releases do not support the latest scikit-learn yet.
"""

import argparse
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PINS = ROOT / ".github" / "requirements" / "ci-requirements.txt"
NOT_CONVERTERS = {"dev", "docs"}
# scikit-survival 0.28.0 and sktime 1.3.0 require scikit-learn<1.10.
# Remove the cap once their pinned releases support the pinned scikit-learn.
SURVIVAL_CAPS = {"scikit-learn": "1.9.1"}
REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$")


def canonical_name(name: str) -> str:
    """Returns the normalized name of a package."""
    return re.sub(r"[-_.]+", "-", name).lower()


def version_key(version: str) -> tuple:
    """Returns a comparable key for a release version such as ``1.9.1``."""
    return tuple(int(part) for part in version.split("."))


def converter_floors(pyproject: pathlib.Path = ROOT / "pyproject.toml") -> dict:
    """Returns the minimum version of every converter library."""
    extras = tomllib.loads(pyproject.read_text())["project"]["optional-dependencies"]
    floors = {}
    for extra, requirements in extras.items():
        if extra in NOT_CONVERTERS:
            continue
        for requirement in requirements:
            match = REQUIREMENT.match(requirement.split(";")[0])
            if match is None:
                raise ValueError(f"Unable to parse requirement {requirement!r}.")
            name = canonical_name(match.group(1))
            bounds = re.findall(r">=\s*([0-9][^,\s]*)", match.group(2))
            if not bounds:
                continue
            if floors.get(name, bounds[0]) != bounds[0]:
                raise ValueError(
                    f"{name!r} has two minimum versions {floors[name]!r} and {bounds[0]!r}."
                )
            floors[name] = bounds[0]
    return floors


def make_constraints(
    mode: str, pins: pathlib.Path = PINS, floors=None, survival: bool = False
) -> str:
    """
    Returns the constraints for one mode, ``latest`` or ``oldest``,
    ``survival`` applies :data:`SURVIVAL_CAPS`.
    """
    if mode not in ("latest", "oldest"):
        raise ValueError(f"Unexpected mode {mode!r}.")
    if floors is None:
        floors = converter_floors()
    lines = []
    for line in pins.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            lines.append(line)
            continue
        name = canonical_name(line.split("==")[0].strip())
        version = line.split("==")[1].strip()
        if mode == "oldest" and name in floors:
            version = floors[name]
        cap = SURVIVAL_CAPS.get(name) if survival else None
        if cap is not None and version_key(version) > version_key(cap):
            version = cap
        lines.append(f"{name}=={version}" if version != line.split("==")[1].strip() else line)
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    """Writes the constraints of the requested mode."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("mode", choices=["latest", "oldest"])
    parser.add_argument(
        "--survival", action="store_true", help="caps scikit-learn for scikit-survival and sktime"
    )
    parser.add_argument("-o", "--output", help="output file, standard output by default")
    args = parser.parse_args(argv)
    text = make_constraints(args.mode, survival=args.survival)
    if args.output:
        pathlib.Path(args.output).write_text(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
