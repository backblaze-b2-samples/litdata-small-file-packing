import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

REPO = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
LOCK = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
PACKAGES = LOCK["package"]
ROOT = next(package for package in PACKAGES if package["source"] == {"editable": "."})


def test_litdata_uses_the_version_verified_for_b2_transport():
    requirements = [Requirement(value) for value in PROJECT["project"]["dependencies"]]
    assert [str(item.specifier) for item in requirements if item.name == "litdata"] == ["==0.2.78"]
    assert [package["version"] for package in PACKAGES if package["name"] == "litdata"] == ["0.2.78"]


def test_lock_agrees_with_project_dependencies():
    project = PROJECT["project"]
    assert ROOT["name"] == canonicalize_name(project["name"])
    assert ROOT["version"] == project["version"]
    expected = {Requirement(value) for value in project["dependencies"]}
    for extra, values in project["optional-dependencies"].items():
        expected.update(Requirement(f"{value}; extra == '{extra}'") for value in values)
    assert set(ROOT["metadata"]["provides-extras"]) == set(project["optional-dependencies"])
    assert locked_requirements(ROOT["metadata"]["requires-dist"]) == expected
    locked_dev = {
        group: locked_requirements(rows)
        for group, rows in ROOT["metadata"]["requires-dev"].items()
    }
    assert locked_dev == {
        group: {Requirement(value) for value in values}
        for group, values in PROJECT["dependency-groups"].items()
    }
    all_requirements = expected.union(*locked_dev.values())
    for requirement in all_requirements:
        versions = [
            package["version"] for package in PACKAGES
            if package["name"] == canonicalize_name(requirement.name)
        ]
        assert versions and all(version in requirement.specifier for version in versions), requirement


def locked_requirements(rows):
    return {
        Requirement(row["name"] + row.get("specifier", "") + (
            f"; {row['marker']}" if "marker" in row else ""
        ))
        for row in rows
    }


def test_every_external_package_has_hashed_artifacts():
    for package in PACKAGES:
        if package is ROOT:
            continue
        artifacts = [*package.get("wheels", [])]
        if "sdist" in package:
            artifacts.append(package["sdist"])
        assert artifacts, package["name"]
        for artifact in artifacts:
            assert re.fullmatch(r"sha256:[a-f0-9]{64}", artifact.get("hash", "")), package["name"]


def test_removed_server_and_extra_decoder_dependencies_are_not_locked():
    names = {package["name"] for package in PACKAGES}
    removed = {
        "fastapi", "starlette", "uvicorn", "gunicorn", "python-multipart",
        "pydantic-settings", "httptools", "uvloop", "watchfiles",
        "nodejs", "npm", "pnpm", "nextjs", "railway", "vercel",
        "tensorflow", "tensorflow-datasets", "tfds", "protobuf", "tfrecord",
    }
    assert not (names & removed)
    assert not any(name.startswith("tensorflow-") for name in names)


def test_python_312_baseline_is_consistent():
    assert (REPO / ".python-version").read_text(encoding="utf-8").strip() == "3.12"
    assert PROJECT["tool"]["ruff"]["target-version"] == "py312"
    for constraints in (PROJECT["project"]["requires-python"], LOCK["requires-python"]):
        supported = SpecifierSet(constraints)
        assert all(version in supported for version in ("3.12", "3.12.99"))
        assert all(version not in supported for version in ("3.11.99", "3.13", "4.0"))
