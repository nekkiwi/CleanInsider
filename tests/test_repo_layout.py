"""Repo-layout guards: dependency files referenced by CI / deploy exist, and the
legacy v1 entry points stay out of the repo root."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
REQ_TOKEN = re.compile(r"[\w./-]*requirements[\w./-]*\.txt")
LEGACY_ENTRY_POINTS = [
    "evaluate_strategies.py",
    "run_backtest.py",
    "run_inference.py",
    "run_reconcile.py",
    "run_robustness.py",
    "scrape_data.py",
    "train_walk_forward.py",
]


def _pip_r_paths(text: str) -> list[str]:
    """`-r <file>` arguments of every `pip install` line (not e.g. `read -r`)."""
    return [
        p
        for line in text.splitlines()
        if re.search(r"\bpip3?\s+install\b", line)
        for p in re.findall(r"(?:-r|--requirement)\s+(\S+)", line)
    ]


def _walk(node):
    """Yield every (key, value) pair in a parsed YAML document."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def _workflow_requirement_paths(path: Path) -> set[str]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for key, value in _walk(doc):
        if key == "cache-dependency-path" and isinstance(value, str):
            found.update(line.strip() for line in value.splitlines() if line.strip())
        elif key == "run" and isinstance(value, str):
            found.update(_pip_r_paths(value))
    # anything else that names a requirements file (comments included)
    found.update(REQ_TOKEN.findall(path.read_text(encoding="utf-8")))
    return found


def _dockerfile_requirement_paths() -> set[str]:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    found = set(_pip_r_paths(text))
    for line in text.splitlines():
        m = re.match(r"\s*COPY\s+(?:--\S+\s+)*(\S+)\s+\S+\s*$", line)
        if m and "requirements" in m.group(1):
            found.add(m.group(1))
    found.update(REQ_TOKEN.findall(text))
    return found


def test_workflows_found():
    names = {p.name for p in WORKFLOWS}
    assert {"ci.yaml", "live_daemon.yaml"} <= names


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_requirement_files_exist(workflow):
    paths = _workflow_requirement_paths(workflow)
    missing = sorted(p for p in paths if not (ROOT / p).is_file())
    assert not missing, f"{workflow.name} references missing files: {missing}"


def test_workflows_install_from_requirements_dir():
    for wf in WORKFLOWS:
        doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
        for key, value in _walk(doc):
            if key == "run" and isinstance(value, str):
                for p in _pip_r_paths(value):
                    assert p.startswith("requirements/"), (wf.name, p)


def test_dockerfile_requirement_files_exist():
    paths = _dockerfile_requirement_paths()
    assert "requirements/live.txt" in paths
    missing = sorted(p for p in paths if not (ROOT / p).is_file())
    assert not missing, f"Dockerfile references missing files: {missing}"


def test_dockerfile_installs_what_it_copies():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = {
        m.group(2)
        for m in re.finditer(r"^\s*COPY\s+(?:--\S+\s+)*(\S+)\s+(\S+)\s*$", text, re.M)
        if "requirements" in m.group(1)
    }
    installed_paths = _pip_r_paths(text)
    assert installed_paths, "Dockerfile installs no requirements file"
    for installed in installed_paths:
        assert (
            installed in copied
        ), f"Dockerfile installs {installed} but never copies it"


def test_no_legacy_entry_points_in_root():
    stray = [n for n in LEGACY_ENTRY_POINTS if (ROOT / n).exists()]
    assert not stray, f"legacy v1 entry points belong in legacy/: {stray}"
    for name in LEGACY_ENTRY_POINTS:
        assert (ROOT / "legacy" / name).is_file(), name


def test_no_requirements_files_in_root():
    assert not sorted(p.name for p in ROOT.glob("requirements*.txt"))
