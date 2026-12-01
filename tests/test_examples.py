"""Run every script in examples/ against the Ollama stub (see conftest.py),
in a temporary working directory with its own database, so the examples
keep working as notecast changes."""

from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
PYTHON = sorted(EXAMPLES.glob("*.py"))
SHELL = sorted(EXAMPLES.glob("*.sh"))


def _run(script: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=120, check=False
    )


def test_there_are_examples():
    assert len(PYTHON) >= 1
    assert len(SHELL) >= 3


@pytest.mark.parametrize("script", PYTHON, ids=[p.name for p in PYTHON])
def test_python_example_runs(script, sandbox, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(script)])
    code: object = 0
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exit_:
        code = exit_.code
    assert code in (None, 0), f"{script.name} exited with {code}"
    assert capsys.readouterr().out.strip()


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("script", SHELL, ids=[p.name for p in SHELL])
def test_shell_example_runs(script, sandbox):
    result = _run(script, sandbox)
    assert result.returncode == 0, f"{script.name}:\n{result.stdout}\n{result.stderr}"
    assert "notes:" in result.stdout  # every script ends with `notecast status`


def test_quickstart_builds_a_graph(sandbox):
    result = _run(EXAMPLES / "quickstart.sh", sandbox)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "processed 8" in out
    assert "classified 8" in out
    assert "splits created: 0" not in out  # Tech has 4 notes > split_threshold 3
    assert "similar to 'Kubernetes" in out


def test_import_folder_reports_unchanged_then_updated(sandbox):
    result = _run(EXAMPLES / "import_folder.sh", sandbox)
    assert result.returncode == 0, result.stderr
    assert "added 0, updated 0, unchanged 8" in result.stdout
    assert "added 0, updated 1, unchanged 7" in result.stdout
