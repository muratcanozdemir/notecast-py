"""Keep README.md and docs/ honest.

- Every ```python block runs on its own, in a temporary directory with a
  fresh database and the Ollama stub (see conftest.py). It fails the test
  if it raises, so examples should assert what they show.
- Every `notecast …` command line in a ```bash/```sh block must name a real
  command and real options (checked by parsing it with `--help` appended).

A block is skipped when the line just before it is

    <!-- docs-test: skip -->

Skipped bash blocks are still checked for command names and options; only
python blocks are not run.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
from click.testing import CliRunner

from notecast import cli

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
FENCE = re.compile(r"^```(\w+)[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
SKIP = "<!-- docs-test: skip -->"


def _blocks(languages: set[str], *, honour_skip: bool) -> list[tuple[str, str]]:
    blocks = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for match in FENCE.finditer(text):
            if match.group(1) not in languages:
                continue
            before = text[: match.start()].rstrip().rsplit("\n", 1)[-1].strip()
            if honour_skip and before == SKIP:
                continue
            line = text[: match.start()].count("\n") + 1
            blocks.append((f"{page.relative_to(ROOT)}:{line}", match.group(2)))
    return blocks


PYTHON = _blocks({"python"}, honour_skip=True)


def _commands() -> list[tuple[str, list[str]]]:
    out = []
    for where, code in _blocks({"bash", "sh", "shell"}, honour_skip=False):
        for line in code.replace("\\\n", " ").splitlines():
            for part in re.split(r"&&|;", line):
                words = shlex.split(part, comments=True)
                if words[:1] == ["notecast"]:
                    out.append((where, words[1:]))
    return out


COMMANDS = _commands()


def test_the_docs_have_examples():
    assert len(PYTHON) >= 3
    assert len(COMMANDS) >= 40


@pytest.mark.parametrize(("where", "code"), PYTHON, ids=[w for w, _ in PYTHON])
def test_doc_python_example_runs(where, code, sandbox):
    # the code is this repository's own documentation
    exec(compile(code, where, "exec", dont_inherit=True), {"__name__": "__main__"})  # noqa: S102


@pytest.mark.parametrize(
    ("where", "args"), COMMANDS, ids=[f"{w} {' '.join(a)}" for w, a in COMMANDS]
)
def test_doc_command_is_valid(where, args):
    # Click handles --help eagerly, after it has parsed (and rejected) any
    # unknown command or option before it; nothing is executed.
    result = CliRunner().invoke(cli.cli, [*args, "--help"])
    assert result.exit_code == 0, f"{where}: notecast {' '.join(args)}\n{result.output}"
