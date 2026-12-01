# Python packaging with uv

Tags: tech, python

`uv init` creates a project with `pyproject.toml`; `uv add` records a
dependency and updates `uv.lock`. `uv build` produces the sdist and wheel,
and trusted publishing lets CI upload to PyPI without a stored token.
