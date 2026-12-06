"""Problem registry. Importing this package is cheap; a problem module (which imports torch) is only
imported when you ask for it with get_problem()."""
from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path


def list_problem_names() -> list[str]:
    here = Path(__file__).parent
    return sorted(
        m.name for m in pkgutil.iter_modules([str(here)]) if not m.name.startswith("_") and m.name != "base"
    )


def get_problem(name: str):
    if name not in list_problem_names():
        raise KeyError(f"unknown problem '{name}'. available: {list_problem_names()}")
    return importlib.import_module(f"autoresearch.problems.{name}").PROBLEM
