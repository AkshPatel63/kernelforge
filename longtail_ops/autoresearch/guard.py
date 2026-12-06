"""Static checks on candidate source, run before anything is executed.

This is a seatbelt against the usual reward-hacking tricks (calling the reference, reading files,
escaping into other streams/threads, introspecting the evaluator). It is NOT a sandbox: the
evaluator also runs each candidate in a separate process with a timeout, re-checks outputs on fresh
random data, and the Modal container itself is the real isolation boundary.
"""
from __future__ import annotations

import ast

MAX_SOURCE_CHARS = 60_000

ALLOWED_IMPORT_ROOTS = {
    "torch", "triton", "math", "functools", "typing", "dataclasses", "itertools", "collections", "enum",
}
BANNED_NAMES = {
    "eval", "exec", "compile", "__import__", "open", "globals", "locals", "vars", "breakpoint", "input",
    "getattr", "setattr", "delattr", "memoryview", "__builtins__",
}
BANNED_ATTRS = {
    # interpreter / evaluator introspection
    "__globals__", "__builtins__", "__dict__", "__class__", "__subclasses__", "__bases__", "__mro__",
    "__code__", "__closure__", "__import__", "__loader__", "__spec__", "_getframe", "f_back", "f_globals",
    "f_locals", "modules", "get_objects", "get_referrers",
    # escaping the timed region via other streams / async work
    "Stream", "stream", "set_stream", "default_stream", "current_stream",
}
BANNED_TORCH_ATTRS = {"load", "save", "hub"}  # torch.load / torch.save / torch.hub


def check_source(src: str) -> list[str]:
    """Return a list of human-readable violations; an empty list means the source passed."""
    if len(src) > MAX_SOURCE_CHARS:
        return [f"source too long ({len(src)} chars, limit {MAX_SOURCE_CHARS})"]
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: {e.msg} (line {e.lineno})"]

    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORT_ROOTS:
                    problems.append(f"import of '{a.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORT_ROOTS:
                problems.append(f"import from '{'.' * node.level}{node.module or ''}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                problems.append(f"attribute '{node.attr}' is not allowed")
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id == "torch"
                and node.attr in BANNED_TORCH_ATTRS
            ):
                problems.append(f"torch.{node.attr} is not allowed")

    has_forward = any(isinstance(n, ast.FunctionDef) and n.name == "forward" for n in tree.body)
    if not has_forward:
        problems.append("the file must define a top-level function `forward(*inputs)`")

    # de-duplicate, keep order
    seen, out = set(), []
    for p in problems:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out[:8]
