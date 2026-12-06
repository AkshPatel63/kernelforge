"""Terminal presentation for the demo: colors, verdict labels, short error messages.

Colors are off when output is not a terminal or NO_COLOR is set (logs stay clean).
"""
import os
import shutil
import sys

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code):
    return (lambda s: f"\033[{code}m{s}\033[0m") if _COLOR else (lambda s: str(s))


bold, dim, green, red, yellow, cyan, magenta = (_c("1"), _c("2"), _c("1;32"), _c("1;31"),
                                                _c("1;33"), _c("36"), _c("1;35"))

WIDTH = min(110, shutil.get_terminal_size((104, 30)).columns)
RULE = "━" * WIDTH

VERDICT = {
    "ok": ("✓", "VERIFIED", green),
    "incorrect": ("✗", "WRONG OUTPUT", red),
    "cheating": ("✗", "CHEATING", red),
    "compile_error": ("✗", "COMPILE ERROR", red),
    "runtime_error": ("✗", "CRASHED", red),
    "timeout": ("✗", "TIMEOUT", red),
    "no_code": ("!", "NO CODE", yellow),
    "infra_error": ("!", "INFRA ERROR", yellow),
    "wrong_gpu": ("!", "WRONG GPU", yellow),
}


def verdict(status):
    mark, label, color = VERDICT.get(status, ("?", status.upper(), yellow))
    return color(mark), color(f"{label:13s}")


def short_error(text, n=78):
    """The most informative single line of an error/traceback."""
    lines = [l.strip() for l in (text or "").strip().splitlines() if l.strip()]
    for l in reversed(lines):
        if l.startswith(("Repro command", "File ", "^", "~")):
            continue
        return l[:n] + ("…" if len(l) > n else "")
    return ""


def clip(text, n):
    text = " ".join((text or "").split())
    return text[:n - 1] + "…" if len(text) > n else text


def banner(title, rows):
    print(cyan(RULE))
    print(bold(f" {title}"))
    for k, v in rows:
        print(f" {dim(f'{k:11s}')} {v}")
    print(cyan(RULE))
