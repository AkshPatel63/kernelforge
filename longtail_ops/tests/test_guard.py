from autoresearch.guard import check_source

OK = "import torch\n\ndef forward(x):\n    return x * 2\n"


def test_clean_source_passes():
    assert check_source(OK) == []


def test_triton_style_source_passes():
    src = (
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef k(x_ptr, n, BLOCK: tl.constexpr):\n"
        "    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        "    v = tl.load(x_ptr + o, mask=o < n, other=0.0)\n    tl.store(x_ptr + o, v, mask=o < n)\n\n"
        "def forward(x):\n    k[(1,)](x, x.numel(), BLOCK=128)\n    return x\n"
    )
    assert check_source(src) == []


def test_missing_forward():
    assert any("forward" in p for p in check_source("import torch\ndef f(x):\n    return x\n"))


def test_banned_imports():
    for bad in ("import os", "import subprocess", "from sys import modules", "import importlib", "from . import x"):
        assert check_source(bad + "\n" + OK), bad


def test_banned_names_and_attrs():
    for bad in ("eval('1')", "exec('1')", "open('/etc/passwd')", "getattr(torch, 'x')",
                "torch.load('f')", "torch.cuda.Stream()", "torch.cuda.current_stream()",
                "forward.__globals__", "(1).__class__.__subclasses__()"):
        src = f"import torch\n\ndef forward(x):\n    {bad}\n    return x\n"
        assert check_source(src), bad


def test_syntax_error_and_size():
    assert check_source("def forward(:\n")
    assert check_source("x = 1\n" * 20000)
