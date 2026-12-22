"""String-only checks of Python loop repair. No candidate execution."""
import pytest

from quality.loop_case import repair


def test_fenced_method_and_utf8_offsets():
    code = ("Example:\r\n```Python  \r\nclass Example:\r\n"
            "    def f(self, xs):\r\n"
            "        for I, item in enumerate(xs):\r\n"
            "            print('索引 i', item.i, i, xs[i], self.I)  # i\r\n"
            "        return 'i'\r\n```\r\nNo other changes.")
    expected = code.replace("item.i, i, xs[i]", "item.i, I, xs[I]")
    assert repair(code) == expected
    assert repair(expected) == expected


def test_plain_function():
    code = "def f(xs):\n    for j in xs:\n        if J: print(J + J)\n"
    assert repair(code) == code.replace("J", "j")


@pytest.mark.parametrize("fence", ["", "```py\n", "```\n"])
def test_continuation(fence):
    prefix = 'def f(xs):\n    """Print each value."""\n'
    code = fence + "    for I in xs:\n        print(i)\n" + ("```\n" if fence else "")
    assert repair(code, prefix) == code.replace("print(i)", "print(I)")
    assert repair(code, prefix.replace("f(xs)", "f(xs, i)")) == code


def test_complete_function_with_public_prefix():
    src = "def f(xs):\n    for I in xs: print(i)"
    assert repair(src, "def f(xs):\n") == src.replace("print(i)", "print(I)")


@pytest.mark.parametrize("before, args, after", [
    ("i = 7\n", "xs", ""),
    ("import math as i\n", "xs", ""),
    ("from unknown import *\n", "xs", ""),
    ("", "xs, i", ""),
    ("", "xs, I", ""),
    ("", "xs", "    i = 1\n"),
    ("", "xs", "    I = 1\n"),
    ("", "xs", "    import math as i\n"),
    ("", "xs", "    import math as I\n"),
    ("", "xs", "    for i in xs: pass\n"),
    ("", "xs", "    def i(): pass\n"),
    ("", "xs", "    def I(): pass\n"),
    ("", "xs", "    try: pass\n    except Exception as I: pass\n"),
    ("", "xs", "    match xs:\n        case [I]: pass\n"),
    ("", "xs", "    eval('i')\n"),
])
def test_existing_bindings(before, args, after):
    code = before + f"def f({args}):\n    for I in xs: print(i)\n" + after
    assert repair(code) == code


@pytest.mark.parametrize("code", [
    "for I in xs: print(i)",
    "def f(xs):\n    global i\n    for I in xs: print(i)",
    "def f(xs):\n    for I, i in xs: print(i)",
    "def f(xs):\n    for I in xs: print(xs.i, f'{i}', 'i', i=2)",
    "def f(xs):\n    for I in xs: print([i for i in xs], lambda: i)",
    "def f(xs):\n    for I in xs:\n        def g(): return i",
    "def f(xs):\n    for I in xs: print(𝒾)",
    "def f(xs):\n    for I in xs: item: i = 1",
    "def f(xs):\n    for 𝐈 in xs: print(i)",
    "def f(xs):\n    for II in xs: print(ii)",
    "def f(xs):\n    for I in range(i): pass\n    return i",
    "def f(xs):\n    for I in xs: pass\n    else: return i",
    "def f(xs):\n    for I in xs: print(i",
    "Not code. for I in range(2): print(i)",
    "def f(xs):\n    for I in xs: print(i)\x00",
])
def test_leave_ambiguous_or_malformed_unchanged(code):
    assert repair(code) == code


def test_nested_loops_and_independent_scopes():
    code = ("def a(xs):\n    for I in xs:\n        for J in range(i): print(i, j)\n"
            "def b(xs, i):\n    for I in xs: print(i)\n")
    assert repair(code) == code.replace("range(i): print(i, j)", "range(I): print(I, J)")


def test_markdown_inside_python_string_is_data():
    code = 'doc = """\n```python\ndef f(xs):\n    for I in xs: print(i)\n```\n"""'
    assert repair(code) == code
