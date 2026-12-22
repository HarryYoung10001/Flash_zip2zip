import pytest

from .answer_stop import find_stop
from .scoring import math_score


@pytest.mark.parametrize("answer, gold", [
    (r"因此 \boxed{42}", "42"),
    (r"$\fbox{ -7.5 }", "-7.5"),
    (r"\boxed {\$1,234.50}", "1234.50"),
    (r"\fbox{ $ 0.03}", "0.03"),
    (r"\boxed{€ +3,456,789}", "3456789"),
    ("Result\n#### 42\n", "42"),
    ("Result\n  #### $1,234.56 \r\n", "1234.56"),
])
def test_first_complete_marker_is_prefix_stable(answer, gold):
    for end in range(len(answer)):
        assert find_stop(answer[:end]) is None
    assert find_stop(answer) == len(answer)
    generated = answer + "\\]\n\nGiven the function 3x+5.\n#### 314\n"
    end = find_stop(generated)
    assert end == len(answer)
    assert math_score("#### " + gold, generated[:end])["correct"]


@pytest.mark.parametrize("fragment", [
    "", "42", "#### 7", "#### 7\r", "#### 7/2\n", "#### 42 dollars\n",
    "answer #### 2\n", "##### 7\n", "#### -3.2e5\n",
    r"\boxed{7", r"\fbox{}", r"\boxed{7/2}", r"\boxed{7+1}",
    r"\boxed{\frac{7}{2}}", r"\boxed{3.5x}", r"\boxed{2\%}",
    r"\boxed{1,00}", r"\boxed{1{,}500}", r"\boxed{.5}",
    r"\boxed{-\$50}", r"\\boxed{12}", r"\fboxed{12}",
])
def test_skip_ambiguous_or_incomplete_answers(fragment):
    assert find_stop(fragment) is None


def test_find_first_valid_value_without_rewriting():
    prefix = r"Work \boxed{7/2} then \fbox{3.50}"
    text = prefix + " more work\n#### 42\n"
    assert text[:find_stop(text)] == prefix
    assert find_stop("#### 2\n" + text) == len("#### 2\n")


def test_interactive_final_line_does_not_change_frozen_policy():
    line = "Work\nFinal answer: 43\n"
    assert find_stop(line) is None
    assert find_stop(line + "#### 9\n", final_line=True) == len(line)
    assert find_stop("#### 3\n" + line, final_line=True) == len("#### 3\n")
    for fragment in ("Final answer: 43", "Final answer: 2+3\n", "the final answer: 3\n"):
        assert find_stop(fragment, final_line=True) is None
