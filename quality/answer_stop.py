"""Causal stop positions in decoded math completions."""

import re

from .scoring import NUMBER

# Keep the digits, grouping, sign and decimal point contiguous so the ordinary
# scorer reads the same number directly from the unmodified response.
_VALUE = rf"[ \t]*(?:\\?[$£€¥][ \t]*)?{NUMBER}[ \t]*"
_STOP = re.compile(
    r"(?<!\\)\\(?:boxed|fbox)[ \t]*\{" + _VALUE + r"\}"
    r"|^[ \t]*####" + _VALUE + r"\r?\n",
    re.MULTILINE | re.ASCII,
)
_FINAL_LINE = re.compile(r"^[ \t]*Final answer:" + _VALUE + r"\r?\n", re.MULTILINE | re.ASCII | re.I)


def find_stop(text: str, *, final_line=False) -> int | None:
    """Return the exclusive character offset of the first complete numeric marker.

    Pass only the generated text. A closing brace or a real line break makes
    the match stable under further appends. An unfinished hash line can still
    gain more digits or an operator, even when its current final digit is valid.
    The caller can score text[:end] verbatim and count all tokens it generated.
    """
    match = _STOP.search(text)
    if final_line:
        extra = _FINAL_LINE.search(text)
        if extra and (not match or extra.end() < match.end()):
            return extra.end()
    return match.end() if match else None
