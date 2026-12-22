from .continuation_corpus import NUMINA, audit, build_index, split
from .continuation_probe import ending


def test_exact_boundaries():
    pairs = [("a", "b"), ("x", "y" * 50 + "\\boxed{7}"), ("Given the function x", "z")]
    doc = "\n".join(p + "\n\n" + a for p, a in pairs)
    index = build_index(pairs + pairs)
    assert split(doc, index) == tuple(pairs)
    assert split(doc[:-1], index) is None
    assert split(doc + "\n", index) is None
    report, samples = audit([(NUMINA, doc), ("other", doc)], index)
    assert report["counts"]["internal"] == 2
    assert report["counts"]["box_internal"] == 1
    assert report["counts"]["end"] == 1
    assert report["starts"][2] == [("Given the function", 1)]
    assert samples == []


def test_ambiguous_segmentation():
    index = build_index([("a", "b"), ("x", "y"), ("a", "b\nx\n\ny")])
    assert split("a\n\nb\nx\n\ny", index) is False


def test_only_last_line_changes():
    text = "A line\nThe step.\n#### -12"
    assert ending(text, "hash") == text
    assert ending(text, "box") == "A line\nThe step.\n$\\boxed{-12}$."
    assert ending(text, "math") == "A line\nThe step.\n$-12$."
