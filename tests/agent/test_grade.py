import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.eval.grade import yesno, first_number, grade_answer, citation_precision


def test_yesno():
    assert yesno("Yes, there is an apple") == "yes"
    assert yesno("No banana was found") == "no"
    assert yesno("not found") == "no"
    assert yesno("The scene has no banana.") == "no"
    assert yesno("maybe") is None


def test_count_and_open():
    assert first_number("There are two ducks") == 2 and first_number("3 cookies") == 3 and first_number("none") is None
    assert grade_answer({"answer_kind": "count", "expected": 2}, "2 rubber ducks (ids 4, 9)")
    assert not grade_answer({"answer_kind": "count", "expected": 2}, "ids 4 and 9")
    q = {"answer_kind": "open", "must_mention": [["napkin", "paper"]]}
    assert grade_answer(q, "They rest on a Paper Napkin") and not grade_answer(q, "on a plate")


def test_citation_precision():
    q = {"cite_categories": ["apple"]}
    assert citation_precision(q, [1, 2, 3], {"1": {"apple": 0.9}, "2": {"apple": 0.2}, "3": {"cup": 1.0}}) == (1, 3)
