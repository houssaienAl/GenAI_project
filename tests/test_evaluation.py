import json

import pytest

from api_model import ApiError, EmptyAnswer
from api_model.client import ApiAnswer
from evaluation.ask_api import ask_api
from evaluation.charts import trade_off
from evaluation.dataset import Question, is_correct, load_questions
from evaluation.metrics import auroc, bootstrap_interval, choose_threshold, escalate
from evaluation.scoring import score_questions
from evaluation.summary import summarise
from evaluation.tables import results
from report.fill import fill_report


def question(answer="Tokyo", aliases=(), id="q1"):
    return Question(id, "Which city?", answer, list(aliases))


def test_the_questions_are_50_and_100_different_ones():
    evaluation, calibration = load_questions("evaluation"), load_questions("calibration")
    assert (len(evaluation), len(calibration)) == (50, 100)
    assert len({q.question for q in evaluation + calibration}) == 150


@pytest.mark.parametrize(
    "answer, reference, expected",
    [
        ("It is Tokyo.", "TOKYO", True),
        ("the jungle book", "Jungle Book", True),
        ("‘Schindlers List’", "'SCHINDLER'S LIST'", True),
        ("Beyoncé", "Beyonce", True),
        ("Tirana", "Iran", False),  # whole words only
        ("Kyoto", "Tokyo", False),
        ("", "Tokyo", False),
        ("anything", "The", False),  # nothing is left of this reference
    ],
)
def test_judge(answer, reference, expected):
    assert is_correct(answer, question(reference)) is expected


def test_judge_accepts_any_alias():
    assert is_correct("Edo", question("Tokyo", ["Edo", "Tōkyō"]))


def test_auroc():
    wrong = [True, True, False, False]
    assert auroc([4, 3, 2, 1], wrong) == 1
    assert auroc([1, 2, 3, 4], wrong) == 0
    assert auroc([1, 1, 1, 1], wrong) == 0.5
    assert auroc([4, 1, 2, 0], wrong) == 0.75
    with pytest.raises(ValueError):
        auroc([1, 2], [False, False])


def test_bootstrap_interval_is_around_the_result():
    scores = [i % 7 for i in range(50)]
    wrong = [i % 7 > 3 or i % 5 == 0 for i in range(50)]
    value = auroc(scores, wrong)
    low, high = bootstrap_interval(
        lambda drawn: auroc([scores[i] for i in drawn], [wrong[i] for i in drawn]), 50
    )
    assert low < value < high


def test_threshold_separates_right_from_wrong():
    # Every threshold from 0.4 to 0.95 is perfect: the middle one is chosen.
    threshold = choose_threshold([0.2, 0.4, 1.0, 1.5], [False, False, True, True])
    assert 0.6 <= threshold <= 0.75


def test_escalation_counts_and_cost():
    evse, wrong = [0.1, 0.2, 1.0, 2.0], [False, True, False, True]
    row = escalate(evse, wrong, 0.5, [False, False, True, False], [0.1, 0.1, 0.1, 0.3])
    assert (row.api_calls, row.wrong_escalated, row.right_escalated) == (2, 1, 1)
    assert (row.wrong_kept, row.right_kept) == (1, 1)
    assert row.correct == 2  # the 1st stays right, the API loses the 3rd and wins the 4th
    assert row.cost == pytest.approx(0.4)
    assert escalate(evse, wrong, 0.5).correct is None  # nothing invented without the API
    assert escalate(evse, wrong, 0.5, wrong, [None] * 4).cost is None


class FakeNli:
    def for_question(self, text):
        return lambda a, b: a.lower() == b.lower()

    def save_cache(self):
        pass


def saved(*answers):
    return [{"text": text, "probability": p} for text, p in answers]


def test_first_m_answers_are_scored():
    answers = {"q1": saved(("Kyoto", 0.3), ("Tokyo", 0.2), ("tokyo", 0.2))}
    two, three = (score_questions([question()], answers, FakeNli(), m)[0] for m in (2, 3))
    assert (two.local_answer, two.wrong) == ("Kyoto", True)
    assert (three.local_answer, three.wrong) == ("Tokyo", False)
    with pytest.raises(ValueError, match="Only 3"):
        score_questions([question()], answers, FakeNli(), 5)


def api_answer(text):
    return ApiAnswer(text, "Test", "big", 10, 5, 0.001, 1.0)


class FakeApi:
    def __init__(self, *replies):
        self.replies = list(replies)

    def answer(self, text):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_empty_api_answer_is_wrong_but_paid():
    api = FakeApi(api_answer("Tokyo"), EmptyAnswer("empty", api_answer("")))
    right, empty = ask_api([question(), question(id="q2")], api)
    assert not right.wrong and empty.wrong
    assert empty.cost == 0.001


def test_api_failure_stops_the_evaluation():
    with pytest.raises(ApiError):
        ask_api([question()], FakeApi(ApiError("no credit")))


def small_summary(api_results=None):
    questions = [question(id=f"q{i}") for i in range(4)]
    answers = {
        "q0": saved(("Tokyo", 0.9), ("Kyoto", 0.05)),
        "q1": saved(("Tokyo", 0.8), ("Kyoto", 0.05)),
        "q2": saved(("Osaka", 0.2), ("Kyoto", 0.1)),
        "q3": saved(("Nara", 0.1), ("Kyoto", 0.1)),
    }
    scored = score_questions(questions, answers, FakeNli(), 2)
    model = {"model": "m", "parameters": "3B", "quantization": "Q4"}
    return questions, summarise(model, {5: scored}, scored, api_results)


def test_summary_without_the_api_says_not_measured():
    _, summary = small_summary()
    assert summary["local_correct"] == 2
    assert summary["by_m"][5]["auroc_evse"] == 1
    assert "api" not in summary
    assert "not measured" in results(summary)
    json.dumps(summary)


def test_summary_with_the_api():
    questions, _ = small_summary()
    _, summary = small_summary(ask_api(questions, FakeApi(*[api_answer("Tokyo")] * 4)))
    chosen = next(r for r in summary["trade_off"] if r["threshold"] == summary["threshold"])
    assert (chosen["api_calls"], chosen["correct"]) == (2, 4)
    assert chosen["cost"] == pytest.approx(0.002)
    counts = [(p["api_calls"], p["correct"]) for p in summary["curve"]]
    assert counts[0] == (4, 4) and counts[-1] == (0, 2)


def test_interval_that_cannot_be_computed_is_an_error():
    with pytest.raises(ValueError):
        bootstrap_interval(lambda drawn: auroc([1.0] * 3, [True] * 3), 3)


@pytest.fixture
def filled(tmp_path):
    """A report with markers, and the results to write in it."""
    docx = pytest.importorskip("docx")
    questions, _ = small_summary()
    _, summary = small_summary(ask_api(questions, FakeApi(*[api_answer("Tokyo")] * 4)))
    summary["api"] |= {"model": "big", "provider": "Test"}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "questions.csv").write_text("question,api_answer\nWhich city?,Tokyo\n")
    trade_off(tmp_path / "trade_off.png", summary)
    document = docx.Document()
    paragraph = document.add_paragraph("Our own words. Alone: ")
    paragraph.add_run("[API cor")  # Word can cut a marker like this
    paragraph.add_run("rect].")
    document.add_paragraph("[API chart]")
    document.add_paragraph("[API answer to: Which city?]")
    document.add_paragraph("[API correct at 9.99]")
    document.save(tmp_path / "report.docx")
    return tmp_path


def test_report_is_filled_once_and_keeps_the_text(filled):
    docx = pytest.importorskip("docx")
    message = fill_report(filled, filled / "report.docx")
    document = docx.Document(filled / "report.docx")
    texts = [p.text for p in document.paragraphs]
    assert texts[0] == "Our own words. Alone: 4/4."
    assert texts[2] == "Tokyo"
    assert len(document.inline_shapes) == 1
    assert "Still to fill by hand:\n[API correct at 9.99]" in message
    assert "already filled" in fill_report(filled, filled / "report.docx")
