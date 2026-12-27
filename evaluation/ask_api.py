"""Send the 50 evaluation questions to the API, once (the part that costs money)."""

from dataclasses import dataclass

from api_model import ApiModel, EmptyAnswer
from evaluation.dataset import Question, is_correct


@dataclass(frozen=True)
class ApiResult:
    question: Question
    text: str
    wrong: bool
    cost: float | None  # dollars; None if the price of the model is not known
    seconds: float


def all_saved(questions: list[Question], api_model: ApiModel) -> bool:
    """True if the API has already answered every question: nothing left to pay."""
    return all(api_model.is_saved(question.question) for question in questions)


def ask_api(questions: list[Question], api_model: ApiModel) -> list[ApiResult]:
    """Every question is asked, even the confident ones.

    This is what lets us compare all the thresholds afterwards without paying
    again. The answers are saved one by one, so if the API stops in the middle,
    the next run continues from there. An ApiError stops the evaluation: a
    question that the API could not answer must not count as an API answer.
    """
    results = []
    for number, question in enumerate(questions, start=1):
        try:
            answer = api_model.answer(question.question)
        except EmptyAnswer as error:  # paid, and nothing to show: a wrong answer
            answer = error.answer
        wrong = not is_correct(answer.text, question)
        results.append(ApiResult(question, answer.text, wrong, answer.cost, answer.seconds))
        print(f"\rAPI: {number}/{len(questions)}", end="", flush=True)
    print()
    return results
