"""Turn the saved answers into EVSE, SE and right / wrong for each question."""

from dataclasses import dataclass

from assistant import choose_local_answer
from evaluation.dataset import Question, is_correct
from uncertainty import SampledAnswer, UncertaintyResult, score_answers
from uncertainty.nli import NliModel


@dataclass(frozen=True)
class ScoredQuestion:
    question: Question
    samples: list[SampledAnswer]
    uncertainty: UncertaintyResult
    local_answer: str  # the answer that the assistant would show
    wrong: bool


def score_questions(
    questions: list[Question], saved_answers: dict[str, list[dict]], nli: NliModel, m: int
) -> list[ScoredQuestion]:
    """Score each question with its first M saved answers."""
    scored = []
    for question in questions:
        samples = [SampledAnswer(**answer) for answer in saved_answers[question.id][:m]]
        if len(samples) < m:
            raise ValueError(f"Only {len(samples)} answers saved for {question.id}, not {m}.")
        uncertainty = score_answers(samples, nli.for_question(question.question))
        nli.save_cache()  # so that an interrupted run continues where it stopped
        answer = choose_local_answer(samples, uncertainty)
        wrong = not is_correct(answer, question)
        scored.append(ScoredQuestion(question, samples, uncertainty, answer, wrong))
    return scored
