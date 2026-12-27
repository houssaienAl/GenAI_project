"""AUROC, choice of the threshold, and accuracy / cost for one threshold.

In this file `wrong` is a list of booleans, one per question: True if the local
answer is wrong. A good uncertainty score is high when `wrong` is True.
"""

import random
from dataclasses import dataclass

THRESHOLD_STEP = 0.05  # bits, the same step as the slider of the interface


def auroc(scores: list[float], wrong: list[bool]) -> float:
    """Probability that a wrong answer has a higher score than a right one.

    1 is a perfect score, 0.5 is no better than chance. A tie counts for half.
    """
    of_wrong = [s for s, w in zip(scores, wrong) if w]
    of_right = [s for s, w in zip(scores, wrong) if not w]
    if not of_wrong or not of_right:
        raise ValueError("AUROC needs at least one right and one wrong answer.")
    wins = sum((w > r) + 0.5 * (w == r) for w in of_wrong for r in of_right)
    return wins / (len(of_wrong) * len(of_right))


def bootstrap_interval(statistic, n: int, repeats: int = 2000) -> tuple[float, float]:
    """95% interval of a result measured on n questions.

    We draw n questions again and again, with repetition, and look at how much
    the result moves. `statistic` receives the positions of the drawn questions.
    """
    statistic(list(range(n)))  # stops here if it cannot be computed at all
    generator = random.Random(0)
    values = []
    while len(values) < repeats:
        try:
            values.append(statistic([generator.randrange(n) for _ in range(n)]))
        except ValueError:  # only right, or only wrong, answers were drawn
            continue
    values.sort()
    return values[int(0.025 * repeats)], values[int(0.975 * repeats) - 1]


def choose_threshold(evse: list[float], wrong: list[bool]) -> float:
    """The threshold that best separates wrong answers from right ones.

    It maximises (share of wrong answers escalated) - (share of right answers
    escalated), known as Youden's J. If several thresholds are equally good, we
    take the middle one.
    """

    def separation(threshold: float) -> float:
        return share([e > threshold for e, w in zip(evse, wrong) if w]) - share(
            [e > threshold for e, w in zip(evse, wrong) if not w]
        )

    steps = range(int(max(evse) / THRESHOLD_STEP) + 2)
    grid = [round(i * THRESHOLD_STEP, 2) for i in steps]
    best = max(separation(t) for t in grid)
    good = [t for t in grid if separation(t) > best - 1e-9]
    return good[len(good) // 2]


def share(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass(frozen=True)
class Escalation:
    """What happens on the questions with one threshold."""

    threshold: float
    api_calls: int
    wrong_escalated: int  # wrong local answers sent to the API: what we want
    right_escalated: int  # right local answers sent to the API: money for nothing
    wrong_kept: int  # wrong local answers shown to the user
    right_kept: int
    # Only known once the API has answered:
    correct: int | None = None  # right final answers, local and API together
    cost: float | None = None  # dollars


def escalate(
    evse: list[float],
    wrong: list[bool],
    threshold: float,
    api_wrong: list[bool] | None = None,
    api_costs: list[float | None] | None = None,
) -> Escalation:
    """Replay the decision of the assistant. No model is called."""
    sent = [e > threshold for e in evse]
    correct = cost = None
    if api_wrong is not None:
        correct = sum(not (a if s else w) for s, w, a in zip(sent, wrong, api_wrong))
        paid = [c for s, c in zip(sent, api_costs) if s]
        cost = None if None in paid else sum(paid)
    return Escalation(
        threshold=threshold,
        api_calls=sum(sent),
        wrong_escalated=sum(s and w for s, w in zip(sent, wrong)),
        right_escalated=sum(s and not w for s, w in zip(sent, wrong)),
        wrong_kept=sum(not s and w for s, w in zip(sent, wrong)),
        right_kept=sum(not s and not w for s, w in zip(sent, wrong)),
        correct=correct,
        cost=cost,
    )
