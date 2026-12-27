"""All the numbers of the report, computed from the scored questions."""

from dataclasses import asdict

from evaluation.ask_api import ApiResult
from evaluation.metrics import auroc, bootstrap_interval, choose_threshold, escalate
from evaluation.scoring import ScoredQuestion

# Thresholds to compare, in bits. The chosen one is added to the list.
THRESHOLDS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]


def summarise(
    local_model: dict,
    by_m: dict[int, list[ScoredQuestion]],
    calibration: list[ScoredQuestion],
    api_results: list[ApiResult] | None,
) -> dict:
    main = by_m[5]
    threshold = choose_threshold(evse_of(calibration), wrong_of(calibration))
    summary = {
        "local_model": local_model,
        "questions": len(main),
        "local_correct": len(main) - sum(wrong_of(main)),
        "threshold": threshold,
        "calibration": describe_scores(calibration, fixed_labels=None)
        | {"questions": len(calibration)},
        "by_m": {
            m: describe_scores(scored, fixed_labels=wrong_of(main))
            | {"api_calls": sum(e > threshold for e in evse_of(scored))}
            for m, scored in by_m.items()
        },
    }

    api_wrong = api_costs = None
    if api_results is not None:
        api_wrong = [r.wrong for r in api_results]
        api_costs = [r.cost for r in api_results]
        summary["api"] = {
            "correct": len(api_wrong) - sum(api_wrong),
            "cost": None if None in api_costs else sum(api_costs),
            "mean_seconds": sum(r.seconds for r in api_results) / len(api_results),
        }

    def replay(value: float) -> dict:
        return asdict(escalate(evse_of(main), wrong_of(main), value, api_wrong, api_costs))

    summary["trade_off"] = [replay(t) for t in sorted({*THRESHOLDS, threshold})]
    # Every possible number of API calls, for the curve: one threshold per score.
    summary["curve"] = [replay(t) for t in sorted({-1.0, *evse_of(main)})]
    return summary


def describe_scores(scored: list[ScoredQuestion], fixed_labels: list[bool] | None) -> dict:
    evse, wrong = evse_of(scored), wrong_of(scored)
    se = [s.uncertainty.se for s in scored]

    def difference(drawn: list[int]) -> float:
        labels = [wrong[i] for i in drawn]
        return auroc([evse[i] for i in drawn], labels) - auroc([se[i] for i in drawn], labels)

    result = {
        "correct": len(wrong) - sum(wrong),
        "mean_evse": sum(evse) / len(evse),
        "mean_unobserved": sum(s.uncertainty.unobserved_mass for s in scored) / len(scored),
        "evse_minus_se_95": bootstrap_interval(difference, len(scored)),
    }
    for name, scores in (("evse", evse), ("se", se)):
        result[f"auroc_{name}"] = auroc(scores, wrong)
        result[f"auroc_{name}_95"] = bootstrap_interval(
            lambda drawn: auroc([scores[i] for i in drawn], [wrong[i] for i in drawn]),
            len(scored),
        )
        if fixed_labels is not None:
            # With another M the shown answer can change too. Here the answers
            # judged are those of M = 5, so that only the score changes.
            result[f"auroc_{name}_same_answers"] = auroc(scores, fixed_labels)
    return result


def evse_of(scored: list[ScoredQuestion]) -> list[float]:
    return [s.uncertainty.evse for s in scored]


def wrong_of(scored: list[ScoredQuestion]) -> list[bool]:
    return [s.wrong for s in scored]
