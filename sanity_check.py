"""Sanity check of the brief: EVSE must be 1.83 and 2.20, SE 1.55 twice.

Running example of the paper (Tables 1 and 2), done in two ways:
  1. from the masses given in the caption of Table 2;
  2. from the five sampled answers, through the whole pipeline. The entailments
     are written by hand here, so no NLI model is needed.
"""

import sys

from uncertainty import SampledAnswer, score_answers
from uncertainty.evidence import evidential_semantic_entropy, semantic_entropy

FRAME = frozenset(["t1", "t2", "t3", "t4", "t5"])
ANSWERS = ["george vi", "george VI", "queen elizabeth ii", "queen elizabeth", "edward viii"]
ENTAILMENTS = {
    ("george vi", "george VI"),
    ("george VI", "george vi"),
    ("queen elizabeth ii", "queen elizabeth"),
}
# name, masses of {t1}, {t2}, {t2,t3}, {t4}, probabilities of the answers, EVSE, SE
SCENARIOS = [
    ("Scenario 1", [0.5, 0.1, 0.1, 0.1], [0.4, 0.1, 0.1, 0.1, 0.1], 1.83, 1.55),
    ("Scenario 2", [0.25, 0.05, 0.05, 0.05], [0.2, 0.05, 0.05, 0.05, 0.05], 2.20, 1.55),
]


def scores_from_masses(cluster_masses):
    sets = [frozenset(["t1"]), frozenset(["t2"]), frozenset(["t2", "t3"]), frozenset(["t4"])]
    masses = [*zip(sets, cluster_masses), (FRAME, 1 - sum(cluster_masses))]
    return evidential_semantic_entropy(masses, FRAME), semantic_entropy(cluster_masses)


def scores_from_answers(probabilities):
    answers = [SampledAnswer(text, p) for text, p in zip(ANSWERS, probabilities)]
    result = score_answers(answers, lambda a, b: (a, b) in ENTAILMENTS)
    return result.evse, result.se


def main() -> int:
    all_ok = True
    print(f"{'':12}{'computed from':16}{'EVSE':>8}{'expected':>10}{'SE':>8}{'expected':>10}")
    for name, masses, probabilities, expected_evse, expected_se in SCENARIOS:
        for source, (evse, se) in (
            ("masses", scores_from_masses(masses)),
            ("answers", scores_from_answers(probabilities)),
        ):
            ok = round(evse, 2) == expected_evse and round(se, 2) == expected_se
            all_ok &= ok
            print(
                f"{name:12}{source:16}{evse:8.4f}{expected_evse:10.2f}"
                f"{se:8.4f}{expected_se:10.2f}  {'OK' if ok else 'MISMATCH'}"
            )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
