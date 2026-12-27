"""The full pipeline: from sampled answers to EVSE and SE."""

import math
from dataclasses import dataclass

from uncertainty.clustering import EntailmentFunction, cluster_answers, entailment_matrix
from uncertainty.evidence import (
    assign_masses,
    build_frame,
    evidential_semantic_entropy,
    normalise_if_above_one,
    pignistic_probability,
    semantic_entropy,
)


@dataclass(frozen=True)
class SampledAnswer:
    """One answer of the local model and its probability p(s | x)."""

    text: str
    probability: float

    @classmethod
    def from_token_logprobs(cls, text: str, token_logprobs: list[float]) -> "SampledAnswer":
        """Product of the token probabilities.

        `token_logprobs` are natural logs and MUST include the end-of-sequence
        token, otherwise the probability is too high.
        """
        if not token_logprobs:
            raise ValueError("No token log-probabilities given.")
        return cls(text, math.exp(sum(token_logprobs)))


@dataclass(frozen=True)
class UncertaintyResult:
    """The two scores, plus everything the interface may want to display."""

    evse: float
    se: float
    unobserved_mass: float
    clusters: list[list[str]]
    cluster_probabilities: list[float]
    pignistic: list[tuple[str, float]]  # (meaning, probability)


def score_answers(
    answers: list[SampledAnswer], entails: EntailmentFunction
) -> UncertaintyResult:
    """Compute EVSE and SE (in bits) for any number of sampled answers.

    To study the influence of M, save 10 answers and call this function on
    answers[:3], answers[:5] and answers[:10].
    """
    if not answers:
        raise ValueError("At least one sampled answer is needed.")

    # The same text sampled twice is ONE possible answer: count p(s | x) once.
    unique: dict[str, float] = {}
    for answer in answers:
        if not 0 <= answer.probability <= 1 + 1e-6:
            raise ValueError(f"Invalid probability {answer.probability} for {answer.text!r}.")
        unique.setdefault(answer.text, answer.probability)
    texts = list(unique)

    clusters, graph = cluster_answers(entailment_matrix(texts, entails))
    names = [texts[cluster[0]] for cluster in clusters]
    probabilities = normalise_if_above_one(
        [sum(unique[texts[i]] for i in cluster) for cluster in clusters]
    )

    cluster_sets, frame = build_frame(names, graph)
    masses = assign_masses(cluster_sets, probabilities, frame)

    return UncertaintyResult(
        evse=evidential_semantic_entropy(masses, frame),
        se=semantic_entropy(probabilities),
        unobserved_mass=masses[-1][1],
        clusters=[[texts[i] for i in cluster] for cluster in clusters],
        cluster_probabilities=probabilities,
        pignistic=[
            (label, p) for (_, label), p in pignistic_probability(masses, frame).items()
        ],
    )
