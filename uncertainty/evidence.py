"""Steps 3 to 5: frame of discernment, masses, pignistic probability, entropy."""

import logging
import math

import networkx as nx

# One element of the frame: (number, label). The number keeps two elements
# apart even if their labels are the same text; the label is for display.
Meaning = tuple[int, str]
# A focal set is a set of possible meanings.
FocalSet = frozenset[Meaning]

OTHER: Meaning = (-1, "any other answer")


def build_frame(names: list[str], graph: nx.DiGraph) -> tuple[list[FocalSet], FocalSet]:
    """Step 3: write each cluster as a set of possible meanings.

    `graph` has an edge a -> b when cluster a is more precise than cluster b.

    * A cluster with nothing more precise below it is a single meaning.
    * A vaguer cluster contains all the meanings of the more precise ones.
      If only one is known, we add "<vague> but not <precise>", otherwise the
      two clusters would be the same set.
    * The whole frame also contains one element for any other answer.

    Returns the set of each cluster (same order as `names`) and the whole frame.
    """
    # Keep direct links only: with a -> b -> c, the link a -> c is implied.
    direct = nx.transitive_reduction(graph)

    sets: dict[int, FocalSet] = {}
    for cluster in nx.topological_sort(direct):  # most precise clusters first
        more_precise = list(direct.predecessors(cluster))
        if not more_precise:
            sets[cluster] = frozenset([(cluster, names[cluster])])
            continue
        meanings = frozenset().union(*(sets[child] for child in more_precise))
        if len(more_precise) == 1:
            meanings |= {(cluster, f"{names[cluster]} but not {names[more_precise[0]]}")}
        sets[cluster] = meanings

    cluster_sets = [sets[i] for i in range(len(names))]
    frame = frozenset([OTHER]).union(*cluster_sets)
    return cluster_sets, frame


def assign_masses(
    cluster_sets: list[FocalSet], cluster_probabilities: list[float], frame: FocalSet
) -> list[tuple[FocalSet, float]]:
    """Step 4: each cluster gets its probability, the whole frame gets the rest.

    The rest, 1 - sum(p), is the probability of the answers we did not observe.
    We know nothing about them, so it goes to the whole frame.
    """
    unobserved = max(0.0, 1.0 - sum(cluster_probabilities))
    return [*zip(cluster_sets, cluster_probabilities), (frame, unobserved)]


def normalise_if_above_one(probabilities: list[float]) -> list[float]:
    """Bring the probabilities back to a sum of 1 if they exceed it.

    Should not happen for distinct answers, except for rounding or if the
    end-of-sequence probability is missing. The authors do the same.
    """
    total = sum(probabilities)
    if total <= 1:
        return probabilities
    if total > 1 + 1e-6:
        logging.warning("Observed probabilities sum to %.4f > 1: normalising.", total)
    return [p / total for p in probabilities]


def pignistic_probability(
    masses: list[tuple[FocalSet, float]], frame: FocalSet
) -> dict[Meaning, float]:
    """Step 5a: share the mass of each set equally between its elements."""
    probability = {element: 0.0 for element in sorted(frame)}
    for focal_set, mass in masses:
        for element in focal_set:
            probability[element] += mass / len(focal_set)
    return probability


def entropy_bits(probabilities) -> float:
    """Shannon entropy in bits: 0 when certain, higher when spread out."""
    return sum(-p * math.log2(p) for p in probabilities if p > 0)


def evidential_semantic_entropy(
    masses: list[tuple[FocalSet, float]], frame: FocalSet
) -> float:
    """Step 5b: EVSE is the entropy of the pignistic probability."""
    return entropy_bits(pignistic_probability(masses, frame).values())


def semantic_entropy(cluster_probabilities: list[float]) -> float:
    """Classical SE: normalise the observed probabilities to 1, then entropy.

    The normalisation is what hides the unobserved answers.
    """
    total = sum(cluster_probabilities)
    if total <= 0:
        raise ValueError("Semantic entropy needs at least one answer with probability > 0.")
    return entropy_bits(p / total for p in cluster_probabilities)
