"""Step 2: group answers that mean the same thing, and spot vaguer clusters.

Everything here starts from one yes/no question asked for each pair of answers:
"does answer i entail answer j?" (if i is true, is j necessarily true?).

* i entails j AND j entails i  -> same meaning, same cluster
* i entails j only             -> j is a vaguer version of i
  ("queen elizabeth ii" entails "queen elizabeth", not the other way round)
"""

from collections.abc import Callable

import networkx as nx

# A cluster is the list of the positions of its answers, e.g. [0, 1].
Cluster = list[int]
# entails(a, b) is True when answer a entails answer b.
EntailmentFunction = Callable[[str, str], bool]


def entailment_matrix(answers: list[str], entails: EntailmentFunction) -> list[list[bool]]:
    """matrix[i][j] is True when answer i entails answer j."""
    return [
        [i == j or entails(first, second) for j, second in enumerate(answers)]
        for i, first in enumerate(answers)
    ]


def cluster_answers(matrix: list[list[bool]]) -> tuple[list[Cluster], nx.DiGraph]:
    """Return the clusters and the graph of "is more precise than" between them.

    We start with one cluster per answer. A cycle in the graph (A entails B and
    B entails A) means "same meaning", so we merge two clusters of the cycle and
    look again, until no cycle is left.

    This is the authors' algorithm. The NLI model is not always consistent (it
    can say a=b and b=c but not a=c). The result can then depend on the order of
    the answers, because a link between clusters needs ALL their answers to agree.
    """
    clusters: list[Cluster] = [[i] for i in range(len(matrix))]
    while True:
        graph = _cluster_graph(clusters, matrix)
        try:
            first, second = nx.find_cycle(graph)[0][:2]
        except nx.NetworkXNoCycle:
            return clusters, graph
        clusters[first] = sorted(clusters[first] + clusters[second])
        del clusters[second]


def _cluster_graph(clusters: list[Cluster], matrix: list[list[bool]]) -> nx.DiGraph:
    """Edge a -> b when every answer of cluster a entails every answer of b."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(clusters)))
    for a, cluster_a in enumerate(clusters):
        for b, cluster_b in enumerate(clusters):
            if a != b and all(matrix[i][j] for i in cluster_a for j in cluster_b):
                graph.add_edge(a, b)
    return graph
