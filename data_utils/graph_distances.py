"""
Compute sample-level graph distance matrix from the taxonomy tree.

The taxonomy tree defines distances between grasp *classes*.
We build a sample-level (N x N) matrix where D[i,j] = tree_distance(label[i], label[j]).
"""

import numpy as np
import networkx as nx
from .loader import ABBREV_TO_FULL


def compute_class_distance_matrix(
    tree: nx.Graph,
    class_names: list,
) -> np.ndarray:
    """
    Compute tree shortest-path distances between all grasp classes.

    Only considers leaf nodes (abbreviated names) that appear in class_names.
    Internal nodes of the taxonomy tree are used as intermediate hops only.

    Args:
        tree: networkx.Graph of the taxonomy (loaded from CSV)
        class_names: list of full grasp names (e.g. 'Lateral', 'PowerDisk', ...)

    Returns:
        np.ndarray (C, C) -- pairwise tree distances between classes
    """
    # Build reverse mapping: full name -> abbreviated name in tree
    full_to_abbrev = {v: k for k, v in ABBREV_TO_FULL.items()}

    # Map each class name to its node in the tree
    class_nodes = []
    for name in class_names:
        abbrev = full_to_abbrev.get(name)
        if abbrev is None:
            raise ValueError(
                f"Class '{name}' has no abbreviation mapping. "
                f"Add it to ABBREV_TO_FULL in loader.py."
            )
        if abbrev not in tree:
            raise ValueError(
                f"Abbreviation '{abbrev}' (for '{name}') not found in taxonomy tree. "
                f"Tree nodes: {sorted(tree.nodes())}"
            )
        class_nodes.append(abbrev)

    C = len(class_names)
    D = np.zeros((C, C), dtype=np.float64)

    # Precompute all-pairs shortest paths once
    all_paths = dict(nx.all_pairs_shortest_path_length(tree))

    for i, u in enumerate(class_nodes):
        for j, v in enumerate(class_nodes):
            D[i, j] = all_paths[u][v]

    return D


def build_sample_distance_matrix(
    class_dist: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """
    Expand class-level distances to sample-level distances.

    D_sample[i, j] = class_dist[label[i], label[j]]

    Args:
        class_dist: (C, C) class distance matrix
        labels: (N,) integer class labels

    Returns:
        np.ndarray (N, N)
    """
    return class_dist[labels[:, None], labels[None, :]]


def normalize_distances(D: np.ndarray) -> np.ndarray:
    """
    Normalize distances to [0, 1] by dividing by the maximum.

    Args:
        D: (N, N) distance matrix

    Returns:
        np.ndarray (N, N)
    """
    max_d = D.max()
    if max_d < 1e-8:
        return D
    return D / max_d
