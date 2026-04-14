"""
Load the hand grasp dataset and taxonomy tree.

Data source: Jaquier et al. ICML 2024, downloaded from:
  https://github.com/NoemieJaquier/hyperbolic-gplvms/tree/master/data/hand_grasps
"""

import numpy as np
import networkx as nx


# Mapping from abbreviated taxonomy node names to full grasp names in the dataset
ABBREV_TO_FULL = {
    'La':  'Lateral',
    'ET':  'ExtensionType',
    'Qu':  'Quadpod',
    'PE':  'ParallelExtension',
    'IE':  'IndexFingerExtension',
    'St':  'Stick',
    'WT':  'WritingTripod',
    'PF':  'PrismaticFourFingers',
    'PD':  'PowerDisk',
    'LD':  'LargeDiameter',
    'MW':  'MediumWrap',
    'SD':  'SmallDiameter',
    'FH':  'FixedHook',
    'Tr':  'Tripod',
    'PS':  'PowerSphere',
    'RS':  'PrecisionSphere',
    'TS':  'ThreeFingersSphere',   # not in dataset; ignored during distance build
    'PP':  'PrismaticPinch',
    'TP':  'TipPinch',
    'Ri':  'Ring',
}


def load_grasp_data(npz_path: str):
    """
    Load grasp joint angles and integer class labels.

    Args:
        npz_path: path to grasp_dataset.npz

    Returns:
        dict with keys:
            'Y'      : np.ndarray (N, 24)  -- joint angles, normalized
            'labels' : np.ndarray (N,) int -- class indices 0..C-1
            'names'  : list of str (C,)    -- class names in label order
            'Y_mean' : np.ndarray (24,)    -- mean used for normalization
            'Y_std'  : np.ndarray (24,)    -- std used for normalization
    """
    d = np.load(npz_path, allow_pickle=True)
    Y_raw       = d['joint_data'].astype(np.float64)   # (N, 24)
    grasp_names = d['grasp_names']                      # (N,) string

    # Build ordered class list from unique names (sorted for reproducibility)
    class_names = sorted(set(grasp_names.tolist()))
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    labels      = np.array([name_to_idx[n] for n in grasp_names], dtype=np.int64)

    # Normalize per feature: zero mean, unit std
    Y_mean = Y_raw.mean(axis=0)
    Y_std  = Y_raw.std(axis=0)
    Y_std  = np.where(Y_std < 1e-8, 1.0, Y_std)   # avoid divide-by-zero
    Y      = (Y_raw - Y_mean) / Y_std

    return {
        'Y':      Y,
        'labels': labels,
        'names':  class_names,
        'Y_mean': Y_mean,
        'Y_std':  Y_std,
    }


def load_taxonomy_tree(csv_path: str) -> nx.Graph:
    """
    Load the hand grasp taxonomy tree from the closure CSV.

    CSV format: id1,id2,weight (header line)
    Each row is an edge in the tree.

    Args:
        csv_path: path to hand_grasps_closure.csv

    Returns:
        networkx.Graph -- the taxonomy tree
    """
    G = nx.Graph()
    with open(csv_path, 'r') as f:
        lines = f.read().strip().splitlines()

    # Detect and skip header
    start = 1 if lines[0].startswith('id') else 0
    for line in lines[start:]:
        parts = line.strip().split(',')
        if len(parts) < 2:
            continue
        u, v = parts[0].strip(), parts[1].strip()
        G.add_edge(u, v)

    if not nx.is_connected(G):
        raise ValueError("Taxonomy graph is not connected.")
    return G
