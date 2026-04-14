"""
Tests for data loading and graph distance computation.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from data_utils.loader import load_grasp_data, load_taxonomy_tree
from data_utils.graph_distances import (
    compute_class_distance_matrix, build_sample_distance_matrix,
    normalize_distances,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
NPZ_PATH = os.path.join(DATA_DIR, 'grasp_dataset.npz')
CSV_PATH = os.path.join(DATA_DIR, 'hand_grasps_closure.csv')


class TestDataLoader:

    def test_shapes(self):
        d = load_grasp_data(NPZ_PATH)
        assert d['Y'].shape == (94, 24)
        assert d['labels'].shape == (94,)
        assert len(d['names']) == 19

    def test_normalized(self):
        d = load_grasp_data(NPZ_PATH)
        # After normalization, each feature should have ~0 mean and ~1 std
        assert np.allclose(d['Y'].mean(axis=0), 0.0, atol=1e-10)
        assert np.allclose(d['Y'].std(axis=0), 1.0, atol=1e-6)

    def test_labels_range(self):
        d = load_grasp_data(NPZ_PATH)
        assert d['labels'].min() == 0
        assert d['labels'].max() == 18   # 19 classes, 0-indexed

    def test_class_counts(self):
        d = load_grasp_data(NPZ_PATH)
        counts = np.bincount(d['labels'])
        # 18 classes with 5 samples, 1 class (TipPinch) with 4
        assert counts.sum() == 94
        assert counts.min() >= 4
        assert counts.max() <= 5

    def test_label_names_sorted(self):
        d = load_grasp_data(NPZ_PATH)
        assert d['names'] == sorted(d['names'])


class TestTaxonomyTree:

    def test_loads(self):
        tree = load_taxonomy_tree(CSV_PATH)
        assert tree.number_of_nodes() > 0
        assert tree.number_of_edges() > 0

    def test_connected(self):
        import networkx as nx
        tree = load_taxonomy_tree(CSV_PATH)
        assert nx.is_connected(tree)

    def test_contains_leaf_nodes(self):
        tree = load_taxonomy_tree(CSV_PATH)
        from data_utils.loader import ABBREV_TO_FULL
        for abbrev in ABBREV_TO_FULL:
            if abbrev == 'TS':
                continue  # ThreeFingersSphere not in dataset
            assert abbrev in tree.nodes(), f"Node '{abbrev}' missing from tree"


class TestGraphDistances:

    def setup_method(self):
        self.data = load_grasp_data(NPZ_PATH)
        self.tree = load_taxonomy_tree(CSV_PATH)

    def test_class_dist_shape(self):
        D = compute_class_distance_matrix(self.tree, self.data['names'])
        C = len(self.data['names'])
        assert D.shape == (C, C)

    def test_class_dist_symmetric(self):
        D = compute_class_distance_matrix(self.tree, self.data['names'])
        np.testing.assert_allclose(D, D.T)

    def test_class_dist_zero_diagonal(self):
        D = compute_class_distance_matrix(self.tree, self.data['names'])
        np.testing.assert_allclose(np.diag(D), 0.0)

    def test_class_dist_nonnegative(self):
        D = compute_class_distance_matrix(self.tree, self.data['names'])
        assert np.all(D >= 0)

    def test_sample_dist_shape(self):
        D_class = compute_class_distance_matrix(self.tree, self.data['names'])
        D_sample = build_sample_distance_matrix(D_class, self.data['labels'])
        assert D_sample.shape == (94, 94)

    def test_sample_dist_same_class_zero(self):
        D_class = compute_class_distance_matrix(self.tree, self.data['names'])
        D_sample = build_sample_distance_matrix(D_class, self.data['labels'])
        labels = self.data['labels']
        for i in range(len(labels)):
            for j in range(len(labels)):
                if labels[i] == labels[j]:
                    assert D_sample[i, j] == 0.0

    def test_normalize_range(self):
        D_class = compute_class_distance_matrix(self.tree, self.data['names'])
        D_norm = normalize_distances(D_class)
        assert D_norm.max() <= 1.0 + 1e-10
        assert D_norm.min() >= 0.0
