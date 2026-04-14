"""
Generate supplementary figures for the GPHLVM reproduction:
  1. Stress error histogram — pairwise |d_latent - d_graph| distribution
  2. Annotated Poincaré disk — key grasp classes labelled

Usage:
    python scripts/make_figures.py

Reads from results/hyperbolic_result.npz and results/euclidean_result.npz.
Outputs:
    results/stress_histogram.png
    results/poincare_annotated.png
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from data_utils.loader import load_grasp_data, load_taxonomy_tree
from data_utils.graph_distances import (
    compute_class_distance_matrix, build_sample_distance_matrix, normalize_distances,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs('results', exist_ok=True)


def _lorentz_dist_matrix_np(X_lorentz):
    inner = -np.outer(X_lorentz[:, 0], X_lorentz[:, 0]) + X_lorentz[:, 1:] @ X_lorentz[:, 1:].T
    D = np.arccosh(np.clip(-inner, 1.0 + 1e-6, None))
    np.fill_diagonal(D, 0.0)
    return D


def _normalise(D_latent, D_graph):
    d_max = D_latent.max()
    if d_max > 1e-8:
        return D_latent / d_max * D_graph.max()
    return D_latent


def _class_colors(n):
    cmap = plt.get_cmap('tab20')
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def stress_histogram(hyp_data, euc_data, D_graph, save_path):
    X_lorentz = hyp_data['X_lorentz']
    X_poincare = hyp_data['X_poincare']
    X_euc     = euc_data['X_latent']

    D_hyp = _normalise(_lorentz_dist_matrix_np(X_lorentz), D_graph)

    sq = (X_euc ** 2).sum(1, keepdims=True)
    D_euc_raw = np.sqrt(np.clip(sq + sq.T - 2 * X_euc @ X_euc.T, 0, None))
    D_euc = _normalise(D_euc_raw, D_graph)

    N = D_graph.shape[0]
    idx_i, idx_j = np.triu_indices(N, k=1)

    err_hyp = np.abs(D_hyp[idx_i, idx_j] - D_graph[idx_i, idx_j])
    err_euc = np.abs(D_euc[idx_i, idx_j] - D_graph[idx_i, idx_j])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor='#0d0d0d')
    fig.suptitle('Pairwise distance error  |d_latent − d_graph|',
                 color='#e8e8e8', fontsize=13)

    # Left: overlapping histogram
    ax = axes[0]
    ax.set_facecolor('#111111')
    bins = np.linspace(0, max(err_hyp.max(), err_euc.max()) * 1.02, 50)
    ax.hist(err_euc, bins=bins, color='#e07070', alpha=0.65, label=f'Euclidean  μ={err_euc.mean():.3f}')
    ax.hist(err_hyp, bins=bins, color='#5b9bd5', alpha=0.65, label=f'Hyperbolic  μ={err_hyp.mean():.3f}')
    ax.axvline(err_hyp.mean(), color='#5b9bd5', linewidth=1.5, linestyle='--')
    ax.axvline(err_euc.mean(), color='#e07070', linewidth=1.5, linestyle='--')
    ax.legend(fontsize=10, facecolor='#1a1a1a', labelcolor='white', edgecolor='#444')
    ax.set_xlabel('Absolute distance error', color='#aaaaaa')
    ax.set_ylabel('Number of pairs', color='#aaaaaa')
    ax.tick_params(colors='#aaaaaa')
    for sp in ax.spines.values():
        sp.set_edgecolor('#333')
    ax.set_title('Distribution of errors (all pairs)', color='#e8e8e8', fontsize=11)

    # Right: mean error by taxonomy distance bucket
    ax2 = axes[1]
    ax2.set_facecolor('#111111')
    d_vals = D_graph[idx_i, idx_j]
    unique_d = np.unique(d_vals)
    means_hyp, means_euc, xs = [], [], []
    for d in unique_d:
        mask = d_vals == d
        if mask.sum() > 0:
            means_hyp.append(err_hyp[mask].mean())
            means_euc.append(err_euc[mask].mean())
            xs.append(d)
    xs = np.array(xs)
    w = 0.03
    ax2.bar(xs - w, means_hyp, width=w*1.8, color='#5b9bd5', alpha=0.85, label='Hyperbolic')
    ax2.bar(xs + w, means_euc, width=w*1.8, color='#e07070', alpha=0.85, label='Euclidean')
    ax2.legend(fontsize=10, facecolor='#1a1a1a', labelcolor='white', edgecolor='#444')
    ax2.set_xlabel('Taxonomy distance bucket', color='#aaaaaa')
    ax2.set_ylabel('Mean absolute error', color='#aaaaaa')
    ax2.tick_params(colors='#aaaaaa')
    for sp in ax2.spines.values():
        sp.set_edgecolor('#333')
    ax2.set_title('Error by taxonomy distance', color='#e8e8e8', fontsize=11)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close(fig)
    print(f'Saved: {save_path}')


def annotated_poincare(hyp_data, labels, names, save_path):
    X_p = hyp_data['X_poincare']
    colors = _class_colors(len(names))
    theta = np.linspace(0, 2 * np.pi, 300)

    fig, ax = plt.subplots(figsize=(7, 7), facecolor='#0d0d0d')
    ax.set_facecolor('#111111')
    ax.plot(np.cos(theta), np.sin(theta), color='#555555', linewidth=1.0, zorder=1)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Hyperbolic GPLVM — Poincaré disk\n(annotated)', color='#e8e8e8', fontsize=12, pad=8)

    for c, name in enumerate(names):
        mask = labels == c
        if not mask.any():
            continue
        ax.scatter(X_p[mask, 0], X_p[mask, 1],
                   c=[colors[c]], s=45, zorder=3,
                   edgecolors='white', linewidths=0.4)
        # Label at class centroid
        cx, cy = X_p[mask, 0].mean(), X_p[mask, 1].mean()
        # Short name: first 4 chars
        short = name[:5]
        ax.annotate(short, (cx, cy),
                    fontsize=6, color='white', ha='center', va='bottom',
                    xytext=(0, 5), textcoords='offset points',
                    zorder=5)

    handles = [mpatches.Patch(color=colors[c], label=name) for c, name in enumerate(names)]
    ax.legend(handles=handles, fontsize=6,
              loc='upper right', bbox_to_anchor=(1.42, 1.0),
              frameon=True, framealpha=0.8,
              facecolor='#1a1a1a', labelcolor='white', edgecolor='#444')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close(fig)
    print(f'Saved: {save_path}')


def main():
    data = load_grasp_data(os.path.join(DATA_DIR, 'grasp_dataset.npz'))
    tree = load_taxonomy_tree(os.path.join(DATA_DIR, 'hand_grasps_closure.csv'))

    labels = data['labels']
    names  = data['names']

    D_class  = compute_class_distance_matrix(tree, names)
    D_sample = build_sample_distance_matrix(D_class, labels)
    D_norm   = normalize_distances(D_sample)

    hyp_data = np.load('results/hyperbolic_result.npz')
    euc_data = np.load('results/euclidean_result.npz')

    stress_histogram(hyp_data, euc_data, D_norm, 'results/stress_histogram.png')
    annotated_poincare(hyp_data, labels, names, 'results/poincare_annotated.png')
    print('All figures done.')


if __name__ == '__main__':
    main()
