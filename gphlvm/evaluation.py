"""
Evaluation metrics and visualisation for GPHLVM results.

All visualisation uses matplotlib only — no mayavi.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba


# ── Metrics ───────────────────────────────────────────────────────────────────

def _lorentz_dist_matrix_np(X_lorentz: np.ndarray) -> np.ndarray:
    """Pairwise Lorentz geodesic distances from (N, Q+1) Lorentz coordinates."""
    inner = -np.outer(X_lorentz[:, 0], X_lorentz[:, 0]) + X_lorentz[:, 1:] @ X_lorentz[:, 1:].T
    D = np.arccosh(np.clip(-inner, 1.0 + 1e-6, None))
    np.fill_diagonal(D, 0.0)
    return D


def mean_stress_euclidean(X_latent: np.ndarray, D_graph: np.ndarray) -> float:
    """
    Mean stress for Euclidean model.
    Uses Euclidean distances in latent space, normalised to D_graph scale.
    """
    N = X_latent.shape[0]
    sq_norms = (X_latent ** 2).sum(axis=1, keepdims=True)
    sq_dist  = np.clip(sq_norms + sq_norms.T - 2.0 * X_latent @ X_latent.T, 0.0, None)
    D_latent = np.sqrt(sq_dist)
    np.fill_diagonal(D_latent, 0.0)

    # Normalise latent distances to match D_graph scale
    d_max = D_latent.max()
    if d_max > 1e-8:
        D_latent = D_latent / d_max * D_graph.max()

    idx_i, idx_j = np.triu_indices(N, k=1)
    diff = D_latent[idx_i, idx_j] - D_graph[idx_i, idx_j]
    return float(np.mean(diff ** 2))


def mean_stress_hyperbolic(X_lorentz: np.ndarray, D_graph: np.ndarray) -> float:
    """
    Mean stress for Hyperbolic model.
    Uses Lorentz geodesic distances (same metric as training), normalised to D_graph scale.
    """
    N = X_lorentz.shape[0]
    D_latent = _lorentz_dist_matrix_np(X_lorentz)

    # Normalise to D_graph scale for fair comparison
    d_max = D_latent.max()
    if d_max > 1e-8:
        D_latent = D_latent / d_max * D_graph.max()

    idx_i, idx_j = np.triu_indices(N, k=1)
    diff = D_latent[idx_i, idx_j] - D_graph[idx_i, idx_j]
    return float(np.mean(diff ** 2))


def taxonomic_coherence(
    X_latent: np.ndarray,
    labels: np.ndarray,
    D_class: np.ndarray,
    k: int = 5,
) -> float:
    """
    Taxonomic coherence: for each point, compute the mean taxonomy distance
    to its k nearest latent-space neighbours.

    Lower is better (neighbours are taxonomically close).

    Args:
        X_latent: (N, K) latent coordinates
        labels:   (N,) integer class labels
        D_class:  (C, C) class-level taxonomy distances
        k:        number of neighbours

    Returns:
        float -- mean taxonomy distance to k-NN (lower = better)
    """
    N = X_latent.shape[0]
    sq_norms = (X_latent ** 2).sum(axis=1, keepdims=True)
    sq_dist  = np.clip(sq_norms + sq_norms.T - 2.0 * X_latent @ X_latent.T, 0.0, None)
    np.fill_diagonal(sq_dist, np.inf)   # exclude self

    total = 0.0
    for i in range(N):
        nn_idx = np.argsort(sq_dist[i])[:k]
        total += D_class[labels[i], labels[nn_idx]].mean()

    return total / N


# ── Visualisation ─────────────────────────────────────────────────────────────

# Colour palette for 19 grasp classes (tab20)
_TAB20 = plt.get_cmap('tab20').colors


def _class_colors(n_classes: int):
    cmap = plt.get_cmap('tab20')
    return [cmap(i / max(n_classes - 1, 1)) for i in range(n_classes)]


def plot_poincare_disk(
    X_poincare: np.ndarray,
    labels: np.ndarray,
    class_names: list,
    title: str = 'Poincaré disk',
    ax: plt.Axes = None,
    show_legend: bool = True,
):
    """
    Scatter plot of latent points in the Poincaré disk (2D only).

    Args:
        X_poincare: (N, 2) Poincaré disk coordinates, ||p|| < 1
        labels:     (N,) integer class labels
        class_names: list of class names
        title:      plot title
        ax:         matplotlib Axes (created if None)
        show_legend: whether to draw the legend
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(6, 6))

    # Draw the unit disk boundary
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=1.0, zorder=1)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=12, pad=8)

    colors = _class_colors(len(class_names))

    for c, name in enumerate(class_names):
        mask = labels == c
        if not mask.any():
            continue
        ax.scatter(
            X_poincare[mask, 0], X_poincare[mask, 1],
            c=[colors[c]], s=40, zorder=3,
            edgecolors='white', linewidths=0.4, label=name,
        )

    if show_legend:
        handles = [
            mpatches.Patch(color=colors[c], label=name)
            for c, name in enumerate(class_names)
        ]
        ax.legend(
            handles=handles, fontsize=6,
            loc='upper right', bbox_to_anchor=(1.35, 1.0),
            frameon=True, framealpha=0.8,
        )


def plot_euclidean_latent(
    X_latent: np.ndarray,
    labels: np.ndarray,
    class_names: list,
    title: str = 'Euclidean latent space',
    ax: plt.Axes = None,
    show_legend: bool = True,
):
    """
    Scatter plot of Euclidean GPLVM latent points.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(6, 6))

    colors = _class_colors(len(class_names))

    for c, name in enumerate(class_names):
        mask = labels == c
        if not mask.any():
            continue
        ax.scatter(
            X_latent[mask, 0], X_latent[mask, 1],
            c=[colors[c]], s=40, zorder=3,
            edgecolors='white', linewidths=0.4, label=name,
        )

    ax.set_aspect('equal')
    ax.set_title(title, fontsize=12, pad=8)
    ax.tick_params(labelsize=7)

    if show_legend:
        handles = [
            mpatches.Patch(color=colors[c], label=name)
            for c, name in enumerate(class_names)
        ]
        ax.legend(
            handles=handles, fontsize=6,
            loc='upper right', bbox_to_anchor=(1.35, 1.0),
            frameon=True, framealpha=0.8,
        )


def plot_distance_heatmap(
    X_latent: np.ndarray,
    D_graph: np.ndarray,
    labels: np.ndarray,
    title: str = 'Distance error |d_latent - d_graph|',
    ax: plt.Axes = None,
):
    """
    Heatmap of absolute distance error between latent and taxonomy distances.
    Rows/columns ordered by class label to group same-class samples together.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(6, 5))

    N = X_latent.shape[0]
    sq_norms = (X_latent ** 2).sum(axis=1, keepdims=True)
    sq_dist  = np.clip(sq_norms + sq_norms.T - 2.0 * X_latent @ X_latent.T, 0.0, None)
    D_latent = np.sqrt(sq_dist)
    np.fill_diagonal(D_latent, 0.0)

    # Normalize latent distances to match D_graph scale
    d_max = D_latent.max()
    if d_max > 1e-8:
        D_latent_norm = D_latent / d_max * D_graph.max()
    else:
        D_latent_norm = D_latent

    error = np.abs(D_latent_norm - D_graph)

    # Sort by label
    order = np.argsort(labels)
    error_sorted = error[np.ix_(order, order)]

    im = ax.imshow(error_sorted, cmap='Blues_r', vmin=0, aspect='auto')
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('Sample (sorted by class)', fontsize=8)
    ax.set_ylabel('Sample (sorted by class)', fontsize=8)
    ax.tick_params(labelsize=7)


def plot_loss_curves(
    hyp_history: list,
    euc_history: list,
    save_path: str,
):
    """
    Three-panel plot of training loss curves for both models.

    Args:
        hyp_history: list of (total, gp_ll, prior, stress) from hyperbolic training
        euc_history: list of (total, gp_ll, prior, stress) from Euclidean training
        save_path: path to save the figure
    """
    hyp = np.array(hyp_history)
    euc = np.array(euc_history)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle('Training loss components', fontsize=12)

    labels_idx = [
        (0, 'Total loss (negative)'),
        (1, 'GP log-likelihood'),
        (3, 'Stress loss'),
    ]

    for ax, (col, name) in zip(axes, labels_idx):
        ax.plot(hyp[:, col], label='Hyperbolic', color='#5b9bd5', linewidth=1.5)
        ax.plot(euc[:, col], label='Euclidean',  color='#e07070', linewidth=1.5)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel('Iteration')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def make_comparison_figure(
    hyp_result: dict,
    euc_result: dict,
    labels: np.ndarray,
    class_names: list,
    D_graph: np.ndarray,
    save_path: str,
):
    """
    Main comparison figure: Poincaré disk vs Euclidean latent space + distance heatmaps.

    Args:
        hyp_result:  output of train_hyperbolic
        euc_result:  output of train_euclidean
        labels:      (N,) integer class labels
        class_names: list of class names
        D_graph:     (N, N) normalised graph distances
        save_path:   path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.patch.set_facecolor('#0d0d0d')

    for ax in axes.flat:
        ax.set_facecolor('#111111')

    # Row 0: latent space scatter
    plot_poincare_disk(
        hyp_result['X_poincare'], labels, class_names,
        title='Hyperbolic GPLVM — Poincaré disk',
        ax=axes[0, 0], show_legend=True,
    )
    plot_euclidean_latent(
        euc_result['X_latent'], labels, class_names,
        title='Euclidean GPLVM — latent space',
        ax=axes[0, 1], show_legend=True,
    )

    # Row 1: distance error heatmaps
    plot_distance_heatmap(
        hyp_result['X_poincare'], D_graph, labels,
        title='Hyperbolic — distance error',
        ax=axes[1, 0],
    )
    plot_distance_heatmap(
        euc_result['X_latent'], D_graph, labels,
        title='Euclidean — distance error',
        ax=axes[1, 1],
    )

    # Style
    for ax in axes.flat:
        ax.tick_params(colors='#aaaaaa')
        ax.title.set_color('#e8e8e8')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333333')

    fig.suptitle(
        'Hyperbolic GPLVM vs Euclidean GPLVM\n'
        'Grasp taxonomy: 94 samples × 24 joint angles, 19 grasp types',
        color='#e8e8e8', fontsize=13, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close(fig)
    print(f'Saved: {save_path}')
