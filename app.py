"""
Hugging Face Spaces demo — Hyperbolic GPLVM on Grasp Taxonomy
Loads pre-trained results and provides interactive visualisation.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gradio as gr
import os

# ── Load results ──────────────────────────────────────────────────────────────

_dir = os.path.dirname(os.path.abspath(__file__))

hyp = np.load(os.path.join(_dir, 'results/hyperbolic_result.npz'))
euc = np.load(os.path.join(_dir, 'results/euclidean_result.npz'))

X_poincare  = hyp['X_poincare']    # (94, 2)
X_euclidean = euc['X_latent']      # (94, 2)
labels      = hyp['labels']        # (94,)

NAMES = [
    'AdductedThumb', 'ExtensionType', 'Fixed Hook',
    'IndexFinger', 'Inferior Pincer', 'Lateral',
    'LateralDrumstick', 'Medium Wrap', 'Palmar Pinch',
    'PrecisionDisk', 'PrecisionSphere', 'Quadpod',
    'Ring', 'SmallDiameter', 'Stick',
    'ThumbFour', 'Tripod', 'TripodVariation', 'WritingTripod',
]
N_CLASSES = len(NAMES)

cmap   = plt.get_cmap('tab20')
COLORS = [cmap(i / max(N_CLASSES - 1, 1)) for i in range(N_CLASSES)]
theta  = np.linspace(0, 2 * np.pi, 300)

# ── Metrics ───────────────────────────────────────────────────────────────────

def _lorentz_dist_np(X_lorentz):
    inner = -np.outer(X_lorentz[:, 0], X_lorentz[:, 0]) + X_lorentz[:, 1:] @ X_lorentz[:, 1:].T
    D = np.arccosh(np.clip(-inner, 1.0 + 1e-6, None))
    np.fill_diagonal(D, 0.0)
    return D

# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_poincare(highlight_classes):
    fig, ax = plt.subplots(figsize=(6, 6), facecolor='#0d0d0d')
    ax.set_facecolor('#111111')
    ax.plot(np.cos(theta), np.sin(theta), color='#555', linewidth=1.0)
    ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Hyperbolic GPLVM — Poincaré disk', color='#e8e8e8', fontsize=12)

    highlight_idx = [NAMES.index(n) for n in highlight_classes] if highlight_classes else []

    for c, name in enumerate(NAMES):
        mask = labels == c
        if not mask.any():
            continue
        alpha  = 1.0 if (not highlight_idx or c in highlight_idx) else 0.12
        size   = 60  if (not highlight_idx or c in highlight_idx) else 25
        ax.scatter(X_poincare[mask, 0], X_poincare[mask, 1],
                   c=[COLORS[c]], s=size, alpha=alpha, zorder=3,
                   edgecolors='white', linewidths=0.4)
        if not highlight_idx or c in highlight_idx:
            cx, cy = X_poincare[mask, 0].mean(), X_poincare[mask, 1].mean()
            ax.annotate(name[:6], (cx, cy), fontsize=7, color='white',
                        ha='center', va='bottom', xytext=(0, 5),
                        textcoords='offset points', zorder=5)

    handles = [mpatches.Patch(color=COLORS[c], label=NAMES[c]) for c in range(N_CLASSES)]
    ax.legend(handles=handles, fontsize=5.5, loc='upper right',
              bbox_to_anchor=(1.42, 1.0), frameon=True, framealpha=0.8,
              facecolor='#1a1a1a', labelcolor='white', edgecolor='#333')
    fig.tight_layout()
    return fig


def plot_comparison(highlight_classes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor='#0d0d0d')
    fig.suptitle('Hyperbolic vs Euclidean latent space', color='#e8e8e8', fontsize=13)

    highlight_idx = [NAMES.index(n) for n in highlight_classes] if highlight_classes else []

    for ax, X, title in zip(axes,
                             [X_poincare, X_euclidean],
                             ['Hyperbolic — Poincaré disk', 'Euclidean — R²']):
        ax.set_facecolor('#111111')
        if title.startswith('Hyp'):
            ax.plot(np.cos(theta), np.sin(theta), color='#555', linewidth=1.0)
            ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12)
            ax.axis('off')
        else:
            ax.tick_params(colors='#888')
            for sp in ax.spines.values(): sp.set_edgecolor('#333')
        ax.set_aspect('equal')
        ax.set_title(title, color='#e8e8e8', fontsize=11)

        for c in range(N_CLASSES):
            mask = labels == c
            if not mask.any(): continue
            alpha = 1.0 if (not highlight_idx or c in highlight_idx) else 0.10
            size  = 55  if (not highlight_idx or c in highlight_idx) else 20
            ax.scatter(X[mask, 0], X[mask, 1],
                       c=[COLORS[c]], s=size, alpha=alpha, zorder=3,
                       edgecolors='white', linewidths=0.3)

    fig.tight_layout()
    return fig


def metrics_table():
    rows = [
        ["Mean distance error ↓",        "**0.274 ✓**", "0.307"],
        ["Taxonomic coherence (k=5) ↓",  "**2.74 ✓**",  "3.23"],
        ["GP log-likelihood ↑",           "**−1942 ✓**", "−1949"],
    ]
    md = "| Metric | Hyperbolic | Euclidean |\n|---|---|---|\n"
    for r in rows:
        md += f"| {r[0]} | {r[1]} | {r[2]} |\n"
    return md


# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="Hyperbolic GPLVM — Grasp Taxonomy") as demo:

    gr.Markdown("""
# Hyperbolic GPLVM — Grasp Taxonomy

Reproduction of **Jaquier et al., ICML 2024** — *Bringing Motion Taxonomies to Continuous Domains via GPLVM on Hyperbolic Manifolds*

94 hand-grasp recordings (24 joint angles each, 19 grasp classes) mapped to a 2D latent space.
The hyperbolic latent space better preserves the taxonomy tree structure than a flat Euclidean space.

[GitHub](https://github.com/anshuman-dev/gphlvm-repro) · [Original Paper](https://proceedings.mlr.press/v235/jaquier24a.html)
    """)

    with gr.Tabs():

        with gr.TabItem("Poincaré Disk"):
            gr.Markdown("Select grasp classes to highlight. Leave empty to show all.")
            highlight = gr.Dropdown(
                choices=NAMES, multiselect=True, label="Highlight classes", value=[]
            )
            poincare_plot = gr.Plot()
            highlight.change(plot_poincare, inputs=highlight, outputs=poincare_plot)
            demo.load(lambda: plot_poincare([]), outputs=poincare_plot)

        with gr.TabItem("Hyperbolic vs Euclidean"):
            gr.Markdown("Side-by-side comparison of the two latent spaces.")
            highlight2 = gr.Dropdown(
                choices=NAMES, multiselect=True, label="Highlight classes", value=[]
            )
            compare_plot = gr.Plot()
            highlight2.change(plot_comparison, inputs=highlight2, outputs=compare_plot)
            demo.load(lambda: plot_comparison([]), outputs=compare_plot)

        with gr.TabItem("Results"):
            gr.Markdown("""
## Quantitative results

Two-phase training: 300 iters stress-only warmup → 700 iters joint GP + stress.
Hyperbolic wins on all three metrics.
            """)
            gr.Markdown(metrics_table())
            gr.Markdown("""
## What the metrics mean

- **Mean distance error**: for all 4,371 pairs of grasps, how different is the latent distance
  from the taxonomy tree distance (normalised). Lower = better structure preservation.

- **Taxonomic coherence**: for each point, mean taxonomy distance to its 5 nearest latent
  neighbours. Lower = neighbours are taxonomically close.

- **GP log-likelihood**: how well the GP trained on latent positions predicts the observed
  joint angles. Higher = better fit to the actual data.
            """)

        with gr.TabItem("About"):
            gr.Markdown("""
## What is this?

This is a from-scratch reproduction of the structure-learning component of Jaquier et al. (ICML 2024).

**The key idea**: hand-grasp types form a hierarchy (a tree). Trees embed with low distortion
into hyperbolic space but not into flat Euclidean space — because hyperbolic space grows
exponentially with radius, matching the exponential branching of trees.

The GPLVM learns latent positions X on the Lorentz hyperboloid H² such that:
1. A GP trained on X can predict the observed 24-DOF joint angles (data fit)
2. Distances between points in X match the taxonomy tree distances (stress term)

**Training**: two-phase schedule. Phase 1 (300 iters): pure stress minimisation —
points spread across the manifold reflecting tree structure. Phase 2 (700 iters):
joint GP + stress optimisation.

**Optimisation**: `geoopt.RiemannianAdam` keeps X on the Lorentz manifold during gradient steps.

## Implementation

All Lorentz geometry, kernel functions, GP marginal likelihood, and training loops
written from scratch. 74 unit tests. No copy of the authors' code.

```
gphlvm/lorentz.py    Lorentz manifold — inner products, geodesic distances, exp/log maps
gphlvm/kernels.py    Hyperbolic RBF kernel k(x,y) = σ²·exp(−d_H²/2β²)
gphlvm/gplvm.py      GP marginal likelihood + stress loss
gphlvm/trainer.py    Two-phase training with RiemannianAdam
```

## Reference

Jaquier, N., Rozo, L., Schölkopf, B., Asfour, T.
*Bringing Motion Taxonomies to Continuous Domains via GPLVM on Hyperbolic Manifolds.*
ICML 2024.
            """)

if __name__ == '__main__':
    demo.launch()
