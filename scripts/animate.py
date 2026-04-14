"""
Generate training-evolution GIF for the Hyperbolic GPLVM.

Shows the 94 grasp points moving across the Poincaré disk from PCA
initialisation → taxonomy-preserving latent structure, coloured by
grasp class. The warmup phase (stress-only) and joint phase are
labelled separately.

Usage:
    python scripts/animate.py [--n-iter N] [--fps F] [--stress-scale S]

Output:
    results/training_evolution.gif
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter

from data_utils.loader import load_grasp_data, load_taxonomy_tree
from data_utils.graph_distances import (
    compute_class_distance_matrix, build_sample_distance_matrix, normalize_distances,
)
from gphlvm.trainer import TrainerConfig, train_hyperbolic

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs('results', exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n-iter',       type=int,   default=1000)
    p.add_argument('--stress-scale', type=float, default=5.0)
    p.add_argument('--stress-warmup',type=int,   default=300)
    p.add_argument('--snapshot-every',type=int,  default=10,
                   help='Capture a frame every N iterations')
    p.add_argument('--fps',          type=int,   default=20)
    p.add_argument('--seed',         type=int,   default=42)
    return p.parse_args()


def _class_colors(n):
    cmap = plt.get_cmap('tab20')
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def main():
    args = parse_args()

    print('Loading data...')
    data = load_grasp_data(os.path.join(DATA_DIR, 'grasp_dataset.npz'))
    tree = load_taxonomy_tree(os.path.join(DATA_DIR, 'hand_grasps_closure.csv'))

    Y      = data['Y'].astype(np.float32)
    labels = data['labels']
    names  = data['names']

    D_class  = compute_class_distance_matrix(tree, names)
    D_sample = build_sample_distance_matrix(D_class, labels)
    D_norm   = normalize_distances(D_sample)

    cfg = TrainerConfig(
        n_iter            = args.n_iter,
        stress_scale      = args.stress_scale,
        stress_warmup     = args.stress_warmup,
        snapshot_interval = args.snapshot_every,
        seed              = args.seed,
        log_interval      = max(1, args.n_iter // 10),
    )

    print(f'Training with snapshot every {args.snapshot_every} iters...')
    result = train_hyperbolic(Y, D_norm, cfg)
    snapshots = result['snapshots']   # list of (iter_num, X_poincare)

    # Add final frame
    snapshots.append((args.n_iter, result['X_poincare']))

    print(f'Collected {len(snapshots)} frames. Building animation...')

    colors = _class_colors(len(names))
    theta  = np.linspace(0, 2 * np.pi, 300)

    fig, ax = plt.subplots(figsize=(6, 6), facecolor='#0d0d0d')
    ax.set_facecolor('#111111')
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect('equal')
    ax.axis('off')

    # Static: unit disk boundary
    ax.plot(np.cos(theta), np.sin(theta), color='#555555', linewidth=1.0, zorder=1)

    # Legend (static)
    handles = [mpatches.Patch(color=colors[c], label=name) for c, name in enumerate(names)]
    ax.legend(handles=handles, fontsize=5, loc='upper right',
              bbox_to_anchor=(1.38, 1.0), frameon=True, framealpha=0.7,
              labelcolor='white', facecolor='#1a1a1a', edgecolor='#444')

    # Scatter artists — one per class
    scatters = []
    for c in range(len(names)):
        sc = ax.scatter([], [], c=[colors[c]], s=35, zorder=3,
                        edgecolors='white', linewidths=0.3)
        scatters.append(sc)

    title = ax.set_title('', color='#e8e8e8', fontsize=11, pad=10)
    iter_text = ax.text(0.02, 0.02, '', transform=ax.transAxes,
                        color='#aaaaaa', fontsize=8, va='bottom')

    def update(frame_idx):
        iter_num, X_p = snapshots[frame_idx]
        for c in range(len(names)):
            mask = labels == c
            if mask.any():
                scatters[c].set_offsets(X_p[mask])

        phase = 'Phase 1: stress warmup' if iter_num <= args.stress_warmup else 'Phase 2: joint GP + stress'
        title.set_text(f'Hyperbolic GPLVM — Poincaré disk\n{phase}')
        iter_text.set_text(f'iter {iter_num}/{args.n_iter}')
        return scatters + [title, iter_text]

    anim = FuncAnimation(
        fig, update,
        frames=len(snapshots),
        interval=1000 // args.fps,
        blit=False,
    )

    out = 'results/training_evolution.gif'
    print(f'Saving {out} ...')
    anim.save(out, writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    print(f'Done → {out}  ({len(snapshots)} frames @ {args.fps} fps)')


if __name__ == '__main__':
    main()
