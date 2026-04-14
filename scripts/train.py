"""
Main training script: train both GPHLVM models and save results.

Usage:
    python scripts/train.py [--n-iter N] [--stress-scale S] [--seed K]

Outputs to results/:
    hyperbolic_result.npz  -- latent coordinates + loss history
    euclidean_result.npz   -- latent coordinates + loss history
    comparison.png         -- Poincaré disk vs Euclidean + distance heatmaps
    loss_curves.png        -- training loss components
    metrics.txt            -- numeric comparison table
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch

from data_utils.loader import load_grasp_data, load_taxonomy_tree
from data_utils.graph_distances import (
    compute_class_distance_matrix, build_sample_distance_matrix, normalize_distances,
)
from gphlvm.trainer import TrainerConfig, train_hyperbolic, train_euclidean
from gphlvm.evaluation import (
    mean_stress_hyperbolic, mean_stress_euclidean,
    taxonomic_coherence,
    make_comparison_figure, plot_loss_curves,
)

os.makedirs('results', exist_ok=True)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n-iter',      type=int,   default=1000)
    p.add_argument('--stress-scale',type=float, default=5.0)
    p.add_argument('--seed',        type=int,   default=42)
    p.add_argument('--lr',             type=float, default=0.01)
    p.add_argument('--Q',              type=int,   default=2,
                   help='Latent dimensionality')
    p.add_argument('--stress-warmup',  type=int,   default=300,
                   help='Stress-only pre-training iterations (0 = disabled)')
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load data ──────────────────────────────────────────────────────────────
    print('Loading data...')
    data = load_grasp_data(os.path.join(DATA_DIR, 'grasp_dataset.npz'))
    tree = load_taxonomy_tree(os.path.join(DATA_DIR, 'hand_grasps_closure.csv'))

    Y       = data['Y'].astype(np.float32)     # (94, 24)
    labels  = data['labels']                   # (94,)
    names   = data['names']                    # list of 19 class names

    D_class  = compute_class_distance_matrix(tree, names)     # (19, 19)
    D_sample = build_sample_distance_matrix(D_class, labels)  # (94, 94)
    D_norm   = normalize_distances(D_sample)                  # (94, 94), max=1

    print(f'  N={Y.shape[0]}, D={Y.shape[1]}, C={len(names)}')
    print(f'  Graph dist range: [{D_sample.min():.1f}, {D_sample.max():.1f}]')

    cfg = TrainerConfig(
        n_iter         = args.n_iter,
        lr_latent      = args.lr,
        lr_kern        = args.lr,
        Q              = args.Q,
        stress_scale   = args.stress_scale,
        stress_warmup  = args.stress_warmup,
        seed           = args.seed,
        log_interval   = max(1, args.n_iter // 10),
    )

    D_t = torch.tensor(D_norm, dtype=torch.float32)

    # ── Train hyperbolic ───────────────────────────────────────────────────────
    print(f'\n=== Hyperbolic GPLVM (Q={cfg.Q}, stress_scale={cfg.stress_scale}) ===')
    hyp = train_hyperbolic(Y, D_norm, cfg)

    # ── Train Euclidean ────────────────────────────────────────────────────────
    print(f'\n=== Euclidean GPLVM (Q={cfg.Q}) ===')
    euc = train_euclidean(Y, D_norm, cfg)

    # ── Metrics ────────────────────────────────────────────────────────────────
    s_hyp = mean_stress_hyperbolic(hyp['X_lorentz'], D_norm)
    s_euc = mean_stress_euclidean(euc['X_latent'],   D_norm)

    tc_hyp = taxonomic_coherence(hyp['X_poincare'], labels, D_class)
    tc_euc = taxonomic_coherence(euc['X_latent'],   labels, D_class)

    final_gp_hyp = hyp['loss_history'][-1][1]   # gp_ll component
    final_gp_euc = euc['loss_history'][-1][1]

    lines = [
        '=' * 60,
        'Results: Hyperbolic GPLVM vs Euclidean GPLVM',
        '=' * 60,
        f'{"Metric":<35} {"Hyperbolic":>10} {"Euclidean":>10}',
        '-' * 60,
        f'{"Mean stress (lower=better)":<35} {s_hyp:>10.4f} {s_euc:>10.4f}',
        f'{"Taxonomic coherence (lower=better)":<35} {tc_hyp:>10.4f} {tc_euc:>10.4f}',
        f'{"Final GP log-likelihood (higher=better)":<35} {final_gp_hyp:>10.2f} {final_gp_euc:>10.2f}',
        '-' * 60,
        f'{"Stress winner":<35} {"Hyp ✓" if s_hyp < s_euc else "Euc ✓":>10}',
        f'{"GP fit winner":<35} {"Hyp ✓" if final_gp_hyp > final_gp_euc else "Euc ✓":>10}',
        '=' * 60,
    ]
    for line in lines:
        print(line)

    with open('results/metrics.txt', 'w') as f:
        f.write('\n'.join(lines))
    print('\nSaved: results/metrics.txt')

    # ── Save raw results ───────────────────────────────────────────────────────
    np.savez(
        'results/hyperbolic_result.npz',
        X_lorentz   = hyp['X_lorentz'],
        X_poincare  = hyp['X_poincare'],
        loss_history= np.array(hyp['loss_history']),
        labels      = labels,
    )
    np.savez(
        'results/euclidean_result.npz',
        X_latent    = euc['X_latent'],
        loss_history= np.array(euc['loss_history']),
        labels      = labels,
    )
    print('Saved: results/hyperbolic_result.npz, results/euclidean_result.npz')

    # ── Figures ────────────────────────────────────────────────────────────────
    make_comparison_figure(
        hyp, euc, labels, names, D_norm,
        save_path='results/comparison.png',
    )
    plot_loss_curves(
        hyp['loss_history'], euc['loss_history'],
        save_path='results/loss_curves.png',
    )
    print('Saved: results/loss_curves.png')
    print('\nAll done.')


if __name__ == '__main__':
    main()
