# Hyperbolic GPLVM — Grasp Taxonomy Reproduction

A clean, from-scratch implementation of the core model in:

> **Bringing Motion Taxonomies to Continuous Domains via GPLVM on Hyperbolic Manifolds**
> Noémie Jaquier, Leonel Rozo, Bernhard Schölkopf, Tamim Asfour — *ICML 2024*

![Training evolution](results/training_evolution.gif)

*94 hand-grasp recordings arranging themselves on the Poincaré disk during training.
Phase 1 (0–300 iters): pure stress minimisation forces taxonomy structure.
Phase 2 (300–1000 iters): GP coupling to observed 24-DOF joint angles.*

---

## The core idea

Human knowledge about motion is hierarchical — grasp types form a taxonomy tree. Robot joint angles are continuous. The paper asks: **can we learn a 2D latent map of joint angles that respects the tree structure?**

The answer depends on the geometry of the latent space.

A flat (Euclidean) map cannot embed a tree without distortion — trees branch exponentially, but flat space grows only polynomially. **Hyperbolic space grows exponentially with radius**, so trees embed into it naturally with provably low distortion.

The model places the latent variables on the **Lorentz hyperboloid** H² and uses a hyperbolic RBF kernel:

```
k(x, y) = σ² · exp( −d_H(x,y)² / 2β² )
```

where d_H is the geodesic distance on the manifold. The training objective balances three terms:

```
maximise:   GP log-marginal-likelihood(Y | X)    ← fit joint angles
          + wrapped-normal log-prior(X)           ← stay near origin
          − stress(X, D_tree)                     ← match taxonomy distances
```

---

## Results

Two-phase training: 300 iterations of stress-only warmup, then 700 iterations of joint optimisation.

| Metric | Hyperbolic | Euclidean |
|--------|-----------|-----------|
| Mean pairwise distance error ↓ | **0.274** | 0.307 |
| Taxonomic coherence (k=5 NN) ↓ | **2.74** | 3.23 |
| GP log-likelihood ↑ | **−1942** | −1949 |

Hyperbolic wins on all three. The geometry of the latent space matters.

![Stress histogram](results/stress_histogram.png)

*Left: distribution of |d_latent − d_graph| over all 4,371 pairs. Hyperbolic (blue) is shifted left.
Right: mean error broken down by taxonomy distance bucket — hyperbolic is consistently lower.*

![Poincaré disk](results/poincare_annotated.png)

*Final latent positions on the Poincaré disk. Each point is one of 94 hand-grasp recordings,
coloured by grasp class. Taxonomically related grasps cluster together.*

---

## Implementation

Everything written from scratch — no copy of the authors' code.

```
gphlvm/
├── lorentz.py       Lorentz manifold geometry — inner products, geodesic distances,
│                    exp/log maps, Poincaré projection, PCA initialisation,
│                    wrapped-normal log-probability
├── kernels.py       Hyperbolic RBF kernel, Euclidean baseline, stable Cholesky
│                    with adaptive jitter
├── gplvm.py         GP marginal likelihood, stress loss, full GPLVM objectives
└── trainer.py       Two-phase training loop — geoopt RiemannianAdam keeps X on
                     the Lorentz manifold during gradient steps

data_utils/
├── loader.py        Loads 94×24 grasp dataset, normalises, maps abbreviations → names
└── graph_distances.py  Shortest-path distances on the taxonomy tree (networkx)

scripts/
├── train.py         Full training pipeline
├── animate.py       Generates training-evolution GIF
└── make_figures.py  Stress histogram + annotated Poincaré disk
```

**74 unit tests** covering every mathematical component:

```bash
pytest tests/       # lorentz geometry, kernels, GP likelihood, stress loss, convergence
```

### Key implementation decisions

- **Stable Cholesky**: adaptive jitter 1e-6 → 10.0 to handle near-singular kernel matrices during early training
- **ACOSH diagonal fix**: `arccosh(clamp(−⟨x,x⟩, 1+ε))` gives ~1.4e-3 not zero — diagonal zeroed explicitly
- **NaN-safe Euclidean distances**: `sqrt(sq_dist + 1e-10)` before zeroing diagonal prevents infinite gradients at d(x,x)
- **Two-phase training**: stress warmup forces taxonomy-respecting initialisation before GP coupling switches on — without this, the GP dominates early and the hyperbolic structure never develops

---

## Data

- **Joint angles**: `data/grasp_dataset.npz` — 94 samples × 24 DOF, 19 grasp classes
  (Feix et al. 2016 / Stival et al. 2019 dataset, publicly available)
- **Taxonomy tree**: `data/hand_grasps_closure.csv` — 38 edges encoding the GRASP taxonomy hierarchy

---

## Setup

```bash
conda create -n gphlvm python=3.11
conda activate gphlvm
pip install torch numpy scipy networkx matplotlib geoopt pytest
```

```bash
python scripts/train.py --n-iter 1000 --stress-scale 5.0 --stress-warmup 300
python scripts/animate.py    # generates training_evolution.gif
python scripts/make_figures.py   # generates stress_histogram.png etc.
```

---

## What this is not

This reproduction covers the **structure-learning** part of the paper — learning a hyperbolic latent space that respects the taxonomy. The full paper also demonstrates **motion generation** by sampling in latent space and decoding through the GP. That extension is the natural next step.

---

## Reference

```bibtex
@inproceedings{jaquier2024hyperbolic,
  title     = {Bringing Motion Taxonomies to Continuous Domains via GPLVM on Hyperbolic Manifolds},
  author    = {Jaquier, Noémie and Rozo, Leonel and Schölkopf, Bernhard and Asfour, Tamim},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2024}
}
```
