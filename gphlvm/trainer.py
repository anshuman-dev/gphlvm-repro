"""
Training loops for Hyperbolic GPLVM and Euclidean GPLVM.

Uses geoopt RiemannianAdam for the hyperbolic model (X lives on Lorentz manifold).
Uses standard Adam for the Euclidean baseline.
"""

import torch
import numpy as np
from dataclasses import dataclass
from .lorentz import pca_lorentz_init, lorentz_to_poincare, spatial_to_lorentz
from .kernels import HyperbolicRBFKernel, EuclideanRBFKernel
from .gplvm import hyperbolic_gplvm_loss, euclidean_gplvm_loss

try:
    import geoopt
    GEOOPT_AVAILABLE = True
except ImportError:
    GEOOPT_AVAILABLE = False


@dataclass
class TrainerConfig:
    n_iter:            int   = 1000
    lr_latent:         float = 0.01
    lr_kern:           float = 0.01
    Q:                 int   = 2
    prior_sigma2:      float = 1.0
    stress_scale:      float = 1.0
    stress_warmup:     int   = 300   # iters of pure stress-only pre-training (0 = disabled)
    snapshot_interval: int   = 0     # save X_poincare every N iters (0 = disabled)
    log_interval:      int   = 100
    seed:              int   = 42
    device:            str   = 'cpu'


def train_hyperbolic(
    Y: np.ndarray,
    D_graph: np.ndarray,
    cfg: TrainerConfig,
) -> dict:
    """
    Train the Hyperbolic GPLVM.

    X lives on the Lorentz manifold H^Q.
    Uses geoopt.RiemannianAdam if available, else spatial reparameterization.

    Args:
        Y:       (N, D) observed data (numpy, already normalized)
        D_graph: (N, N) taxonomy graph distances (numpy)
        cfg:     TrainerConfig

    Returns:
        dict with keys:
            'X_lorentz'  : (N, Q+1) final latent positions on H^Q
            'X_poincare' : (N, Q)   Poincaré disk/ball coordinates
            'loss_history': list of (total, gp_ll, prior, stress) per iteration
            'kernel'     : trained HyperbolicRBFKernel
    """
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    Y_t = torch.tensor(Y, dtype=torch.float32, device=device)
    D_t = torch.tensor(D_graph, dtype=torch.float32, device=device)

    # Initialise latent variables near the north pole via PCA
    X_init = pca_lorentz_init(Y_t, Q=cfg.Q, scale=0.1)   # (N, Q+1)

    kernel = HyperbolicRBFKernel().to(device)

    if GEOOPT_AVAILABLE:
        manifold = geoopt.Lorentz()
        X_param  = geoopt.ManifoldParameter(X_init.clone(), manifold=manifold)
        opt_X    = geoopt.optim.RiemannianAdam([X_param], lr=cfg.lr_latent)
        opt_kern = torch.optim.Adam(kernel.parameters(), lr=cfg.lr_kern)
        use_geoopt = True
    else:
        # Fallback: optimise spatial coordinates and project at each step
        X_spatial = torch.nn.Parameter(X_init[:, 1:].clone())   # (N, Q)
        opt_X     = torch.optim.Adam([X_spatial], lr=cfg.lr_latent)
        opt_kern  = torch.optim.Adam(kernel.parameters(), lr=cfg.lr_kern)
        use_geoopt = False

    loss_history = []
    snapshots    = []   # list of (iter, X_poincare_np) when snapshot_interval > 0

    for i in range(cfg.n_iter):
        opt_X.zero_grad()
        opt_kern.zero_grad()

        if use_geoopt:
            X = X_param
        else:
            X = spatial_to_lorentz(X_spatial)

        warmup = cfg.stress_warmup > 0 and i < cfg.stress_warmup

        if warmup:
            # Phase 1: pure stress minimisation — spread points on the manifold
            # to reflect taxonomy structure before GP coupling.
            from .lorentz import lorentz_dist_matrix
            from .gplvm import stress_loss as _stress_loss
            D_lat = lorentz_dist_matrix(X)
            stress = _stress_loss(D_lat, D_t, scale=cfg.stress_scale)
            total  = stress
            with torch.no_grad():
                gp_ll = torch.tensor(0.0)
                prior = torch.tensor(0.0)
        else:
            total, gp_ll, prior, stress = hyperbolic_gplvm_loss(
                X, Y_t, kernel, D_t,
                prior_sigma2=cfg.prior_sigma2,
                stress_scale=cfg.stress_scale,
            )

        total.backward()

        # Clip gradients to prevent runaway steps
        if use_geoopt:
            torch.nn.utils.clip_grad_norm_([X_param], max_norm=5.0)
        else:
            torch.nn.utils.clip_grad_norm_([X_spatial], max_norm=5.0)
        torch.nn.utils.clip_grad_norm_(kernel.parameters(), max_norm=5.0)

        opt_X.step()
        if not warmup:
            opt_kern.step()

        loss_history.append((
            total.item(), gp_ll.item(), prior.item(),
            stress.item() if isinstance(stress, torch.Tensor) else stress
        ))

        if cfg.snapshot_interval > 0 and (i + 1) % cfg.snapshot_interval == 0:
            with torch.no_grad():
                X_snap = X_param.data if use_geoopt else spatial_to_lorentz(X_spatial)
                snapshots.append((i + 1, lorentz_to_poincare(X_snap).cpu().numpy()))

        if (i + 1) % cfg.log_interval == 0:
            phase_tag = "[Hyp/warmup]" if warmup else "[Hyp]      "
            print(
                f"{phase_tag} iter {i+1:4d}/{cfg.n_iter}  "
                f"loss={total.item():10.2f}  "
                f"gp_ll={gp_ll.item():10.2f}  "
                f"prior={prior.item():8.2f}  "
                f"stress={stress.item() if isinstance(stress, torch.Tensor) else stress:8.4f}"
            )

    with torch.no_grad():
        X_final = X_param.data if use_geoopt else spatial_to_lorentz(X_spatial)
        X_poincare = lorentz_to_poincare(X_final).cpu().numpy()
        X_lorentz  = X_final.cpu().numpy()

    return {
        'X_lorentz':    X_lorentz,
        'X_poincare':   X_poincare,
        'loss_history': loss_history,
        'snapshots':    snapshots,
        'kernel':       kernel,
    }


def train_euclidean(
    Y: np.ndarray,
    D_graph: np.ndarray,
    cfg: TrainerConfig,
) -> dict:
    """
    Train the Euclidean GPLVM baseline.

    X lives in flat R^Q. Standard Adam optimizer.

    Args:
        Y:       (N, D) observed data (numpy, already normalized)
        D_graph: (N, N) taxonomy graph distances (numpy)
        cfg:     TrainerConfig

    Returns:
        dict with keys:
            'X_latent'   : (N, Q) final latent positions in R^Q
            'loss_history': list of (total, gp_ll, prior, stress) per iteration
            'kernel'     : trained EuclideanRBFKernel
    """
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    Y_t = torch.tensor(Y, dtype=torch.float32, device=device)
    D_t = torch.tensor(D_graph, dtype=torch.float32, device=device)

    # Initialise via PCA (top-Q principal components)
    Y_centered = Y_t - Y_t.mean(dim=0, keepdim=True)
    U, S, _ = torch.linalg.svd(Y_centered, full_matrices=False)
    X_init = (U[:, :cfg.Q] * S[:cfg.Q].unsqueeze(0)) * 0.1
    X_param = torch.nn.Parameter(X_init.clone())

    kernel   = EuclideanRBFKernel().to(device)
    all_params = [X_param] + list(kernel.parameters())
    optimizer  = torch.optim.Adam(all_params, lr=cfg.lr_latent)

    loss_history = []

    for i in range(cfg.n_iter):
        optimizer.zero_grad()

        warmup = cfg.stress_warmup > 0 and i < cfg.stress_warmup

        if warmup:
            # Phase 1: pure stress-only pre-training
            sq_norms = (X_param * X_param).sum(dim=-1, keepdim=True)
            sq_dist  = torch.clamp(sq_norms + sq_norms.T - 2.0 * X_param @ X_param.T, min=0.0)
            D_lat    = torch.sqrt(sq_dist + 1e-10)
            D_lat    = D_lat * (1.0 - torch.eye(X_param.shape[0], dtype=X_param.dtype, device=X_param.device))
            from .gplvm import stress_loss as _stress_loss
            stress = _stress_loss(D_lat, D_t, scale=cfg.stress_scale)
            total  = stress
            with torch.no_grad():
                gp_ll = torch.tensor(0.0)
                prior = torch.tensor(0.0)
        else:
            total, gp_ll, prior, stress = euclidean_gplvm_loss(
                X_param, Y_t, kernel, D_t,
                prior_sigma2=cfg.prior_sigma2,
                stress_scale=cfg.stress_scale,
            )

        total.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=5.0)
        optimizer.step()

        loss_history.append((
            total.item(), gp_ll.item(), prior.item(),
            stress.item() if isinstance(stress, torch.Tensor) else stress
        ))

        if (i + 1) % cfg.log_interval == 0:
            phase_tag = "[Euc/warmup]" if warmup else "[Euc]      "
            print(
                f"{phase_tag} iter {i+1:4d}/{cfg.n_iter}  "
                f"loss={total.item():10.2f}  "
                f"gp_ll={gp_ll.item():10.2f}  "
                f"prior={prior.item():8.2f}  "
                f"stress={stress.item() if isinstance(stress, torch.Tensor) else stress:8.4f}"
            )

    X_latent = X_param.detach().cpu().numpy()

    return {
        'X_latent':     X_latent,
        'loss_history': loss_history,
        'kernel':       kernel,
    }
