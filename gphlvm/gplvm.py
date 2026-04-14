"""
GPLVM loss function.

The objective maximized during training is:
    L(X, theta) = GP_log_marginal_likelihood(Y | X, theta)
                + wrapped_normal_log_prob(X)
                - stress_loss(X, D_graph)

We minimize the negative of this.
"""

import torch
from .lorentz import lorentz_dist_matrix, wrapped_normal_log_prob
from .kernels import stable_cholesky


def gp_log_marginal_likelihood(L: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    Log marginal likelihood of a GP: log p(Y | K) where K = L L^T.

    Handles all D output dimensions simultaneously with a single Cholesky solve.

    log p(Y|K) = -D/2 * log|K| - 1/2 * tr(Y^T K^{-1} Y) - N*D/2 * log(2*pi)

    Args:
        L: (N, N) lower triangular Cholesky factor of K
        Y: (N, D) observed data (each column is one output dimension)

    Returns:
        scalar log marginal likelihood
    """
    N, D = Y.shape

    # log|K| = 2 * sum(log(diag(L)))
    log_det = 2.0 * torch.log(torch.diagonal(L)).sum()

    # K^{-1} Y via Cholesky solve: alpha = L^{-T} L^{-1} Y
    alpha = torch.cholesky_solve(Y, L)           # (N, D)

    # tr(Y^T K^{-1} Y) = sum(Y * alpha)
    data_fit = -0.5 * (Y * alpha).sum()

    complexity = -0.5 * D * log_det
    const      = -0.5 * N * D * torch.log(torch.tensor(2.0 * torch.pi))

    return data_fit + complexity + const


def stress_loss(
    D_latent: torch.Tensor,
    D_graph: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """
    Stress loss: penalises mismatch between latent distances and taxonomy distances.

    L_stress = scale * mean_{i<j} (D_latent[i,j] - D_graph[i,j])^2

    Only upper-triangular pairs (i<j) are used to avoid double-counting.

    Args:
        D_latent: (N, N) pairwise distances in latent space (carries gradients)
        D_graph:  (N, N) pairwise graph distances (fixed, no gradients)
        scale: weighting coefficient

    Returns:
        scalar stress (positive; subtracted from the GPLVM objective)
    """
    N = D_latent.shape[0]
    idx_i, idx_j = torch.triu_indices(N, N, offset=1, device=D_latent.device)
    diff = D_latent[idx_i, idx_j] - D_graph[idx_i, idx_j]
    return scale * (diff ** 2).mean()


def hyperbolic_gplvm_loss(
    X: torch.Tensor,
    Y: torch.Tensor,
    kernel,
    D_graph: torch.Tensor,
    prior_sigma2: float = 1.0,
    stress_scale: float = 1.0,
) -> tuple:
    """
    Full GPLVM loss for the hyperbolic model (to be minimized).

    Returns negative of:
        GP_ll(Y | K(X)) + log_p(X) - stress(X, D_graph)

    Args:
        X:           (N, Q+1) latent points on Lorentz manifold
        Y:           (N, D)   observed data
        kernel:      HyperbolicRBFKernel instance
        D_graph:     (N, N)   taxonomy graph distances (no grad)
        prior_sigma2: variance of wrapped normal prior
        stress_scale: weight on stress loss term

    Returns:
        (total_loss, gp_ll, prior_lp, stress) -- all scalars
    """
    K = kernel.K_matrix(X)
    L, _ = stable_cholesky(K)

    gp_ll    = gp_log_marginal_likelihood(L, Y)
    prior_lp = wrapped_normal_log_prob(X, sigma2=prior_sigma2)
    D_lat    = lorentz_dist_matrix(X)
    stress   = stress_loss(D_lat, D_graph, scale=stress_scale)

    total_loss = -(gp_ll + prior_lp - stress)
    return total_loss, gp_ll.detach(), prior_lp.detach(), stress.detach()


def euclidean_gplvm_loss(
    X: torch.Tensor,
    Y: torch.Tensor,
    kernel,
    D_graph: torch.Tensor,
    prior_sigma2: float = 1.0,
    stress_scale: float = 1.0,
) -> tuple:
    """
    Full GPLVM loss for the Euclidean baseline model (to be minimized).

    X lives in flat R^Q (no manifold constraint).
    Prior is isotropic Gaussian: log p(X) = -||X||^2 / (2*sigma2).
    Stress uses Euclidean distances in latent space.

    Args:
        X:           (N, Q)   latent points in R^Q
        Y:           (N, D)   observed data
        kernel:      EuclideanRBFKernel instance
        D_graph:     (N, N)   taxonomy graph distances (no grad)
        prior_sigma2: variance of Gaussian prior on X
        stress_scale: weight on stress loss term

    Returns:
        (total_loss, gp_ll, prior_lp, stress) -- all scalars
    """
    K = kernel.K_matrix(X)
    L, _ = stable_cholesky(K)

    gp_ll    = gp_log_marginal_likelihood(L, Y)
    prior_lp = -0.5 / prior_sigma2 * (X ** 2).sum()

    # Euclidean pairwise distances
    # Clamp to 1e-10 before sqrt to prevent NaN gradients at the diagonal (d/dx sqrt(0) = inf)
    sq_norms = (X * X).sum(dim=-1, keepdim=True)
    sq_dist  = sq_norms + sq_norms.T - 2.0 * X @ X.T
    sq_dist  = torch.clamp(sq_dist, min=0.0)
    D_lat    = torch.sqrt(sq_dist + 1e-10)
    # Zero diagonal explicitly: d(x,x) = 0 by definition
    D_lat    = D_lat * (1.0 - torch.eye(X.shape[0], dtype=X.dtype, device=X.device))

    stress   = stress_loss(D_lat, D_graph, scale=stress_scale)

    total_loss = -(gp_ll + prior_lp - stress)
    return total_loss, gp_ll.detach(), prior_lp.detach(), stress.detach()
