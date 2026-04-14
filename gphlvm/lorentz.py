"""
Lorentz (hyperboloid) model of hyperbolic space H^n.

Points live on the upper sheet of the hyperboloid:
    H^n = { x in R^{n+1} : <x,x>_L = -1, x_0 > 0 }

Minkowski inner product:
    <x,y>_L = -x_0*y_0 + x_1*y_1 + ... + x_n*y_n

All operations are PyTorch-native and support autograd.
"""

import torch

# Numerical floor for acosh argument to prevent NaN gradients at x==y.
ACOSH_EPS = 1e-6


# ── Inner products ────────────────────────────────────────────────────────────

def lorentz_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Minkowski inner product <x,y>_L for batched inputs.

    Args:
        x: (..., n+1)
        y: (..., n+1)
    Returns:
        (...,)  -- scalar per batch element
    """
    return -x[..., 0] * y[..., 0] + (x[..., 1:] * y[..., 1:]).sum(dim=-1)


def lorentz_inner_pairwise(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    Pairwise Minkowski inner products between two sets of points.

    Args:
        X: (N, n+1)
        Y: (M, n+1)
    Returns:
        (N, M)
    """
    return -torch.outer(X[:, 0], Y[:, 0]) + X[:, 1:] @ Y[:, 1:].T


# ── Distances ─────────────────────────────────────────────────────────────────

def lorentz_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Geodesic distance d(x,y) = arccosh(-<x,y>_L) for single pairs.

    Args:
        x: (..., n+1)
        y: (..., n+1)
    Returns:
        (...,)
    """
    inner = lorentz_inner(x, y)
    return torch.acosh(torch.clamp(-inner, min=1.0 + ACOSH_EPS))


def lorentz_dist_matrix(X: torch.Tensor) -> torch.Tensor:
    """
    Pairwise geodesic distance matrix for a set of points.

    Diagonal is exactly zero (d(x,x)=0 by definition).
    Off-diagonal: arccosh(-<x_i, x_j>_L) with ACOSH_EPS clamp for stability.

    Args:
        X: (N, n+1)
    Returns:
        (N, N)  -- symmetric, zero diagonal
    """
    inner = lorentz_inner_pairwise(X, X)
    D = torch.acosh(torch.clamp(-inner, min=1.0 + ACOSH_EPS))
    # Zero the diagonal: d(x,x)=0 by definition; clamp introduces ~1e-3 artefact
    D = D * (1.0 - torch.eye(X.shape[0], dtype=X.dtype, device=X.device))
    return D


# ── Exponential and logarithmic maps ─────────────────────────────────────────

def exp_map(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Exponential map: move from x along tangent vector v.

    v must lie in the tangent space T_x H^n: <x,v>_L = 0.

    Args:
        x: (..., n+1)  -- base point on H^n
        v: (..., n+1)  -- tangent vector at x
    Returns:
        (..., n+1)  -- point on H^n
    """
    v_norm = torch.sqrt(torch.clamp(lorentz_inner(v, v), min=1e-10))
    v_norm = v_norm.unsqueeze(-1)
    return torch.cosh(v_norm) * x + torch.sinh(v_norm) * (v / v_norm)


def log_map(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Logarithmic map: tangent vector at x pointing toward y.

    Returns zero vector when x == y (d < 1e-7).

    Args:
        x: (..., n+1)  -- base point on H^n
        y: (..., n+1)  -- target point on H^n
    Returns:
        (..., n+1)  -- tangent vector at x, satisfies <x, result>_L = 0
    """
    d = lorentz_dist(x, y)                      # (...,)
    inner = lorentz_inner(x, y)                 # (...,)
    # Direction in tangent space: u = y + <x,y>_L * x
    u = y + inner.unsqueeze(-1) * x
    u_norm = torch.sqrt(torch.clamp(lorentz_inner(u, u), min=1e-10))   # (...,)
    # When x==y, d~0 and u~0; return zero tangent vector to avoid 0/0
    safe_scale = torch.where(d < 1e-2, torch.zeros_like(d), d / u_norm)
    return safe_scale.unsqueeze(-1) * u


# ── Tangent space projection ──────────────────────────────────────────────────

def project_tangent(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Project v onto the tangent space T_x H^n.

    The tangent space at x is { v : <x,v>_L = 0 }.
    Projection: v_tan = v - <x,v>_L / <x,x>_L * x = v + <x,v>_L * x
    (since <x,x>_L = -1 on the manifold).

    Args:
        x: (..., n+1)  -- point on H^n
        v: (..., n+1)  -- arbitrary vector
    Returns:
        (..., n+1)  -- tangent vector at x
    """
    inner = lorentz_inner(x, v).unsqueeze(-1)
    return v + inner * x


# ── Manifold projection ───────────────────────────────────────────────────────

def project_to_manifold(x: torch.Tensor) -> torch.Tensor:
    """
    Project spatial coordinates onto H^n.

    Given the spatial part x[..., 1:], compute x[..., 0] = sqrt(1 + ||x[...,1:]||^2)
    so that <result, result>_L = -1.

    Args:
        x: (..., n+1)  -- any tensor (x[..., 0] is overwritten)
    Returns:
        (..., n+1)  -- point on H^n
    """
    spatial = x[..., 1:]
    x0 = torch.sqrt(1.0 + (spatial * spatial).sum(dim=-1, keepdim=True))
    return torch.cat([x0, spatial], dim=-1)


def spatial_to_lorentz(s: torch.Tensor) -> torch.Tensor:
    """
    Lift spatial coordinates s in R^n to the Lorentz manifold H^n.

    Args:
        s: (..., n)
    Returns:
        (..., n+1)  -- on H^n
    """
    x0 = torch.sqrt(1.0 + (s * s).sum(dim=-1, keepdim=True))
    return torch.cat([x0, s], dim=-1)


# ── Coordinate conversion ─────────────────────────────────────────────────────

def lorentz_to_poincare(X: torch.Tensor) -> torch.Tensor:
    """
    Convert Lorentz coordinates to Poincaré disk/ball coordinates.

    p_i = x_i / (1 + x_0)  for i = 1, ..., n.
    Output lies strictly inside the unit ball: ||p|| < 1.

    Args:
        X: (..., n+1)
    Returns:
        (..., n)
    """
    return X[..., 1:] / (1.0 + X[..., 0:1])


# ── Initialization ────────────────────────────────────────────────────────────

def pca_lorentz_init(Y: torch.Tensor, Q: int, scale: float = 0.1) -> torch.Tensor:
    """
    PCA-based initialization of latent variables on H^Q.

    Takes the top-Q principal components of Y, scales them to keep
    points near the north pole (where optimization is well-conditioned),
    then lifts to Lorentz coordinates.

    Args:
        Y: (N, D)  -- observed data
        Q: int     -- latent dimension
        scale: float -- scaling factor for spatial coords (smaller = nearer pole)
    Returns:
        (N, Q+1)  -- on H^Q
    """
    Y_centered = Y - Y.mean(dim=0, keepdim=True)
    U, S, Vh = torch.linalg.svd(Y_centered, full_matrices=False)
    # Top-Q scores
    spatial = U[:, :Q] * S[:Q].unsqueeze(0)
    # Normalize to [-1, 1] range, then apply scale
    max_val = spatial.abs().max().clamp(min=1e-8)
    spatial = spatial / max_val * scale
    return spatial_to_lorentz(spatial)


# ── Prior ─────────────────────────────────────────────────────────────────────

def wrapped_normal_log_prob(
    X: torch.Tensor,
    sigma2: float = 1.0,
    mu: torch.Tensor = None,
) -> torch.Tensor:
    """
    Log probability under the wrapped normal prior on H^n.

    log p(X) = -1/(2*sigma2) * sum_i d(mu, x_i)^2

    The normalizing constant is omitted (absorbed into sigma2 as a hyperparameter).

    Args:
        X: (N, n+1)  -- latent points on H^n
        sigma2: float -- prior variance
        mu: (n+1,) or None  -- prior mean; defaults to north pole [1,0,...,0]
    Returns:
        scalar
    """
    n_plus_1 = X.shape[-1]
    if mu is None:
        mu = torch.zeros(n_plus_1, dtype=X.dtype, device=X.device)
        mu[0] = 1.0
    d = lorentz_dist(mu.unsqueeze(0).expand_as(X), X)
    return -0.5 / sigma2 * (d ** 2).sum()
