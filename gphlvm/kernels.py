"""
Kernels for GPLVM.

HyperbolicRBFKernel : k(x,y) = sigma2 * exp(-d_H(x,y)^2 / (2*beta2))
                      where d_H is the Lorentz geodesic distance.

EuclideanRBFKernel  : k(x,y) = sigma2 * exp(-||x-y||^2 / (2*beta2))

Both use log-space parameters for unconstrained optimization.
"""

import torch
import torch.nn as nn
from .lorentz import lorentz_dist_matrix


def stable_cholesky(K: torch.Tensor, jitter_start: float = 1e-6):
    """
    Cholesky decomposition with adaptive jitter for numerical stability.

    Tries increasing jitter values until Cholesky succeeds.

    Args:
        K: (N, N) positive semi-definite matrix
        jitter_start: initial jitter added to diagonal

    Returns:
        L: (N, N) lower triangular Cholesky factor
        jitter: final jitter used
    """
    N = K.shape[0]
    jitter = jitter_start
    for _ in range(6):
        try:
            L = torch.linalg.cholesky(K + jitter * torch.eye(N, dtype=K.dtype, device=K.device))
            return L, jitter
        except RuntimeError:
            jitter *= 10.0
    raise RuntimeError(
        f"Cholesky failed even with jitter={jitter:.1e}. "
        "Check that kernel parameters are reasonable."
    )


class HyperbolicRBFKernel(nn.Module):
    """
    RBF kernel using hyperbolic geodesic distance.

    k(x,y) = sigma2 * exp(-d_H(x,y)^2 / (2*beta2))

    Parameters stored in log-space for unconstrained optimization:
        log_sigma2  : log output scale
        log_beta2   : log squared lengthscale
        log_noise   : log noise variance (added to diagonal)
    """

    def __init__(
        self,
        log_sigma2: float = 0.0,
        log_beta2: float = 0.0,
        log_noise: float = -3.0,
    ):
        super().__init__()
        self.log_sigma2 = nn.Parameter(torch.tensor(log_sigma2))
        self.log_beta2  = nn.Parameter(torch.tensor(log_beta2))
        self.log_noise  = nn.Parameter(torch.tensor(log_noise))

    def K_matrix(self, X: torch.Tensor) -> torch.Tensor:
        """
        Compute full (N, N) kernel matrix including noise on diagonal.

        Args:
            X: (N, Q+1)  Lorentz coordinates
        Returns:
            (N, N) kernel matrix
        """
        D = lorentz_dist_matrix(X)                         # (N, N), zero diagonal
        sigma2 = torch.exp(self.log_sigma2)
        beta2  = torch.exp(self.log_beta2)
        noise  = torch.exp(self.log_noise)
        K = sigma2 * torch.exp(-D ** 2 / (2.0 * beta2))
        K = K + (noise + 1e-6) * torch.eye(X.shape[0], dtype=X.dtype, device=X.device)
        return K

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.K_matrix(X)


class EuclideanRBFKernel(nn.Module):
    """
    Standard RBF kernel using Euclidean distance.

    k(x,y) = sigma2 * exp(-||x-y||^2 / (2*beta2))

    Used as the Euclidean GPLVM baseline. Inputs are flat (N, Q) tensors.
    """

    def __init__(
        self,
        log_sigma2: float = 0.0,
        log_beta2: float = 0.0,
        log_noise: float = -3.0,
    ):
        super().__init__()
        self.log_sigma2 = nn.Parameter(torch.tensor(log_sigma2))
        self.log_beta2  = nn.Parameter(torch.tensor(log_beta2))
        self.log_noise  = nn.Parameter(torch.tensor(log_noise))

    def K_matrix(self, X: torch.Tensor) -> torch.Tensor:
        """
        Compute full (N, N) kernel matrix including noise on diagonal.

        Args:
            X: (N, Q)  Euclidean latent coordinates
        Returns:
            (N, N) kernel matrix
        """
        # Squared Euclidean distances via ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x.y
        sq_norms = (X * X).sum(dim=-1, keepdim=True)      # (N, 1)
        sq_dist = sq_norms + sq_norms.T - 2.0 * X @ X.T   # (N, N)
        sq_dist = torch.clamp(sq_dist, min=0.0)            # numerical safety

        sigma2 = torch.exp(self.log_sigma2)
        beta2  = torch.exp(self.log_beta2)
        noise  = torch.exp(self.log_noise)
        K = sigma2 * torch.exp(-sq_dist / (2.0 * beta2))
        K = (K + K.T) / 2.0   # enforce symmetry numerically
        K = K + (noise + 1e-6) * torch.eye(X.shape[0], dtype=X.dtype, device=X.device)
        return K

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.K_matrix(X)
