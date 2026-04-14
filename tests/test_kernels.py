"""
Unit tests for kernel implementations.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from gphlvm.lorentz import spatial_to_lorentz
from gphlvm.kernels import HyperbolicRBFKernel, EuclideanRBFKernel, stable_cholesky

torch.manual_seed(42)


def random_lorentz(N, Q):
    s = torch.randn(N, Q) * 0.5
    return spatial_to_lorentz(s)


class TestHyperbolicKernel:

    def test_shape(self):
        X = random_lorentz(10, 2)
        k = HyperbolicRBFKernel()
        K = k.K_matrix(X)
        assert K.shape == (10, 10)

    def test_symmetric(self):
        X = random_lorentz(8, 2)
        k = HyperbolicRBFKernel()
        K = k.K_matrix(X)
        assert torch.allclose(K, K.T, atol=1e-6)

    def test_positive_definite(self):
        X = random_lorentz(10, 2)
        k = HyperbolicRBFKernel()
        K = k.K_matrix(X)
        eigvals = torch.linalg.eigvalsh(K)
        assert torch.all(eigvals > 0), f"Not PD: min eigval = {eigvals.min().item():.2e}"

    def test_diagonal_equals_sigma2_plus_noise(self):
        X = random_lorentz(5, 2)
        k = HyperbolicRBFKernel(log_sigma2=0.0, log_noise=-3.0)
        K = k.K_matrix(X)
        sigma2 = torch.exp(k.log_sigma2).item()
        noise  = torch.exp(k.log_noise).item()
        expected_diag = sigma2 + noise + 1e-6
        for i in range(5):
            assert abs(K[i, i].item() - expected_diag) < 1e-4

    def test_gradient_flows(self):
        X = random_lorentz(6, 2)
        X.requires_grad_(True)
        k = HyperbolicRBFKernel()
        K = k.K_matrix(X)
        K.sum().backward()
        assert torch.all(torch.isfinite(X.grad)), "NaN gradient in hyperbolic kernel"

    def test_kernel_params_gradient(self):
        X = random_lorentz(6, 2)
        k = HyperbolicRBFKernel()
        K = k.K_matrix(X)
        K.sum().backward()
        assert k.log_sigma2.grad is not None
        assert k.log_beta2.grad is not None


class TestEuclideanKernel:

    def test_shape(self):
        X = torch.randn(10, 2)
        k = EuclideanRBFKernel()
        K = k.K_matrix(X)
        assert K.shape == (10, 10)

    def test_symmetric(self):
        X = torch.randn(8, 2)
        k = EuclideanRBFKernel()
        K = k.K_matrix(X)
        assert torch.allclose(K, K.T, atol=1e-6)

    def test_positive_definite(self):
        X = torch.randn(10, 2)
        k = EuclideanRBFKernel()
        K = k.K_matrix(X)
        eigvals = torch.linalg.eigvalsh(K)
        assert torch.all(eigvals > 0)

    def test_gradient_flows(self):
        X = torch.randn(6, 2, requires_grad=True)
        k = EuclideanRBFKernel()
        K = k.K_matrix(X)
        K.sum().backward()
        assert torch.all(torch.isfinite(X.grad))


class TestStableCholesky:

    def test_well_conditioned(self):
        X = torch.randn(10, 2)
        k = EuclideanRBFKernel()
        K = k.K_matrix(X)
        L, jitter = stable_cholesky(K)
        assert L.shape == (10, 10)
        assert jitter <= 1e-4

    def test_cholesky_reconstructs_K(self):
        X = torch.randn(8, 2)
        k = EuclideanRBFKernel()
        K = k.K_matrix(X)
        L, jitter = stable_cholesky(K)
        K_reconstructed = L @ L.T
        assert torch.allclose(K_reconstructed, K + jitter * torch.eye(8), atol=1e-5)

    def test_near_singular_succeeds(self):
        # Near-rank-deficient matrix
        v = torch.randn(10, 1)
        K = v @ v.T + 1e-10 * torch.eye(10)
        L, jitter = stable_cholesky(K)
        assert jitter > 1e-10
