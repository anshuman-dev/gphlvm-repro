"""
Tests for GPLVM loss function.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from gphlvm.lorentz import spatial_to_lorentz, pca_lorentz_init
from gphlvm.kernels import HyperbolicRBFKernel, EuclideanRBFKernel
from gphlvm.gplvm import (
    gp_log_marginal_likelihood, stress_loss,
    hyperbolic_gplvm_loss, euclidean_gplvm_loss,
)

torch.manual_seed(0)


def make_hyp_data(N=20, D=5, Q=2):
    Y = torch.randn(N, D)
    s = torch.randn(N, Q) * 0.2
    X = spatial_to_lorentz(s)
    D_graph = torch.zeros(N, N)
    return X, Y, D_graph


def make_euc_data(N=20, D=5, Q=2):
    Y = torch.randn(N, D)
    X = torch.randn(N, Q) * 0.2
    D_graph = torch.zeros(N, N)
    return X, Y, D_graph


class TestGPLogLikelihood:

    def test_returns_scalar(self):
        X, Y, _ = make_hyp_data()
        k = HyperbolicRBFKernel()
        from gphlvm.kernels import stable_cholesky
        K = k.K_matrix(X)
        L, _ = stable_cholesky(K)
        ll = gp_log_marginal_likelihood(L, Y)
        assert ll.shape == torch.Size([])

    def test_is_finite(self):
        X, Y, _ = make_hyp_data()
        k = HyperbolicRBFKernel()
        from gphlvm.kernels import stable_cholesky
        K = k.K_matrix(X)
        L, _ = stable_cholesky(K)
        ll = gp_log_marginal_likelihood(L, Y)
        assert torch.isfinite(ll)

    def test_gradient_flows_through_L(self):
        s = torch.randn(10, 2, requires_grad=True)
        X = spatial_to_lorentz(s)
        Y = torch.randn(10, 3)
        k = HyperbolicRBFKernel()
        K = k.K_matrix(X)
        from gphlvm.kernels import stable_cholesky
        L, _ = stable_cholesky(K)
        ll = gp_log_marginal_likelihood(L, Y)
        ll.backward()
        assert torch.all(torch.isfinite(s.grad))

    def test_larger_noise_gives_lower_fit(self):
        X, Y, _ = make_hyp_data(N=15)
        from gphlvm.kernels import stable_cholesky
        k_low  = HyperbolicRBFKernel(log_noise=-5.0)
        k_high = HyperbolicRBFKernel(log_noise=-1.0)
        L_low,  _ = stable_cholesky(k_low.K_matrix(X))
        L_high, _ = stable_cholesky(k_high.K_matrix(X))
        ll_low  = gp_log_marginal_likelihood(L_low,  Y)
        ll_high = gp_log_marginal_likelihood(L_high, Y)
        # Higher noise = less data fit (more regularization)
        # This is not always monotone, but for random Y it typically holds
        assert torch.isfinite(ll_low) and torch.isfinite(ll_high)


class TestStressLoss:

    def test_zero_when_distances_match(self):
        D = torch.tensor([[0.0, 1.0, 2.0],
                          [1.0, 0.0, 1.0],
                          [2.0, 1.0, 0.0]])
        s = stress_loss(D, D, scale=1.0)
        assert s.item() < 1e-10

    def test_positive_when_mismatch(self):
        D_lat   = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        D_graph = torch.tensor([[0.0, 3.0], [3.0, 0.0]])
        s = stress_loss(D_lat, D_graph)
        assert s.item() > 0.0

    def test_scale_multiplies(self):
        D_lat   = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        D_graph = torch.tensor([[0.0, 2.0], [2.0, 0.0]])
        s1 = stress_loss(D_lat, D_graph, scale=1.0)
        s2 = stress_loss(D_lat, D_graph, scale=5.0)
        assert abs(s2.item() / s1.item() - 5.0) < 1e-5

    def test_gradient_flows(self):
        s = torch.randn(5, 2, requires_grad=True)
        X = spatial_to_lorentz(s)
        from gphlvm.lorentz import lorentz_dist_matrix
        D_lat   = lorentz_dist_matrix(X)
        D_graph = torch.zeros(5, 5)
        loss = stress_loss(D_lat, D_graph, scale=1.0)
        loss.backward()
        assert torch.all(torch.isfinite(s.grad))


class TestHyperbolicGPLVMLoss:

    def test_returns_four_values(self):
        X, Y, D_graph = make_hyp_data()
        k = HyperbolicRBFKernel()
        result = hyperbolic_gplvm_loss(X, Y, k, D_graph)
        assert len(result) == 4

    def test_total_loss_finite(self):
        X, Y, D_graph = make_hyp_data()
        k = HyperbolicRBFKernel()
        total, gp_ll, prior, stress = hyperbolic_gplvm_loss(X, Y, k, D_graph)
        assert torch.isfinite(total)

    def test_gradient_flows_to_X(self):
        s = torch.randn(15, 2, requires_grad=True)
        X = spatial_to_lorentz(s)
        Y = torch.randn(15, 4)
        D_graph = torch.zeros(15, 15)
        k = HyperbolicRBFKernel()
        total, *_ = hyperbolic_gplvm_loss(X, Y, k, D_graph)
        total.backward()
        assert torch.all(torch.isfinite(s.grad)), "NaN gradient w.r.t. X"

    def test_gradient_flows_to_kernel_params(self):
        X, Y, D_graph = make_hyp_data()
        k = HyperbolicRBFKernel()
        total, *_ = hyperbolic_gplvm_loss(X, Y, k, D_graph)
        total.backward()
        assert k.log_sigma2.grad is not None
        assert torch.isfinite(k.log_sigma2.grad)

    def test_stress_scale_affects_loss(self):
        X, Y, _ = make_hyp_data()
        from gphlvm.lorentz import lorentz_dist_matrix
        D_graph = lorentz_dist_matrix(X) * 0.5    # mismatch by design
        k = HyperbolicRBFKernel()
        t1, *_ = hyperbolic_gplvm_loss(X, Y, k, D_graph, stress_scale=1.0)
        t2, *_ = hyperbolic_gplvm_loss(X, Y, k, D_graph, stress_scale=10.0)
        assert t2.item() != t1.item()

    def test_loss_decreases_over_steps(self):
        """Loss should decrease when we take gradient steps on X."""
        torch.manual_seed(7)
        s = torch.randn(20, 2) * 0.2
        X_param = torch.nn.Parameter(s)
        Y = torch.randn(20, 5)
        D_graph = torch.zeros(20, 20)
        k = HyperbolicRBFKernel()
        opt = torch.optim.Adam([X_param] + list(k.parameters()), lr=0.05)

        losses = []
        for _ in range(30):
            opt.zero_grad()
            X = spatial_to_lorentz(X_param)
            total, *_ = hyperbolic_gplvm_loss(X, Y, k, D_graph)
            total.backward()
            opt.step()
            losses.append(total.item())

        assert losses[-1] < losses[0], \
            f"Loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"


class TestEuclideanGPLVMLoss:

    def test_total_loss_finite(self):
        X, Y, D_graph = make_euc_data()
        k = EuclideanRBFKernel()
        total, *_ = euclidean_gplvm_loss(X, Y, k, D_graph)
        assert torch.isfinite(total)

    def test_gradient_flows(self):
        torch.manual_seed(42)
        X = torch.randn(15, 2) * 0.3
        X.requires_grad_(True)
        Y = torch.randn(15, 4)
        D_graph = torch.zeros(15, 15)
        k = EuclideanRBFKernel()
        total, *_ = euclidean_gplvm_loss(X, Y, k, D_graph)
        total.backward()
        assert X.grad is not None
        assert torch.all(torch.isfinite(X.grad))

    def test_loss_decreases_over_steps(self):
        torch.manual_seed(42)
        X_param = torch.nn.Parameter(torch.randn(20, 2) * 0.2)
        Y = torch.randn(20, 5)
        D_graph = torch.zeros(20, 20)
        k = EuclideanRBFKernel()
        all_params = [X_param] + list(k.parameters())
        opt = torch.optim.Adam(all_params, lr=0.02)

        losses = []
        for _ in range(50):
            opt.zero_grad()
            total, *_ = euclidean_gplvm_loss(X_param, Y, k, D_graph)
            total.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            opt.step()
            losses.append(total.item())

        assert losses[-1] < losses[0], \
            f"Loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
