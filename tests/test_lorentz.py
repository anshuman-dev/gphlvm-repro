"""
Unit tests for Lorentz manifold operations.
These must all pass before anything else is built.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from gphlvm.lorentz import (
    lorentz_inner, lorentz_inner_pairwise,
    lorentz_dist, lorentz_dist_matrix,
    exp_map, log_map,
    project_tangent, project_to_manifold, spatial_to_lorentz,
    lorentz_to_poincare, pca_lorentz_init, wrapped_normal_log_prob,
)

torch.manual_seed(42)


# ── Helpers ───────────────────────────────────────────────────────────────────

def random_lorentz(N: int, Q: int) -> torch.Tensor:
    """Generate N random points on H^Q."""
    s = torch.randn(N, Q) * 0.5
    return spatial_to_lorentz(s)


def is_on_manifold(X: torch.Tensor, tol: float = 1e-5) -> bool:
    inner = lorentz_inner(X, X)
    return torch.allclose(inner, torch.full_like(inner, -1.0), atol=tol)


def is_tangent(x: torch.Tensor, v: torch.Tensor, tol: float = 1e-5) -> bool:
    return torch.allclose(lorentz_inner(x, v), torch.zeros(x.shape[:-1]), atol=tol)


# ── Manifold constraint tests ─────────────────────────────────────────────────

class TestManifoldConstraint:

    def test_spatial_to_lorentz_on_manifold(self):
        s = torch.randn(20, 3)
        X = spatial_to_lorentz(s)
        assert is_on_manifold(X), "spatial_to_lorentz output not on manifold"

    def test_project_to_manifold_on_manifold(self):
        X_noisy = torch.randn(20, 4)
        X = project_to_manifold(X_noisy)
        assert is_on_manifold(X)

    def test_north_pole_on_manifold(self):
        pole = torch.tensor([1.0, 0.0, 0.0])
        inner = lorentz_inner(pole, pole)
        assert abs(inner.item() + 1.0) < 1e-6


# ── Inner product tests ───────────────────────────────────────────────────────

class TestInnerProduct:

    def test_inner_negative_on_manifold(self):
        X = random_lorentz(10, 2)
        inner = lorentz_inner(X, X)
        assert torch.all(inner < 0), "Lorentz inner product must be negative on manifold"

    def test_pairwise_inner_shape(self):
        X = random_lorentz(7, 3)
        Y = random_lorentz(5, 3)
        G = lorentz_inner_pairwise(X, Y)
        assert G.shape == (7, 5)

    def test_pairwise_inner_matches_elementwise(self):
        X = random_lorentz(4, 2)
        G = lorentz_inner_pairwise(X, X)
        for i in range(4):
            for j in range(4):
                expected = lorentz_inner(X[i], X[j])
                assert abs(G[i, j].item() - expected.item()) < 1e-6


# ── Distance tests ────────────────────────────────────────────────────────────

class TestDistance:

    def test_dist_zero_at_self(self):
        # lorentz_dist clamps to 1+ACOSH_EPS for numerical stability,
        # so d(x,x) = acosh(1+1e-6) ~ 1.4e-3, not exactly 0.
        # The dist_matrix handles this by zeroing the diagonal explicitly.
        X = random_lorentz(10, 2)
        for x in X:
            d = lorentz_dist(x, x)
            assert d.item() < 5e-2, f"d(x,x) = {d.item()}, expected near 0"

    def test_dist_symmetric(self):
        X = random_lorentz(10, 2)
        for i in range(5):
            d_xy = lorentz_dist(X[i], X[i + 5])
            d_yx = lorentz_dist(X[i + 5], X[i])
            assert abs(d_xy.item() - d_yx.item()) < 1e-5

    def test_dist_nonnegative(self):
        X = random_lorentz(15, 3)
        for i in range(len(X)):
            for j in range(len(X)):
                d = lorentz_dist(X[i], X[j])
                assert d.item() >= 0.0

    def test_dist_matrix_shape(self):
        X = random_lorentz(8, 2)
        D = lorentz_dist_matrix(X)
        assert D.shape == (8, 8)

    def test_dist_matrix_symmetric(self):
        X = random_lorentz(8, 2)
        D = lorentz_dist_matrix(X)
        assert torch.allclose(D, D.T, atol=1e-5)

    def test_dist_matrix_zero_diagonal(self):
        X = random_lorentz(8, 2)
        D = lorentz_dist_matrix(X)
        assert torch.allclose(D.diagonal(), torch.zeros(8), atol=1e-5)

    def test_dist_matrix_matches_scalar(self):
        # dist_matrix zeroes the diagonal explicitly; scalar lorentz_dist does not.
        # Compare only off-diagonal entries.
        X = random_lorentz(5, 2)
        D = lorentz_dist_matrix(X)
        for i in range(5):
            for j in range(5):
                if i == j:
                    continue
                d_scalar = lorentz_dist(X[i], X[j])
                assert abs(D[i, j].item() - d_scalar.item()) < 1e-5

    def test_dist_finite_for_nearby_points(self):
        """Near-equal points should not produce NaN."""
        x = random_lorentz(1, 2)[0]
        eps = torch.zeros_like(x)
        eps[1] = 1e-8
        y = project_to_manifold((x + eps).unsqueeze(0))[0]
        d = lorentz_dist(x, y)
        assert torch.isfinite(d), "Distance is NaN for nearly equal points"

    def test_dist_gradient_finite(self):
        """Gradient of distance must be finite (no NaN from acosh)."""
        s = torch.randn(2, 2, requires_grad=False)
        X = spatial_to_lorentz(s)
        X.requires_grad_(True)
        D = lorentz_dist_matrix(X)
        D.sum().backward()
        assert torch.all(torch.isfinite(X.grad)), "NaN gradient in distance"


# ── Exp / Log map tests ───────────────────────────────────────────────────────

class TestExpLogMap:

    def test_exp_map_stays_on_manifold(self):
        X = random_lorentz(10, 2)
        for x in X:
            v = torch.randn(3) * 0.3
            v = project_tangent(x, v)
            y = exp_map(x, v)
            assert is_on_manifold(y.unsqueeze(0)), "exp_map output not on manifold"

    def test_log_map_zero_at_self(self):
        X = random_lorentz(5, 2)
        for x in X:
            v = log_map(x, x)
            assert torch.allclose(v, torch.zeros_like(v), atol=1e-5), \
                f"log_map(x,x) != 0, got {v}"

    def test_exp_log_roundtrip(self):
        """exp_map(x, log_map(x, y)) == y for all x, y on manifold."""
        X = random_lorentz(8, 2)
        Y = random_lorentz(8, 2)
        for x, y in zip(X, Y):
            v = log_map(x, y)
            y_back = exp_map(x, v)
            assert torch.allclose(y_back, y, atol=1e-4), \
                f"Roundtrip failed: max error {(y_back - y).abs().max():.2e}"

    def test_log_map_is_tangent(self):
        """log_map(x, y) must lie in T_x H^n: <x, log_map(x,y)>_L = 0."""
        X = random_lorentz(8, 2)
        Y = random_lorentz(8, 2)
        for x, y in zip(X, Y):
            v = log_map(x, y)
            assert is_tangent(x.unsqueeze(0), v.unsqueeze(0)), \
                f"log_map result not tangent: <x,v>_L = {lorentz_inner(x, v).item():.2e}"

    def test_exp_map_distance_matches(self):
        """d(x, exp_map(x, v)) == ||v||_L."""
        X = random_lorentz(5, 2)
        for x in X:
            v = torch.randn(3) * 0.5
            v = project_tangent(x, v)
            v_norm = torch.sqrt(lorentz_inner(v, v).clamp(min=0))
            y = exp_map(x, v)
            d = lorentz_dist(x, y)
            assert abs(d.item() - v_norm.item()) < 1e-4, \
                f"d(x, exp(x,v)) = {d.item():.4f}, ||v||_L = {v_norm.item():.4f}"


# ── Tangent projection tests ──────────────────────────────────────────────────

class TestTangentProjection:

    def test_project_tangent_is_tangent(self):
        X = random_lorentz(10, 2)
        for x in X:
            v_arbitrary = torch.randn(3)
            v_tan = project_tangent(x, v_arbitrary)
            assert is_tangent(x.unsqueeze(0), v_tan.unsqueeze(0))

    def test_tangent_vector_stays_tangent(self):
        """If v is already tangent, projection should not change it."""
        X = random_lorentz(5, 2)
        Y = random_lorentz(5, 2)
        for x, y in zip(X, Y):
            v = log_map(x, y)
            v2 = project_tangent(x, v)
            assert torch.allclose(v, v2, atol=1e-5)


# ── Poincaré conversion tests ─────────────────────────────────────────────────

class TestPoincare:

    def test_poincare_inside_unit_ball(self):
        X = random_lorentz(50, 2)
        P = lorentz_to_poincare(X)
        norms = torch.norm(P, dim=-1)
        assert torch.all(norms < 1.0), \
            f"Points outside unit disk: max norm = {norms.max().item():.4f}"

    def test_poincare_shape(self):
        X = random_lorentz(10, 3)
        P = lorentz_to_poincare(X)
        assert P.shape == (10, 3)


# ── Initialization tests ──────────────────────────────────────────────────────

class TestInitialization:

    def test_pca_init_on_manifold(self):
        Y = torch.randn(94, 24)
        X = pca_lorentz_init(Y, Q=2)
        assert X.shape == (94, 3)
        assert is_on_manifold(X)

    def test_pca_init_near_north_pole(self):
        """Initial points should be close to north pole for numerical stability."""
        Y = torch.randn(94, 24)
        X = pca_lorentz_init(Y, Q=2, scale=0.1)
        P = lorentz_to_poincare(X)
        norms = torch.norm(P, dim=-1)
        assert norms.max().item() < 0.5, \
            f"Initialization too far from north pole: max ||p||={norms.max().item():.3f}"


# ── Prior tests ───────────────────────────────────────────────────────────────

class TestPrior:

    def test_wrapped_normal_is_scalar(self):
        X = random_lorentz(10, 2)
        lp = wrapped_normal_log_prob(X)
        assert lp.shape == torch.Size([])

    def test_wrapped_normal_decreases_with_distance(self):
        """Points closer to north pole should have higher log prob."""
        X_close = pca_lorentz_init(torch.randn(10, 5), Q=2, scale=0.05)
        X_far = pca_lorentz_init(torch.randn(10, 5), Q=2, scale=1.0)
        lp_close = wrapped_normal_log_prob(X_close)
        lp_far = wrapped_normal_log_prob(X_far)
        assert lp_close.item() > lp_far.item()

    def test_wrapped_normal_gradient_flows(self):
        s = torch.randn(10, 2, requires_grad=True)
        X = spatial_to_lorentz(s)
        lp = wrapped_normal_log_prob(X)
        lp.backward()
        assert torch.all(torch.isfinite(s.grad))
