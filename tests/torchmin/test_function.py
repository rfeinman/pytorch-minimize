"""Tests for ScalarFunction and VectorFunction autograd wrappers."""
import pytest
import torch

from torchmin.benchmarks import rosen
from torchmin.function import ScalarFunction, VectorFunction


def _quadratic_scalar(x):
    """f(x) = 0.5 * x^T A x + b^T x with known analytical grad and hess."""
    flat = x.reshape(-1)
    n = flat.numel()
    idx = torch.arange(1, n + 1, dtype=flat.dtype, device=flat.device)
    # SPD matrix A = diag(idx) + 0.1 * ones
    A = torch.diag(idx) + 0.1 * torch.ones(n, n, dtype=flat.dtype, device=flat.device)
    b = idx * 0.5
    return 0.5 * flat @ (A @ flat) + b @ flat


class TestScalarFunction:
    def test_first_order_only(self):
        x = torch.tensor([1.2, -0.5, 0.8], dtype=torch.float64)
        sf = ScalarFunction(rosen, x.shape, hessp=False, hess=False)
        res = sf.closure(x)
        assert sf.nfev == 1
        assert res.hessp is None and res.hess is None
        torch.testing.assert_close(res.f, rosen(x))
        assert res.grad.shape == x.shape

    @pytest.mark.parametrize('hess_mode', ['jacrev', 'jacfwd'])
    def test_hess_modes_match_analytical(self, hess_mode):
        x = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
        n = x.numel()
        idx = torch.arange(1, n + 1, dtype=x.dtype)
        A = torch.diag(idx) + 0.1 * torch.ones(n, n, dtype=x.dtype)
        b = idx * 0.5

        sf = ScalarFunction(_quadratic_scalar, x.shape, hess=True, hess_mode=hess_mode)
        res = sf.closure(x)

        assert sf.nfev == 1
        assert res.hessp is None
        torch.testing.assert_close(res.f, 0.5 * x @ (A @ x) + b @ x)
        torch.testing.assert_close(res.grad, A @ x + b)
        torch.testing.assert_close(res.hess, A)

    def test_jacrev_matches_jacfwd_on_rosen(self):
        x = torch.tensor([1.2, -0.5, 0.8, 0.3], dtype=torch.float64)
        sf_rev = ScalarFunction(rosen, x.shape, hess=True, hess_mode='jacrev')
        sf_fwd = ScalarFunction(rosen, x.shape, hess=True, hess_mode='jacfwd')
        r_rev = sf_rev.closure(x)
        r_fwd = sf_fwd.closure(x)
        torch.testing.assert_close(r_rev.f, r_fwd.f)
        torch.testing.assert_close(r_rev.grad, r_fwd.grad)
        torch.testing.assert_close(r_rev.hess, r_fwd.hess)

    def test_invalid_hess_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid hess_mode"):
            ScalarFunction(rosen, (3,), hess=True, hess_mode='invalid')

    @pytest.mark.parametrize('chunk_size', [1, 2, 4])
    def test_hess_chunk_size(self, chunk_size):
        x = torch.tensor([1.2, -0.5, 0.8, 0.3], dtype=torch.float64)
        sf_ref = ScalarFunction(rosen, x.shape, hess=True)
        sf_chunked = ScalarFunction(
            rosen, x.shape, hess=True, hess_chunk_size=chunk_size
        )
        r_ref = sf_ref.closure(x)
        r_chunked = sf_chunked.closure(x)
        torch.testing.assert_close(r_chunked.f, r_ref.f)
        torch.testing.assert_close(r_chunked.grad, r_ref.grad)
        torch.testing.assert_close(r_chunked.hess, r_ref.hess)

    def test_hess_chunk_size_validation(self):
        with pytest.raises(ValueError, match="only supported when hess_mode='jacrev'"):
            ScalarFunction(rosen, (3,), hess=True, hess_mode='jacfwd', hess_chunk_size=2)
        for bad in (0, -1, 1.5):
            with pytest.raises(ValueError, match="positive integer"):
                ScalarFunction(rosen, (3,), hess=True, hess_chunk_size=bad)

    @pytest.mark.parametrize('twice_diffable', [True, False])
    def test_hessp(self, twice_diffable):
        x = torch.tensor([1.2, -0.5, 0.8], dtype=torch.float64)
        v = torch.tensor([0.3, -0.7, 0.4], dtype=torch.float64)

        sf_hess = ScalarFunction(rosen, x.shape, hess=True)
        r_hess = sf_hess.closure(x)

        sf_hessp = ScalarFunction(
            rosen, x.shape, hessp=True, twice_diffable=twice_diffable
        )
        r_hessp = sf_hessp.closure(x)

        assert sf_hessp.nfev == 1
        assert r_hessp.hess is None
        torch.testing.assert_close(r_hessp.f, r_hess.f)
        torch.testing.assert_close(r_hessp.grad, r_hess.grad)
        torch.testing.assert_close(r_hessp.hessp.mv(v), r_hess.hess @ v)
        torch.testing.assert_close(r_hessp.hessp.rmv(v), r_hess.hess.T @ v)

    def test_hessp_and_hess_together(self):
        x = torch.tensor([1.2, -0.5, 0.8], dtype=torch.float64)
        v = torch.tensor([0.3, -0.7, 0.4], dtype=torch.float64)
        sf = ScalarFunction(rosen, x.shape, hessp=True, hess=True)
        res = sf.closure(x)
        assert res.hessp is not None and res.hess is not None
        torch.testing.assert_close(res.hessp.mv(v), res.hess @ v)

    def test_multidim_x_shape(self):
        x = torch.randn(2, 3, dtype=torch.float64)
        x_flat = x.view(-1)
        sf = ScalarFunction(_quadratic_scalar, x.shape, hess=True)
        res = sf.closure(x_flat)
        assert res.grad.shape == x_flat.shape
        assert res.hess.shape == (6, 6)


class TestVectorFunction:
    @pytest.mark.parametrize('m,n', [(5, 3), (3, 3), (2, 4)])
    def test_jac_and_jacp(self, m, n):
        torch.manual_seed(0)
        A = torch.randn(m, n, dtype=torch.float64)
        x = torch.randn(n, dtype=torch.float64)
        v = torch.randn(n, dtype=torch.float64)
        u = torch.randn(m, dtype=torch.float64)

        def fun(z):
            return torch.sin(A @ z)

        expected_f = torch.sin(A @ x)
        expected_jac = torch.diag(torch.cos(A @ x)) @ A

        vf_jac = VectorFunction(fun, x.shape, jac=True)
        r1 = vf_jac.closure(x)
        r2 = vf_jac.closure(x)  # second call exercises cached _jac_fn
        assert vf_jac.nfev == 2
        torch.testing.assert_close(r1.f, expected_f)
        torch.testing.assert_close(r1.jac, expected_jac)
        torch.testing.assert_close(r2.jac, expected_jac)

        vf_jacp = VectorFunction(fun, x.shape, jacp=True)
        rp = vf_jacp.closure(x)
        assert vf_jacp.nfev == 1
        torch.testing.assert_close(rp.f, expected_f)
        torch.testing.assert_close(rp.jacp.mv(v), expected_jac @ v)
        torch.testing.assert_close(rp.jacp.rmv(u), expected_jac.T @ u)

    def test_jac_and_jacp_together(self):
        torch.manual_seed(1)
        A = torch.randn(4, 3, dtype=torch.float64)
        x = torch.randn(3, dtype=torch.float64)
        v = torch.randn(3, dtype=torch.float64)
        vf = VectorFunction(lambda z: torch.sin(A @ z), x.shape, jacp=True, jac=True)
        res = vf.closure(x)
        assert res.jac is not None and res.jacp is not None
        torch.testing.assert_close(res.jacp.mv(v), res.jac @ v)
