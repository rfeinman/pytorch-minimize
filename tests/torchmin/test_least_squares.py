"""Tests for least_squares and lstsq linear operators."""
import pytest
import torch

from torchmin import least_squares
from torchmin.lstsq.linear_operator import (
    aslinearoperator,
    jacobian_dense,
    jacobian_linop,
)


class TestLinearOperator:
    def test_aslinearoperator_matvec_and_matmat(self):
        torch.manual_seed(0)
        A = torch.randn(6, 4, dtype=torch.float64)
        v = torch.randn(4, dtype=torch.float64)
        u = torch.randn(6, dtype=torch.float64)
        X = torch.randn(4, 3, dtype=torch.float64)
        Y = torch.randn(6, 2, dtype=torch.float64)

        op = aslinearoperator(A)
        assert op.shape == (6, 4)
        torch.testing.assert_close(op.mv(v), A @ v)
        torch.testing.assert_close(op.rmv(u), A.T @ u)
        torch.testing.assert_close(op.matmat(X), A @ X)
        torch.testing.assert_close(op.T.matmat(Y), A.T @ Y)

    @pytest.mark.parametrize('m,n', [(6, 3), (3, 5)])
    def test_jacobian_dense_and_linop(self, m, n):
        torch.manual_seed(1)
        A = torch.randn(m, n, dtype=torch.float64)
        x = torch.randn(n, dtype=torch.float64)
        v = torch.randn(n, dtype=torch.float64)
        u = torch.randn(m, dtype=torch.float64)
        V = torch.randn(n, 2, dtype=torch.float64)

        def fun(z):
            return torch.sin(A @ z) + 0.5 * (A @ z) ** 2

        expected_f = fun(x)
        expected_J = torch.diag(torch.cos(A @ x) + (A @ x)) @ A

        J_dense = jacobian_dense(fun, x)
        torch.testing.assert_close(J_dense, expected_J)

        J_op, f_out = jacobian_linop(fun, x, return_f=True)
        assert J_op.shape == (m, n)
        torch.testing.assert_close(f_out, expected_f)
        torch.testing.assert_close(J_op.mv(v), expected_J @ v)
        torch.testing.assert_close(J_op.rmv(u), expected_J.T @ u)
        torch.testing.assert_close(J_op.matmat(V), expected_J @ V)
        torch.testing.assert_close(J_op.T.mv(u), expected_J.T @ u)


class TestLeastSquares:
    @pytest.mark.parametrize('tr_solver', ['exact', 'lsmr', 'cgls'])
    def test_rosenbrock_residuals(self, tr_solver):
        def fun(x):
            return torch.stack([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])

        x0 = torch.tensor([-1.2, 1.0], dtype=torch.float64)
        res = least_squares(fun, x0, tr_solver=tr_solver)
        torch.testing.assert_close(
            res.x, torch.ones(2, dtype=torch.float64), atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize('tr_solver', ['exact', 'lsmr', 'cgls'])
    def test_overdetermined_nonlinear_fit(self, tr_solver):
        t = torch.linspace(0.0, 2.0, 20, dtype=torch.float64)
        true_params = torch.tensor([2.5, 1.3, 0.5], dtype=torch.float64)
        y = true_params[0] * torch.exp(-true_params[1] * t) + true_params[2]

        def residuals(p):
            return p[0] * torch.exp(-p[1] * t) + p[2] - y

        x0 = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float64)
        res = least_squares(residuals, x0, tr_solver=tr_solver)
        torch.testing.assert_close(res.x, true_params, atol=1e-4, rtol=1e-4)
