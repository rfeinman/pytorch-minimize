"""Tests for ScipyMinimizer optimizer wrapper."""
import torch

from torchmin import ScipyMinimizer


def test_scipy_minimizer_unconstrained_multi_param():
    p1 = torch.nn.Parameter(torch.tensor([-1.2], dtype=torch.float64))
    p2 = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    opt = ScipyMinimizer([p1, p2], method='bfgs')

    def closure():
        opt.zero_grad()
        loss = 100.0 * (p2[0] - p1[0] ** 2) ** 2 + (1.0 - p1[0]) ** 2
        loss.backward()
        return loss

    opt.step(closure)
    torch.testing.assert_close(
        p1.detach(), torch.tensor([1.0], dtype=torch.float64), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        p2.detach(), torch.tensor([1.0], dtype=torch.float64), atol=1e-4, rtol=1e-4
    )


def test_scipy_minimizer_bounded():
    p = torch.nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float64))
    opt = ScipyMinimizer([p], method='l-bfgs-b', bounds=[(0.0, 1.5)])

    def closure():
        opt.zero_grad()
        loss = (p[0] - 2.0) ** 2 + (p[1] - 1.0) ** 2
        loss.backward()
        return loss

    opt.step(closure)
    torch.testing.assert_close(
        p.detach(), torch.tensor([1.5, 1.0], dtype=torch.float64), atol=1e-4, rtol=1e-4
    )


def test_scipy_minimizer_nonlinear_constraints():
    # Minimize ||p - [2, 0]||^2 subject to ||p||^2 <= 1; optimum at [1, 0].
    # Exercises _jacobian and torch.func.vmap across multiple parameters.
    p1 = torch.nn.Parameter(torch.tensor([0.5], dtype=torch.float64))
    p2 = torch.nn.Parameter(torch.tensor([0.5], dtype=torch.float64))
    opt = ScipyMinimizer(
        [p1, p2],
        method='trust-constr',
        constraints={
            'fun': lambda: (p1 ** 2 + p2 ** 2).reshape(1),
            'lb': 0.0,
            'ub': 1.0,
        },
    )

    def closure():
        opt.zero_grad()
        loss = (p1[0] - 2.0) ** 2 + p2[0] ** 2
        loss.backward()
        return loss

    opt.step(closure)
    torch.testing.assert_close(
        p1.detach(), torch.tensor([1.0], dtype=torch.float64), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        p2.detach(), torch.tensor([0.0], dtype=torch.float64), atol=1e-3, rtol=1e-3
    )
