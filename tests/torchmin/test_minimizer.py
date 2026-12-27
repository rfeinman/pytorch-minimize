"""Tests for the Minimizer optimizer class."""
import warnings

import pytest
import torch

from torchmin import Minimizer


@pytest.mark.parametrize('method', [
    'bfgs',
    'l-bfgs',
    'newton-cg',
    'trust-ncg',
    'newton-exact',
    'trust-exact',
])
def test_minimizer_rosenbrock_multi_param(method):
    p1 = torch.nn.Parameter(torch.tensor([-1.2], dtype=torch.float64))
    p2 = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    opt = Minimizer([p1, p2], method=method)

    def closure():
        opt.zero_grad()
        return 100.0 * (p2[0] - p1[0] ** 2) ** 2 + (1.0 - p1[0]) ** 2

    opt.step(closure)
    torch.testing.assert_close(
        p1.detach(), torch.tensor([1.0], dtype=torch.float64), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        p2.detach(), torch.tensor([1.0], dtype=torch.float64), atol=1e-3, rtol=1e-3
    )


@pytest.mark.parametrize('method', ['newton-cg', 'newton-exact'])
def test_minimizer_no_backward_create_graph_warning_or_grad_cycle(method):
    """Regression test for #29: no UserWarning or .grad reference cycle."""
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 6),
        torch.nn.Tanh(),
        torch.nn.Linear(6, 1),
    )
    torch.manual_seed(0)
    x = torch.randn(16, 4)
    y = torch.randn(16, 1)

    opt = Minimizer(model.parameters(), method=method, max_iter=3)

    def closure():
        opt.zero_grad()
        return ((model(x) - y) ** 2).mean()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.step(closure)

    backward_leak_warnings = [
        w for w in caught
        if "create_graph=True" in str(w.message) or "reference cycle" in str(w.message)
    ]
    assert backward_leak_warnings == []
    # Parameters should not hold graph-retaining .grad tensors after step()
    for p in model.parameters():
        assert p.grad is None or p.grad.grad_fn is None


def test_minimizer_unused_parameter():
    """Minimizer handles unused parameters gracefully (allow_unused=True)."""
    p_used = torch.nn.Parameter(torch.tensor([3.0], dtype=torch.float64))
    p_unused = torch.nn.Parameter(torch.tensor([5.0], dtype=torch.float64))
    opt = Minimizer([p_used, p_unused], method='newton-exact')

    def closure():
        opt.zero_grad()
        return (p_used[0] - 1.0) ** 2

    opt.step(closure)
    torch.testing.assert_close(
        p_used.detach(), torch.tensor([1.0], dtype=torch.float64), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        p_unused.detach(), torch.tensor([5.0], dtype=torch.float64)
    )
