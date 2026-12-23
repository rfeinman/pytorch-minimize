"""
Test unconstrained minimization methods on various objective functions.

This module tests all unconstrained optimization methods provided by torchmin
on a variety of test problems. To add a new test problem:
1. Create a fixture in conftest.py (or here) following the standard format
2. Add the fixture name to the PROBLEMS list below

NOTE: The problem fixtures are defined in `conftest.py`
"""
import pytest
import torch

from torchmin import minimize


# All unconstrained optimization methods
ALL_METHODS = [
    'bfgs',
    'l-bfgs',
    'cg',
    'newton-cg',
    'newton-exact',
    'trust-ncg',
    # 'trust-krylov',  # TODO: fix trust-krylov solver and add this back
    'trust-exact',
    'dogleg',
]

# All test problems - add new problem fixture names here
PROBLEMS = [
    'least_squares_problem',
    'rosenbrock_problem',
]


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def problem(request):
    """
    Indirect fixture that routes to specific problem fixtures.

    This allows parametrizing over multiple problem fixtures without
    duplicating test code.
    """
    return request.getfixturevalue(request.param)


# =============================================================================
# Tests
# =============================================================================

@pytest.mark.parametrize('method', ALL_METHODS)
@pytest.mark.parametrize('stop,nit,status,message', [
    (True, 1, 5, 'Stopped by the user through the callback function.'),
    (None, 3, 1, 'Maximum number of iterations has been exceeded.'),
], ids=['stop', 'continue'])
def test_callback_stop(method, stop, nit, status, message, rosenbrock_problem):
    """Test that a true return value from the callback stops the method."""
    result = minimize(
        rosenbrock_problem['objective'],
        rosenbrock_problem['x0'],
        method=method,
        max_iter=3,
        callback=lambda x: stop,
    )

    assert result.nit == nit
    assert result.status == status
    assert not result.success
    assert result.message == message


@pytest.mark.parametrize('problem', PROBLEMS, indirect=True)
@pytest.mark.parametrize('method', ALL_METHODS)
def test_minimize(method, problem):
    """Test minimization methods on various optimization problems."""
    result = minimize(problem['objective'], problem['x0'], method=method)

    # TODO: should we check result.success??
    # assert result.success, (
    #     f"Optimization failed for method {method} on {problem['name']}: "
    #     f"{result.message}"
    # )

    torch.testing.assert_close(
        result.x, problem['solution'],
        rtol=1e-4, atol=1e-3,
        msg=f"Solution incorrect for method {method} on {problem['name']}"
    )


@pytest.mark.parametrize('method', ALL_METHODS)
def test_minimize_x0_is_solution(method):
    """Starting at the minimum should succeed without moving."""
    x0 = torch.ones(5)
    result = minimize(lambda x: (x - 1).square().sum(), x0, method=method)

    assert result.success, f"{method}: {result.message}"
    torch.testing.assert_close(result.x, x0)


@pytest.mark.parametrize('method', ['newton-exact', 'trust-exact', 'dogleg'])
@pytest.mark.parametrize('options', [
    {'hess_chunk_size': 1},
    {'hess_mode': 'jacfwd'},
])
def test_minimize_hess_options(method, options, rosenbrock_problem):
    """Test hess_chunk_size and hess_mode options on full-Hessian solvers."""
    result = minimize(
        rosenbrock_problem['objective'],
        rosenbrock_problem['x0'],
        method=method,
        options=options,
    )
    torch.testing.assert_close(
        result.x, rosenbrock_problem['solution'],
        rtol=1e-4, atol=1e-3,
    )
