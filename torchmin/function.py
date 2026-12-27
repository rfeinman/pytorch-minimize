from collections import namedtuple
from torch import Tensor
import torch
import torch.autograd as autograd

from .optim.minimizer import Minimizer

__all__ = ['ScalarFunction', 'VectorFunction']


# scalar function result (value)
sf_value = namedtuple('sf_value', ['f', 'grad', 'hessp', 'hess'])

# directional evaluate result
de_value = namedtuple('de_value', ['f', 'grad'])

# vector function result (value)
vf_value = namedtuple('vf_value', ['f', 'jacp', 'jac'])


class JacobianLinearOperator(object):
    def __init__(self, x, func, symmetric: bool = False, has_aux: bool = False):
        x = x.detach()
        # Compute current function value and vjp callable
        if has_aux:
            f, vjp_func, aux = torch.func.vjp(func, x, has_aux=True)
        else:
            f, vjp_func = torch.func.vjp(func, x)
            aux = None

        # core properties
        self.x = x
        self.f = f
        self.aux = aux
        self.func = func
        self.vjp_func = vjp_func
        self.symmetric = symmetric
        self._has_aux = has_aux

        # tensor-like properties
        self.shape = (f.numel(), x.numel())
        self.dtype = x.dtype
        self.device = x.device

    def mv(self, v: Tensor) -> Tensor:
        if self.symmetric:
            return self.rmv(v)
        return torch.func.jvp(
            self.func, (self.x,), (v,), has_aux=self._has_aux
        )[1]

    def rmv(self, v: Tensor) -> Tensor:
        return self.vjp_func(v)[0]


class ScalarFunction(object):
    """Scalar-valued objective function with autograd backend.

    This class provides a general-purpose objective wrapper which will
    compute first- and second-order derivatives via autograd as specified
    by the parameters of __init__.
    """
    def __new__(cls, fun, x_shape, hessp=False, hess=False,
                twice_diffable=True, **kwargs):
        if isinstance(fun, Minimizer):
            assert fun._hessp == hessp
            assert fun._hess == hess
            return fun
        return super(ScalarFunction, cls).__new__(cls)

    def __init__(self, fun, x_shape, hessp=False, hess=False,
                 twice_diffable=True, hess_mode='jacrev',
                 hess_chunk_size=None):
        if hess_mode not in ('jacrev', 'jacfwd'):
            raise ValueError(
                f"Invalid hess_mode '{hess_mode}'. Expected 'jacrev' or 'jacfwd'."
            )
        if hess_chunk_size is not None:
            if hess_mode != 'jacrev':
                raise ValueError(
                    "hess_chunk_size is only supported when hess_mode='jacrev'."
                )
            if not isinstance(hess_chunk_size, int) or hess_chunk_size <= 0:
                raise ValueError(
                    "hess_chunk_size must be a positive integer or None."
                )
        self._fun = fun
        self._x_shape = x_shape
        self._hessp = hessp
        self._hess = hess
        self._twice_diffable = twice_diffable
        self._hess_mode = hess_mode
        self._hess_chunk_size = hess_chunk_size
        self.nfev = 0

        if self._hessp or self._hess:
            self._grad_and_val = torch.func.grad_and_value(self.fun)
        else:
            self._grad_and_val = None
        if self._hess:
            def _grad_with_aux(z):
                g, val = self._grad_and_val(z)
                return g, (val, g)
            if hess_mode == 'jacrev':
                self._hess_fn = torch.func.jacrev(
                    _grad_with_aux, has_aux=True, chunk_size=hess_chunk_size
                )
            else:
                self._hess_fn = torch.func.jacfwd(
                    _grad_with_aux, has_aux=True
                )
        else:
            self._hess_fn = None

    def fun(self, x):
        if x.shape != self._x_shape:
            x = x.view(self._x_shape)
        f = self._fun(x)
        if f.numel() != 1:
            raise RuntimeError('ScalarFunction was supplied a function '
                               'that does not return scalar outputs.')
        self.nfev += 1

        return f

    def closure(self, x):
        """Evaluate the function, gradient, and hessian/hessian-product

        This method represents the core function call. It is used for
        computing newton/quasi newton directions, etc.
        """
        if not self._hessp and not self._hess:
            x = x.detach().requires_grad_(True)
            with torch.enable_grad():
                f = self.fun(x)
                grad = autograd.grad(f, x)[0]
            return sf_value(f=f.detach(), grad=grad.detach(), hessp=None, hess=None)

        x = x.detach()
        hessp = None
        hess = None

        if self._hess:
            hess, (f, grad) = self._hess_fn(x)
            if self._hessp:
                hessp = JacobianLinearOperator(
                    x, self._grad_and_val,
                    symmetric=self._twice_diffable, has_aux=True
                )
            hess = hess.detach()
        else:
            hessp = JacobianLinearOperator(
                x, self._grad_and_val,
                symmetric=self._twice_diffable, has_aux=True
            )
            grad = hessp.f
            f = hessp.aux

        return sf_value(f=f.detach(), grad=grad.detach(), hessp=hessp, hess=hess)

    def dir_evaluate(self, x, t, d):
        """Evaluate a direction and step size.

        We define a separate "directional evaluate" function to be used
        for strong-wolfe line search. Only the function value and gradient
        are needed for this use case, so we avoid computational overhead.
        """
        x = x + d.mul(t)
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            f = self.fun(x)
        grad = autograd.grad(f, x)[0]

        return de_value(f=float(f), grad=grad)


class VectorFunction(object):
    """Vector-valued objective function with autograd backend."""
    def __init__(self, fun, x_shape, jacp=False, jac=False):
        self._fun = fun
        self._x_shape = x_shape
        self._jacp = jacp
        self._jac = jac
        self._jac_fn = None
        self.nfev = 0

    def fun(self, x):
        if x.shape != self._x_shape:
            x = x.view(self._x_shape)
        f = self._fun(x)
        if f.dim() == 0:
            raise RuntimeError('VectorFunction expected vector outputs but '
                               'received a scalar.')
        elif f.dim() > 1:
            f = f.view(-1)
        self.nfev += 1

        return f

    def _fun_with_aux(self, x):
        f = self.fun(x)
        return f, f

    def closure(self, x):
        x = x.detach()
        jacp = None
        jac = None

        if self._jac:
            if self._jac_fn is None:
                # Default to jacfwd on first call (optimal for m >= n),
                # then switch to jacrev if the Jacobian is wide (m < n).
                jac, f = torch.func.jacfwd(self._fun_with_aux, has_aux=True)(x)
                jac_transform = (
                    torch.func.jacfwd if f.numel() >= x.numel() else torch.func.jacrev
                )
                self._jac_fn = jac_transform(self._fun_with_aux, has_aux=True)
            else:
                jac, f = self._jac_fn(x)
            jac = jac.detach()
            if self._jacp:
                jacp = JacobianLinearOperator(x, self.fun)
        elif self._jacp:
            jacp = JacobianLinearOperator(x, self.fun)
            f = jacp.f
        else:
            f = self.fun(x)

        return vf_value(f=f.detach(), jacp=jacp, jac=jac)
