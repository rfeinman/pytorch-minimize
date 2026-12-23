import torch


def jacobian_dense(fun, x):
    return torch.func.jacfwd(fun)(x.detach())


def jacobian_linop(fun, x, return_f=False):
    x = x.detach()
    f, vjp_func = torch.func.vjp(fun, x)

    # vector-jacobian product
    def vjp(v):
        return vjp_func(v.view_as(f))[0].reshape(-1)

    # jacobian-vector product
    def jvp(v):
        return torch.func.jvp(fun, (x,), (v.view_as(x),))[1].reshape(-1)

    jac = TorchLinearOperator((f.numel(), x.numel()), matvec=jvp, rmatvec=vjp)

    if return_f:
        return jac, f.detach()
    return jac


class TorchLinearOperator(object):
    """Linear operator defined in terms of user-specified operations."""
    def __init__(self, shape, matvec, rmatvec):
        self.shape = shape
        self._matvec = matvec
        self._rmatvec = rmatvec

    def matvec(self, x):
        return self._matvec(x)

    def rmatvec(self, x):
        return self._rmatvec(x)

    def matmat(self, X):
        try:
            return torch.func.vmap(self.matvec)(X.T).T
        except Exception:
            return torch.hstack([self.matvec(col).view(-1,1) for col in X.T])

    def transpose(self):
        new_shape = (self.shape[1], self.shape[0])
        return type(self)(new_shape, self._rmatvec, self._matvec)

    mv = matvec
    rmv = rmatvec
    matmul = matmat
    t = transpose
    T = property(transpose)


def aslinearoperator(A):
    if isinstance(A, TorchLinearOperator):
        return A
    elif isinstance(A, torch.Tensor):
        assert A.dim() == 2
        return TorchLinearOperator(A.shape, matvec=A.mv, rmatvec=A.T.mv)
    else:
        raise ValueError('Input must be either a Tensor or TorchLinearOperator')