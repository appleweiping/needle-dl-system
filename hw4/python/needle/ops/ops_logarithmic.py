from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

from ..backend_selection import array_api, BACKEND


def _reduce_shape(shape, axes):
    """Return `shape` with the given axes set to size 1 (keepdims form)."""
    if axes is None:
        return tuple(1 for _ in shape)
    if isinstance(axes, int):
        axes = (axes,)
    return tuple(1 if i in {a % len(shape) for a in axes} else s
                 for i, s in enumerate(shape))


class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        # log_softmax(z) = z - logsumexp(z), over the last axis, done stably.
        last = Z.ndim - 1
        keep = _reduce_shape(Z.shape, (last,))
        max_z = Z.max(axis=last).reshape(keep).broadcast_to(Z.shape)
        shifted = Z - max_z
        log_sum = shifted.exp().sum(axis=last).reshape(keep).broadcast_to(Z.shape).log()
        return shifted - log_sum
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        # d log_softmax = g - softmax * sum(g), along the last axis.
        softmax = exp(node)
        sum_grad = summation(out_grad, axes=(-1,))
        sum_grad = reshape(sum_grad, (*sum_grad.shape, 1))
        sum_grad = broadcast_to(sum_grad, out_grad.shape)
        return out_grad - softmax * sum_grad
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        # Numerically-stable logsumexp: max + log(sum(exp(Z - max))).
        keep = _reduce_shape(Z.shape, self.axes)
        # Max over reduced axes, kept in broadcastable (keepdims) form.
        max_keep = self._reduce_max(Z, self.axes).reshape(keep)
        max_b = max_keep.broadcast_to(Z.shape)
        stable = (Z - max_b).exp()
        summed = self._reduce_sum(stable, self.axes)
        # Add back the (squeezed) max term.
        return summed.log() + max_keep.reshape(summed.shape)
        ### END YOUR SOLUTION

    @staticmethod
    def _reduce_axes(axes, ndim):
        if axes is None:
            return tuple(range(ndim))
        if isinstance(axes, int):
            return (axes,)
        return tuple(a % ndim for a in axes)

    @classmethod
    def _reduce_sum(cls, X, axes):
        for ax in sorted(cls._reduce_axes(axes, X.ndim), reverse=True):
            X = X.sum(axis=ax)
        return X

    @classmethod
    def _reduce_max(cls, X, axes):
        for ax in sorted(cls._reduce_axes(axes, X.ndim), reverse=True):
            X = X.max(axis=ax)
        return X

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]
        input_shape = Z.shape
        # Which axes were reduced.
        if self.axes is None:
            axes = tuple(range(len(input_shape)))
        elif isinstance(self.axes, int):
            axes = (self.axes,)
        else:
            axes = self.axes
        # Restore reduced dims as size-1, broadcast node (=logsumexp) and grad.
        new_shape = list(input_shape)
        for ax in axes:
            new_shape[ax] = 1
        node_r = broadcast_to(reshape(node, new_shape), input_shape)
        grad_r = broadcast_to(reshape(out_grad, new_shape), input_shape)
        # softmax(Z) along reduced axes = exp(Z - logsumexp(Z)).
        return grad_r * exp(Z - node_r)
        ### END YOUR SOLUTION


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)