from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

import numpy as array_api

class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        # log_softmax(z) = z - logsumexp(z), over the last axis, done stably.
        max_z = array_api.max(Z, axis=-1, keepdims=True)
        shifted = Z - max_z
        log_sum = array_api.log(array_api.sum(array_api.exp(shifted), axis=-1, keepdims=True))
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
        max_z = array_api.max(Z, axis=self.axes, keepdims=True)
        stable = array_api.exp(Z - max_z)
        summed = array_api.sum(stable, axis=self.axes)
        # Squeeze the reduced axes off the max term to match `summed`'s shape.
        max_z_squeezed = array_api.max(Z, axis=self.axes)
        return array_api.log(summed) + max_z_squeezed
        ### END YOUR SOLUTION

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