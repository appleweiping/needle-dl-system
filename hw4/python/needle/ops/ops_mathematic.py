"""Operator implementations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
from .ops_tuple import make_tuple
import numpy

# Use the selected backend (numpy or the needle NDArray) as array_api. In hw3+
# this becomes the custom NDArray backend rather than raw numpy.
from ..backend_selection import array_api, BACKEND

class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """Op to element-wise raise a tensor to a power."""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        return a ** b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a, b = node.inputs
        grad_a = out_grad * b * (a ** (b - 1))
        grad_b = out_grad * (a ** b) * log(a)
        return grad_a, grad_b
        ### END YOUR SOLUTION

def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        return a ** self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a = node.inputs[0]
        return (out_grad * self.scalar * (a ** (self.scalar - 1)),)
        ### END YOUR SOLUTION


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        return a / b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a, b = node.inputs
        grad_a = out_grad / b
        grad_b = -out_grad * a / (b * b)
        return grad_a, grad_b
        ### END YOUR SOLUTION


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a / self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return (out_grad / self.scalar,)
        ### END YOUR SOLUTION


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        # In needle, transpose swaps two axes (default: last two), unlike
        # numpy's full-reverse default. NDArray uses .permute() for this.
        order = list(range(a.ndim))
        if self.axes is None:
            order[-1], order[-2] = order[-2], order[-1]
        else:
            i, j = self.axes
            order[i], order[j] = order[j], order[i]
        return a.permute(tuple(order)).compact()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # Transpose is its own inverse for a single axis swap.
        return (transpose(out_grad, self.axes),)
        ### END YOUR SOLUTION


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        # NDArray.reshape requires a compact source array.
        return array_api.reshape(a.compact() if hasattr(a, "compact") else a, self.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return (reshape(out_grad, node.inputs[0].shape),)
        ### END YOUR SOLUTION


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.broadcast_to(a, self.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        input_shape = node.inputs[0].shape
        out_shape = self.shape
        # Right-align the input shape against the output shape; any axis that
        # was added or expanded (size 1 -> N) must be summed in the gradient.
        n_extra = len(out_shape) - len(input_shape)
        padded_input = (1,) * n_extra + tuple(input_shape)
        axes = tuple(
            i for i, (si, so) in enumerate(zip(padded_input, out_shape)) if si != so
        )
        grad = summation(out_grad, axes) if axes else out_grad
        return (reshape(grad, input_shape),)
        ### END YOUR SOLUTION


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        # The NDArray backend only reduces a single axis at a time, so fold a
        # tuple of axes by summing them one-by-one (high index first so the
        # remaining axis indices stay valid).
        if self.axes is None:
            return a.sum()
        if isinstance(self.axes, int):
            return a.sum(axis=self.axes)
        out = a
        for ax in sorted(self.axes, reverse=True):
            out = out.sum(axis=ax)
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        input_shape = node.inputs[0].shape
        # Determine which axes were reduced.
        if self.axes is None:
            axes = tuple(range(len(input_shape)))
        elif isinstance(self.axes, int):
            axes = (self.axes,)
        else:
            axes = self.axes
        # Insert size-1 dims where the sum removed them, then broadcast back.
        new_shape = list(input_shape)
        for ax in axes:
            new_shape[ax] = 1
        return (broadcast_to(reshape(out_grad, new_shape), input_shape),)
        ### END YOUR SOLUTION


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        return a @ b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        lhs, rhs = node.inputs
        grad_lhs = matmul(out_grad, transpose(rhs))
        grad_rhs = matmul(transpose(lhs), out_grad)
        # When one operand had extra (broadcast) leading batch dims, the
        # corresponding gradient must be summed back down to that operand's rank.
        if len(grad_lhs.shape) > len(lhs.shape):
            grad_lhs = summation(grad_lhs, tuple(range(len(grad_lhs.shape) - len(lhs.shape))))
        if len(grad_rhs.shape) > len(rhs.shape):
            grad_rhs = summation(grad_rhs, tuple(range(len(grad_rhs.shape) - len(rhs.shape))))
        return grad_lhs, grad_rhs
        ### END YOUR SOLUTION


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return -a
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return (-out_grad,)
        ### END YOUR SOLUTION


def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.log(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return (out_grad / node.inputs[0],)
        ### END YOUR SOLUTION


def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.exp(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return (out_grad * exp(node.inputs[0]),)
        ### END YOUR SOLUTION


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.maximum(a, 0)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # Gradient passes through only where the input was positive.
        out = node.realize_cached_data()
        mask = Tensor(out > 0, dtype=out_grad.dtype, requires_grad=False)
        return (out_grad * mask,)
        ### END YOUR SOLUTION


def relu(a):
    return ReLU()(a)

class Tanh(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a.tanh()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # d/dx tanh(x) = 1 - tanh(x)^2. (Written to avoid int.__sub__(Tensor).)
        t2 = tanh(node.inputs[0]) ** 2
        return (out_grad * (add_scalar(negate(t2), 1)),)
        ### END YOUR SOLUTION


def tanh(a):
    return Tanh()(a)


class Stack(TensorOp):
    def __init__(self, axis: int):
        """
        Concatenates a sequence of arrays along a new dimension.
        Parameters:
        axis - dimension to concatenate along
        All arrays need to be of the same size.
        """
        self.axis = axis

    def compute(self, args: TensorTuple) -> Tensor:
        ### BEGIN YOUR SOLUTION
        n = len(args)
        base_shape = args[0].shape
        # New array has an extra dimension of size n at position `axis`.
        new_shape = list(base_shape)
        new_shape.insert(self.axis, n)
        out = array_api.empty(tuple(new_shape), device=args[0].device)
        for i, arr in enumerate(args):
            # Assign arr into the i-th slice along `axis`.
            idxs = [slice(None)] * len(new_shape)
            idxs[self.axis] = i
            out[tuple(idxs)] = arr
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # Gradient of stacking is splitting back along the same axis.
        return split(out_grad, self.axis)
        ### END YOUR SOLUTION


def stack(args, axis):
    return Stack(axis)(make_tuple(*args))


class Split(TensorTupleOp):
    def __init__(self, axis: int):
        """
        Splits a tensor along an axis into a tuple of tensors.
        (The "inverse" of Stack)
        Parameters:
        axis - dimension to split
        """
        self.axis = axis

    def compute(self, A):
        ### BEGIN YOUR SOLUTION
        n = A.shape[self.axis]
        out_shape = tuple(s for i, s in enumerate(A.shape) if i != self.axis)
        results = []
        for i in range(n):
            idxs = [slice(None)] * A.ndim
            idxs[self.axis] = i
            sliced = A[tuple(idxs)]
            results.append(sliced.compact().reshape(out_shape))
        return tuple(results)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # Gradient of splitting is stacking the per-slice grads back together.
        return stack(out_grad, self.axis)
        ### END YOUR SOLUTION


def split(a, axis):
    return Split(axis)(a)


class Flip(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a.flip(self.axes)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        # Flipping is its own inverse.
        return (flip(out_grad, self.axes),)
        ### END YOUR SOLUTION


def flip(a, axes):
    return Flip(axes)(a)


class Dilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        # Insert `dilation` zeros between elements along each axis in `axes`.
        new_shape = list(a.shape)
        for ax in self.axes:
            if ax < len(new_shape):
                new_shape[ax] = a.shape[ax] * (self.dilation + 1)
        out = array_api.full(tuple(new_shape), 0.0, device=a.device)
        slices = [slice(None)] * len(new_shape)
        for ax in self.axes:
            if ax < len(new_shape):
                slices[ax] = slice(0, new_shape[ax], self.dilation + 1)
        out[tuple(slices)] = a
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return (undilate(out_grad, self.axes, self.dilation),)
        ### END YOUR SOLUTION


def dilate(a, axes, dilation):
    return Dilate(axes, dilation)(a)


class UnDilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        # Take every (dilation+1)-th element along each dilated axis.
        slices = [slice(None)] * a.ndim
        for ax in self.axes:
            if ax < a.ndim:
                slices[ax] = slice(0, a.shape[ax], self.dilation + 1)
        return a[tuple(slices)].compact()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return (dilate(out_grad, self.axes, self.dilation),)
        ### END YOUR SOLUTION


def undilate(a, axes, dilation):
    return UnDilate(axes, dilation)(a)


class Conv(TensorOp):
    def __init__(self, stride: Optional[int] = 1, padding: Optional[int] = 0):
        self.stride = stride
        self.padding = padding

    def compute(self, A, B):
        ### BEGIN YOUR SOLUTION
        # A: NHWC input, B: (K, K, C_in, C_out) kernel.
        if self.padding > 0:
            A = A.pad(
                ((0, 0), (self.padding, self.padding),
                 (self.padding, self.padding), (0, 0))
            )
        N, H, W, C_in = A.shape
        K, _, _, C_out = B.shape
        Ns, Hs, Ws, Cs = A.strides
        out_H = (H - K) // self.stride + 1
        out_W = (W - K) // self.stride + 1
        # im2col via strided view: (N, out_H, out_W, K, K, C_in).
        A = A.compact()
        Ns, Hs, Ws, Cs = A.strides
        inner_dim = K * K * C_in
        strided = A.as_strided(
            shape=(N, out_H, out_W, K, K, C_in),
            strides=(Ns, Hs * self.stride, Ws * self.stride, Hs, Ws, Cs),
        ).compact().reshape((N * out_H * out_W, inner_dim))
        out = strided @ B.compact().reshape((inner_dim, C_out))
        return out.compact().reshape((N, out_H, out_W, C_out))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        X, W = node.inputs  # X: NHWC, W: (K,K,C_in,C_out)
        K = W.shape[0]
        # Undo stride by dilating the output gradient.
        if self.stride > 1:
            out_grad = dilate(out_grad, (1, 2), self.stride - 1)

        # Gradient w.r.t. input: full conv of out_grad with the flipped,
        # in/out-swapped kernel. Padding chosen so shapes line up.
        W_flip = flip(W, (0, 1))                       # (K,K,C_in,C_out)
        W_flip = transpose(W_flip, (2, 3))             # (K,K,C_out,C_in)
        grad_X = conv(out_grad, W_flip, stride=1, padding=K - 1 - self.padding)

        # Gradient w.r.t. weights: conv of the (permuted) input with the
        # (permuted) output gradient.
        X_perm = transpose(X, (0, 3))                  # C_in-major: (C_in,H,W,N)
        grad_perm = transpose(transpose(out_grad, (0, 1)), (1, 2))  # (H',W',N,C_out)
        grad_W = conv(X_perm, grad_perm, stride=1, padding=self.padding)
        grad_W = transpose(transpose(grad_W, (0, 1)), (1, 2))       # -> (K,K,C_in,C_out)
        return grad_X, grad_W
        ### END YOUR SOLUTION


def conv(a, b, stride=1, padding=1):
    return Conv(stride, padding)(a, b)


