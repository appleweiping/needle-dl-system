"""The module.
"""
from typing import Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np


class Parameter(Tensor):
    """A special kind of tensor that represents parameters."""


def _unpack_params(value: object) -> list[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []


def _child_modules(value: object) -> list["Module"]:
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []


class Module:
    def __init__(self) -> None:
        self.training = True

    def parameters(self) -> list[Tensor]:
        """Return the list of parameters in the module."""
        return _unpack_params(self.__dict__)

    def _children(self) -> list["Module"]:
        return _child_modules(self.__dict__)

    def eval(self) -> None:
        self.training = False
        for m in self._children():
            m.training = False

    def train(self) -> None:
        self.training = True
        for m in self._children():
            m.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Identity(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(
            init.kaiming_uniform(in_features, out_features, device=device, dtype=dtype),
            device=device, dtype=dtype,
        )
        if bias:
            # Kaiming-uniform bias of shape (out_features,), stored as (1, out).
            b = init.kaiming_uniform(out_features, 1, device=device, dtype=dtype)
            self.bias = Parameter(
                ops.reshape(b, (1, out_features)), device=device, dtype=dtype
            )
        else:
            self.bias = None
        ### END YOUR SOLUTION

    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        out = X @ self.weight
        if self.bias is not None:
            out = out + ops.broadcast_to(self.bias, out.shape)
        return out
        ### END YOUR SOLUTION


class Flatten(Module):
    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        # Flatten everything except the batch dimension.
        batch = X.shape[0]
        rest = 1
        for d in X.shape[1:]:
            rest *= d
        return ops.reshape(X, (batch, rest))
        ### END YOUR SOLUTION


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return ops.relu(x)
        ### END YOUR SOLUTION

class Sequential(Module):
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        for module in self.modules:
            x = module(x)
        return x
        ### END YOUR SOLUTION


class SoftmaxLoss(Module):
    def forward(self, logits: Tensor, y: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        batch_size, num_classes = logits.shape
        # log-sum-exp of logits, minus the true-class logit, averaged.
        log_sum_exp = ops.logsumexp(logits, axes=(1,))
        y_one_hot = init.one_hot(num_classes, y, device=logits.device)
        true_logits = ops.summation(logits * y_one_hot, axes=(1,))
        return ops.summation(log_sum_exp - true_logits) / batch_size
        ### END YOUR SOLUTION


class BatchNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.1, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        # Running statistics (not parameters, not tracked by autodiff).
        self.running_mean = init.zeros(dim, device=device, dtype=dtype)
        self.running_var = init.ones(dim, device=device, dtype=dtype)
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        batch_size, dim = x.shape
        w = ops.broadcast_to(ops.reshape(self.weight, (1, dim)), x.shape)
        b = ops.broadcast_to(ops.reshape(self.bias, (1, dim)), x.shape)
        if self.training:
            # Batch statistics over the batch dimension.
            mean = ops.summation(x, axes=(0,)) / batch_size
            mean_b = ops.broadcast_to(ops.reshape(mean, (1, dim)), x.shape)
            var = ops.summation((x - mean_b) ** 2, axes=(0,)) / batch_size
            var_b = ops.broadcast_to(ops.reshape(var, (1, dim)), x.shape)
            # Update running stats (detach from the graph).
            self.running_mean = (
                (1 - self.momentum) * self.running_mean + self.momentum * mean.data
            )
            self.running_var = (
                (1 - self.momentum) * self.running_var + self.momentum * var.data
            )
            norm = (x - mean_b) / ((var_b + self.eps) ** 0.5)
        else:
            # Use running statistics at eval time.
            mean_b = ops.broadcast_to(ops.reshape(self.running_mean, (1, dim)), x.shape)
            var_b = ops.broadcast_to(ops.reshape(self.running_var, (1, dim)), x.shape)
            norm = (x - mean_b) / ((var_b + self.eps) ** 0.5)
        return w * norm + b
        ### END YOUR SOLUTION


class BatchNorm2d(BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor):
        # nchw -> nhcw -> nhwc, run 1d batchnorm over channels, then back.
        s = x.shape
        _x = x.transpose((1, 2)).transpose((2, 3)).reshape((s[0] * s[2] * s[3], s[1]))
        y = super().forward(_x).reshape((s[0], s[2], s[3], s[1]))
        return y.transpose((2, 3)).transpose((1, 2))


class LayerNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        batch_size, dim = x.shape
        # Normalize over the feature dimension for each row.
        mean = ops.summation(x, axes=(1,)) / dim
        mean = ops.broadcast_to(ops.reshape(mean, (batch_size, 1)), x.shape)
        var = ops.summation((x - mean) ** 2, axes=(1,)) / dim
        var = ops.broadcast_to(ops.reshape(var, (batch_size, 1)), x.shape)
        norm = (x - mean) / ((var + self.eps) ** 0.5)
        w = ops.broadcast_to(ops.reshape(self.weight, (1, dim)), x.shape)
        b = ops.broadcast_to(ops.reshape(self.bias, (1, dim)), x.shape)
        return w * norm + b
        ### END YOUR SOLUTION


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        if self.training:
            # Inverted dropout: mask then rescale by 1/(1-p).
            mask = init.randb(*x.shape, p=1 - self.p, device=x.device)
            return x * mask / (1 - self.p)
        return x
        ### END YOUR SOLUTION


class Residual(Module):
    def __init__(self, fn: Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return self.fn(x) + x
        ### END YOUR SOLUTION
