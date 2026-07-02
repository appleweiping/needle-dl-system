"""The module.
"""
from typing import List, Callable, Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


class Conv(Module):
    """
    Multi-channel 2D convolutional layer
    IMPORTANT: Accepts inputs in NCHW format, outputs also in NCHW format
    Only supports padding=same
    No grouped convolution or dilation
    Only supports square kernels
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        if isinstance(kernel_size, tuple):
            kernel_size = kernel_size[0]
        if isinstance(stride, tuple):
            stride = stride[0]
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        ### BEGIN YOUR SOLUTION
        # Kaiming-uniform kernel of shape (K, K, C_in, C_out).
        fan_in = in_channels * kernel_size * kernel_size
        fan_out = out_channels * kernel_size * kernel_size
        self.weight = Parameter(
            init.kaiming_uniform(
                fan_in, fan_out,
                shape=(kernel_size, kernel_size, in_channels, out_channels),
                device=device, dtype=dtype,
            )
        )
        if bias:
            bound = 1.0 / (fan_in ** 0.5)
            self.bias = Parameter(
                init.rand(out_channels, low=-bound, high=bound,
                          device=device, dtype=dtype)
            )
        else:
            self.bias = None
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        # x is NCHW; the conv op works in NHWC, so transpose in and out.
        _x = x.transpose((1, 2)).transpose((2, 3))          # NCHW -> NHWC
        pad = self.kernel_size // 2                          # "same" padding
        out = ops.conv(_x, self.weight, stride=self.stride, padding=pad)
        if self.bias is not None:
            out = out + ops.broadcast_to(
                ops.reshape(self.bias, (1, 1, 1, self.out_channels)), out.shape
            )
        return out.transpose((2, 3)).transpose((1, 2))       # NHWC -> NCHW
        ### END YOUR SOLUTION