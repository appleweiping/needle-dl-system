"""Optimization module"""
import needle as ndl
import numpy as np


class Optimizer:
    def __init__(self, params):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        ### BEGIN YOUR SOLUTION
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            # Gradient with weight decay (L2), as float data.
            grad = p.grad.data + self.weight_decay * p.data
            # Momentum buffer.
            u_prev = self.u.get(i, 0.0)
            u = self.momentum * u_prev + (1 - self.momentum) * grad
            self.u[i] = u
            # Cast the update to the parameter dtype to avoid drift.
            p.data = p.data - self.lr * ndl.Tensor(u, dtype=p.dtype)
        ### END YOUR SOLUTION

    def clip_grad_norm(self, max_norm=0.25):
        """
        Clips gradient norm of parameters.
        Note: This does not need to be implemented for HW2 and can be skipped.
        """
        ### BEGIN YOUR SOLUTION
        total_norm = 0.0
        for p in self.params:
            if p.grad is not None:
                total_norm += float((p.grad.data ** 2).sum().numpy())
        total_norm = total_norm ** 0.5
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for p in self.params:
                if p.grad is not None:
                    p.grad = p.grad.data * clip_coef
        ### END YOUR SOLUTION


class Adam(Optimizer):
    def __init__(
        self,
        params,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = {}
        self.v = {}

    def step(self):
        ### BEGIN YOUR SOLUTION
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad.data + self.weight_decay * p.data
            # First and second moment estimates.
            m_prev = self.m.get(i, 0.0)
            v_prev = self.v.get(i, 0.0)
            m = self.beta1 * m_prev + (1 - self.beta1) * grad
            v = self.beta2 * v_prev + (1 - self.beta2) * (grad ** 2)
            self.m[i] = m
            self.v[i] = v
            # Bias correction.
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            update = m_hat / (v_hat ** 0.5 + self.eps)
            p.data = p.data - self.lr * ndl.Tensor(update, dtype=p.dtype)
        ### END YOUR SOLUTION
