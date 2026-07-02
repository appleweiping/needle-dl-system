"""The module.
"""
from typing import List
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


def _init_uniform(fan_in, *shape, device=None, dtype="float32"):
    """U(-sqrt(k), sqrt(k)) with k = 1/fan_in, used for RNN/LSTM weights."""
    k = 1.0 / fan_in
    bound = k ** 0.5
    return Parameter(
        init.rand(*shape, low=-bound, high=bound, device=device, dtype=dtype)
    )


class Sigmoid(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return (1 + ops.exp(-x)) ** (-1)
        ### END YOUR SOLUTION

class RNNCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        """
        Applies an RNN cell with tanh or ReLU nonlinearity.

        Parameters:
        input_size: The number of expected features in the input X
        hidden_size: The number of features in the hidden state h
        bias: If False, then the layer does not use bias weights
        nonlinearity: The non-linearity to use. Can be either 'tanh' or 'relu'.

        Variables:
        W_ih: The learnable input-hidden weights of shape (input_size, hidden_size).
        W_hh: The learnable hidden-hidden weights of shape (hidden_size, hidden_size).
        bias_ih: The learnable input-hidden bias of shape (hidden_size,).
        bias_hh: The learnable hidden-hidden bias of shape (hidden_size,).

        Weights and biases are initialized from U(-sqrt(k), sqrt(k)) where k = 1/hidden_size
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.nonlinearity = ops.tanh if nonlinearity == "tanh" else ops.relu
        self.device = device
        self.dtype = dtype
        self.W_ih = _init_uniform(hidden_size, input_size, hidden_size, device=device, dtype=dtype)
        self.W_hh = _init_uniform(hidden_size, hidden_size, hidden_size, device=device, dtype=dtype)
        if bias:
            self.bias_ih = _init_uniform(hidden_size, hidden_size, device=device, dtype=dtype)
            self.bias_hh = _init_uniform(hidden_size, hidden_size, device=device, dtype=dtype)
        else:
            self.bias_ih = None
            self.bias_hh = None
        ### END YOUR SOLUTION

    def forward(self, X, h=None):
        """
        Inputs:
        X of shape (bs, input_size): Tensor containing input features
        h of shape (bs, hidden_size): Tensor containing the initial hidden state
            for each element in the batch. Defaults to zero if not provided.

        Outputs:
        h' of shape (bs, hidden_size): Tensor contianing the next hidden state
            for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        bs = X.shape[0]
        if h is None:
            h = init.zeros(bs, self.hidden_size, device=self.device, dtype=self.dtype)
        out = X @ self.W_ih + h @ self.W_hh
        if self.bias:
            out = out + ops.broadcast_to(
                ops.reshape(self.bias_ih, (1, self.hidden_size)), out.shape
            )
            out = out + ops.broadcast_to(
                ops.reshape(self.bias_hh, (1, self.hidden_size)), out.shape
            )
        return self.nonlinearity(out)
        ### END YOUR SOLUTION


class RNN(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        """
        Applies a multi-layer RNN with tanh or ReLU non-linearity to an input sequence.

        Parameters:
        input_size - The number of expected features in the input x
        hidden_size - The number of features in the hidden state h
        num_layers - Number of recurrent layers.
        nonlinearity - The non-linearity to use. Can be either 'tanh' or 'relu'.
        bias - If False, then the layer does not use bias weights.

        Variables:
        rnn_cells[k].W_ih: The learnable input-hidden weights of the k-th layer,
            of shape (input_size, hidden_size) for k=0. Otherwise the shape is
            (hidden_size, hidden_size).
        rnn_cells[k].W_hh: The learnable hidden-hidden weights of the k-th layer,
            of shape (hidden_size, hidden_size).
        rnn_cells[k].bias_ih: The learnable input-hidden bias of the k-th layer,
            of shape (hidden_size,).
        rnn_cells[k].bias_hh: The learnable hidden-hidden bias of the k-th layer,
            of shape (hidden_size,).
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device
        self.dtype = dtype
        self.rnn_cells = [
            RNNCell(
                input_size if k == 0 else hidden_size, hidden_size,
                bias=bias, nonlinearity=nonlinearity, device=device, dtype=dtype,
            )
            for k in range(num_layers)
        ]
        ### END YOUR SOLUTION

    def forward(self, X, h0=None):
        """
        Inputs:
        X of shape (seq_len, bs, input_size) containing the features of the input sequence.
        h_0 of shape (num_layers, bs, hidden_size) containing the initial
            hidden state for each element in the batch. Defaults to zeros if not provided.

        Outputs
        output of shape (seq_len, bs, hidden_size) containing the output features
            (h_t) from the last layer of the RNN, for each t.
        h_n of shape (num_layers, bs, hidden_size) containing the final hidden state for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        seq_len, bs, _ = X.shape
        if h0 is None:
            h0_layers = [
                init.zeros(bs, self.hidden_size, device=self.device, dtype=self.dtype)
                for _ in range(self.num_layers)
            ]
        else:
            h0_layers = list(ops.split(h0, 0))
        inputs = list(ops.split(X, 0))  # list of (bs, input_size)
        h_n = []
        for k, cell in enumerate(self.rnn_cells):
            h = h0_layers[k]
            outputs = []
            for t in range(seq_len):
                h = cell(inputs[t], h)
                outputs.append(h)
            inputs = outputs  # feed this layer's outputs to the next layer
            h_n.append(h)
        output = ops.stack(inputs, 0)
        return output, ops.stack(h_n, 0)
        ### END YOUR SOLUTION


class LSTMCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype="float32"):
        """
        A long short-term memory (LSTM) cell.

        Parameters:
        input_size - The number of expected features in the input X
        hidden_size - The number of features in the hidden state h
        bias - If False, then the layer does not use bias weights

        Variables:
        W_ih - The learnable input-hidden weights, of shape (input_size, 4*hidden_size).
        W_hh - The learnable hidden-hidden weights, of shape (hidden_size, 4*hidden_size).
        bias_ih - The learnable input-hidden bias, of shape (4*hidden_size,).
        bias_hh - The learnable hidden-hidden bias, of shape (4*hidden_size,).

        Weights and biases are initialized from U(-sqrt(k), sqrt(k)) where k = 1/hidden_size
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.device = device
        self.dtype = dtype
        self.sigmoid = Sigmoid()
        self.W_ih = _init_uniform(hidden_size, input_size, 4 * hidden_size, device=device, dtype=dtype)
        self.W_hh = _init_uniform(hidden_size, hidden_size, 4 * hidden_size, device=device, dtype=dtype)
        if bias:
            self.bias_ih = _init_uniform(hidden_size, 4 * hidden_size, device=device, dtype=dtype)
            self.bias_hh = _init_uniform(hidden_size, 4 * hidden_size, device=device, dtype=dtype)
        else:
            self.bias_ih = None
            self.bias_hh = None
        ### END YOUR SOLUTION


    def forward(self, X, h=None):
        """
        Inputs: X, h
        X of shape (batch, input_size): Tensor containing input features
        h, tuple of (h0, c0), with
            h0 of shape (bs, hidden_size): Tensor containing the initial hidden state
                for each element in the batch. Defaults to zero if not provided.
            c0 of shape (bs, hidden_size): Tensor containing the initial cell state
                for each element in the batch. Defaults to zero if not provided.

        Outputs: (h', c')
        h' of shape (bs, hidden_size): Tensor containing the next hidden state for each
            element in the batch.
        c' of shape (bs, hidden_size): Tensor containing the next cell state for each
            element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        bs = X.shape[0]
        H = self.hidden_size
        if h is None:
            h0 = init.zeros(bs, H, device=self.device, dtype=self.dtype)
            c0 = init.zeros(bs, H, device=self.device, dtype=self.dtype)
        else:
            h0, c0 = h
        # Combined gate pre-activation of shape (bs, 4H).
        gates = X @ self.W_ih + h0 @ self.W_hh
        if self.bias:
            gates = gates + ops.broadcast_to(
                ops.reshape(self.bias_ih, (1, 4 * H)), gates.shape
            )
            gates = gates + ops.broadcast_to(
                ops.reshape(self.bias_hh, (1, 4 * H)), gates.shape
            )
        # Split into the four gates i, f, g, o. Reshape to (bs, 4, H) and split
        # along axis 1 (needle Tensors don't support numpy-style slicing).
        gates = ops.reshape(gates, (bs, 4, H))
        chunks = ops.split(gates, 1)  # tuple of 4 tensors, each (bs, H)
        i = self.sigmoid(chunks[0])
        f = self.sigmoid(chunks[1])
        g = ops.tanh(chunks[2])
        o = self.sigmoid(chunks[3])
        c_out = f * c0 + i * g
        h_out = o * ops.tanh(c_out)
        return h_out, c_out
        ### END YOUR SOLUTION


class LSTM(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        """
        Applies a multi-layer long short-term memory (LSTM) RNN to an input sequence.

        Parameters:
        input_size - The number of expected features in the input x
        hidden_size - The number of features in the hidden state h
        num_layers - Number of recurrent layers.
        bias - If False, then the layer does not use bias weights.

        Variables:
        lstm_cells[k].W_ih: The learnable input-hidden weights of the k-th layer,
            of shape (input_size, 4*hidden_size) for k=0. Otherwise the shape is
            (hidden_size, 4*hidden_size).
        lstm_cells[k].W_hh: The learnable hidden-hidden weights of the k-th layer,
            of shape (hidden_size, 4*hidden_size).
        lstm_cells[k].bias_ih: The learnable input-hidden bias of the k-th layer,
            of shape (4*hidden_size,).
        lstm_cells[k].bias_hh: The learnable hidden-hidden bias of the k-th layer,
            of shape (4*hidden_size,).
        """
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device
        self.dtype = dtype
        self.lstm_cells = [
            LSTMCell(
                input_size if k == 0 else hidden_size, hidden_size,
                bias=bias, device=device, dtype=dtype,
            )
            for k in range(num_layers)
        ]
        ### END YOUR SOLUTION

    def forward(self, X, h=None):
        """
        Inputs: X, h
        X of shape (seq_len, bs, input_size) containing the features of the input sequence.
        h, tuple of (h0, c0) with
            h_0 of shape (num_layers, bs, hidden_size) containing the initial
                hidden state for each element in the batch. Defaults to zeros if not provided.
            c0 of shape (num_layers, bs, hidden_size) containing the initial
                hidden cell state for each element in the batch. Defaults to zeros if not provided.

        Outputs: (output, (h_n, c_n))
        output of shape (seq_len, bs, hidden_size) containing the output features
            (h_t) from the last layer of the LSTM, for each t.
        tuple of (h_n, c_n) with
            h_n of shape (num_layers, bs, hidden_size) containing the final hidden state for each element in the batch.
            h_n of shape (num_layers, bs, hidden_size) containing the final hidden cell state for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        seq_len, bs, _ = X.shape
        if h is None:
            h0_layers = [
                init.zeros(bs, self.hidden_size, device=self.device, dtype=self.dtype)
                for _ in range(self.num_layers)
            ]
            c0_layers = [
                init.zeros(bs, self.hidden_size, device=self.device, dtype=self.dtype)
                for _ in range(self.num_layers)
            ]
        else:
            h0, c0 = h
            h0_layers = list(ops.split(h0, 0))
            c0_layers = list(ops.split(c0, 0))
        inputs = list(ops.split(X, 0))
        h_n, c_n = [], []
        for k, cell in enumerate(self.lstm_cells):
            hk, ck = h0_layers[k], c0_layers[k]
            outputs = []
            for t in range(seq_len):
                hk, ck = cell(inputs[t], (hk, ck))
                outputs.append(hk)
            inputs = outputs
            h_n.append(hk)
            c_n.append(ck)
        output = ops.stack(inputs, 0)
        return output, (ops.stack(h_n, 0), ops.stack(c_n, 0))
        ### END YOUR SOLUTION

class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype="float32"):
        super().__init__()
        """
        Maps one-hot word vectors from a dictionary of fixed size to embeddings.

        Parameters:
        num_embeddings (int) - Size of the dictionary
        embedding_dim (int) - The size of each embedding vector

        Variables:
        weight - The learnable weights of shape (num_embeddings, embedding_dim)
            initialized from N(0, 1).
        """
        ### BEGIN YOUR SOLUTION
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.weight = Parameter(
            init.randn(num_embeddings, embedding_dim, mean=0.0, std=1.0,
                       device=device, dtype=dtype)
        )
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        """
        Maps word indices to one-hot vectors, and projects to embedding vectors

        Input:
        x of shape (seq_len, bs)

        Output:
        output of shape (seq_len, bs, embedding_dim)
        """
        ### BEGIN YOUR SOLUTION
        seq_len, bs = x.shape
        # One-hot encode indices, then project via the embedding matrix.
        one_hot = init.one_hot(self.num_embeddings, x, device=self.device, dtype=self.dtype)
        one_hot = ops.reshape(one_hot, (seq_len * bs, self.num_embeddings))
        out = one_hot @ self.weight
        return ops.reshape(out, (seq_len, bs, self.embedding_dim))
        ### END YOUR SOLUTION