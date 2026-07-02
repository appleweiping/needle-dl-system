#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <iostream>

namespace py = pybind11;


void softmax_regression_epoch_cpp(const float *X, const unsigned char *y,
								  float *theta, size_t m, size_t n, size_t k,
								  float lr, size_t batch)
{
    /**
     * A C++ version of the softmax regression epoch code.  This should run a
     * single epoch over the data defined by X and y (and sizes m,n,k), and
     * modify theta in place.  Your function will probably want to allocate
     * (and then delete) some helper arrays to store the logits and gradients.
     *
     * Args:
     *     X (const float *): pointer to X data, of size m*n, stored in row
     *          major (C) format
     *     y (const unsigned char *): pointer to y data, of size m
     *     theta (float *): pointer to theta data, of size n*k, stored in row
     *          major (C) format
     *     m (size_t): number of examples
     *     n (size_t): input dimension
     *     k (size_t): number of classes
     *     lr (float): learning rate / SGD step size
     *     batch (int): SGD minibatch size
     *
     * Returns:
     *     (None)
     */

    /// BEGIN YOUR CODE
    // Temporary buffers reused across minibatches.
    float *logits = new float[batch * k];   // softmax probabilities for a batch
    float *grad = new float[n * k];         // gradient accumulator for theta

    for (size_t start = 0; start < m; start += batch) {
        size_t cur = std::min(batch, m - start);  // handle a ragged last batch
        const float *Xb = X + start * n;
        const unsigned char *yb = y + start;

        // logits = Xb @ theta, then row-wise softmax.
        for (size_t i = 0; i < cur; i++) {
            float row_max = -1e30f;
            for (size_t j = 0; j < k; j++) {
                float s = 0.0f;
                for (size_t l = 0; l < n; l++) {
                    s += Xb[i * n + l] * theta[l * k + j];
                }
                logits[i * k + j] = s;
                if (s > row_max) row_max = s;
            }
            float denom = 0.0f;
            for (size_t j = 0; j < k; j++) {
                float e = std::exp(logits[i * k + j] - row_max);
                logits[i * k + j] = e;
                denom += e;
            }
            for (size_t j = 0; j < k; j++) {
                logits[i * k + j] /= denom;
            }
            // Subtract the one-hot label -> (softmax - I_y).
            logits[i * k + yb[i]] -= 1.0f;
        }

        // grad = Xb^T @ (softmax - I_y) / cur.
        for (size_t l = 0; l < n; l++) {
            for (size_t j = 0; j < k; j++) {
                float s = 0.0f;
                for (size_t i = 0; i < cur; i++) {
                    s += Xb[i * n + l] * logits[i * k + j];
                }
                grad[l * k + j] = s / static_cast<float>(cur);
            }
        }

        // SGD step: theta -= lr * grad.
        for (size_t idx = 0; idx < n * k; idx++) {
            theta[idx] -= lr * grad[idx];
        }
    }

    delete[] logits;
    delete[] grad;
    /// END YOUR CODE
}


/**
 * This is the pybind11 code that wraps the function above.  It's only role is
 * wrap the function above in a Python module, and you do not need to make any
 * edits to the code
 */
PYBIND11_MODULE(simple_ml_ext, m) {
    m.def("softmax_regression_epoch_cpp",
    	[](py::array_t<float, py::array::c_style> X,
           py::array_t<unsigned char, py::array::c_style> y,
           py::array_t<float, py::array::c_style> theta,
           float lr,
           int batch) {
        softmax_regression_epoch_cpp(
        	static_cast<const float*>(X.request().ptr),
            static_cast<const unsigned char*>(y.request().ptr),
            static_cast<float*>(theta.request().ptr),
            X.request().shape[0],
            X.request().shape[1],
            theta.request().shape[1],
            lr,
            batch
           );
    },
    py::arg("X"), py::arg("y"), py::arg("theta"),
    py::arg("lr"), py::arg("batch"));
}
