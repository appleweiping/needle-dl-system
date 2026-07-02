"""Build the hw0 C++ softmax-regression extension.

Usage (from the hw0 directory):
    python setup.py build_ext --inplace

Produces `src/simple_ml_ext.*.pyd` (Windows) / `.so` (Linux/macOS) which the
tests import as `simple_ml_ext`. Requires pybind11 and a C++ compiler
(MSVC on Windows, g++/clang elsewhere).
"""
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "simple_ml_ext",
        ["src/simple_ml_ext.cpp"],
        cxx_std=11,
    ),
]

setup(
    name="simple_ml_ext",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
