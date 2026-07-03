"""Download the datasets used by the needle test suites and apps.

Datasets are intentionally *not* committed to the repo (see .gitignore). Run
this script once to populate `data/` (and per-hw `data/` copies for hw0-hw2,
which load MNIST via a relative `data/` path).

Usage:
    python scripts/download_data.py

Downloads:
    * MNIST (hw0, hw1, hw2)  -- from the tensorflow public mirror
    * CIFAR-10 (hw4 conv)    -- optional, pass --cifar
    * Penn Treebank (hw4 rnn)-- optional, pass --ptb

Everything is CPU-scale and small.
"""
import argparse
import gzip
import os
import shutil
import sys
import tarfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

MNIST_FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]
# Public mirror of the LeCun MNIST files.
MNIST_BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def _fetch(url, dest):
    if os.path.exists(dest):
        print(f"  [skip] {os.path.basename(dest)} already present")
        return
    print(f"  [get ] {url}")
    urllib.request.urlretrieve(url, dest)


def download_mnist():
    print("MNIST -> data/")
    os.makedirs(DATA, exist_ok=True)
    for f in MNIST_FILES:
        _fetch(MNIST_BASE + f, os.path.join(DATA, f))
    # hw0/hw1/hw2 load MNIST via a relative ./data path, so mirror the files.
    for hw in ("hw0", "hw1", "hw2"):
        hwdata = os.path.join(ROOT, hw, "data")
        os.makedirs(hwdata, exist_ok=True)
        for f in MNIST_FILES:
            src = os.path.join(DATA, f)
            dst = os.path.join(hwdata, f)
            if not os.path.exists(dst):
                shutil.copy(src, dst)
    print("  MNIST ready.")


def download_cifar():
    print("CIFAR-10 -> data/cifar-10-batches-py/")
    os.makedirs(DATA, exist_ok=True)
    tgz = os.path.join(DATA, "cifar-10-python.tar.gz")
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    _fetch(url, tgz)
    if not os.path.exists(os.path.join(DATA, "cifar-10-batches-py")):
        print("  extracting CIFAR-10 ...")
        with tarfile.open(tgz) as t:
            t.extractall(DATA)
    print("  CIFAR-10 ready.")


def download_ptb():
    print("Penn Treebank -> data/ptb/")
    ptb = os.path.join(DATA, "ptb")
    os.makedirs(ptb, exist_ok=True)
    base = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/"
    for split in ("ptb.train.txt", "ptb.valid.txt", "ptb.test.txt"):
        _fetch(base + split, os.path.join(ptb, split))
    # needle's Corpus expects train.txt / valid.txt / test.txt.
    for src, dst in (("ptb.train.txt", "train.txt"),
                     ("ptb.valid.txt", "valid.txt"),
                     ("ptb.test.txt", "test.txt")):
        s, d = os.path.join(ptb, src), os.path.join(ptb, dst)
        if os.path.exists(s) and not os.path.exists(d):
            shutil.copy(s, d)
    print("  PTB ready.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", action="store_true", help="also download CIFAR-10")
    ap.add_argument("--ptb", action="store_true", help="also download Penn Treebank")
    args = ap.parse_args()
    download_mnist()
    if args.cifar:
        download_cifar()
    if args.ptb:
        download_ptb()
    print("Done.")
