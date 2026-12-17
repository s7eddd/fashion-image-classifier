"""Download and read Fashion-MNIST (IDX format)."""
import gzip
import os
import urllib.request

import numpy as np

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
FILES = {
    "x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz",
}


def read_idx(raw):
    """Parse an IDX file: magic number, dimension sizes, then uint8 data."""
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load(data_dir, base_url):
    os.makedirs(data_dir, exist_ok=True)
    out = {}
    for key, fname in FILES.items():
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            urllib.request.urlretrieve(base_url + fname, path)
        with gzip.open(path, "rb") as f:
            out[key] = read_idx(f.read())
    return out


def train_val_split(x, y, val_size, random_state=42):
    """Stratified split so every class appears equally in validation."""
    rng = np.random.default_rng(random_state)
    val_idx = []
    per_class = val_size // len(np.unique(y))
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        val_idx.extend(rng.choice(idx, per_class, replace=False))
    mask = np.zeros(len(y), bool)
    mask[val_idx] = True
    return x[~mask], y[~mask], x[mask], y[mask]
