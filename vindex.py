"""Flat inner-product vector index: FAISS when installed, otherwise an exact NumPy equivalent.

The router (3 persona vectors) and the knowledge base (15 passages) are tiny, so a brute-force
NumPy search returns exactly what FAISS's IndexFlatIP does. Keeping FAISS optional removes ~110 MB
from the Vercel bundle (500 MB limit). Force the NumPy path with VINDEX_BACKEND=numpy.
"""
import os

import numpy as np


class NumpyFlatIP:
    """Drop-in for the subset of faiss.IndexFlatIP this project uses: add / search / ntotal."""

    def __init__(self, dim: int):
        self.d = dim
        self._v = np.zeros((0, dim), dtype="float32")

    @property
    def ntotal(self) -> int:
        return self._v.shape[0]

    def add(self, vecs) -> None:
        self._v = np.vstack([self._v, np.asarray(vecs, dtype="float32")])

    def search(self, queries, k: int):
        sims = np.asarray(queries, dtype="float32") @ self._v.T
        k = min(k, self.ntotal)
        idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx.astype("int64")


def _faiss():
    if os.getenv("VINDEX_BACKEND", "").lower() == "numpy":
        return None
    try:
        import faiss
        return faiss
    except ImportError:
        return None


def flat_ip_index(dim: int):
    f = _faiss()
    return f.IndexFlatIP(dim) if f else NumpyFlatIP(dim)


def backend_name() -> str:
    return "FAISS" if _faiss() else "NumPy"
