"""vindex: the NumPy fallback must return exactly what FAISS would."""
import numpy as np
import pytest

import vindex


def _data():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(15, 384)).astype("float32"); v /= np.linalg.norm(v, axis=1, keepdims=True)
    q = rng.normal(size=(4, 384)).astype("float32"); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return v, q


def test_numpy_index_basics():
    v, q = _data()
    ix = vindex.NumpyFlatIP(384); ix.add(v)
    s, i = ix.search(q, k=3)
    assert ix.ntotal == 15 and s.shape == i.shape == (4, 3)
    assert (np.diff(s, axis=1) <= 1e-7).all()                      # sorted best-first
    assert i[0, 0] == int(np.argmax(q[0] @ v.T))


def test_numpy_matches_faiss():
    faiss = pytest.importorskip("faiss")
    v, q = _data()
    a = faiss.IndexFlatIP(384); a.add(v)
    b = vindex.NumpyFlatIP(384); b.add(v)
    (sa, ia), (sb, ib) = a.search(q, 5), b.search(q, 5)
    assert (ia == ib).all() and np.allclose(sa, sb, atol=1e-5)


def test_backend_can_be_forced(monkeypatch):
    monkeypatch.setenv("VINDEX_BACKEND", "numpy")
    assert vindex.backend_name() == "NumPy" and isinstance(vindex.flat_ip_index(8), vindex.NumpyFlatIP)
