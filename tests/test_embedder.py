"""The ONNX embedder that replaced sentence-transformers/PyTorch."""
import numpy as np
import pytest

from embedder import OnnxEmbedder


@pytest.fixture(scope="module")
def emb():
    return OnnxEmbedder()


def test_shape_dtype_and_unit_length(emb):
    v = emb.encode(["hello world", "Fed holds rates at 5.25%", "x" * 5000])   # last one is truncated, not an error
    assert v.shape == (3, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_single_string_and_empty_batch(emb):
    assert emb.encode("one sentence").shape == (384,)
    assert emb.encode([]).shape == (0, 384)


def test_deterministic_and_batch_independent(emb):
    a = emb.encode(["interest rates"])[0]
    b = emb.encode(["interest rates", "a much longer sentence that forces padding in the batch"])[0]
    assert np.allclose(a, b, atol=1e-5)   # padding must not change a sentence's vector


def test_semantics(emb):
    q, near, far = emb.encode(["What did the Fed do with interest rates?",
                               "Fed holds rates at 5.25%; bond yield curve un-inverts",
                               "NASA announces the Artemis III crew"])
    assert q @ near > 0.5 > q @ far


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        OnnxEmbedder(model_dir=tmp_path)
