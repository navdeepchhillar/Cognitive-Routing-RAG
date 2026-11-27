"""
embedder.py — all-MiniLM-L6-v2 sentence embeddings on ONNX Runtime (no PyTorch)
--------------------------------------------------------------------------------
Drop-in replacement for `SentenceTransformer("all-MiniLM-L6-v2").encode(...)`:
same model, same mean pooling + L2 normalisation, same 384-dim output, but it
runs on onnxruntime + tokenizers (~60 MB installed) instead of torch (~550 MB),
so the app fits a serverless function (Vercel) and loads in well under a second.

Model files live in models/all-MiniLM-L6-v2/ (exported by Xenova on Hugging Face):
  tokenizer.json and model.onnx (fp32, 90 MB). Measured against the PyTorch model on the
  knowledge base, personas and test prompts: cosine 1.0000, i.e. identical results.
  (The int8 model_quantized.onnx is 23 MB but shifts similarities by up to 0.04, enough to
  flip threshold decisions; set EMBEDDING_ONNX_FILE=model_quantized.onnx only if size matters more.)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence, Union

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "all-MiniLM-L6-v2"
MAX_TOKENS = 256          # same max_seq_length sentence-transformers uses for this model


class OnnxEmbedder:
    def __init__(self, model_dir: Path = MODEL_DIR, onnx_file: str | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx_file = onnx_file or os.getenv("EMBEDDING_ONNX_FILE") or "model.onnx"
        path = model_dir / onnx_file
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: {path} (see howtorun.md, 'Model files')")

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("EMBEDDING_THREADS", "1"))   # tiny model: 1 thread is fastest per request
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.model_file = onnx_file

    def encode(self, texts: Union[str, Sequence[str]], normalize_embeddings: bool = True,
               show_progress_bar: bool = False, **_ignored) -> np.ndarray:
        """Same call shape as SentenceTransformer.encode; returns float32 (n, 384)."""
        single = isinstance(texts, str)
        batch: List[str] = [texts] if single else list(texts)
        if not batch:
            return np.zeros((0, 384), dtype=np.float32)

        enc = self.tokenizer.encode_batch(batch)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)

        token_vecs = self.session.run(None, feed)[0]                     # (n, seq, 384)
        m = mask[..., None].astype(np.float32)
        vecs = (token_vecs * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)   # mean pooling
        if normalize_embeddings:
            vecs = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)
        vecs = vecs.astype(np.float32)
        return vecs[0] if single else vecs
