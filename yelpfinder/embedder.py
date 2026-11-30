"""
Text -> 384-d unit vectors.

Two interchangeable back-ends (same dimension so the schema is fixed):
  * 'minilm' : sentence-transformers/all-MiniLM-L6-v2 (pre-trained, default
               when the package + model download are available)
  * 'lsa'    : TF-IDF (1-2 grams) + TruncatedSVD(384) fitted on the review
               corpus (classic Latent Semantic Analysis). Fully offline and
               deterministic; used when the model cannot be downloaded.
The model name is stored in embedding_model so query-time and index-time
embeddings can never be silently mixed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

DIM = 384
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MINILM_NAME = "all-MiniLM-L6-v2"
LSA_NAME = "lsa-tfidf-svd-384"


class MiniLMEmbedder:
    name = MINILM_NAME

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(f"sentence-transformers/{MINILM_NAME}")

    def fit(self, texts):  # pre-trained: nothing to fit
        return self

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 5000).astype(np.float32)


class LSAEmbedder:
    name = LSA_NAME
    path = MODELS_DIR / "lsa.joblib"

    def __init__(self):
        self.pipe = None
        if self.path.exists():
            import joblib
            self.pipe = joblib.load(self.path)

    def fit(self, texts: Sequence[str]):
        import joblib
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60_000,
                            sublinear_tf=True, stop_words="english"),
            TruncatedSVD(n_components=DIM, random_state=341),
        )
        self.pipe.fit(list(texts))
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(self.pipe, self.path)
        return self

    def encode(self, texts: Sequence[str], batch_size: int = 0) -> np.ndarray:
        if self.pipe is None:
            raise RuntimeError("LSA model not fitted: run etl/embed_reviews.py --model lsa first")
        v = self.pipe.transform(list(texts)).astype(np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return v / n


def get_embedder(name: str):
    name = name.lower()
    if name in ("minilm", MINILM_NAME.lower()):
        return MiniLMEmbedder()
    if name in ("lsa", LSA_NAME):
        return LSAEmbedder()
    raise ValueError(f"unknown embedder {name!r}")
