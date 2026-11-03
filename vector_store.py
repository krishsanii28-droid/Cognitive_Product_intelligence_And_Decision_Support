"""Semantic embeddings (sentence-transformers) and a FAISS vector index."""
import hashlib
import logging
import os
import threading

import numpy as np

import config

log = logging.getLogger(__name__)


class Embedder:
    """Wraps a sentence-transformers model. Falls back to a hashing vectorizer only if the model
    cannot be loaded (e.g. no internet on first run), and reports that in `backend`."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.backend = None
        self.model = None
        self.dim = 384
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(config.EMBEDDING_MODEL, device='cpu')
            # Long reviews dominate CPU time; the opening 128 tokens carry most of the meaning
            self.model.max_seq_length = min(self.model.max_seq_length, config.EMBED_MAX_TOKENS)
            dim_fn = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
            self.dim = dim_fn()
            self.backend = f'sentence-transformers ({config.EMBEDDING_MODEL.split("/")[-1]})'
        except Exception as e:  # pragma: no cover - only when the model is unavailable
            log.warning('Embedding model unavailable (%s); using hashing fallback.', e)
            from sklearn.feature_extraction.text import HashingVectorizer
            self.model = HashingVectorizer(n_features=self.dim, alternate_sign=False, ngram_range=(1, 2),
                                           stop_words='english')
            self.backend = 'hashing-vectorizer fallback (embedding model could not be loaded)'

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = Embedder()
            return cls._instance

    def encode(self, texts, batch_size=64, progress=None):
        texts = [t if isinstance(t, str) and t.strip() else ' ' for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype='float32')
        if hasattr(self.model, 'encode'):
            out = []
            step = 512
            for i in range(0, len(texts), step):
                out.append(self.model.encode(texts[i:i + step], batch_size=batch_size, normalize_embeddings=True,
                                             show_progress_bar=False, convert_to_numpy=True))
                if progress:
                    progress(min(i + step, len(texts)), len(texts))
            return np.vstack(out).astype('float32')
        vecs = self.model.transform(texts).toarray().astype('float32')
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-9)

    def encode_cached(self, cache_key, texts, progress=None):
        """Encode with an on-disk cache keyed by dataset id + content hash."""
        digest = hashlib.md5(('\x1f'.join(texts) + self.backend + str(config.EMBED_MAX_TOKENS)).encode('utf-8', 'replace')).hexdigest()[:12]
        path = os.path.join(config.CACHE_DIR, f'{cache_key}_emb_{digest}.npy')
        if os.path.exists(path):
            return np.load(path)
        vecs = self.encode(texts, progress=progress)
        np.save(path, vecs)
        return vecs


class VectorStore:
    """FAISS inner-product index over normalised embeddings (= cosine similarity)."""

    def __init__(self, dim):
        import faiss
        self.faiss = faiss
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.docs = []      # metadata dicts aligned with index rows
        self.vectors = None

    def add(self, vectors, docs):
        if len(docs) == 0:
            return
        vectors = np.ascontiguousarray(vectors, dtype='float32')
        self.index.add(vectors)
        self.docs.extend(docs)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def __len__(self):
        return len(self.docs)

    def search(self, query_vec, top_k=10, kinds=None, min_score=0.2):
        if not self.docs:
            return []
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype='float32')
        # Over-fetch when filtering by kind
        k = min(len(self.docs), top_k * (8 if kinds else 1))
        scores, idx = self.index.search(q, k)
        results = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0 or s < min_score:
                continue
            doc = self.docs[i]
            if kinds and doc['kind'] not in kinds:
                continue
            results.append({**doc, 'score': float(s)})
            if len(results) >= top_k:
                break
        return results
