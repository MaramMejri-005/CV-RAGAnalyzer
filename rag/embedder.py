"""Embeddings : modèle multilingue (FR/EN) pour la prod, embedder à hachage pour tests hors-ligne."""
import re
import unicodedata
import zlib
import numpy as np

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer  # import tardif : dépendance lourde
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        v = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)
    


class HashingEmbedder:
    """Sac de mots haché (sans dépendance, déterministe). Pour tests et démo hors-ligne uniquement."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    @staticmethod
    def _tokens(text):
        t = unicodedata.normalize("NFKD", text.lower())
        t = "".join(c for c in t if not unicodedata.combining(c))
        return re.findall(r"[a-z0-9+#.]+", t)

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in self._tokens(text):
                h = zlib.crc32(tok.encode())
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)
