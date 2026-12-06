"""Index vectoriel minimal (cosinus sur vecteurs normalisés), sauvegardable sur disque."""
import json
from pathlib import Path
import numpy as np


class VectorStore:
    def __init__(self):
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.meta = []

    def add(self, vectors, metas):
        vectors = np.asarray(vectors, dtype=np.float32)
        self.vectors = vectors if self.vectors.size == 0 else np.vstack([self.vectors, vectors])
        self.meta += list(metas)

    def search(self, query_vec, k: int = 3):
        if not self.meta:
            return []
        scores = self.vectors @ np.asarray(query_vec, dtype=np.float32)
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), self.meta[i]) for i in top]

    def save(self, directory):
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        d = Path(directory); s = cls()
        s.vectors = np.load(d / "vectors.npy")
        s.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        return s
