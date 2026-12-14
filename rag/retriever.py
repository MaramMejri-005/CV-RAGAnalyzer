
"""RAG core: retrieve CV passages that support each job offer requirement."""
import argparse
import re
from pathlib import Path

from .chunker import chunk_cv
from .store import VectorStore


def build_store(cv_text: str, embedder, doc_id: str = "cv") -> VectorStore:
    chunks = chunk_cv(cv_text, doc_id)
    # Data minimization: the header (name, e-mail, phone) is never indexed,
    # so it can never be sent to the LLM. Keep everything if nothing else exists.
    chunks = [c for c in chunks if c.section != "entete"] or chunks
    store = VectorStore()
    store.add(embedder.encode([c.text for c in chunks]), [c.to_dict() for c in chunks])
    return store


def split_requirements(offer_text: str):
    reqs = []
    for line in offer_text.splitlines():
        s = re.sub(r"^[\s\-\*•·▪]+|^\d+[\.\)]\s*", "", line).strip()
        if len(s) >= 3 and not s.endswith(":"):
            reqs.append(s)
    return reqs


def evidence_for_offer(offer_text: str, store: VectorStore, embedder, k: int = 2):
    reqs = split_requirements(offer_text)
    qvecs = embedder.encode(reqs)
    return [
        {"requirement": r,
         "evidence": [{"score": round(s, 3), "section": m["section"], "text": m["text"]}
                      for s, m in store.search(q, k)]}
        for r, q in zip(reqs, qvecs)
    ]


def evidence_for_requirements(reqs: list[dict], store: VectorStore, embedder, k: int = 2):
    qvecs = embedder.encode([r["text"] for r in reqs])
    return [
        {**r, "evidence": [{"score": round(s, 3), "section": m["section"], "text": m["text"]}
                           for s, m in store.search(q, k)]}
        for r, q in zip(reqs, qvecs)
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Retrieve CV evidence for each job requirement")
    ap.add_argument("cv")
    ap.add_argument("offer")
    ap.add_argument("-k", type=int, default=2)
    ap.add_argument("--offline", action="store_true", help="Use hashing embeddings without downloading a model")
    a = ap.parse_args()

    if a.offline:
        from .embedder import HashingEmbedder as Emb
    else:
        from .embedder import Embedder as Emb

    emb = Emb()
    st = build_store(Path(a.cv).read_text(encoding="utf-8"), emb)

    for item in evidence_for_offer(Path(a.offer).read_text(encoding="utf-8"), st, emb, a.k):
        print(f"\n {item['requirement']}")
        for ev in item["evidence"]:
            print(f"   {ev['score']:+.2f}  {ev['text'][:110]}")
