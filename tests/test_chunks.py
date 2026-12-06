from rag.chunker import chunk_cv, split_sections
from rag.embedder import HashingEmbedder
from rag.retriever import build_store, evidence_for_offer, split_requirements
from rag.store import VectorStore

CV = """Sara Ben Ali
sara@example.com

Profil
Développeuse backend, passionnée par les API et la data.

Expériences professionnelles
Développeuse Python chez Acme (2023-2025)
Conception d'APIs FastAPI, tests pytest, déploiement Docker.

Compétences
Python, FastAPI, Docker, SQL, Git

Formation
Licence en informatique, ISIMM
"""

OFFER = """Profil recherché:
- Maîtrise de Python et FastAPI
- Connaissance de Docker
- Licence en informatique
"""


def test_sections_detected():
    names = [s for s, _ in split_sections(CV)]
    assert names == ["entete", "profil", "experience", "competences", "formation"]


def test_chunks_are_tagged_and_indexed():
    chunks = chunk_cv(CV, "sara")
    assert [c.idx for c in chunks] == list(range(len(chunks)))
    assert all(c.text.startswith("[") and c.doc_id == "sara" for c in chunks)


def test_long_section_is_windowed():
    long_cv = "Compétences\n" + " ".join(f"mot{i}" for i in range(300))
    assert len(chunk_cv(long_cv, max_words=100, overlap=20)) >= 3


def test_requirements_skip_headings():
    assert split_requirements(OFFER) == ["Maîtrise de Python et FastAPI", "Connaissance de Docker", "Licence en informatique"]


def test_evidence_points_to_right_section(tmp_path):
    emb = HashingEmbedder()
    store = build_store(CV, emb, "sara")
    res = {r["requirement"]: r for r in evidence_for_offer(OFFER, store, emb, k=2)}
    assert any(e["section"] in ("experience", "competences") for e in res["Connaissance de Docker"]["evidence"])
    assert res["Licence en informatique"]["evidence"][0]["section"] == "formation"


def test_store_roundtrip(tmp_path):
    emb = HashingEmbedder()
    store = build_store(CV, emb)
    store.save(tmp_path / "idx")
    again = VectorStore.load(tmp_path / "idx")
    q = emb.encode(["FastAPI"])[0]
    assert store.search(q, 1) == again.search(q, 1)
