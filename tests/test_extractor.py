from rag import extractor
from rag.llm import LLMError

OFFRE = """Missions
- Développer des APIs REST
Profil recherché
- Maîtrise de Python (obligatoire)
- Notions de Docker (un plus)
"""


def test_extraction_normalise_les_types(monkeypatch):
    fake = {"requirements": [
        {"text": "Python", "type": "must"},
        {"text": "Docker", "type": "nice"},
        {"text": "SQL", "type": "bizarre"},
        {"text": "", "type": "must"},
    ]}
    monkeypatch.setattr(extractor, "ask_json", lambda system, user: fake)
    reqs = extractor.get_requirements(OFFRE)
    assert [r["text"] for r in reqs] == ["Python", "Docker", "SQL"]
    assert [r["type"] for r in reqs] == ["must", "nice", "must"]


def test_repli_si_llm_indisponible(monkeypatch):
    def boom(system, user):
        raise LLMError("pas de clé")
    monkeypatch.setattr(extractor, "ask_json", boom)
    reqs = extractor.get_requirements(OFFRE)
    assert len(reqs) > 0
    assert all(r["type"] == "must" for r in reqs)
