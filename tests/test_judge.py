from rag import judge
from rag.llm import LLMError
from rag.scoring import global_score

CV_LINE = "[competences] Python, SQL, Docker (bases)"
ITEMS = [
    {"text": "Python", "type": "must", "evidence": [{"score": 0.8, "section": "competences", "text": CV_LINE}]},
    {"text": "Docker", "type": "nice", "evidence": [{"score": 0.4, "section": "competences", "text": CV_LINE}]},
    {"text": "AWS", "type": "nice", "evidence": [{"score": 0.1, "section": "experience", "text": "[experience] API REST"}]},
]


def test_weighted_score():
    r = [{"type": "must", "verdict": "covered"},
         {"type": "nice", "verdict": "covered"},
         {"type": "nice", "verdict": "missing"}]
    assert global_score(r) == 75          # (2 + 1 + 0) / 4


def test_score_edge_cases():
    assert global_score([]) == 0
    assert global_score([{"type": "must", "verdict": "covered"}]) == 100
    assert global_score([{"type": "must", "verdict": "missing"}]) == 0


def test_llm_judgement_and_quote_verification(monkeypatch):
    fake = {"results": [
        {"id": 0, "verdict": "covered", "evidence": "Python, SQL, Docker (bases)", "comment": "ok"},
        {"id": 1, "verdict": "partial", "evidence": "Docker avancé", "comment": "niveau bases"},
        {"id": 2, "verdict": "missing", "evidence": "", "comment": "aucune preuve"},
    ]}
    monkeypatch.setattr(judge, "ask_json", lambda s, u: fake)
    res = judge.judge_requirements(ITEMS)
    assert [r["verdict"] for r in res] == ["covered", "partial", "missing"]
    assert res[0]["verified"] is True
    assert res[1]["verified"] is False    # invented quote: not present in the CV
    assert all(r["method"] == "llm" for r in res)


def test_fallback_to_similarity_score_when_llm_unavailable(monkeypatch):
    def boom(s, u):
        raise LLMError("quota")
    monkeypatch.setattr(judge, "ask_json", boom)
    res = judge.judge_requirements(ITEMS)
    assert [r["verdict"] for r in res] == ["covered", "partial", "missing"]
    assert all(r["method"] == "score" for r in res)


def test_invalid_verdict_or_missing_id_uses_fallback(monkeypatch):
    fake = {"results": [{"id": 0, "verdict": "bizarre", "evidence": ""}]}
    monkeypatch.setattr(judge, "ask_json", lambda s, u: fake)
    res = judge.judge_requirements(ITEMS)
    assert all(r["method"] == "score" for r in res)
