
from rag import judge
from rag.llm import LLMError
from rag.scoring import global_score

CV_LINE = "[competences] Python, SQL, Docker (bases)"

ITEMS = [
    {"text": "Python", "type": "must",
     "evidence": [{"score": 0.8, "section": "competences", "text": CV_LINE}]},
    {"text": "Docker", "type": "nice",
     "evidence": [{"score": 0.4, "section": "competences", "text": CV_LINE}]},
    {"text": "AWS", "type": "nice",
     "evidence": [{"score": 0.1, "section": "experience", "text": "[experience] API REST"}]},
]


def test_fallback_to_similarity_score_when_llm_unavailable(monkeypatch):
    def boom(s, u):
        raise LLMError("quota")

    monkeypatch.setattr(judge, "ask_json", boom)

    res = judge.judge_requirements(ITEMS)

    print("\n=== Résultats du fallback ===")
    for r in res:
        best = max((ev["score"] for ev in r["evidence"]), default=0.0)
        print(r["text"], "| Score:", best,
              "| Verdict:", r["verdict"],
              "| Méthode:", r["method"])

    assert [r["verdict"] for r in res] == [
        "covered", "partial", "missing"
    ]
    assert all(r["method"] == "score" for r in res)
