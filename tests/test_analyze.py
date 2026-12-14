from rag import analyze, extractor, judge
from rag.embedder import HashingEmbedder
from rag.llm import LLMError
from src.parser import extract_text


def test_full_pipeline_offline(monkeypatch):
    def boom(s, u):
        raise LLMError("offline")
    # Force both LLM steps (extraction and judging) onto their fallbacks
    monkeypatch.setattr(extractor, "ask_json", boom)
    monkeypatch.setattr(judge, "ask_json", boom)
    cv = extract_text("data/samples/cv_sara.txt")
    offer = extract_text("data/samples/offre_python_junior.txt")
    report = analyze.analyze(cv, offer, HashingEmbedder())

from pprint import pprint

def test_full_pipeline_offline(monkeypatch):
    def boom(s, u):
        raise LLMError("offline")

    # Désactiver les deux appels LLM
    monkeypatch.setattr(extractor, "ask_json", boom)
    monkeypatch.setattr(judge, "ask_json", boom)

    cv = extract_text("data/samples/cv_sara.txt")
    offer = extract_text("data/samples/offre_python_junior.txt")

    # Exécuter le pipeline complet
    report = analyze.analyze(cv, offer, HashingEmbedder())

    # Afficher le rapport formaté
    print("\n========== RAPPORT FINAL ==========")
    analyze.print_report(report)

    # Afficher toutes les données retournées
    print("\n========== DETAILS DU REPORT ==========")
    pprint(report)

    assert 0 <= report["score"] <= 100
    assert len(report["results"]) > 0

    assert 0 <= report["score"] <= 100
    assert len(report["results"]) > 0
