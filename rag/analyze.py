"""Full pipeline: CV + job offer -> score, verdicts and evidence."""
import argparse

from src.parser import extract_text

from .extractor import get_requirements
from .judge import judge_requirements
from .retriever import build_store, evidence_for_requirements
from .scoring import global_score

LABEL = {"covered": "COUVERT", "partial": "PARTIEL", "missing": "ABSENT"}


def analyze(cv_text: str, offer_text: str, embedder, k: int = 2) -> dict:
    """Run the whole RAG pipeline and return {"score": int, "results": list[dict]}."""
    # 1. Extract the requirements from the offer (LLM, with fallback)
    reqs = get_requirements(offer_text)
    if not reqs:
        raise ValueError("Aucune exigence trouvée dans l'offre.")
    # 2. Index the CV chunks in the vector store
    store = build_store(cv_text, embedder)
    # 3. Retrieve the k best CV excerpts for each requirement
    items = evidence_for_requirements(reqs, store, embedder, k)
    # 4. Judge each requirement against its excerpts, then compute the global score
    results = judge_requirements(items)
    return {"score": global_score(results), "results": results}


def print_report(report: dict) -> None:
    """Print the score and the verdict of each requirement."""
    print(f"\nCompatibility score : {report['score']} / 100\n")
    for r in report["results"]:
        print(f"[{LABEL[r['verdict']]:7}] ({r['type']}) {r['text']}")
        if r["quote"]:
            warn = "" if r["verified"] else "   (citation non retrouvée dans le CV)"
            print(f"           preuve : « {r['quote']} »{warn}")
        if r["comment"]:
            print(f"           {r['comment']}")
        if r["method"] == "score":
            print("           (estimation sans LLM, d'après la similarité)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyse la compatibilité entre un CV et une offre")
    ap.add_argument("cv")
    ap.add_argument("offer")
    ap.add_argument("-k", type=int, default=2, help="nombre de Evidence per requirement")
    ap.add_argument("--offline", action="store_true",
                    help="embedder à hachage (sans téléchargement de modèle ; le LLM reste utilisé)")
    a = ap.parse_args()
    # --offline only swaps the embedder; the LLM calls are unchanged
    if a.offline:
        from .embedder import HashingEmbedder as Emb
    else:
        from .embedder import Embedder as Emb
    print_report(analyze(extract_text(a.cv), extract_text(a.offer), Emb(), a.k))


if __name__ == "__main__":
    main()
