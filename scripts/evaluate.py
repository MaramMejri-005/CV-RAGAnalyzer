"""Evaluate the judge on a small hand-labelled set and calibrate the similarity fallback."""
import argparse
import json
from pathlib import Path

from rag.judge import COVERED_MIN, PARTIAL_MIN, judge_requirements
from rag.retriever import build_store, evidence_for_requirements
from src.parser import extract_text

GOLD = Path("data/eval/gold.json")


def predict(best: float, covered_min: float, partial_min: float) -> str:
    """Same rule as the judge fallback, with explicit thresholds."""
    if best >= covered_min:
        return "covered"
    return "partial" if best >= partial_min else "missing"


def load_cases(path: Path = GOLD):
    """Yield (cv name, cv text, requirements, expected verdicts) for every CV of the gold set."""
    gold = json.loads(path.read_text(encoding="utf-8-sig"))
    reqs = [{"text": r["text"], "type": r["type"]} for r in gold["requirements"]]
    for name, cv_path in gold["cvs"].items():
        expected = [r["expected"][name] for r in gold["requirements"]]
        yield name, extract_text(cv_path), reqs, expected


def calibrate(rows: list[tuple[float, str]]) -> None:
    """Show the similarity range of each expected verdict, then grid-search the best fallback thresholds."""
    print("\nSimilarité du meilleur passage, selon le verdict attendu :")
    for label in ("covered", "partial", "missing"):
        s = [x for x, e in rows if e == label]
        if s:
            print(f"  {label:8} min={min(s):.2f}  max={max(s):.2f}  (n={len(s)})")

    grid = [i / 100 for i in range(5, 91, 5)]
    best_acc, best = -1, None
    for cov in grid:
        for par in grid:
            if par >= cov:
                continue
            acc = sum(predict(s, cov, par) == e for s, e in rows)
            if acc > best_acc:
                best_acc, best = acc, (cov, par)
    current = sum(predict(s, COVERED_MIN, PARTIAL_MIN) == e for s, e in rows)
    n = len(rows)
    print(f"\nRepli par similarité, seuils actuels ({COVERED_MIN} / {PARTIAL_MIN}) : {current}/{n}")
    print(f"Meilleurs seuils sur ce jeu : covered >= {best[0]}, partial >= {best[1]} -> {best_acc}/{n}")
    print("(jeu très petit : arrondis les seuils, ne les prends pas comme une vérité)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Évalue le jugement sur le jeu annoté")
    ap.add_argument("--offline", action="store_true",
                    help="embedder à hachage (scores peu représentatifs : à éviter pour calibrer)")
    ap.add_argument("--no-llm", action="store_true", help="évalue seulement le repli par similarité")
    ap.add_argument("-k", type=int, default=2)
    a = ap.parse_args()
    if a.offline:
        from rag.embedder import HashingEmbedder as Emb
    else:
        from rag.embedder import Embedder as Emb
    emb = Emb()

    rows = []   # (best similarity, expected verdict), used for the calibration
    ok = total = quoted = verified = fallback = 0
    for name, cv_text, reqs, expected in load_cases():
        store = build_store(cv_text, emb)
        items = evidence_for_requirements(reqs, store, emb, a.k)
        rows += [(max((ev["score"] for ev in it["evidence"]), default=0.0), exp)
                 for it, exp in zip(items, expected)]
        if a.no_llm:
            continue
        print(f"\n=== {name} ===")
        for res, exp in zip(judge_requirements(items), expected):
            good = res["verdict"] == exp
            ok += good
            total += 1
            fallback += res["method"] == "score"
            if res["quote"]:
                quoted += 1
                verified += res["verified"]
            print(f"{'OK  ' if good else 'FAIL'} {res['text'][:42]:42} "
                  f"attendu={exp:8} obtenu={res['verdict']:8} ({res['method']})")

    if total:
        print(f"\nJugement : {ok}/{total} corrects ({100 * ok // total} %)")
        print(f"Citations retrouvées dans le CV : {verified}/{quoted}")
        if fallback:
            print(f"ATTENTION : {fallback} verdicts viennent du repli (LLM indisponible) : relance plus tard.")
    calibrate(rows)


if __name__ == "__main__":
    main()
