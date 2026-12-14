"""Extraction des exigences d'une offre : LLM, avec repli sans LLM."""
import sys

from .llm import LLMError, ask_json
from .retriever import split_requirements

MAX_REQS = 12

SYSTEM = """Tu es recruteur. Extrais de l'offre les EXIGENCES vérifiables sur un CV
(compétences, outils, diplôme, années d'expérience, langues).
Ignore les missions, les avantages et la présentation de l'entreprise.
Garde la langue originale de l'offre pour chaque exigence (français ou anglais). Ne traduis pas
Réponds uniquement en JSON : {"requirements":[{"text":"...","type":"must|nice"}]}
- "must" = obligatoire ; "nice" = un plus, apprécié, notions.
- 12 exigences maximum, courtes, une seule compétence par exigence."""
def get_requirements(offer_text: str) -> list[dict]:
    try:
        data = ask_json(SYSTEM, offer_text)
        items = data.get("requirements", []) if isinstance(data, dict) else []
        reqs = []
        for r in items:
            if isinstance(r, dict) and str(r.get("text", "")).strip():
                kind = r.get("type") if r.get("type") in ("must", "nice") else "must"
                reqs.append({"text": str(r["text"]).strip(), "type": kind})
        if reqs:
            return reqs[:MAX_REQS]
    except LLMError as e:
        print(f"[avertissement] LLM indisponible ({e}) : repli sans LLM", file=sys.stderr)
    return [{"text": t, "type": "must"} for t in split_requirements(offer_text)]
