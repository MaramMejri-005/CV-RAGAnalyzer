"""Streamlit UI for the CV / job offer analyzer."""

from collections import Counter
from pathlib import Path

import streamlit as st

from rag.analyze import analyze
from src.parser import ParsingError, extract_text

SAMPLES = Path("data/samples")

LABEL = {
    "covered": "Couvert",
    "partial": "Partiel",
    "missing": "Absent streamlit run app.py"
}

st.set_page_config(
    page_title="CV RAG Analyzer",
    layout="wide"
)


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def load_embedder(fast_mode: bool):
    """Load the embedder once and reuse it across reruns."""
    if fast_mode:
        from rag.embedder import HashingEmbedder
        return HashingEmbedder()

    from rag.embedder import Embedder
    return Embedder()


def run_analysis(cv_file, offer_text, use_samples, fast_mode, k):
    """Parse inputs and run the analysis."""
    try:
        if use_samples:
            cv_text = extract_text(SAMPLES / "cv_sara.pdf")
            offer = extract_text(SAMPLES / "offre_python_junior.txt")
        else:
            if cv_file is None or not offer_text.strip():
                st.warning(
                    "Ajoute un CV et une offre, ou coche "
                    "« Utiliser les exemples »."
                )
                return None

            cv_text = extract_text(cv_file)
            offer = offer_text

        with st.spinner("Analyse en cours..."):
            return analyze(
                cv_text,
                offer,
                load_embedder(fast_mode),
                k
            )

    except ParsingError as e:
        st.error(f"Lecture du fichier impossible : {e}")

    except ValueError as e:
        st.error(str(e))

    except Exception as e:
        st.error(f"Erreur inattendue : {e}")

    return None


def show_report(report: dict) -> None:
    """Display the score, summary and detailed results."""

    results = report["results"]
    score = report["score"]

    counts = Counter(r["verdict"] for r in results)

    missing_must = [
        r["text"]
        for r in results
        if r["type"] == "must" and r["verdict"] == "missing"
    ]

    st.subheader("Résultat")

    if any(r["method"] == "score" for r in results):
        st.warning(
            "Le LLM n'a pas répondu pour tout ou partie du jugement. "
            "Certains verdicts sont de simples estimations basées "
            "sur la similarité."
        )

    c1, c2, c3 = st.columns(3)

    c1.metric("Score de compatibilité", f"{score} %")
    c2.metric(
        "Exigences couvertes",
        f"{counts['covered']} / {len(results)}"
    )
    c3.metric(
        "Obligatoires absentes",
        len(missing_must)
    )

    st.progress(score / 100)

    if missing_must:
        st.warning(
            "Exigences obligatoires non trouvées : "
            + ", ".join(missing_must)
        )

    st.subheader("Détail des exigences")

    for r in results:

        kind = (
            "obligatoire"
            if r["type"] == "must"
            else "un plus"
        )

        title = (
            f"{r['text']} — "
            f"{LABEL[r['verdict']]} "
            f"({kind})"
        )

        with st.expander(
            title,
            expanded=r["verdict"] != "covered"
        ):

            if r["comment"]:
                st.write(r["comment"])

            if r["quote"]:
                st.markdown(f"> {r['quote']}")

                if not r["verified"]:
                    st.caption(
                        "Citation non retrouvée dans le CV : "
                        "à vérifier."
                    )

            if r["method"] == "score":
                st.caption(
                    "Estimation sans LLM (basée sur la similarité)."
                )

            st.caption("Passages du CV retrouvés :")

            for ev in r["evidence"]:
                st.caption(
                    f"[{ev['section']}] "
                    f"Similarité : {ev['score']:.2f} — "
                    f"{ev['text'][:200]}"
                )


# Main application
st.title("CV RAG Analyzer")

st.write(
    "Compare un CV à une offre d'emploi. "
    "Chaque verdict est justifié par un passage du CV."
)

st.caption(
    "Le texte est envoyé à l'API Gemini. "
    "Utilise des CV fictifs pour tester."
)


# Sidebar options
with st.sidebar:

    st.header("Options")

    fast_mode = st.checkbox(
        "Mode rapide (embeddings simplifiés)",
        value=False,
        help=(
            "Aucun téléchargement de modèle, mais les preuves "
            "retrouvées sont moins précises."
        )
    )

    k = st.slider(
        "Preuves par exigence",
        min_value=1,
        max_value=4,
        value=2
    )

    use_samples = st.checkbox(
        "Utiliser les exemples fournis",
        value=False
    )


# Input section
col_cv, col_offer = st.columns(2)

with col_cv:

    cv_file = st.file_uploader(
        "CV (PDF, DOCX ou TXT)",
        type=["pdf", "docx", "txt"]
    )

with col_offer:

    offer_text = st.text_area(
        "Offre d'emploi",
        height=250
    )


# Analysis button
if st.button("Analyser", type="primary"):

    report = run_analysis(
        cv_file,
        offer_text,
        use_samples,
        fast_mode,
        k
    )

    if report:
        show_report(report)
