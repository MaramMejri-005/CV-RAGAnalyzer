from pathlib import Path
import pdfplumber
from docx import Document


class ParsingError(Exception):
    pass


def _clean(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\r", "").split("\n")]
    out, prev_blank = [], False
    for line in lines:
        blank = not line
        if blank and prev_blank:
            continue
        out.append(line)
        prev_blank = blank
    return "\n".join(out).strip()


def extract_text(source) -> str:
    """source : chemin (str/Path) ou fichier uploadé (ex. Streamlit) avec un attribut .name"""
    if isinstance(source, Path):
        source = str(source)
    name = str(getattr(source, "name", source)).lower()

    if name.endswith(".pdf"):
        with pdfplumber.open(source) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif name.endswith(".docx"):
        text = "\n".join(p.text for p in Document(source).paragraphs)
    elif name.endswith(".txt"):
        if hasattr(source, "read"):
            raw = source.read()
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        else:
            text = Path(source).read_text(encoding="utf-8")
    else:
        raise ParsingError(f"Format non supporté : {name}")

    text = _clean(text)
    if len(text) < 50:
        raise ParsingError("Texte vide ou trop court (PDF scanné en image ?)")
    return text