"""Découpe un CV en chunks par section."""
import re
from dataclasses import dataclass, asdict

SECTIONS = {
    "profil": r"profil|r[ée]sum[ée]|summary|about(?: me)?|[àa] propos",
    "experience": r"exp[ée]riences?(?: professionnelles?)?|work experience|professional experience",
    "formation": r"formations?|[ée]ducation|[ée]tudes|studies",
    "competences": r"comp[ée]tences?(?: techniques?)?|skills|technologies|outils|tools",
    "projets": r"projets?|projects?",
    "langues": r"langues?|languages?",
    "certifications": r"certifications?|certificats?",
}
_HEADING = {name: re.compile(rf"(?:{pat})\s*:?", re.I) for name, pat in SECTIONS.items()}


@dataclass
class Chunk:
    doc_id: str
    section: str
    idx: int
    text: str

    def to_dict(self):
        return asdict(self)


def _heading_of(line: str):
    s = line.strip().strip("#*_-=• ").strip()
    if not s or len(s) > 40:
        return None
    for name, rx in _HEADING.items():
        if rx.fullmatch(s):
            return name
    return None


def split_sections(text: str):
    """Retourne [(section, corps)] ; le texte avant le premier titre devient « entete »."""
    out, current, buf = [], "entete", []
    for line in text.splitlines():
        h = _heading_of(line)
        if h:
            if "".join(buf).strip():
                out.append((current, "\n".join(buf).strip()))
            current, buf = h, []
        else:
            buf.append(line)
    if "".join(buf).strip():
        out.append((current, "\n".join(buf).strip()))
    return out


def _windows(words, size, overlap):
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        yield words[start:start + size]
        if start + size >= len(words):
            break


def _pack(body: str, max_words: int, overlap: int):
    """Regroupe les paragraphes jusqu'à max_words ; fenêtre glissante si un paragraphe est trop long."""
    pieces, cur, cur_n = [], [], 0
    for para in re.split(r"\n\s*\n", body):
        words = para.split()
        if not words:
            continue
        if len(words) > max_words:
            if cur:
                pieces.append(" ".join(cur)); cur, cur_n = [], 0
            pieces += [" ".join(w) for w in _windows(words, max_words, overlap)]
        elif cur_n + len(words) > max_words:
            pieces.append(" ".join(cur)); cur, cur_n = words[:], len(words)
        else:
            cur += words; cur_n += len(words)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_cv(text: str, doc_id: str = "cv", max_words: int = 120, overlap: int = 25):
    chunks, idx = [], 0
    for section, body in split_sections(text):
        for piece in _pack(body, max_words, overlap):
            chunks.append(Chunk(doc_id, section, idx, f"[{section}] {piece}"))
            idx += 1
    return chunks
