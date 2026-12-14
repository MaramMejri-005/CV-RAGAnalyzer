
from pathlib import Path
import pytest
from src.parser import extract_text, ParsingError

SAMPLES = Path("data/samples")


@pytest.mark.parametrize("ext", [".txt", ".pdf", ".docx"])
def test_extraction_contient_les_sections(ext):
    text = extract_text(SAMPLES / f"cv_sara{ext}")
    assert "Python" in text
    assert "Expérience" in text
    assert "Compétences" in text


def test_format_non_supporte(tmp_path):
    f = tmp_path / "cv.xyz"
    f.write_text("contenu")
    with pytest.raises(ParsingError):
        extract_text(f)


def test_texte_trop_court(tmp_path):
    f = tmp_path / "cv.txt"
    f.write_text("trop court")
    with pytest.raises(ParsingError):
        extract_text(f)


# Display the extracted text from the TXT CV
def test_afficher_resultat_parser():
    cv_path = SAMPLES / "cv_sara.txt"

    text = extract_text(cv_path)

    print("\nTEXTE EXTRAIT DU CV ")
    print(text)

    print("\nINFORMATIONS")
    print("Type :", type(text))
    print("Nombre de caractères :", len(text))

    assert isinstance(text, str)
    assert len(text.strip()) > 0
