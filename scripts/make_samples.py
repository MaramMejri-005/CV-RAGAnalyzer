from pathlib import Path
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

SAMPLES = Path("data/samples")


def to_docx(txt: Path):
    doc = Document()
    for line in txt.read_text(encoding="utf-8").splitlines():
        doc.add_paragraph(line)
    doc.save(txt.with_suffix(".docx"))


def to_pdf(txt: Path):
    c = canvas.Canvas(str(txt.with_suffix(".pdf")), pagesize=A4)
    c.setFont("Helvetica", 10)
    y = 800
    for line in txt.read_text(encoding="utf-8").splitlines():
        c.drawString(50, y, line)
        y -= 16
        if y < 50:
            c.showPage()
            c.setFont("Helvetica", 10)
            y = 800
    c.save()


if __name__ == "__main__":
    for txt in SAMPLES.glob("cv_*.txt"):
        to_docx(txt)
        to_pdf(txt)
        print("Généré :", txt.stem)