from pathlib import Path
from rag.extractor import get_requirements

offer = Path("data/samples/offre_python_junior.txt").read_text(encoding="utf-8")
for r in get_requirements(offer):
    print(f"[{r['type']}] {r['text']}")
