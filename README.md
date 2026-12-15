# CV RAG Analyzer

Compare a CV with a job offer and get a **compatibility score**, where every verdict is **backed by a quote from the CV**.
 Works with French and English documents.


## What it does
1. You upload a CV (PDF, DOCX or TXT) and paste a job offer.
2. The app extracts the offer's requirements and tags each one as **must-have** or **nice-to-have**.
3. For each requirement it finds the most relevant passages of the CV and judges it: **covered**, **partial** or **missing**.
4. Each verdict comes with a quote from the CV, and the code checks that the quote really exists in the CV.
5. You get a weighted score from 0 to 100.

## How it works

```mermaid
flowchart LR
    CV["CV file"] --> P["Parse text"] --> C["Chunk by section"] --> E["Embeddings"] --> S[("Vector store")]
    O["Job offer"] --> X["LLM: extract requirements"]
    X --> R["Retrieve top-k CV passages"]
    S --> R
    R --> J["LLM: judge + quote"]
    J --> V["Check the quote exists in the CV"]
    V --> SC["Weighted score"]
```

| Step | What happens | Where |
|---|---|---|
| Parse | PDF / DOCX / TXT to clean text | `src/parser.py` |
| Chunk | Split the CV by section (experience, skills...) into ~120-word passages | `rag/chunker.py` |
| Embed | Multilingual model `paraphrase-multilingual-MiniLM-L12-v2` turns text into vectors | `rag/embedder.py` |
| Retrieve | Cosine similarity over a small NumPy vector store finds the best passages | `rag/store.py`, `rag/retriever.py` |
| Extract | The LLM lists the offer's requirements as JSON (must / nice) | `rag/extractor.py` |
| Judge | One LLM call judges all requirements and quotes the CV | `rag/judge.py` |
| Score | must-have counts x2, nice-to-have x1; covered = 1, partial = 0.5, missing = 0 | `rag/scoring.py` |

**The LLM understands, the code verifies.** The LLM reads the offer and judges the evidence. Everything else (parsing, retrieval, quote checking, scoring) is plain deterministic code.

## Key design choices

- **Evidence, not just a number.** Every verdict shows a CV quote, and quotes that cannot be found in the CV are flagged in the UI.
- **Graceful fallback.** If the LLM is unavailable (quota, server error), the app keeps working with simpler rules and clearly warns that verdicts are estimates.
- **Privacy by design.** The CV header (name, e-mail, phone) is never indexed, so it is never sent to the LLM.
- **Provider-agnostic.** The LLM client uses the OpenAI-compatible API, so Gemini, Groq, Mistral or a local Ollama only need different `.env` values.
- **Simple vector store.** With one CV at a time, a NumPy matrix is enough and easier to understand than a vector database.
- **Few API calls.** One call extracts the requirements and one call judges all of them, which fits free-tier quotas.

## Quick start
Requires Python 3.10+ (developed on 3.13).

```bash
git clone https://github.com/MaramMejri-005/CV-RAGAnalyzer.git
cd CV-RAGAnalyzer
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in:

```
LLM_API_KEY=your_key
LLM_MODEL=a_flash_model_name
```

- Get a free key at [Google AI Studio](https://aistudio.google.com/apikey).
- List the available models with `python -m scripts.list_models`, then check that your choice really answers with `python -m scripts.try_llm`. A model can be listed but unavailable for chat.
- Another OpenAI-compatible provider? Also set `LLM_BASE_URL`.

The first run downloads the embedding model (a few hundred MB).

## Usage

**Web app**

```bash
streamlit run app.py
```

Tick "Utiliser les exemples fournis" to try it with the sample files. The interface and reports are in French.


## Evaluation

The judge was tested on a small hand-labelled set: 2 fake CVs x 7 requirements = 14 judgements (`data/eval/gold.json`).

| Method | Correct verdicts |
|---|---|
| LLM judge | **13 / 14 (92 %)** |
| Similarity only, initial thresholds | 3 / 14 |
| Similarity only, best thresholds found on the same data | 9 / 14 (64 %) |

- Similarity alone cannot tell a partial match ("Docker (bases)") from a full one: the score ranges of covered, partial and missing overlap. This is why the LLM is needed.
- 7 of the 9 quotes given by the LLM were found verbatim in the CV. The other 2 are flagged in the UI for review.
- The set is tiny and the labels are subjective: read these numbers as an indication, not as a benchmark.

```bash
python -m scripts.evaluate
```

## Tests

```bash
python -m pytest -v
```
The test suite runs fully offline: the LLM is replaced by fake answers, so no API key or quota is needed.

## Project structure

```
app.py               Streamlit interface
rag/
  analyze.py         full pipeline + command line
  chunker.py         CV sections and chunks
  embedder.py        embedding models
  store.py           NumPy vector store
  retriever.py       evidence retrieval
  llm.py             LLM client (JSON answers, retries)
  extractor.py       offer requirements extraction
  judge.py           verdicts and quote verification
  scoring.py         weighted score
src/parser.py        PDF / DOCX / TXT reading
scripts/             evaluation, model listing, sample generation
tests/               unit and pipeline tests
data/samples/        fake CVs and job offer
data/eval/gold.json  hand-labelled evaluation set
```

## Limitations

- Scanned PDFs (images) are not supported: there is no OCR.
- Tables in DOCX files are not read, and multi-column PDF layouts can be extracted in the wrong order.
- LLM answers can vary slightly between runs.
- A malicious CV could contain hidden instructions. The prompt tells the model to ignore them, and quote checking limits the damage, but this is not a complete protection.
- On Gemini's free tier, Google may use the submitted text to improve its products. **Use fake or anonymised CVs.**

## Roadmap
- OCR for scanned CVs
- Bigger evaluation set and calibrated fallback thresholds
- Rank several CVs against one offer

## License

MIT, see [LICENSE](LICENSE).

Made by [@MaramMejri-005](https://github.com/MaramMejri-005).
