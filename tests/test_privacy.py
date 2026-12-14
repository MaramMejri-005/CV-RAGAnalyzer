from rag.embedder import HashingEmbedder
from rag.retriever import build_store


def test_header_is_not_indexed():
    cv = "Jane Doe\njane@example.com\n\nCompétences\nPython, SQL\n"
    store = build_store(cv, HashingEmbedder())
    assert len(store.meta) > 0
    assert all("jane@example.com" not in m["text"] for m in store.meta)
