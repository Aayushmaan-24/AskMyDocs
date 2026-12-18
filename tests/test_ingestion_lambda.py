"""Fast checks for the LangChain chunker, citation enforcement and the Lambda chunk builder."""

import os
import sys
from pathlib import Path

os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")  # boto3 client creation at import needs a region
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest_lambda"))

from src.ingestion import chunk_recursive
from src.pipeline import ABSTAIN, enforce_citations, validate_citations


def test_recursive_chunks_overlap():
    words = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_recursive([{"text": words, "source": "a.txt", "page": 3}], target_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 200 and c["page"] == 3 for c in chunks)
    # the previous splitter ignored overlap; consecutive chunks must now share text
    assert chunks[0]["text"].split()[-1] in chunks[1]["text"]


def test_uncited_answer_becomes_abstention():
    cited = "Revenue grew 10% [SOURCE 1]."
    assert enforce_citations(cited, validate_citations(cited, [])) == cited
    partly = "Revenue grew 10% [SOURCE 1]. It was a great year."
    assert enforce_citations(partly, validate_citations(partly, [])) == ABSTAIN


def test_lambda_build_chunks(tmp_path):
    from handler import build_chunks

    doc = tmp_path / "notes.txt"
    doc.write_text("AskMyDocs indexes documents with hybrid retrieval and cites every answer. " * 30)
    chunks = build_chunks(str(doc))
    assert chunks and all(len(c["embedding"]) == 384 and c["source"] == "notes.txt" for c in chunks)
    assert build_chunks(str(tmp_path / "image.png")) is None


def test_pdf_surrogates_are_cleaned(monkeypatch):
    import src.ingestion as ing

    class Page:
        def extract_text(self):
            return "x \ud835\udc00 lone \ud835 end"  # valid pair (math A) + a lone half

    monkeypatch.setattr(ing, "PdfReader", lambda path: type("R", (), {"pages": [Page()]})())
    text = ing.load_pdf("paper.pdf")[0]["text"]
    text.encode("utf-8")  # used to raise UnicodeEncodeError
    assert "\U0001d400" in text and "\ufffd" in text


def test_vector_client_cached_and_rebuild_safe(tmp_path, monkeypatch):
    from src import indexing
    monkeypatch.setattr(indexing, "QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(indexing, "_vector_client", None)
    chunk = lambda i: {"chunk_id": f"c{i}", "text": f"t{i}", "source": "a.pdf", "page": 1, "embedding": [0.1 * (i + 1)] * 384}
    indexing.build_vector_index([chunk(0), chunk(1)])
    client = indexing.load_vector_client()
    assert indexing.load_vector_client() is client  # opened once, reused per query
    # a rebuild in the same process must not hit local Qdrant's folder lock, and queries see the new data
    indexing.build_vector_index([chunk(0)])
    assert client.count(indexing.COLLECTION_NAME).count == 1
    client.close()
