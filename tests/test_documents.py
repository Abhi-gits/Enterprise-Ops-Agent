from ingestion.document_loader import load_documents, chunk_documents
from pathlib import Path

def test_load_sample_documents():
    records = load_documents(Path(__file__).resolve().parents[1] / 'data' / 'sample_documents')
    assert len(records) == 4
    assert any('personal laptops' in r['text'].lower() for r in records)

def test_chunk_overlap():
    chunks = chunk_documents([{'source': 'a.txt', 'page': 1, 'text': 'a' * 120}], size=80, overlap=20)
    assert len(chunks) == 2
    assert all(len(c['text']) <= 80 for c in chunks)
