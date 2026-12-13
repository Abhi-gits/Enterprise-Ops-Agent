import argparse
from ingestion.document_loader import load_documents, chunk_documents
from ingestion.vector_store import KnowledgeStore
from config import BASE_DIR

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', default=str(BASE_DIR / 'data' / 'sample_documents'))
    args = parser.parse_args()
    records = load_documents(args.folder)
    chunks = chunk_documents(records)
    count = KnowledgeStore().add(chunks)
    print(f'Indexed {count} chunks from {len(records)} document pages/records')
