import hashlib
import chromadb
from config import CHROMA_PATH

class KnowledgeStore:
    def __init__(self, path=CHROMA_PATH):
        self.client = chromadb.PersistentClient(path=str(path))
        # Chroma's default local embedding model is downloaded on first use.
        self.collection = self.client.get_or_create_collection('enterprise_knowledge', metadata={'hnsw:space': 'cosine'})

    def add(self, chunks):
        if not chunks:
            return 0
        ids = [hashlib.sha256(f"{c['source']}:{c['page']}:{c['text']}".encode()).hexdigest() for c in chunks]
        self.collection.upsert(ids=ids, documents=[c['text'] for c in chunks],
                               metadatas=[{'source': c['source'], 'page': c['page'], 'chunk': c['chunk']} for c in chunks])
        return len(ids)

    def search(self, query, k=5):
        count = self.collection.count()
        if not count:
            return []
        result = self.collection.query(query_texts=[query], n_results=min(k, count), include=['documents', 'metadatas', 'distances'])
        return [{'id': result['ids'][0][i], 'text': text, 'source': result['metadatas'][0][i]['source'],
                 'page': result['metadatas'][0][i]['page'],
                 'distance': result['distances'][0][i],
                 'relevance': max(0.0, min(1.0, 1.0 - result['distances'][0][i]))}
                for i, text in enumerate(result['documents'][0])]
