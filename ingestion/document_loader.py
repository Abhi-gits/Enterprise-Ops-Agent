from pathlib import Path
from pypdf import PdfReader
from docx import Document

def load_documents(folder):
    records = []
    for path in sorted(Path(folder).rglob('*')):
        if not path.is_file() or path.suffix.lower() not in {'.txt', '.md', '.pdf', '.docx'}:
            continue
        if path.suffix.lower() == '.pdf':
            pages = [(i + 1, page.extract_text() or '') for i, page in enumerate(PdfReader(str(path)).pages)]
        elif path.suffix.lower() == '.docx':
            pages = [(1, '\n'.join(par.text for par in Document(str(path)).paragraphs))]
        else:
            pages = [(1, path.read_text(encoding='utf-8'))]
        for page, text in pages:
            if text.strip():
                records.append({'source': path.name, 'page': page, 'text': text.strip()})
    return records

def chunk_documents(records, size=900, overlap=150):
    if size <= overlap or overlap < 0:
        raise ValueError('size must exceed nonnegative overlap')
    chunks = []
    for record in records:
        text = record['text']
        start = 0
        while start < len(text):
            piece = text[start:start + size]
            chunks.append({**record, 'text': piece, 'chunk': len(chunks)})
            if start + size >= len(text):
                break
            start += size - overlap
    return chunks
