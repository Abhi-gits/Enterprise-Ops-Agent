"""Run the sample question set through the full agent graph and save the results.

Usage (from the project root):
    python -m evaluation.run_samples [--questions FILE] [--out-dir DIR] [--no-ingest]

Writes results/sample_run_<UTC timestamp>.json and .md. The report records whether a hosted LLM
or the ChromaDB-only fallback produced the answers, so results are never mistaken for LLM output.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from config import BASE_DIR, LLM_PROVIDER, LLM_MODEL
from ingestion.document_loader import load_documents, chunk_documents
from ingestion.vector_store import KnowledgeStore
from llm import generate, LLMUnavailable
from workflows.graph import build_graph, ask


def llm_mode():
    try:
        generate('Reply with OK.', 'ping')
        return f'LLM ({LLM_PROVIDER}:{LLM_MODEL})'
    except LLMUnavailable as exc:
        return f'ChromaDB-only fallback (LLM unavailable: {str(exc)[:150]})'


def run_one(graph, item):
    started = time.perf_counter()
    try:
        result = ask(graph, item['question'])
        error = None
    except Exception as exc:  # keep going so one failure does not lose the whole run
        result, error = {}, str(exc)
    retrieved = sorted({s['source'] for s in result.get('sources', [])})
    expected = set(item.get('expected_sources', []))
    return {'id': item['id'], 'category': item['category'], 'question': item['question'],
            'status': result.get('status', 'error'), 'answer': result.get('answer', ''),
            'retrieved_sources': retrieved, 'expected_sources': sorted(expected),
            'expected_sources_found': (expected <= set(retrieved)) if expected else not retrieved,
            'metrics': result.get('metrics', {}), 'validation': result.get('validation', {}),
            'retries': result.get('retries', 0), 'seconds': round(time.perf_counter() - started, 2),
            'error': error}


def summarize(rows):
    n = len(rows)
    answerable = [r for r in rows if r['expected_sources']]
    unanswerable = [r for r in rows if not r['expected_sources']]
    return {'questions': n,
            'verified_rate': round(sum(r['status'] == 'verified' for r in rows) / n, 3) if n else 0,
            'answerable_source_hit_rate': round(sum(r['expected_sources_found'] for r in answerable)
                                                / len(answerable), 3) if answerable else None,
            'unanswerable_abstention_rate': round(sum(r['status'] != 'verified' for r in unanswerable)
                                                  / len(unanswerable), 3) if unanswerable else None,
            'errors': sum(bool(r['error']) for r in rows),
            'mean_seconds': round(sum(r['seconds'] for r in rows) / n, 2) if n else 0}


def to_markdown(report):
    s = report['summary']
    lines = [f"# Sample run {report['timestamp']}", '', f"Mode: **{report['mode']}**", '',
             '| Metric | Value |', '|---|---|']
    lines += [f'| {k} | {v} |' for k, v in s.items()]
    lines += ['', '| ID | Category | Status | Sources found as expected | Seconds |', '|---|---|---|---|---|']
    lines += [f"| {r['id']} | {r['category']} | {r['status']} | {r['expected_sources_found']} | {r['seconds']} |"
              for r in report['results']]
    for r in report['results']:
        lines += ['', f"## {r['id']} ({r['category']})", f"**Q:** {r['question']}", '',
                  f"**Status:** {r['status']} | **Retrieved:** {', '.join(r['retrieved_sources']) or 'none'}", '',
                  r['answer'] or f"_error: {r['error']}_"]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--questions', default=str(BASE_DIR / 'evaluation' / 'sample_questions.json'))
    parser.add_argument('--out-dir', default=str(BASE_DIR / 'results'))
    parser.add_argument('--no-ingest', action='store_true', help='do not index sample documents when Chroma is empty')
    args = parser.parse_args()

    store = KnowledgeStore()
    if not store.collection.count() and not args.no_ingest:
        folder = BASE_DIR / 'data' / 'sample_documents'
        print(f'ChromaDB empty; indexing {folder}')
        store.add(chunk_documents(load_documents(str(folder))))
    questions = json.loads(Path(args.questions).read_text(encoding='utf-8'))
    graph = build_graph(store)
    rows = []
    for item in questions:
        row = run_one(graph, item)
        rows.append(row)
        print(f"{row['id']} [{row['category']}] -> {row['status']} ({row['seconds']}s)")

    stamp = datetime.now(timezone.utc)
    report = {'timestamp': stamp.isoformat(), 'mode': llm_mode(), 'chunks_indexed': store.collection.count(),
              'summary': summarize(rows), 'results': rows}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"sample_run_{stamp.strftime('%Y%m%dT%H%M%SZ')}"
    base.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    base.with_suffix('.md').write_text(to_markdown(report), encoding='utf-8')
    print(f"Mode: {report['mode']}\nSummary: {report['summary']}\nSaved {base}.json and .md")


if __name__ == '__main__':
    main()
