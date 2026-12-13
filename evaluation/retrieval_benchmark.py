"""Transparent source-level information-retrieval metrics (no fabricated results)."""
def evaluate_retrieval(cases, search, k=5):
    """cases: [{'question': str, 'relevant_sources': [filenames]}]."""
    results = []
    for case in cases:
        expected = set(case['relevant_sources'])
        retrieved = [s['source'] for s in search(case['question'], k=k)][:k]
        relevant_positions = [i + 1 for i, name in enumerate(retrieved) if name in expected]
        results.append({'question': case['question'], 'retrieved_sources': retrieved,
                        'recall_at_k': len(set(retrieved) & expected) / len(expected) if expected else 1.0,
                        'precision_at_k': len(relevant_positions) / len(retrieved) if retrieved else 0.0,
                        'reciprocal_rank': 1 / relevant_positions[0] if relevant_positions else 0.0})
    n = len(results)
    return {'count': n, 'k': k,
            'mean_recall_at_k': round(sum(r['recall_at_k'] for r in results) / n, 3) if n else 0,
            'mean_precision_at_k': round(sum(r['precision_at_k'] for r in results) / n, 3) if n else 0,
            'mrr': round(sum(r['reciprocal_rank'] for r in results) / n, 3) if n else 0,
            'cases': results}
