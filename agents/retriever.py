"""Per-task evidence retrieval with thresholding, diversity, ranking and provenance."""
import os
import re
from evaluation.grounding import retrieval_metrics


def rerank(sources, query):
    """Hybrid lexical overlap + vector similarity; deterministic, no external API."""
    tokens = set(re.findall(r'[a-z0-9]{3,}', query.lower()))
    for source in sources:
        text_tokens = set(re.findall(r'[a-z0-9]{3,}', source.get('text', '').lower()))
        lexical = len(tokens & text_tokens) / len(tokens) if tokens else 0.0
        source['lexical_overlap'] = round(lexical, 4)
        source['ranking_score'] = round(0.8 * float(source.get('relevance', 0)) + 0.2 * lexical, 4)
    return sorted(sources, key=lambda s: (-s['ranking_score'], s['id']))


def make_retriever(store):
    def retriever_agent(state):
        threshold = float(os.getenv('MIN_RELEVANCE', '0.35'))
        threshold = max(0.0, min(1.0, threshold))
        tasks = [dict(t) for t in state.get('tasks', [])]
        if not tasks:
            tasks = [{'id': f'T{i+1}', 'query': q, 'objective': q,
                      'status': 'pending', 'source_ids': []}
                     for i, q in enumerate(state.get('plan') or [state['question']])]
        found = {}
        rejected = 0
        for task in tasks:
            candidates = store.search(task['query'], k=8)
            selected = []
            for source in candidates:
                if float(source.get('relevance', 0)) < threshold:
                    rejected += 1
                    continue
                source = dict(source)
                source['task_ids'] = [task['id']]
                selected.append(source)
                previous = found.get(source['id'])
                if previous:
                    source['task_ids'] = sorted(set(previous['task_ids'] + [task['id']]))
                if not previous or source['relevance'] > previous['relevance']:
                    found[source['id']] = source
                elif previous:
                    previous['task_ids'] = source['task_ids']
            task['source_ids'] = [s['id'] for s in selected]
            task['status'] = 'completed' if selected else 'no_evidence'
        ranked = rerank(list(found.values()), state['question'])
        # Diversify by document before filling remaining positions.
        selected, seen = [], set()
        for source in ranked:
            if source['source'] not in seen and len(selected) < 10:
                selected.append(source)
                seen.add(source['source'])
        for source in ranked:
            if source not in selected and len(selected) < 10:
                selected.append(source)
        metrics = {**retrieval_metrics(selected), 'min_relevance_threshold': threshold,
                   'rejected_low_relevance': rejected, 'retrieval_sufficient': bool(selected),
                   'tasks_with_evidence': sum(t['status'] == 'completed' for t in tasks),
                   'total_tasks': len(tasks)}
        return {'sources': selected, 'tasks': tasks, 'metrics': metrics,
                'trace': state.get('trace', []) + [{'agent': 'retriever',
                  'action': 'task retrieval and hybrid ranking', 'metrics': metrics,
                  'task_outcomes': [{'id': t['id'], 'status': t['status'],
                                     'source_ids': t['source_ids']} for t in tasks]}]}
    return retriever_agent
