from agents.orchestrator import normalize_plan, decide_retry
from agents.retriever import make_retriever, rerank
from agents.analyst import analyst_agent
from evaluation.retrieval_benchmark import evaluate_retrieval


def test_structured_planning():
    tasks = normalize_plan('{"tasks":[{"objective":"security","query":"MFA policy"},{"objective":"remote","query":"device rules"}]}', 'q')
    assert [t['id'] for t in tasks] == ['T1', 'T2']
    assert all(t['status'] == 'pending' for t in tasks)


def test_invalid_plan_fallback():
    assert normalize_plan('not json', 'question')[0]['query'] == 'question'


def test_retry_decision_and_bound():
    assert decide_retry({'sources': [], 'retries': 0}) == 'retry_retrieval'
    assert decide_retry({'sources': [], 'retries': 2}) == 'finish'
    assert decide_retry({'validation': {'conflict': True}, 'sources': [{}], 'retries': 0}) == 'finish'


class MultiStore:
    def search(self, query, k=5):
        if 'security' in query:
            return [{'id':'s','source':'security.txt','page':1,'text':'MFA is required', 'relevance':0.85}]
        return [{'id':'r','source':'remote.txt','page':1,'text':'Remote work permitted', 'relevance':0.9}]


def test_task_provenance():
    tasks = [{'id':'T1','query':'security MFA','objective':'security','status':'pending'},
             {'id':'T2','query':'remote work','objective':'remote','status':'pending'}]
    result = make_retriever(MultiStore())({'question':'remote security', 'tasks': tasks})
    assert result['metrics']['distinct_documents'] == 2
    assert all(t['status'] == 'completed' and t['source_ids'] for t in result['tasks'])
    assert all(s['task_ids'] for s in result['sources'])


def test_hybrid_ranking():
    docs = [{'id':'a','text':'unrelated','relevance':0.7},
            {'id':'b','text':'personal laptop security','relevance':0.7}]
    assert rerank(docs, 'personal laptop')[0]['id'] == 'b'


def test_retrieval_metrics():
    cases = [{'question':'security','relevant_sources':['security.txt']}]
    result = evaluate_retrieval(cases, MultiStore().search, k=5)
    assert result['mean_recall_at_k'] == 1
    assert result['mrr'] == 1


def test_structured_analyst(monkeypatch):
    monkeypatch.setattr('agents.analyst.generate', lambda *args, **kwargs:
                        '{"summary":"MFA is required [S1].", "comparisons":[], "conflicts":[], "gaps":[], "conclusion":"MFA applies [S1]."}')
    result = analyst_agent({'question':'MFA?', 'sources':[{'id':'s','source':'security.txt','page':1,'text':'MFA is required'}]})
    assert result['analysis']['summary'] == 'MFA is required [S1].'
    assert 'Conclusion:' in result['draft']
