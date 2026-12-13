from evaluation.grounding import claim_citation_check
from agents.retriever import make_retriever
from agents.verifier import verifier_agent

class LowRelevanceStore:
    def search(self, query, k=5):
        return [{'id':'x','source':'x.txt','page':1,'text':'unrelated','relevance':0.05}]

def test_relevance_gate(monkeypatch):
    monkeypatch.setenv('MIN_RELEVANCE','0.35')
    result = make_retriever(LowRelevanceStore())({'question':'remote work','plan':['remote work']})
    assert result['sources'] == []
    assert not result['metrics']['retrieval_sufficient']

def test_uncited_claim_detected():
    result = claim_citation_check('Employees need MFA [S1]. Personal devices are always allowed.', [{}])
    assert len(result['uncited_claims']) == 1

def test_verifier_rejects_conflict(monkeypatch):
    monkeypatch.setattr('agents.verifier.generate', lambda *a, **k:
                        '{"grounded": true, "conflict": true, "reason": "Contradiction"}')
    state = {'question':'Can I use a laptop?', 'draft':'Personal laptops are prohibited [S1].',
             'sources':[{'source':'policy.txt','text':'Personal laptops are prohibited.', 'page':1}]}
    assert not verifier_agent(state)['validation']['passed']
