import pytest
from workflows.graph import build_graph, ask

class FakeStore:
    def search(self, query, k=5):
        return [{'id': 'one', 'text': 'Personal laptops cannot access confidential customer data.',
                 'source': 'policy.txt', 'page': 1, 'relevance': 0.95}]

def fake_generate(system, user, temperature=0.0):
    if 'planning agent' in system:
        return '["personal laptop policy"]'
    if 'independent factual grounding verifier' in system:
        return '{"grounded": true, "reason": "Supported by policy"}'
    return 'Personal laptops cannot access confidential customer data [S1].'

def test_graph_happy_path(monkeypatch, tmp_path):
    monkeypatch.setattr('agents.orchestrator.generate', fake_generate)
    monkeypatch.setattr('agents.analyst.generate', fake_generate)
    monkeypatch.setattr('agents.verifier.generate', fake_generate)
    monkeypatch.setattr('workflows.graph.record', lambda *a, **k: None)
    result = ask(build_graph(FakeStore()), 'Are personal laptops allowed?')
    assert result['status'] == 'verified'
    assert len(result['trace']) >= 5
    assert result['validation']['passed']

def test_invalid_input():
    with pytest.raises(ValueError):
        ask(None, '')
