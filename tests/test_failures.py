from workflows.graph import build_graph, ask

class EmptyStore:
    def search(self, query, k=5):
        return []

def test_missing_documents(monkeypatch):
    monkeypatch.setattr('agents.orchestrator.generate', lambda *args, **kwargs: '["unknown policy"]')
    monkeypatch.setattr('workflows.graph.record', lambda *args, **kwargs: None)
    result = ask(build_graph(EmptyStore()), 'What is the policy on teleportation?')
    assert result['status'] == 'insufficient_evidence'
    assert 'Insufficient verified evidence' in result['answer']
