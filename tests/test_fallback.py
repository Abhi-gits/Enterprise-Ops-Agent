import pytest
import llm
from llm import LLMUnavailable
from agents.analyst import analyst_agent, _extractive_answer
from agents.orchestrator import orchestrator_agent
from agents.verifier import verifier_agent
from evaluation.grounding import citation_check, claim_citation_check
from workflows.graph import build_graph, ask

POLICY = {'id': 'a', 'text': 'Personal laptops must not access confidential customer information. '
                             'Remote access requires a company-approved VPN and MFA.',
          'source': 'remote_work_policy.txt', 'page': 1, 'relevance': 0.9}


class FakeStore:
    def search(self, query, k=5):
        return [dict(POLICY)]


class EmptyStore:
    def search(self, query, k=5):
        return []


def _down(*args, **kwargs):
    raise LLMUnavailable('simulated outage')


@pytest.fixture
def llm_down(monkeypatch):
    for module in ('orchestrator', 'analyst', 'verifier'):
        monkeypatch.setattr(f'agents.{module}.generate', _down)
    monkeypatch.setattr('workflows.graph.record', lambda *a, **k: None)


# ---- llm.py provider layer -------------------------------------------------

class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_anthropic_missing_key_is_unavailable(monkeypatch):
    monkeypatch.setattr(llm, 'LLM_PROVIDER', 'anthropic')
    monkeypatch.setattr(llm, 'ANTHROPIC_API_KEY', '')
    with pytest.raises(LLMUnavailable):
        llm.generate('s', 'u')


def test_openai_missing_key_is_unavailable(monkeypatch):
    monkeypatch.setattr(llm, 'LLM_PROVIDER', 'openai')
    monkeypatch.setattr(llm, 'OPENAI_API_KEY', '')
    with pytest.raises(LLMUnavailable):
        llm.generate('s', 'u')


def test_network_error_is_unavailable(monkeypatch):
    import requests
    def boom(*a, **k):
        raise requests.ConnectionError('refused')
    monkeypatch.setattr(llm, 'LLM_PROVIDER', 'ollama')
    monkeypatch.setattr(llm.requests, 'post', boom)
    with pytest.raises(LLMUnavailable):
        llm.generate('s', 'u')


def test_malformed_response_is_unavailable(monkeypatch):
    monkeypatch.setattr(llm, 'LLM_PROVIDER', 'anthropic')
    monkeypatch.setattr(llm, 'ANTHROPIC_API_KEY', 'k')
    monkeypatch.setattr(llm.requests, 'post', lambda *a, **k: _Resp({'unexpected': 1}))
    with pytest.raises(LLMUnavailable):
        llm.generate('s', 'u')


def test_anthropic_response_parsed(monkeypatch):
    seen = {}
    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, body=json)
        return _Resp({'content': [{'type': 'text', 'text': ' hello '}]})
    monkeypatch.setattr(llm, 'LLM_PROVIDER', 'anthropic')
    monkeypatch.setattr(llm, 'ANTHROPIC_API_KEY', 'secret')
    monkeypatch.setattr(llm.requests, 'post', fake_post)
    assert llm.generate('sys', 'usr') == 'hello'
    assert seen['url'].endswith('/v1/messages')
    assert seen['headers']['x-api-key'] == 'secret'
    assert seen['body']['system'] == 'sys'


def test_openai_response_parsed(monkeypatch):
    monkeypatch.setattr(llm, 'LLM_PROVIDER', 'openai')
    monkeypatch.setattr(llm, 'OPENAI_API_KEY', 'k')
    monkeypatch.setattr(llm.requests, 'post',
                        lambda *a, **k: _Resp({'choices': [{'message': {'content': ' hi '}}]}))
    assert llm.generate('s', 'u') == 'hi'


# ---- individual agents -----------------------------------------------------

def test_orchestrator_falls_back_to_question(monkeypatch):
    monkeypatch.setattr('agents.orchestrator.generate', _down)
    out = orchestrator_agent({'question': 'Can I use a personal laptop?', 'history': []})
    assert [t['query'] for t in out['tasks']] == ['Can I use a personal laptop?']


def test_extractive_answer_is_fully_cited():
    draft = _extractive_answer('personal laptop confidential', [dict(POLICY)])
    assert citation_check(draft, [POLICY])['valid_citations']
    assert claim_citation_check(draft, [POLICY])['uncited_claims'] == []
    assert 'Personal laptops must not access' in draft


def test_extractive_answer_prefers_relevant_sentences():
    draft = _extractive_answer('VPN MFA remote access', [dict(POLICY)], per_source=1)
    assert 'VPN' in draft and 'Personal laptops' not in draft


def test_analyst_marks_extractive_when_llm_down(monkeypatch):
    monkeypatch.setattr('agents.analyst.generate', _down)
    out = analyst_agent({'question': 'laptops?', 'sources': [dict(POLICY)], 'tasks': []})
    assert out['analysis'] == {'extractive': True}
    assert '[S1]' in out['draft']


def test_verifier_accepts_extractive_draft_when_llm_down(monkeypatch):
    monkeypatch.setattr('agents.verifier.generate', _down)
    draft = _extractive_answer('laptops', [dict(POLICY)])
    out = verifier_agent({'question': 'q', 'sources': [dict(POLICY)], 'draft': draft,
                          'analysis': {'extractive': True}})
    assert out['validation']['passed'] and out['status'] == 'verified'


def test_verifier_rejects_non_extractive_draft_when_llm_down(monkeypatch):
    monkeypatch.setattr('agents.verifier.generate', _down)
    out = verifier_agent({'question': 'q', 'sources': [dict(POLICY)],
                          'draft': 'Laptops are fine for everything [S1].', 'analysis': {}})
    assert not out['validation']['passed']


def test_verifier_still_requires_valid_citations_in_fallback(monkeypatch):
    monkeypatch.setattr('agents.verifier.generate', _down)
    out = verifier_agent({'question': 'q', 'sources': [dict(POLICY)],
                          'draft': 'Made up statement with a bad citation [S9].',
                          'analysis': {'extractive': True}})
    assert not out['validation']['passed']


# ---- whole graph -----------------------------------------------------------

def test_graph_answers_from_chroma_when_llm_down(llm_down):
    result = ask(build_graph(FakeStore()), 'Can personal laptops access customer data?')
    assert result['status'] == 'verified'
    assert 'Personal laptops must not access confidential customer information' in result['answer']
    assert '[S1]' in result['answer']


def test_graph_reports_data_not_available_when_llm_down_and_no_evidence(llm_down):
    result = ask(build_graph(EmptyStore()), 'What is the policy on teleportation?')
    assert result['status'] == 'insufficient_evidence'
    assert result['answer'].startswith('Data not available')


def test_extractive_answer_empty_for_off_topic_question():
    assert _extractive_answer('What is the company policy on teleportation allowances?', [dict(POLICY)]) == ''


def test_graph_says_data_not_available_for_off_topic_question_when_llm_down(llm_down):
    # Store returns a loosely related chunk (as vector search always does); fallback must not quote it.
    result = ask(build_graph(FakeStore()), 'How many vacation days do employees receive per year?')
    assert result['status'] == 'insufficient_evidence'
    assert result['answer'].startswith('Data not available')
