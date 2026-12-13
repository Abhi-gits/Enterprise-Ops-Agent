from evaluation.grounding import citation_check, retrieval_metrics

def test_valid_citation():
    assert citation_check('Policy applies [S1].', [{'source': 'policy'}])['valid_citations']

def test_fabricated_citation_rejected():
    assert not citation_check('Policy applies [S9].', [{'source': 'policy'}])['valid_citations']

def test_missing_citation_rejected():
    assert not citation_check('Policy applies.', [{'source': 'policy'}])['valid_citations']

def test_metrics():
    metrics = retrieval_metrics([{'source': 'a', 'relevance': 0.8}, {'source': 'b', 'relevance': 0.6}])
    assert metrics['distinct_documents'] == 2
    assert metrics['mean_relevance'] == 0.7
