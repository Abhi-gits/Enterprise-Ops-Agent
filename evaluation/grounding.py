import re

def citation_ids(text):
    return set(re.findall(r"\[S(\d+)\]", text))

def citation_check(answer, sources):
    used = citation_ids(answer)
    allowed = {str(i) for i in range(1, len(sources) + 1)}
    return {'citations': sorted(used), 'valid_citations': bool(used) and used <= allowed,
            'invalid_citations': sorted(used - allowed)}

def retrieval_metrics(sources):
    return {'retrieved_count': len(sources),
            'mean_relevance': round(sum(s['relevance'] for s in sources) / len(sources), 3) if sources else 0.0,
            'distinct_documents': len({s['source'] for s in sources})}

def claim_citation_check(answer, sources):
    # Structural citation coverage only. Semantic entailment is checked separately by verifier.
    statements = [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+', answer) if x.strip()]
    # Section headings ("Conclusion:") and bulleted evidence-gap notes are not factual claims.
    substantive = [s for s in statements if len(re.sub(r'\[S\d+\]', '', s).strip()) >= 18
                   and not s.lstrip().startswith(('#', '-', '*'))
                   and not (s.endswith(':') and len(s) <= 40)]
    missing = [s[:180] for s in substantive if not citation_ids(s)]
    return {'claim_count': len(substantive), 'uncited_claims': missing,
            'citation_coverage': round((len(substantive)-len(missing))/len(substantive),3) if substantive else 0.0}
