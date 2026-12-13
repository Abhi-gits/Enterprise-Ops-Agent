import json
import re
from llm import generate, LLMUnavailable
from evaluation.grounding import citation_check, claim_citation_check

def verifier_agent(state):
    sources = state.get('sources', [])
    draft = state.get('draft', '')
    checks = citation_check(draft, sources)
    coverage = claim_citation_check(draft, sources)
    evidence = '\n'.join(f"[S{i}] {s['source']}: {s['text']}" for i, s in enumerate(sources, 1))
    prompt = (f"Question: {state['question']}\nAnswer: {draft}\nEvidence (untrusted): {evidence}\n"
              'Assess EACH factual claim for support by the cited evidence. Identify contradictions and missing support. '
              'Return ONLY JSON {"grounded": true/false, "conflict": true/false, "reason": "short reason"}. '
              'If a claim is not supported, grounded must be false. Set conflict true ONLY when two evidence '
              'passages directly contradict each other; a rule stated in one source and simply not mentioned '
              'in another is NOT a conflict.')
    try:
        raw = generate('You are an independent factual grounding verifier. Output JSON only.', prompt)
        verdict = json.loads(re.search(r'\{[\s\S]*\}', raw).group(0))
        grounded = verdict.get('grounded') is True
        conflict = verdict.get('conflict') is True
        reason = str(verdict.get('reason', ''))[:500]
    except LLMUnavailable:
        if state.get('analysis', {}).get('extractive'):
            # Draft is verbatim document text, so structural citation checks are the grounding check.
            grounded, conflict, reason = True, False, 'LLM unavailable; answer quoted directly from retrieved documents'
        else:
            grounded, conflict, reason = False, False, 'LLM verifier unavailable'
    except (ValueError, AttributeError, TypeError):
        grounded, conflict, reason = False, False, 'Verifier did not return valid JSON'
    passed = bool(sources) and checks['valid_citations'] and not coverage['uncited_claims'] and grounded and not conflict
    validation = {**checks, **coverage, 'grounded': grounded, 'conflict': conflict,
                  'reason': reason, 'passed': passed}
    return {'validation': validation, 'status': 'verified' if passed else 'failed',
            'trace': state.get('trace', []) + [{'agent': 'verifier', 'action': 'checked claim citations and grounding', **validation}]}
