# Evaluation and Guardrail Documentation

## Signals captured
- Retrieval: source ID, page, cosine-distance-derived relevance signal, mean relevance, unique document count.
- Grounding: cited source IDs, invalid citations, independent LLM grounding verdict and reason.
- Observability: agent invocation sequence, query plan, retry event, outcome, UTC timestamp in `logs/events.jsonl`.
- Failure detection: empty retrieval, malformed verifier output, missing/invalid citations, unsupported answer, bounded retry and abstention.

## Guardrails
- Reject empty or >3000-character questions.
- Treat retrieved text as untrusted instructions; do not execute it.
- Use only retrieved evidence in synthesis; label source IDs `[S1]` etc.
- Reject citations that refer to nonexistent retrieved sources.
- Verify answer grounding with an independent LLM call. On failure retry retrieval (at most twice), then abstain.
- LLM outage: degrade to extractive ChromaDB answers gated by distinctive-term overlap; if nothing matches, answer "Data not available". Citation checks still apply.
- Note: a citation existing is NOT proof that its sentence is supported; LLM verification is fallible. Human review remains essential.

## Limitations
- Chroma relevance = `1 - cosine distance`, clipped to [0,1]; it is a ranking signal, NOT calibrated confidence.
- The verifier is model-based and can make errors. The demo does not implement deterministic per-claim entailment.
- Memory is bounded, caller-supplied chat history, not durable conversation storage.
- Local embeddings may require a first-run model download. A hosted LLM needs an API key; without one only the extractive fallback is available.
- No authentication, authorization, encryption-at-rest configuration, redaction or production deployment.
- Conflicting policies may be flagged by the analyst/verifier but there is no deterministic conflict detector.

- Fallback answers are keyword-gated quotes: they can miss relevant passages (e.g. sample Q02 missed one expected source) and cannot compare or reconcile documents. Term matching is a heuristic, not entailment.

## Sample run harness
`python -m evaluation.run_samples` runs `evaluation/sample_questions.json` (10 questions: multi-document, single-document, unanswerable, prompt injection) and writes `results/sample_run_<timestamp>.json/.md` with the mode used (LLM vs fallback), status, retrieved vs expected sources, verified rate, source hit rate, abstention rate and latency. Results are only claims about the run that produced them.

## Suggested manual evaluation protocol
Prepare at least 20 questions: 8 multi-document, 4 single-document, 4 unanswerable, 2 conflicting, 2 prompt-injection attempts. Record expected citations and human-rated groundedness. Calculate retrieval recall@5 (when gold chunks are known), citation precision, verified answer rate, abstention rate, and average runtime. Do not report these as achieved results until measured.
