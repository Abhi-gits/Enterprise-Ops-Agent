# Assignment Rubric Mapping (100 marks)

| Rubric dimension | Max | Evidence |
|---|---:|---|
| Agentic architecture | 20 | Five distinct modules in `agents/`, LangGraph state graph |
| Query planning | 15 | Orchestrator creates up to three retrieval subtasks, bounded retry |
| Retrieval/RAG | 15 | ChromaDB, metadata-preserving chunks, source panel |
| Reasoning/synthesis | 15 | Analyst prompt requires cross-document evidence synthesis |
| Validation/guardrails | 15 | Verifier, citation checking, abstention, input validation |
| Evaluation/observability | 10 | Metrics, decision summaries, JSONL log, failure detection |
| Documentation/explainability | 10 | README, architecture, evaluation, test cases, trace UI |

## Submission checklist
- [ ] Install dependencies and set an LLM API key
- [ ] Index synthetic documents
- [ ] Run automated tests and record output
- [ ] Run `python -m evaluation.run_samples` with a live LLM and keep `results/`
- [ ] Run UI and capture a cross-document example
- [ ] Inspect grounding verdict and citations manually
- [ ] Run manual failure/injection/conflict cases
- [ ] Add dated screenshots, metrics, and test results to report

This is a mapping of intended evidence, not a claim of marks earned or full production-grade assurance.
