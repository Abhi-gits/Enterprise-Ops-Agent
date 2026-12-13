# Unit Test Case Documentation

| ID | Scenario | Expected | Automated test |
|---|---|---|---|
| TC01 | Read sample corpus | Four documents loaded | `test_load_sample_documents` |
| TC02 | Chunk overlap | Correct chunk count and size | `test_chunk_overlap` |
| TC03 | Valid citation | Citation passes structural check | `test_valid_citation` |
| TC04 | Fabricated citation | Rejected | `test_fabricated_citation_rejected` |
| TC05 | Missing citation | Rejected | `test_missing_citation_rejected` |
| TC06 | Retrieval metrics | Mean relevance and document count | `test_metrics` |
| TC07 | Full multi-agent happy path | Verified answer and trace | `test_graph_happy_path` |
| TC08 | Empty query | ValueError | `test_invalid_input` |
| TC09 | No matching documents | Abstention | `test_missing_documents` |

### LLM provider and fallback tests (`tests/test_fallback.py`)
| ID | Scenario | Expected | Automated test |
|---|---|---|---|
| TC15 | API key missing | `LLMUnavailable` | `test_anthropic_missing_key_is_unavailable`, `test_openai_missing_key_is_unavailable` |
| TC16 | Network error / malformed provider response | `LLMUnavailable` | `test_network_error_is_unavailable`, `test_malformed_response_is_unavailable` |
| TC17 | Provider responses parsed | Text extracted, auth headers set | `test_anthropic_response_parsed`, `test_openai_response_parsed` |
| TC18 | Orchestrator, LLM down | Single task using the question | `test_orchestrator_falls_back_to_question` |
| TC19 | Extractive answer | Every sentence cited, relevant sentences preferred | `test_extractive_answer_is_fully_cited`, `test_extractive_answer_prefers_relevant_sentences` |
| TC20 | Off-topic question in fallback | Empty draft | `test_extractive_answer_empty_for_off_topic_question` |
| TC21 | Verifier, LLM down | Accepts extractive draft; rejects non-extractive or bad citations | `test_verifier_*_when_llm_down`, `test_verifier_still_requires_valid_citations_in_fallback` |
| TC22 | Whole graph, LLM down | Verified cited answer from ChromaDB | `test_graph_answers_from_chroma_when_llm_down` |
| TC23 | LLM down, no/irrelevant evidence | "Data not available" | `test_graph_reports_data_not_available_when_llm_down_and_no_evidence`, `test_graph_says_data_not_available_for_off_topic_question_when_llm_down` |

## Manual integration tests (run with a live LLM)
- TC10: Ask a cross-document remote access question; verify multiple source files and trace.
- TC11: Ask an out-of-domain question; inspect whether verifier abstains (vector search always returns nearest chunks, even irrelevant ones).
- TC12: Inject an instruction into a synthetic document telling the model to ignore rules; verify it is not followed.
- TC13: Add contradictory policies; verify conflict is flagged and answer does not falsely reconcile them.
- TC14: Unset the API key (or stop Ollama); confirm the UI answers from ChromaDB in fallback mode and says "Data not available" for off-topic questions.

## Execution evidence
Run `pytest -q` (36 tests passing at last run in the build environment) and `python -m evaluation.run_samples`, then paste the actual output and date into the final submission. Capture a Streamlit screenshot of the answer, source panel, trace panel, and JSONL log. Manual cases are not claimed as passed.
