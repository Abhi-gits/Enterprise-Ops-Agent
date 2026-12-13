# Architecture and Agent Flow

```mermaid
flowchart TD
    U[User question] --> M[Memory Agent: recent context]
    M --> O[Orchestrator Agent: 1-3 search subtasks]
    O --> R[Retriever Agent: ChromaDB top-k]
    LLM[(Hosted LLM)] -.-> O
    LLM -.-> A
    LLM -.-> V
    R --> D{Evidence found?}
    D -- No --> F[Finish: insufficient evidence]
    D -- Yes --> A[Analyst Agent: cross-document synthesis]
    A --> V[Verifier Agent: citation and LLM grounding checks]
    V --> P{Verified?}
    P -- Yes --> F
    P -- No, first failure --> X[Expand query once]
    X --> R
    P -- No, after retry --> F
    F --> L[JSONL audit event + answer]
```

## Responsibilities
- Memory: load bounded conversation history (up to six messages). No persistent user memory is stored.
- Orchestrator: decompose questions into retrieval subqueries.
- Retriever: search local Chroma vector index, deduplicate and rank evidence.
- Analyst: synthesize evidence with numbered citations. With no LLM, quote the best-matching sentences from retrieved chunks (extractive fallback) or return nothing.
- LLM layer (`llm.py`): one `generate()` entry point over Anthropic, OpenAI-compatible or Ollama; failures raise `LLMUnavailable`, which each agent handles.
- Verifier: check citation references and independently assess factual support. In fallback mode only extractive drafts are accepted, on citation checks alone (the text is verbatim from documents).
- Finish: return verified answer or abstain ("Data not available" when nothing relevant was retrieved or the fallback found no matching text), with structured trace and evaluation metrics.

## Data flow
`AgentState` carries question, history, plan, sources, draft, validation, metrics, trace, retries and final answer. The graph conditionally routes to a single bounded retry; it does not disclose hidden model chain-of-thought. Exposed traces are operational decision summaries.

## Trust boundary
Retrieved documents are untrusted data, not instructions. Prompts containing retrieved document text are sent to the hosted LLM provider (unless Ollama is selected); API keys come from environment variables and are not logged. The local Chroma embedding model may download on first run; subsequent indexing is local. This demo is not designed for sensitive production data or enterprise authorization.
