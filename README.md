# Enterprise Knowledge Ops Agent

Multi-agent enterprise document QA using LangGraph, ChromaDB, a hosted LLM (Anthropic or any OpenAI-compatible endpoint; Ollama optional) and Streamlit. The app, vector store and embeddings run locally; only LLM calls leave the machine. If no LLM is reachable it still answers from ChromaDB alone. Developed for the supplied Cognizant SkillSpring case study. Synthetic policies only.

## Requirements
- Python 3.11 or 3.12 recommended
- An LLM API key (`ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` for OpenAI-compatible endpoints) - optional, see fallback below. Ollama also works (`LLM_PROVIDER=ollama`).
- Internet for pip packages, Chroma's default ONNX embedding model (first run) and hosted LLM calls

## Setup
```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure the LLM: copy `.env.example` to `.env` and fill it in (the app loads `.env` automatically; real environment variables take priority). Or set variables in the shell:
```powershell
$env:ANTHROPIC_API_KEY = "your-key"      # or: $env:OPENAI_API_KEY, $env:LLM_PROVIDER = "openai"
# optional: $env:LLM_MODEL = "claude-sonnet-5-5"
```
With no key set, the app runs in ChromaDB-only fallback mode (see below).

With the virtual environment active:
```bash
python ingest.py
pytest -q
streamlit run app.py
```
Restart Streamlit after changing environment variables or code; modules are cached.

CLI alternative:
```bash
python cli.py "Can remote employees use personal laptops to access confidential customer data, and what controls apply?"
```

Run the sample question set and save results to `results/`:
```bash
python -m evaluation.run_samples
```

## LLM configuration and fallback
| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `anthropic`, `openai` or `ollama`; auto-detected from whichever API key is set |
| `LLM_MODEL` | Model name (defaults: `claude-sonnet-5-5`, `gpt-4o-mini`, `llama3.2:3b`) |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OLLAMA_BASE_URL` | Provider credentials/endpoints |

**If the LLM is unavailable** (missing key, network error, HTTP error) every LLM call raises `LLMUnavailable` and the workflow degrades instead of failing:
- Orchestrator uses the user question as the single retrieval query.
- Analyst returns sentences quoted verbatim from ChromaDB results that share distinctive terms with the question, each with an `[S#]` citation.
- Verifier skips the LLM grounding check but still enforces citation validity and coverage.
- If nothing relevant is found, the answer is **"Data not available in the knowledge base."**

Fallback answers are extractive (no cross-document reasoning or summarization) and keyword-gated, so use a live LLM when demonstrating synthesis quality.

**Corporate network / `SSLError`:** if a TLS-inspecting proxy re-signs HTTPS traffic, Python rejects its certificate. The app uses `truststore` (in `requirements.txt`) so Python trusts the operating system certificate store. Alternatively set `REQUESTS_CA_BUNDLE` to your company CA bundle.

## Expected behavior
The orchestrator plans multiple retrieval questions, Chroma retrieves chunks, the analyst synthesizes with `[S#]` citations, and the verifier accepts or rejects the draft. The UI shows sources, metrics, and operational agent traces. Unverified answers are withheld.

## Key files
- `workflows/graph.py`: LangGraph state machine, routing and bounded retry
- `agents/`: five specialized agents
- `ingestion/`: loaders, chunker and Chroma index
- `llm.py`: provider layer (Anthropic / OpenAI-compatible / Ollama) and `LLMUnavailable`
- `evaluation/`: citation checks, JSONL observability, `run_samples.py` + `sample_questions.json`
- `docs/`: architecture, evaluation, tests and rubric mapping

## Important caveats
This is a local educational prototype, not production enterprise software. First-run downloads are required, but LLM calls go to the configured hosted provider unless you choose Ollama; document text retrieved for a question is sent to that provider, so do not use real confidential data. Without an LLM the app runs in the ChromaDB-only fallback. The application is not guaranteed to answer correctly: inspect citations and verifier decisions. The sample corpus is fictional. No real enterprise policies are included.

## Submission architecture diagram and evaluation

![Architecture overview](docs/assets/enterprise_knowledge_architecture.png)

- Architecture image: `docs/assets/enterprise_knowledge_architecture.png`
- The diagram is a conceptual overview; refer to `docs/architecture.md` for actual agent transitions.

## Advanced planning, retrieval, and synthesis (revision)

- **Orchestrator:** generates structured task records (`id`, `objective`, `query`, `status`, `source_ids`), tracks outcomes, and chooses bounded evidence retries (at most two). Conflicts stop automatic retry for manual review.
- **Retriever:** applies a configurable vector relevance threshold (`MIN_RELEVANCE`, default `0.35`), a transparent hybrid lexical/vector ranking score, document diversity, task-to-source traceability, and records filtered counts.
- **Analyst:** requests a structured answer with summary, cross-document comparisons, conflicts, evidence gaps, and conclusion. Claims must cite `[S#]` passages; the existing verifier remains the gatekeeper.
- **Evaluation:** `evaluation/retrieval_benchmark.py` computes source-level Recall@K, Precision@K, and MRR against a manually labeled question set. These metrics are **not** evidence of answer correctness or semantic entailment.

The ranking and threshold are heuristics, not calibrated probabilities. The LLM can fail to emit valid JSON, in which case the analyst falls back to raw text and the verifier still checks the answer. End-to-end runs with a live hosted LLM are not included until you run `python -m evaluation.run_samples` with an API key; see `results/` for recorded runs and the mode each used.
