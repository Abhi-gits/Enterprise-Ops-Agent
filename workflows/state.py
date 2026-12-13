from typing import TypedDict, Any

class AgentState(TypedDict, total=False):
    question: str
    history: list[dict]
    plan: list[str]
    tasks: list[dict]
    sources: list[dict]
    draft: str
    analysis: dict
    answer: str
    validation: dict
    metrics: dict
    trace: list[dict]
    feedback: dict
    retries: int
    status: str
    error: str
