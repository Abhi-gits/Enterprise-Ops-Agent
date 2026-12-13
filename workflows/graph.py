from langgraph.graph import StateGraph, START, END
from workflows.state import AgentState
from agents.memory import memory_agent
from agents.orchestrator import orchestrator_agent, decide_retry
from agents.retriever import make_retriever
from agents.analyst import analyst_agent
from agents.verifier import verifier_agent
from evaluation.observability import record


def build_graph(store):
    graph = StateGraph(AgentState)
    graph.add_node('memory', memory_agent)
    graph.add_node('orchestrator', orchestrator_agent)
    graph.add_node('retriever', make_retriever(store))
    graph.add_node('analyst', analyst_agent)
    graph.add_node('verifier', verifier_agent)

    def route_retrieval(state):
        if state.get('sources'):
            return 'analyst'
        return 'retry' if state.get('retries', 0) < 2 else 'finish'

    def route_validation(state):
        return 'retry' if decide_retry(state) == 'retry_retrieval' else 'finish'

    def retry(state):
        attempt = state.get('retries', 0) + 1
        # Retry failed tasks only, and broaden query vocabulary. Avoid a fixed identical query.
        tasks = [dict(t) for t in state.get('tasks', [])]
        failed = [t for t in tasks if t.get('status') == 'no_evidence']
        if not failed:
            failed = tasks
        for task in failed:
            task['query'] = (task['query'] + ' policy rules restrictions exceptions approval requirements')[:300]
            task['status'] = 'pending'
            task['source_ids'] = []
        if not tasks:
            tasks = [{'id': 'T1', 'objective': 'Find missing evidence',
                      'query': state['question'] + ' policy requirements',
                      'assigned_agent': 'retriever', 'status': 'pending', 'source_ids': []}]
        validation = state.get('validation', {})
        feedback = {'reason': validation.get('reason', ''), 'uncited_claims': validation.get('uncited_claims', [])}
        return {'retries': attempt, 'feedback': feedback, 'tasks': tasks, 'plan': [t['query'] for t in tasks],
                'sources': [], 'draft': '', 'validation': {},
                'trace': state.get('trace', []) + [{'agent': 'orchestrator',
                  'action': 'conditional retrieval retry', 'attempt': attempt,
                  'reason': state.get('validation', {}).get('reason', 'insufficient retrieval')}]}

    def finish(state):
        passed = state.get('validation', {}).get('passed', False)
        reason = state.get('validation', {}).get('reason', 'Insufficient relevant evidence')
        if passed:
            answer = state.get('draft', '')
        elif not state.get('sources') or state.get('analysis', {}).get('extractive'):
            answer = ('Data not available in the knowledge base. Insufficient verified evidence to answer reliably. '
                      'Try rephrasing the question or ingest the relevant documents.')
        else:
            answer = ('Insufficient verified evidence to answer reliably. Review the cited documents or refine the question. '
                      + reason)
        record('query_completed', question=state['question'],
               status='verified' if passed else 'insufficient_evidence',
               metrics=state.get('metrics', {}), validation=state.get('validation', {}),
               tasks=state.get('tasks', []), trace=state.get('trace', []))
        return {'answer': answer, 'status': 'verified' if passed else 'insufficient_evidence'}

    graph.add_node('retry', retry)
    graph.add_node('finish', finish)
    graph.add_edge(START, 'memory')
    graph.add_edge('memory', 'orchestrator')
    graph.add_edge('orchestrator', 'retriever')
    graph.add_conditional_edges('retriever', route_retrieval,
                                {'analyst': 'analyst', 'retry': 'retry', 'finish': 'finish'})
    graph.add_edge('analyst', 'verifier')
    graph.add_conditional_edges('verifier', route_validation,
                                {'finish': 'finish', 'retry': 'retry'})
    graph.add_edge('retry', 'retriever')
    graph.add_edge('finish', END)
    return graph.compile()


def ask(graph, question, history=None):
    if not isinstance(question, str) or not question.strip() or len(question) > 3000:
        raise ValueError('Question must contain 1-3000 characters')
    return graph.invoke({'question': question.strip(), 'history': history or [],
                         'trace': [], 'retries': 0, 'sources': [], 'validation': {}, 'tasks': []})
