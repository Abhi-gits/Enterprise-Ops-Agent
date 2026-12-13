def memory_agent(state):
    history = [m for m in state.get('history', []) if isinstance(m, dict)
               and m.get('role') in ('user', 'assistant') and isinstance(m.get('content'), str)][-6:]
    return {'history': history, 'trace': state.get('trace', []) +
            [{'agent': 'memory', 'action': 'loaded recent conversation', 'messages': len(history)}]}
