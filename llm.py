import requests

try:  # Trust the OS certificate store so corporate TLS-inspection proxies don't cause SSLError.
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from config import (LLM_PROVIDER, LLM_MODEL, ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL,
                    OPENAI_API_KEY, OPENAI_BASE_URL, OLLAMA_URL)


class LLMUnavailable(RuntimeError):
    """Raised when no LLM can be reached; callers fall back to retrieval-only answers."""


def _anthropic(system, user, temperature):
    if not ANTHROPIC_API_KEY:
        raise LLMUnavailable('ANTHROPIC_API_KEY is not set')
    response = requests.post(
        f'{ANTHROPIC_BASE_URL}/v1/messages',
        headers={'x-api-key': ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01'},
        json={'model': LLM_MODEL, 'max_tokens': 2048, 'temperature': temperature,
              'system': system, 'messages': [{'role': 'user', 'content': user}]},
        timeout=120)
    response.raise_for_status()
    return ''.join(b.get('text', '') for b in response.json()['content'] if b.get('type') == 'text').strip()


def _openai(system, user, temperature):
    if not OPENAI_API_KEY:
        raise LLMUnavailable('OPENAI_API_KEY is not set')
    response = requests.post(
        f'{OPENAI_BASE_URL}/chat/completions',
        headers={'Authorization': f'Bearer {OPENAI_API_KEY}'},
        json={'model': LLM_MODEL, 'temperature': temperature,
              'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]},
        timeout=120)
    response.raise_for_status()
    return response.json()['choices'][0]['message']['content'].strip()


def _ollama(system, user, temperature):
    response = requests.post(
        f'{OLLAMA_URL}/api/chat',
        json={'model': LLM_MODEL, 'stream': False, 'options': {'temperature': temperature},
              'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]},
        timeout=180)
    response.raise_for_status()
    return response.json()['message']['content'].strip()


_PROVIDERS = {'anthropic': _anthropic, 'openai': _openai, 'ollama': _ollama}


def generate(system: str, user: str, temperature: float = 0.0) -> str:
    try:
        return _PROVIDERS[LLM_PROVIDER](system, user, temperature)
    except LLMUnavailable:
        raise
    except (requests.RequestException, KeyError, ValueError, IndexError) as exc:
        raise LLMUnavailable(f'{LLM_PROVIDER} LLM unavailable: {exc}') from exc
