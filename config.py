import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(path):
    """Load KEY=VALUE lines from .env without overriding variables already set in the environment."""
    if not path.is_file():
        return
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key, value = key.strip(), value.strip().strip('"\'')
        if key and value:
            os.environ.setdefault(key, value)


_load_dotenv(BASE_DIR / '.env')

ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY', '')
ANTHROPIC_BASE_URL = os.getenv('ANTHROPIC_BASE_URL', 'https://api.anthropic.com').rstrip('/')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
OLLAMA_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')

# LLM_PROVIDER: anthropic | openai (any OpenAI-compatible endpoint) | ollama. Auto-detected from keys if unset.
LLM_PROVIDER = os.getenv('LLM_PROVIDER') or (
    'anthropic' if ANTHROPIC_API_KEY else 'openai' if OPENAI_API_KEY else 'ollama')
_DEFAULT_MODELS = {'anthropic': 'claude-sonnet-5-5', 'openai': 'gpt-4o-mini', 'ollama': 'llama3.2:3b'}
LLM_MODEL = (os.getenv('LLM_MODEL')
             or (os.getenv('OLLAMA_MODEL') if LLM_PROVIDER == 'ollama' else None)
             or _DEFAULT_MODELS.get(LLM_PROVIDER, ''))
MODEL = LLM_MODEL  # backwards-compatible alias

CHROMA_PATH = os.getenv('CHROMA_PATH', str(BASE_DIR / 'chroma_data'))
LOG_PATH = BASE_DIR / 'logs' / 'events.jsonl'
