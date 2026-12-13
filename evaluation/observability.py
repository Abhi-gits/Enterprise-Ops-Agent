import json
from datetime import datetime, timezone
from config import LOG_PATH

def record(event, **fields):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {'timestamp': datetime.now(timezone.utc).isoformat(), 'event': event, **fields}
    with LOG_PATH.open('a', encoding='utf-8') as file:
        file.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')
    return entry
