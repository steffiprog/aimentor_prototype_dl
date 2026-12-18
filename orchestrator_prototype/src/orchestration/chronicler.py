"""Технические события без текстов, контекста, гипотез и содержимого карты."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from langchain_core.runnables import RunnableConfig

LOG_FILE = Path(__file__).resolve().parents[2] / 'logs' / 'events.jsonl'
SAFE_FIELDS = {'latency', 'verdict', 'guardrail_reason', 'agreed', 'tool', 'ok',
               'error_type', 'message_count', 'hypothesis_present'}


def log(session_id: str, event: str, **data) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    safe = {key: value for key, value in data.items() if key in SAFE_FIELDS}
    record = {'ts': datetime.now(timezone.utc).isoformat(),
              'session': session_id, 'event': event, **safe}
    with LOG_FILE.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def logged(name: str):
    def wrap(node):
        def inner(state, config: RunnableConfig):
            session = config['configurable']['thread_id']
            start = time.perf_counter()
            try:
                update = node(state)
            except Exception as error:
                if type(error).__name__ != 'GraphInterrupt':
                    log(session, f'{name}.error', error_type=type(error).__name__)
                raise
            log(session, name, latency=round(time.perf_counter() - start, 3),
                verdict=update.get('verdict'), guardrail_reason=update.get('guardrail_reason'),
                message_count=len(update.get('messages', [])),
                hypothesis_present=bool(update.get('hypothesis')))
            return update
        return inner
    return wrap
