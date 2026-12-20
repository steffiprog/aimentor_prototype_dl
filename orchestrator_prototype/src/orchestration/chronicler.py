"""Структурированные события для оценки, без текста рефлексий и содержимого карты."""
import json
import re
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.runnables import RunnableConfig

LOG_FILE = Path(__file__).resolve().parents[2] / 'logs' / 'events.jsonl'
_CONTEXT = ContextVar('chronicle_context', default={})
_LOCK = threading.Lock()
SAFE_FIELDS = {
    'node', 'elapsed_ms', 'status', 'verdict', 'guardrail_reason', 'agreed',
    'tool', 'source', 'execution_id', 'execution_success', 'error_type',
    'message_count', 'hypothesis_present', 'role', 'model_id',
    'input_tokens', 'output_tokens', 'total_tokens', 'usage_available',
    'accepted', 'validation_reason', 'call_count', 'invalid_call_count',
    'selection_valid', 'schema_valid', 'policy_valid', 'question_id',
    'fallback_used', 'question_delivered',
}


def _identifier(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', value):
        raise ValueError('Идентификаторы событий должны создаваться приложением')
    return value


@contextmanager
def event_context(session, request_id, *, phase='message', experiment_id=None,
                  case_id=None, llm_mode='unknown'):
    context = {'session': _identifier(session), 'request_id': _identifier(request_id),
               'phase': phase if phase in {'message','confirmation'} else 'message',
               'experiment_id': _identifier(experiment_id), 'case_id': _identifier(case_id),
               'llm_mode': llm_mode if llm_mode in {'stub','api','unknown'} else 'unknown'}
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def log(session_id, event: str, **data) -> None:
    context = _CONTEXT.get()
    record = {'schema_version': 2, 'event_id': uuid.uuid4().hex,
              'ts': datetime.now(timezone.utc).isoformat(),
              **context, 'session': _identifier(session_id) if session_id else context.get('session'),
              'event': event, **{key: value for key, value in data.items() if key in SAFE_FIELDS}}
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, LOG_FILE.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def _token_usage(response):
    raw = response.get('raw') if isinstance(response, dict) else response
    metadata = getattr(raw, 'usage_metadata', None)
    if not isinstance(metadata, dict):
        metadata = {}
    result = {}
    for key in ['input_tokens','output_tokens','total_tokens']:
        value = metadata.get(key)
        result[key] = value if type(value) is int and value >= 0 else None
    result['usage_available'] = any(result[k] is not None for k in ['input_tokens','output_tokens','total_tokens'])
    return result


def observe_llm(session_id, role, model, invoke):
    """Один фактический вызов: модель, длительность и доступный usage без prompts/response."""
    started = time.perf_counter()
    model_id = getattr(model, 'model_name', None) or getattr(model, 'model', None)
    if not isinstance(model_id, str):
        model_id = None
    try:
        response = invoke()
    except Exception as error:
        log(session_id, 'llm_call', role=role, model_id=model_id, status='error',
            elapsed_ms=round((time.perf_counter()-started)*1000, 3),
            error_type=type(error).__name__, usage_available=False,
            input_tokens=None, output_tokens=None, total_tokens=None)
        raise
    parse_error = response.get('parsing_error') if isinstance(response, dict) else None
    log(session_id, 'llm_call', role=role, model_id=model_id,
        status='parse_error' if parse_error else 'success',
        error_type=type(parse_error).__name__ if parse_error else None,
        elapsed_ms=round((time.perf_counter()-started)*1000, 3), **_token_usage(response))
    return response


def logged(name: str):
    def wrap(node):
        def inner(state, config: RunnableConfig):
            session = config['configurable']['thread_id']
            started = time.perf_counter()
            log(session, 'node_start', node=name)
            try:
                update = node(state)
            except Exception as error:
                status = 'interrupted' if type(error).__name__ == 'GraphInterrupt' else 'error'
                log(session, 'node_end', node=name, status=status,
                    elapsed_ms=round((time.perf_counter()-started)*1000, 3),
                    error_type=None if status == 'interrupted' else type(error).__name__)
                raise
            log(session, 'node_end', node=name, status='success',
                elapsed_ms=round((time.perf_counter()-started)*1000, 3),
                verdict=update.get('verdict'), guardrail_reason=update.get('guardrail_reason'),
                message_count=len(update.get('messages', [])),
                hypothesis_present=bool(update.get('hypothesis')))
            return update
        return inner
    return wrap
