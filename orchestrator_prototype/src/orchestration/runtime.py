"""Измеряем отдельные invoke, не включая время ожидания ответа человека."""
import time
import uuid

from langgraph.types import Command

from .chronicler import event_context, log


class ObservedGraph:
    def __init__(self, compiled):
        self.compiled = compiled

    def invoke(self, payload, config=None, **kwargs):
        config = dict(config or {})
        configurable = dict(config.get('configurable', {}))
        session = configurable['thread_id']
        metadata = config.get('metadata') or {}
        phase = 'confirmation' if isinstance(payload, Command) else 'message'
        request_id = uuid.uuid4().hex
        config['configurable'] = configurable
        with event_context(session, request_id, phase=phase,
                           experiment_id=metadata.get('experiment_id'),
                           case_id=metadata.get('case_id'), llm_mode=metadata.get('llm_mode','unknown')):
            started = time.perf_counter()
            log(session, 'request_start')
            try:
                result = self.compiled.invoke(payload, config, **kwargs)
            except Exception as error:
                log(session, 'request_end', status='error', error_type=type(error).__name__,
                    elapsed_ms=round((time.perf_counter()-started)*1000, 3))
                raise
            status = 'awaiting_confirmation' if result.get('__interrupt__') else 'completed'
            if result.get('pipeline_error'):
                status = 'handled_error'
            log(session, 'request_end', status=status, verdict=result.get('verdict'),
                elapsed_ms=round((time.perf_counter()-started)*1000, 3))
            return result

    def __getattr__(self, name):
        # Совместимость с get_state/get_graph; request-level метрики относятся к invoke.
        return getattr(self.compiled, name)
