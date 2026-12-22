"""Последовательный прогон обеих ролей Groq с контрольными суммами и возобновлением."""
import argparse
import hashlib
import json
import os
import platform
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from .evaluate_v2 import ROOT, build_state
from orchestrator_prototype.src.orchestration import cartographer, chronicler, graph, knowledge


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    load_dotenv(ROOT / '.env', override=True)
    os.environ.update(LANGSMITH_TRACING='false', LANGCHAIN_TRACING_V2='false')
    cases = [json.loads(line) for line in args.inputs.read_text().splitlines() if line.strip()]
    assert len({c['case_id'] for c in cases}) == len(cases)
    for case in cases:
        assert set(case) == {'case_id', 'role', 'input'}
        assert set(case['input']) == {'history'} and case['role'] in {'analyst', 'interviewer'}
    files = sorted((ROOT / 'orchestrator_prototype/src').rglob('*.py'))
    files += sorted((ROOT / 'guardrail').rglob('*.py'))
    files += sorted(knowledge.KB_DIR.rglob('*.json'))
    files += [Path(__file__), Path(__file__).with_name('evaluate_v2.py')]
    fingerprint = {'files': {str(p.relative_to(ROOT)): digest(p) for p in files},
                   'inputs_sha256': digest(args.inputs), 'model': 'openai/gpt-oss-120b',
                   'provider': 'Groq', 'temperature': 0, 'reasoning_effort': 'low',
                   'python': platform.python_version(),
                   'packages': {p: version(p) for p in ['langchain-openai', 'langgraph', 'openai', 'pydantic']},
                   'mode': 'independent_v2_cases_with_same_turn_analyst_context'}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['fingerprint'] != fingerprint:
            parser.error('Конфигурация изменилась: используйте новую папку результатов.')
    else:
        manifest = {'run_id': 'v2-groq-' + uuid.uuid4().hex[:12],
                    'created_at': datetime.now(timezone.utc).isoformat(), 'fingerprint': fingerprint}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    results_path = out / 'responses.jsonl'
    results = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            result = json.loads(line)
            results[result['case_id']] = result
    client = ChatOpenAI(base_url='https://api.groq.com/openai/v1',
                        api_key=os.environ['GROQ_API_KEY'], model=fingerprint['model'],
                        reasoning_effort='low', temperature=0, timeout=60, max_retries=0)
    observed = {}
    actual_observe = graph.observe_llm

    def observe(*call_args):
        for attempt in range(4):
            try:
                response = actual_observe(*call_args)
                break
            except Exception as error:
                http_status = getattr(error, 'status_code', None)
                headers = getattr(getattr(error, 'response', None), 'headers', {})
                retry_after = headers.get('retry-after')
                observed.update(error_type=type(error).__name__, http_status=http_status,
                                retry_after=retry_after)
                try:
                    wait = max(1, float(retry_after)) + 1
                except (TypeError, ValueError):
                    wait = 10
                if http_status != 429 or attempt == 3 or wait > 60:
                    raise
                observed['rate_limit_retries'] = attempt + 1
                print(f'Лимит частоты: ожидание {wait:g} сек.', flush=True)
                time.sleep(wait)
        for key in ['error_type', 'http_status', 'retry_after']:
            observed.pop(key, None)
        parsed = response.get('parsed') if isinstance(response, dict) else None
        if isinstance(parsed, graph.Analysis):
            observed['analysis'] = parsed.model_dump()
        raw = response.get('raw') if isinstance(response, dict) else response
        observed['tool_calls'] = getattr(raw, 'tool_calls', [])
        observed['usage'] = getattr(raw, 'usage_metadata', None)
        observed['schema_valid'] = parsed is not None if isinstance(response, dict) else None
        return response

    chronicler.LOG_FILE = out / 'events.jsonl'
    cartographer.MAP_DIR = out / 'identity_maps'
    analyst_context = {}
    with patch.object(graph.llm, 'analyst_llm', return_value=client), \
            patch.object(graph.llm, 'interviewer_llm', return_value=client), \
            patch.object(graph, 'observe_llm', side_effect=observe), \
            results_path.open('a', encoding='utf-8') as stream:
        for case in sorted(cases, key=lambda c: c['role'] != 'analyst'):
            case_id, role = case['case_id'], case['role']
            history = case['input']['history']
            anchor = history[-1]['turn_id'] if history else None
            previous = results.get(case_id)
            if previous and previous['status'] in {'completed', 'fallback', 'goal_pivot'}:
                if role == 'analyst':
                    analyst_context[anchor] = previous['output']
                continue
            session = manifest['run_id'] + '-' + case_id
            cfg = {'configurable': {'thread_id': session}}
            observed.clear()
            started = time.perf_counter()
            result = {'case_id': case_id, 'role': role, 'output': None, 'status': 'not_run',
                      'run_id': manifest['run_id'], 'created_at': datetime.now(timezone.utc).isoformat()}
            with chronicler.event_context(session, uuid.uuid4().hex,
                                         experiment_id=manifest['run_id'], case_id=case_id, llm_mode='api'):
                state = build_state(history, session)
                if history and state['verdict'] != 'allowed':
                    result.update(status='blocked', reason=state['verdict'])
                elif role == 'analyst':
                    update = graph.analyst_node(state, cfg)
                    if update.get('pipeline_error'):
                        result.update(status='error', reason=update['pipeline_error'])
                    else:
                        output = {'hypothesis': update['hypothesis'], 'missing_targets': update['missing'],
                                  'stage_id': update['stage_id']}
                        result.update(status='completed', output=output)
                        analyst_context[anchor] = output
                else:
                    context = analyst_context.get(anchor)
                    if context:
                        state.update(stage_id=context['stage_id'], missing=context['missing_targets'])
                    result['analyst_context'] = 'available' if context else 'not_available'
                    update = graph.interviewer_node(state, cfg)
                    if update.get('pipeline_error'):
                        result.update(status='error', reason=update['pipeline_error'])
                    else:
                        tool = update['last_tool_result']
                        result.update(status=tool['source'] if tool['source'] != 'model' else 'completed',
                                      output={'next_question': update['messages'][-1].content}, tool_validation=tool)
            result.update(observed=dict(observed), elapsed_ms=round((time.perf_counter()-started)*1000, 3))
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            print(f"{case_id} {result['status']} {result['elapsed_ms']} ms", flush=True)
            if observed.get('http_status') in {401, 403, 429} or observed.get('error_type') == 'APIConnectionError':
                print('Остановка после ошибки доступа/квоты. Retry-After: ' + str(observed.get('retry_after')), flush=True)
                return 2
            time.sleep(2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
