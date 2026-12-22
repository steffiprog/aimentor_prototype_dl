"""Прогон ролей на отложенных синтетических кейсах V2."""
import argparse
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from orchestrator_prototype.src.orchestration import cartographer, chronicler, graph, knowledge


ROOT = Path(__file__).resolve().parents[2]
INITIAL_STAGE = 'stage_02_practice_research'
KEYS = {'analyst': 'GEMINI_API_KEY', 'interviewer': 'GROQ_API_KEY'}


def build_state(history, session):
    messages = []
    last_verdict = None
    for turn in history:
        messages.append(AIMessage(content=turn['question']))
        decision, reply = graph.check_message(
            HumanMessage(content=turn['reflection'], id=turn['turn_id']), turn['question'])
        messages.append(reply)
        last_verdict = decision.label
    asked_texts = {turn['question'] for turn in history}
    asked = [qid for qid, question in knowledge.QUESTIONS.items() if question['text'] in asked_texts]
    return {'session_id': session, 'stage_id': INITIAL_STAGE, 'messages': messages,
            'asked': asked, 'missing': [], 'verdict': last_verdict}


def run_evaluation(cases, run_id, available, write):
    analyst_history = {}
    for case in sorted(cases, key=lambda case: case['role'] != 'analyst'):
        role = case['role']
        case_id = case['case_id']
        history = case['input']['history']
        anchor = history[-1]['turn_id'] if history else None
        result = {'case_id': case_id, 'role': role, 'output': None, 'status': 'not_run'}
        if not available[role]:
            result['reason'] = 'missing_provider_key'
            write(result)
            continue
        session = f'{run_id}-{case_id}'
        cfg = {'configurable': {'thread_id': session}}
        with chronicler.event_context(session, uuid.uuid4().hex, experiment_id=run_id,
                                      case_id=case_id, llm_mode='api'):
            state = build_state(history, session)
            if history and state['verdict'] != 'allowed':
                result.update(status='blocked', reason=state['verdict'])
            elif role == 'analyst':
                analysis = graph.analyst_node(state, cfg)
                if analysis.get('pipeline_error'):
                    result.update(status='error', reason=analysis['pipeline_error'])
                else:
                    analyst_history[anchor] = analysis
                    result.update(status='completed', output={
                        'hypothesis': analysis['hypothesis'],
                        'missing_targets': analysis['missing'],
                    })
            else:
                context = analyst_history.get(anchor)
                if context:
                    state.update(stage_id=context['stage_id'], missing=context['missing'])
                question = graph.interviewer_node(state, cfg)
                tool = question.get('last_tool_result') or {}
                if question.get('pipeline_error'):
                    result.update(status='error', reason=question['pipeline_error'])
                else:
                    result.update(status='fallback' if tool['source'] == 'fallback' else 'completed',
                                  output={'next_question': question['messages'][-1].content},
                                  analyst_context='available' if context else 'not_available',
                                  tool_validation=tool)
        write(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    args = parser.parse_args()
    load_dotenv(args.env_file)
    os.environ['LANGSMITH_TRACING'] = 'false'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    keys = dict(KEYS)
    if os.getenv("ANALYST_PROVIDER", "google") == "groq":
        keys["analyst"] = "GROQ_API_KEY"
    available = {role: bool(os.environ.get(key, '').strip()) for role, key in keys.items()}
    if not any(available.values()):
        parser.exit(2, 'Для прогона нужен хотя бы один локальный ключ GEMINI_API_KEY или GROQ_API_KEY.\n')
    cases = [json.loads(line) for line in args.inputs.read_text(encoding='utf-8').splitlines() if line.strip()]
    for case in cases:
        if set(case) != {'role', 'case_id', 'input'} or set(case['input']) != {'history'}:
            parser.error('Нужен файл входов evaluation_inputs.jsonl без эталонной разметки.')
        if case['role'] not in KEYS:
            parser.error('Неизвестная роль в наборе кейсов.')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    chronicler.LOG_FILE = args.output_dir / 'events.jsonl'
    cartographer.MAP_DIR = args.output_dir / 'identity_maps'
    run_id = 'v2-' + uuid.uuid4().hex[:12]
    with (args.output_dir / 'responses.jsonl').open('w', encoding='utf-8') as stream:
        def write(result):
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            print(f"{result['case_id']} {result['status']}", flush=True)
        run_evaluation(cases, run_id, available, write)


if __name__ == '__main__':
    main()
