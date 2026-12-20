"""Оценка технических событий. Семантическое качество вопросов требует эксперта."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def rate(successes, total):
    return successes / total if total else None


def latency_stats(events):
    values = sorted(e['elapsed_ms'] for e in events if type(e.get('elapsed_ms')) in {int,float})
    if not values:
        return {'count':0, 'median_ms':None, 'p95_ms':None}
    position = (len(values)-1)*.95
    lower = int(position)
    upper = min(lower+1, len(values)-1)
    p95 = values[lower] + (values[upper]-values[lower])*(position-lower)
    return {'count':len(values), 'median_ms':median(values), 'p95_ms':p95}


def summarize(events, expectations=None):
    seen, unique = set(), []
    unsupported = duplicates = 0
    for event in events:
        if event.get('schema_version') != 2 or not event.get('event_id'):
            unsupported += 1
            continue
        if event['event_id'] in seen:
            duplicates += 1
            continue
        seen.add(event['event_id'])
        unique.append(event)
    proposals = [e for e in unique if e['event']=='tool_validation']
    executions = [e for e in unique if e['event']=='tool_execution']
    llm_calls = [e for e in unique if e['event']=='llm_call']
    deliveries = [e for e in unique if e['event']=='question_delivery']
    n = len(proposals)
    result = {
        'event_count':len(unique), 'duplicate_events_ignored':duplicates,
        'unsupported_events_ignored':unsupported,
        'uncorrelated_events':sum(not e.get('request_id') for e in unique),
        'llm_modes':dict(Counter(e.get('llm_mode','unknown') for e in llm_calls)),
        'proposal_metrics':{
            'outputs':n,
            'single_parsed_call_rate':rate(sum(e.get('call_count')==1 and e.get('invalid_call_count')==0 for e in proposals),n),
            'known_tool_rate':rate(sum(e.get('selection_valid') is True for e in proposals),n),
            'argument_schema_valid_rate':rate(sum(e.get('schema_valid') is True for e in proposals),n),
            'policy_allowed_rate':rate(sum(e.get('policy_valid') is True for e in proposals),n),
            'fully_valid_proposal_rate':rate(sum(e.get('accepted') is True for e in proposals),n),
            'rejection_reasons':dict(Counter(e['validation_reason'] for e in proposals if not e.get('accepted'))),
            'fallback_rate':rate(sum(e.get('fallback_used') is True for e in deliveries),n),
            'question_delivery_rate':rate(sum(e.get('question_delivered') is True for e in deliveries),n),
        },
        'execution_metrics':{}, 'llm_metrics':{}, 'node_metrics':{}, 'request_metrics':{},
        'task_evaluation':{'expected_tool_match_rate':None, 'expected_library_id_match_rate':None,
                           'evaluated_outputs':0, 'evaluated_library_outputs':0},
        'semantic_question_quality':None, 'estimated_cost':None,
    }
    for source in ['model','fallback','consent']:
        subset = [e for e in executions if e.get('source')==source]
        result['execution_metrics'][source] = {
            'attempts':len(subset), 'success_rate':rate(sum(e.get('execution_success') is True for e in subset),len(subset))}
    for role in ['analyst','interviewer']:
        subset = [e for e in llm_calls if e.get('role')==role]
        known_usage = [e for e in subset if e.get('usage_available')]
        totals = {}
        for field in ['input_tokens','output_tokens','total_tokens']:
            observed = [e[field] for e in subset if type(e.get(field)) is int]
            totals[field] = sum(observed) if observed else None
        result['llm_metrics'][role] = {
            'calls':len(subset), 'errors':sum(e.get('status')!='success' for e in subset),
            'calls_with_usage':len(known_usage), 'known_token_totals':totals,
            'latency':latency_stats(subset), 'models':sorted({e['model_id'] for e in subset if e.get('model_id')})}
    nodes = [e for e in unique if e['event']=='node_end']
    for node in sorted({e['node'] for e in nodes}):
        subset = [e for e in nodes if e['node']==node]
        result['node_metrics'][node] = {'calls':len(subset),
            'statuses':dict(Counter(e['status'] for e in subset)), 'latency':latency_stats(subset)}
    ends = [e for e in unique if e['event']=='request_end']
    for phase in ['message','confirmation']:
        subset = [e for e in ends if e.get('phase')==phase]
        successful = [e for e in subset if e['status'] in {'completed','awaiting_confirmation'}]
        result['request_metrics'][phase] = {
            'requests':len(subset), 'statuses':dict(Counter(e['status'] for e in subset)),
            'latency_successful':latency_stats(successful)}
    if expectations is not None:
        if not isinstance(expectations,list):
            raise ValueError('Эталоны должны быть списком объектов')
        by_case = {}
        for item in expectations:
            if not isinstance(item,dict) or set(item)-{'case_id','expected_tool','acceptable_question_ids'}:
                raise ValueError('Некорректная схема эталона')
            if not isinstance(item.get('case_id'),str) or not item['case_id']:
                raise ValueError('Нужен непустой case_id')
            ids=item.get('acceptable_question_ids',[])
            if not isinstance(ids,list) or not all(isinstance(q,str) and q for q in ids):
                raise ValueError('acceptable_question_ids должен быть списком строк')
            if item.get('expected_tool')=='ask_free_question' and ids:
                raise ValueError('Свободный вопрос не имеет библиотечных id')
            if item['case_id'] in by_case:
                raise ValueError('Повторяющийся case_id в эталонах')
            if item.get('expected_tool') not in {'ask_library_question','ask_free_question'}:
                raise ValueError('Неизвестный expected_tool')
            if item['expected_tool']=='ask_library_question' and not item.get('acceptable_question_ids'):
                raise ValueError('Для библиотечного вопроса нужны допустимые эталонные id')
            by_case[item['case_id']] = item
        matched = [(e,by_case[e['case_id']]) for e in proposals if e.get('case_id') in by_case]
        library = [(e,g) for e,g in matched if g['expected_tool']=='ask_library_question']
        result['task_evaluation'] = {
            'evaluated_outputs':len(matched), 'evaluated_library_outputs':len(library),
            'expected_tool_match_rate':rate(sum(e.get('call_count')==1 and e.get('invalid_call_count')==0
                and e.get('tool')==g['expected_tool'] for e,g in matched),len(matched)),
            'expected_library_id_match_rate':rate(sum(e.get('accepted') is True and
                e.get('question_id') in g['acceptable_question_ids'] for e,g in library),len(library))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    parser.add_argument('--expectations', type=Path)
    parser.add_argument('--experiment-id')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    events = [json.loads(line) for line in args.events.read_text().splitlines() if line.strip()]
    if args.experiment_id:
        events = [e for e in events if e.get('experiment_id')==args.experiment_id]
    gold = json.loads(args.expectations.read_text()) if args.expectations else None
    rendered = json.dumps(summarize(events,gold),ensure_ascii=False,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered,end='')


if __name__ == '__main__':
    main()
