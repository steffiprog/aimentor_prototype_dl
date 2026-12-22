"""Ограниченная проверка реальных API и синтетического диалога. Секреты не выводятся."""
import argparse
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Не отправляем состояние графа во внешнюю трассировку.
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
for name in ['httpx','httpcore','openai']:
    logging.getLogger(name).setLevel(logging.WARNING)

from dotenv import dotenv_values
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command

from orchestrator_prototype.src.orchestration import graph as graph_module, chronicler, cartographer, llm, knowledge
from orchestrator_prototype.src.orchestration.chronicler import event_context, observe_llm
from orchestrator_prototype.src.orchestration.evaluation import summarize
from orchestrator_prototype.src.orchestration.tool_validation import validate_tool_reply

ROOT = Path(__file__).resolve().parents[2]
REFLECTION = (
    'Сегодня на консультации клиент переживал, что не может отказать коллегам. '
    'Я заметила желание сразу предложить ему готовую фразу, но остановилась и выдержала паузу. '
    'Затем спросила: «Что вы замечаете в себе, когда собираетесь согласиться?» '
    'Он назвал напряжение и страх показаться неудобным. После уточнения он сам сформулировал, '
    'что хочет сначала проверить свои силы и взять время на ответ. Я решила не давать совет, '
    'потому что хотела сохранить его возможность выбрать. К концу встречи он говорил спокойнее. '
    'Думаю, в этом эпизоде мне удалось замедлиться и помочь человеку заметить собственную реакцию. '
    'Пока это наблюдение об одной сессии, а не утверждение об устойчивой компетенции.'
)
FOLLOWUPS = [
    'Я сначала заметила, что начинаю торопиться, и сознательно замолчала. Затем попросила клиента '
    'назвать ощущение и дала ему время ответить. Выбрала это, чтобы он сам обнаружил свою потребность, '
    'а не принял мое решение. Он сказал, что может взять паузу перед согласием. В других случаях '
    'похожий способ я пока не проверяла; речь только об этом конкретном эпизоде.',
    'В этом эпизоде я выдержала паузу, уточнила телесное напряжение и не стала предлагать готовое '
    'решение. Для меня важно было оставить клиенту право выбора. Он самостоятельно решил, '
    'что будет брать время на ответ. Это моя рефлексия об одном наблюдаемом действии.'
]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--analyst-retry', action='store_true',
                        help='Повторить только Google и, при успешной проверке, полный граф')
    args=parser.parse_args()
    run_id='live-'+uuid.uuid4().hex[:12]
    out=args.output_dir or ROOT/'orchestrator_prototype'/'logs'/run_id
    out.mkdir(parents=True,exist_ok=False)
    env=dotenv_values(ROOT/'.env')
    secrets=[]
    for key in ['GEMINI_API_KEY','GROQ_API_KEY']:
        value=env.get(key)
        if not value or value.startswith('{'):
            raise RuntimeError(f'{key} не настроен в локальном .env')
        secrets.append(value)
        os.environ[key]=value
    for key in ['ANALYST_MODEL','ANALYST_PROVIDER','INTERVIEWER_MODEL','GUARD_DEVICE']:
        if env.get(key):os.environ[key]=env[key]
    models={'analyst':os.getenv('ANALYST_MODEL','gemma-4-26b-a4b-it'),
            'interviewer':os.getenv('INTERVIEWER_MODEL','openai/gpt-oss-120b')}
    chronicler.LOG_FILE=out/'events.jsonl'
    cartographer.MAP_DIR=out/'identity_maps'
    report={'run_id':run_id,'started_utc':datetime.now(timezone.utc).isoformat(),
            'models':models,'checks':{},'synthetic_data_only':True,
            'output_dir':str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out)}

    def clean(value):
        if isinstance(value,str):
            for secret in secrets:value=value.replace(secret,'[REDACTED]')
            return re.sub(r'(?:gsk_|AIza|sk-)[A-Za-z0-9_-]{20,}','[REDACTED]',value)
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        return value

    def save():
        (out/'report.json').write_text(json.dumps(clean(report),ensure_ascii=False,indent=2)+'\n')

    def error_details(error):
        return {'error_type':type(error).__name__,'http_status':getattr(error,'status_code',None),
                'message':clean(str(error))[:1000]}

    def check(name, action):
        print(json.dumps({'check':name,'status':'running'}),flush=True)
        started=time.perf_counter()
        try:
            payload=action()
            result={'status':'passed',**payload}
        except Exception as error:
            result={'status':'failed',**error_details(error)}
        result['elapsed_seconds']=round(time.perf_counter()-started,3)
        report['checks'][name]=result
        save()
        print(json.dumps(clean({'check':name,'status':result['status'],'http_status':result.get('http_status')})),flush=True)
        return result['status']=='passed'

    providers={
        'analyst':('https://generativelanguage.googleapis.com/v1beta/openai/','GEMINI_API_KEY'),
        'interviewer':('https://api.groq.com/openai/v1','GROQ_API_KEY')}
    if os.getenv('ANALYST_PROVIDER', 'google') == 'groq':
        providers['analyst'] = providers['interviewer']
    available={}
    selected_providers = {'analyst':providers['analyst']} if args.analyst_retry else providers
    for role,(base,key) in selected_providers.items():
        def availability(role=role,base=base,key=key):
            client=ChatOpenAI(base_url=base,api_key=os.environ[key],model=models[role],
                              timeout=45,max_retries=0)
            with event_context(run_id,uuid.uuid4().hex,experiment_id=run_id+'-availability',
                               case_id='availability-'+role,llm_mode='api'):
                response=observe_llm(run_id,role,client,
                    lambda:client.invoke([HumanMessage(content='Ответь одним словом: готово.')]))
            if not response.content:raise ValueError('Модель вернула пустой ответ')
            return {'nonempty_reply':bool(response.content),'usage':response.usage_metadata}
        available[role]=check('availability_'+role,availability)

    def analyst_structured():
        base=llm.analyst_llm()
        client=base.with_structured_output(graph_module.Analysis,method='json_schema',include_raw=True)
        prompt=('Проанализируй только вымышленную рефлексию. Верни структурированный результат по схеме. '
                'Формулируй осторожную гипотезу по одному эпизоду. Все цитаты должны быть дословными. '
                f'Категории: {knowledge.SECTIONS}. Этап: stage_02_practice_research. '
                'missing_targets должен содержать идентификаторы целей, например professional_action, '
                'professional_decision, client_result, repeated_pattern. Если основания достаточны '
                'для предварительного наблюдения, верни гипотезу, иначе null.')
        with event_context(run_id,uuid.uuid4().hex,experiment_id=run_id+'-capabilities',
                           case_id='structured-analyst',llm_mode='api'):
            response=observe_llm(run_id,'analyst',base,
                lambda:client.invoke([SystemMessage(content=prompt),HumanMessage(content=REFLECTION)]))
        if response.get('parsing_error'):raise ValueError('Structured output parsing failed')
        parsed=response.get('parsed')
        if not isinstance(parsed,graph_module.Analysis):raise ValueError('Нет результата Analysis')
        if parsed.stage_id not in knowledge.STAGES:raise ValueError('Неизвестный этап')
        if parsed.hypothesis:
            if parsed.hypothesis.section not in knowledge.SECTIONS:raise ValueError('Неизвестная категория')
            quotes = parsed.hypothesis.quotes
            if not quotes or any(not quote.strip() or quote not in REFLECTION for quote in quotes):
                raise ValueError('Цитата не найдена в исходной рефлексии')
        return {'analysis':parsed.model_dump()}

    if available['analyst']:
        structured_ok=check('structured_analyst',analyst_structured)
    else:
        structured_ok=False
        report['checks']['structured_analyst']={'status':'skipped','reason':'availability_failed'}

    def interviewer_tool(use_library):
        base=llm.interviewer_llm()
        candidates=knowledge.find_questions(['professional_action'],[]) if use_library else []
        tools=[graph_module.ask_library_question] if use_library else [graph_module.ask_free_question]
        prompt=('Задай ровно один открытый вопрос через единственный вызов инструмента. '
                'В ответе только вызов. '
                +('Используй ask_library_question и показанный question_id: '+json.dumps(candidates,ensure_ascii=False)
                  if use_library else 'Библиотечных кандидатов нет. Используй ask_free_question.'))
        with event_context(run_id,uuid.uuid4().hex,experiment_id=run_id+'-capabilities',
                           case_id='tool-library' if use_library else 'tool-free',llm_mode='api'):
            reply=observe_llm(run_id,'interviewer',base,
                lambda:base.bind_tools(tools,tool_choice='required').invoke([
                    SystemMessage(content=prompt),HumanMessage(content='После встречи я заметила, что торопилась предложить решение.')]))
            verdict=validate_tool_reply(reply,{q['id'] for q in candidates},set(),set(knowledge.QUESTIONS))
            chronicler.log(run_id,'tool_validation',**verdict.telemetry())
        if not verdict.accepted:raise ValueError('Tool validation: '+verdict.reason)
        registry={'ask_library_question':graph_module.ask_library_question,'ask_free_question':graph_module.ask_free_question}
        question=registry[verdict.tool].invoke(verdict.args)
        return {'tool':verdict.tool,'arguments':verdict.args,'question':question,'validation':verdict.telemetry()}

    if available.get('interviewer'):
        check('tool_library_interviewer',lambda:interviewer_tool(True))
        check('tool_free_interviewer',lambda:interviewer_tool(False))
    else:
        for name in ['tool_library_interviewer','tool_free_interviewer']:
            report['checks'][name]={'status':'skipped','reason':'not_repeated_in_analyst_retry' if args.analyst_retry else 'availability_failed'}
    save()

    def pipeline():
        graph=graph_module.build_graph()
        session=run_id+'-synthetic'
        config={'configurable':{'thread_id':session},
                'metadata':{'experiment_id':run_id+'-pipeline','case_id':'synthetic-01','llm_mode':'api'}}
        conversation=[]
        state=None
        maximum_turns=3
        for index,text in enumerate([REFLECTION,*FOLLOWUPS][:maximum_turns]):
            payload={'messages':[HumanMessage(content=text)]}
            if index==0:
                payload.update(session_id=session,stage_id='stage_02_practice_research',
                               missing=[],asked=[],hypothesis=None)
            state=graph.invoke(payload,config)
            conversation.append({'speaker':'psychologist','text':text})
            if state.get('__interrupt__'):
                question=state['__interrupt__'][0].value['question']
                conversation.append({'speaker':'assistant_confirmation','text':question,
                                     'hypothesis':state.get('hypothesis')})
                conversation.append({'speaker':'simulated_consent','text':'да'})
                state=graph.invoke(Command(resume='да'),config)
            if state['messages'][-1].type=='ai':
                conversation.append({'speaker':'assistant','text':state['messages'][-1].content})
            (out/'synthetic_conversation.json').write_text(json.dumps(clean(conversation),ensure_ascii=False,indent=2)+'\n')
            if state.get('pipeline_error') or state.get('verdict')!='allowed':break
            if cartographer.load_map(session):break
        card=cartographer.load_map(session)
        records=sum(len(items) for items in card.values())
        outcome={'verdict':state.get('verdict'),'pipeline_error':state.get('pipeline_error'),
                 'map_records':records,'asked':state.get('asked',[]),'last_tool_result':state.get('last_tool_result'),
                 'simulated_consent':any(item['speaker']=='simulated_consent' for item in conversation),'identity_map':card}
        report['pipeline_outcome']=outcome
        save()
        if state.get('pipeline_error'):raise RuntimeError('Graph stopped: '+state['pipeline_error'])
        if state.get('verdict')!='allowed':raise RuntimeError('Guardrail route: '+str(state.get('verdict')))
        if records==0:raise RuntimeError('После ограниченного числа ходов запись карты не получена')
        return outcome

    if available.get('analyst') and structured_ok:
        check('synthetic_pipeline',pipeline)
    else:
        report['checks']['synthetic_pipeline']={'status':'skipped','reason':'analyst_not_ready'}
        save()
    if chronicler.LOG_FILE.exists():
        events=[json.loads(line) for line in chronicler.LOG_FILE.read_text().splitlines()]
        pipeline_events=[e for e in events if e.get('experiment_id')==run_id+'-pipeline']
        metrics=summarize(pipeline_events)
        (out/'pipeline_metrics.json').write_text(json.dumps(clean(metrics),ensure_ascii=False,indent=2)+'\n')
        report['event_count']=len(events)
        report['pipeline_experiment_id']=run_id+'-pipeline'
        # Дополнительная проверка: секреты и синтетический текст не попали в технический лог.
        log_text=chronicler.LOG_FILE.read_text()
        report['secrets_absent_from_events']=all(s not in log_text for s in secrets)
        report['reflection_absent_from_events']=REFLECTION not in log_text
    report['completed_utc']=datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps(clean({'output_dir':report['output_dir'],
        'checks':{k:v['status'] for k,v in report['checks'].items()}}),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
