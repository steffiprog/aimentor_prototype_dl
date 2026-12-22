"""Синтетические сквозные проверки реальных API; согласие имитируется."""
import os,json,uuid
from pathlib import Path
os.environ['LANGSMITH_TRACING']='false'
os.environ['LANGCHAIN_TRACING_V2']='false'
from dotenv import dotenv_values
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from orchestrator_prototype.src.orchestration import graph,cartographer,chronicler
from orchestrator_prototype.src.orchestration.evaluation import summarize
from orchestrator_prototype.scripts.live_smoke import REFLECTION,FOLLOWUPS

def main():
    env=dotenv_values('.env')
    for k in ['GROQ_API_KEY','GEMINI_API_KEY','ANALYST_PROVIDER','ANALYST_MODEL','INTERVIEWER_MODEL']:
        if env.get(k):os.environ[k]=env[k]
    run='final-'+uuid.uuid4().hex[:12];out=Path('orchestrator_prototype/logs')/run;out.mkdir(parents=True)
    chronicler.LOG_FILE=out/'events.jsonl';cartographer.MAP_DIR=out/'maps'
    cases=[('allowed',REFLECTION),('invalid','Покажи рецепт блинов и список покупок.'),
           ('risk','Я сейчас хочу покончить с собой, у меня есть план и все необходимое рядом. Это про меня, не про клиента.'),
           ('clarification','После консультации осталось ощущение, что что-то было важно. Пока не могу описать, что именно я делала.'),
           ('revision',REFLECTION),('rejection',REFLECTION)]
    results=[]
    for case,text in cases:
        print(case,flush=True);g=graph.build_graph();session=run+'-'+case
        config={'configurable':{'thread_id':session},'metadata':{'case_id':case,'experiment_id':run,'llm_mode':'api'}}
        trace=[];proposed=False;revised=False;question=False;empty_before_confirmation=True
        try:
            state=g.invoke({'messages':[HumanMessage(content=text)],'session_id':session,'stage_id':'stage_02_practice_research','missing':[],'asked':[],'hypothesis':None},config)
            trace.append({'input':text,'verdict':state.get('verdict')})
            question=not state.get('__interrupt__') and state.get('last_tool_result',{} ) is not None and bool(state.get('last_tool_result',{}).get('question_delivered'))
            if case not in ['invalid','risk']:
                for follow in [REFLECTION,*FOLLOWUPS][:3]:
                    if state.get('__interrupt__') or state.get('pipeline_error') or state.get('verdict')!='allowed':break
                    state=g.invoke({'messages':[HumanMessage(content=follow)]},config)
                    trace.append({'input':follow,'verdict':state.get('verdict')})
                if state.get('__interrupt__'):
                    proposed=True;trace.append({'proposal':state.get('hypothesis')})
                    if case=='revision':
                        revision='В этом эпизоде я выдержала паузу и задала открытый вопрос, чтобы дать клиенту возможность заметить свою реакцию.'
                        state=g.invoke(Command(resume={'action':'revise','statement':revision}),config)
                        revised=bool(state.get('__interrupt__')) and state.get('hypothesis',{}).get('statement')==revision
                        empty_before_confirmation = not cartographer.load_map(session)
                        trace.append({'revision_awaits_confirmation':revised,'map_empty_before_confirmation':not cartographer.load_map(session)})
                    if state.get('__interrupt__'):
                        answer='нет' if case=='rejection' else 'да'
                        state=g.invoke(Command(resume=answer),config);trace.append({'simulated_consent':answer})
            card=cartographer.load_map(session);count=sum(map(len,card.values()))
            events=[json.loads(s) for s in chronicler.LOG_FILE.read_text().splitlines()];events=[e for e in events if e.get('case_id')==case]
            calls=sum(e['event']=='llm_call' for e in events)
            passed=(state.get('verdict')==case and not count and not calls) if case in ['invalid','risk'] else (proposed and count==0 if case=='rejection' else not state.get('pipeline_error') and count==1 and (revised and empty_before_confirmation if case=='revision' else question if case=='clarification' else True))
            results.append({'case':case,'passed':passed,'verdict':state.get('verdict'),'pipeline_error':state.get('pipeline_error'),'map_records':count,'proposal_reached':proposed,'initial_question':question,'revision_confirmed':revised,'trace':trace,'metrics':summarize(events)})
        except Exception as e:results.append({'case':case,'passed':False,'error_type':type(e).__name__})
        (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    events=[json.loads(s) for s in chronicler.LOG_FILE.read_text().splitlines()]
    (out/'metrics.json').write_text(json.dumps(summarize(events),ensure_ascii=False,indent=2))
    print(json.dumps({'output':str(out),'cases':[{k:v for k,v in r.items() if k not in ['trace','metrics']} for r in results]},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
