"""Воспроизводимый пример телеметрии с намеренно ошибочными заглушками, без API."""
import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import HumanMessage
from guardrail.inference import Decision
from orchestrator_prototype.src.orchestration import graph as module, chronicler
from orchestrator_prototype.src.orchestration.evaluation import summarize


def call(name='ask_library_question', **args):
    return {'name':name,'args':args or {'question_id':'q_visible_action','text':'Что вы сделали в этот момент?'}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,
                        default=Path(__file__).resolve().parents[1]/'reports/stub_evaluation')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    path=args.output_dir/'events.jsonl'
    if path.exists():
        raise FileExistsError('Используйте новый output-dir, чтобы не смешать запуски')
    cases=[
        ('valid_library',['professional_action'],[call()]),
        ('valid_free',['uncovered_target'],[call('ask_free_question',text='Что еще важно в этом эпизоде?')]),
        ('unknown_tool',['professional_action'],[call('untrusted_tool')]),
        ('extra_argument',['professional_action'],[call(question_id='q_visible_action',text='Вопрос?',extra=True)]),
        ('multiple_calls',['professional_action'],[call(),call()]),
        ('free_when_library_available',['professional_action'],[call('ask_free_question',text='Вопрос?')]),
        ('missing_call',['professional_action'],[]),
        ('wrong_target',['professional_action'],[call(question_id='q_values',text='Вопрос?')]),
    ]
    gold=[]
    for case_id,targets,calls in cases:
        class Analyst:
            model_name='stub-analyst'
            def with_structured_output(self,*args,**kwargs):return self
            def invoke(self,messages):
                return module.Analysis(stage_id='stage_02_practice_research',missing_targets=targets,hypothesis=None)
        class Interviewer:
            model_name='stub-interviewer'
            def bind_tools(self,*args,**kwargs):return self
            def invoke(self,messages):
                return SimpleNamespace(tool_calls=calls,invalid_tool_calls=[],usage_metadata=None)
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(chronicler,'LOG_FILE',path), \
             patch.object(module.cartographer,'MAP_DIR',Path(temporary)/'maps'), \
             patch.object(module.guardrail,'classify_detailed',return_value=Decision('allowed',{},'stub_verdict')), \
             patch.object(module.llm,'analyst_llm',return_value=Analyst()), \
             patch.object(module.llm,'interviewer_llm',return_value=Interviewer()):
            graph=module.build_graph()
            graph.invoke({'messages':[HumanMessage(content='Синтетический эпизод для проверки маршрутизации.')],
                'session_id':case_id,'stage_id':'stage_02_practice_research','missing':[],'asked':[],'hypothesis':None},
                {'configurable':{'thread_id':case_id},
                 'metadata':{'case_id':case_id,'experiment_id':'stub-demo','llm_mode':'stub'}})
        expected='ask_free_question' if case_id=='valid_free' else 'ask_library_question'
        gold.append({'case_id':case_id,'expected_tool':expected,
                     'acceptable_question_ids':[] if expected=='ask_free_question' else ['q_visible_action']})
    events=[json.loads(line) for line in path.read_text().splitlines()]
    result=summarize(events,gold)
    result['purpose']='Controlled software checks, not a quality or latency benchmark of real LLMs.'
    (args.output_dir/'expectations.json').write_text(json.dumps(gold,ensure_ascii=False,indent=2)+'\n')
    (args.output_dir/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
