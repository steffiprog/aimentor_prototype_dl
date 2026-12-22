"""Проверки протокола инструментов и телеметрии: LLM и вердикт гардрейла — заглушки."""
import json
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from guardrail.inference import Decision
from orchestrator_prototype.run import run_session
from orchestrator_prototype.src.orchestration import graph as module
from orchestrator_prototype.src.orchestration import chronicler
from orchestrator_prototype.src.orchestration.evaluation import summarize


class EvaluationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(patch.stopall)
        self.log_file = Path(self.temp.name)/'events.jsonl'
        self.session = uuid.uuid4().hex
        self.config = {'configurable':{'thread_id':self.session},
                       'metadata':{'case_id':'case-1','experiment_id':'stub-tests','llm_mode':'stub'}}
        self.targets = ['professional_action']
        self.called = {'analyst':0,'interviewer':0}
        self.fail_role = None
        self.parse_error = False
        self.make_hypothesis = False
        self.forced_quotes = None
        self.response = self.tool_reply()
        patch.object(chronicler,'LOG_FILE',self.log_file).start()
        patch.object(module.cartographer,'MAP_DIR',Path(self.temp.name)/'maps').start()
        patch.object(module.guardrail,'classify_detailed',return_value=Decision('allowed',{},'stub_verdict')).start()
        owner = self

        class Analyst:
            model_name = 'stub-analyst'
            def with_structured_output(self,*args,**kwargs): return self
            def invoke(self,messages):
                owner.called['analyst'] += 1
                if owner.fail_role == 'analyst':raise TimeoutError('PRIVATE_SECRET_ERROR')
                hypothesis = None
                if owner.make_hypothesis:
                    quotes = owner.forced_quotes
                    if quotes is None:
                        quotes = [next(m.content for m in reversed(messages) if m.type == 'human')]
                    hypothesis = module.Hypothesis(section=module.knowledge.SECTIONS[0],
                        statement='Предварительное наблюдение', quotes=quotes, status='single_observation')
                parsed = module.Analysis(stage_id='stage_02_practice_research',missing_targets=owner.targets,hypothesis=hypothesis)
                return {'raw':AIMessage(content='PRIVATE_RAW',usage_metadata={'input_tokens':10,'output_tokens':5,'total_tokens':15}),
                        'parsed':None if owner.parse_error else parsed,
                        'parsing_error':ValueError('PRIVATE_PARSE') if owner.parse_error else None}

        class Interviewer:
            model_name = 'stub-interviewer'
            def bind_tools(self,*args,**kwargs): return self
            def invoke(self,messages):
                owner.called['interviewer'] += 1
                if owner.fail_role=='interviewer':raise TimeoutError('PRIVATE_SECRET_ERROR')
                return owner.response

        patch.object(module.llm,'analyst_llm',return_value=Analyst()).start()
        patch.object(module.llm,'interviewer_llm',return_value=Interviewer()).start()
        self.graph = module.build_graph()

    @staticmethod
    def tool_reply(name='ask_library_question',args=None):
        return SimpleNamespace(tool_calls=[{'name':name,'args':args if args is not None else
            {'question_id':'q_visible_action','text':'Что вы сделали?'}}], invalid_tool_calls=[],
            usage_metadata={'input_tokens':11,'output_tokens':7,'total_tokens':18},content='PRIVATE_RESPONSE')

    def invoke(self):
        return self.graph.invoke({'messages':[HumanMessage(content='PRIVATE_REFLECTION')],
            'session_id':self.session,'stage_id':'stage_02_practice_research','missing':[],'asked':[],'hypothesis':None},self.config)

    def events(self,kind=None):
        events = [json.loads(line) for line in self.log_file.read_text().splitlines()]
        return [e for e in events if e['event']==kind] if kind else events

    def test_unknown_missing_target_stops_before_interviewer_and_map(self):
        self.targets = ['professional_action', 'PRIVATE_UNKNOWN_TARGET']
        self.make_hypothesis = True
        result = self.invoke()
        self.assertEqual(result['pipeline_error'], 'analyst_targets_error')
        self.assertIsNone(result['hypothesis'])
        self.assertEqual(self.called['interviewer'], 0)
        self.assertEqual(module.cartographer.load_map(self.session), {})
        self.assertFalse(self.events('missing_targets_validation')[0]['accepted'])
        self.assertNotIn('PRIVATE_UNKNOWN_TARGET', self.log_file.read_text())

    def test_valid_tool_executes_and_logs_usage(self):
        result = self.invoke()
        self.assertEqual(result['messages'][-1].content,'Что вы сделали?')
        self.assertEqual(result['asked'],['q_visible_action'])
        self.assertEqual(result['last_tool_result']['source'],'model')
        metrics = summarize(self.events())
        self.assertEqual(metrics['proposal_metrics']['fully_valid_proposal_rate'],1)
        self.assertEqual(metrics['execution_metrics']['model']['success_rate'],1)
        self.assertEqual(metrics['llm_metrics']['analyst']['known_token_totals']['total_tokens'],15)
        self.assertEqual(metrics['llm_metrics']['interviewer']['known_token_totals']['total_tokens'],18)

    def test_unknown_tool_cannot_pass_with_valid_question_id(self):
        self.response = self.tool_reply('PRIVATE_UNAUTHORIZED_TOOL',{'question_id':'q_visible_action','text':'PRIVATE_MODEL_TEXT'})
        result = self.invoke()
        self.assertEqual(result['last_tool_result']['validation_reason'],'unknown_tool')
        self.assertEqual(result['last_tool_result']['source'],'fallback')
        self.assertEqual(result['messages'][-1].content,module.knowledge.QUESTIONS['q_visible_action']['text'])
        self.assertEqual(self.called['interviewer'],1)
        self.assertNotIn('PRIVATE_UNAUTHORIZED_TOOL',self.log_file.read_text())
        self.assertNotIn('PRIVATE_MODEL_TEXT',self.log_file.read_text())
        metrics = summarize(self.events())
        self.assertEqual(metrics['proposal_metrics']['fully_valid_proposal_rate'],0)
        self.assertEqual(metrics['execution_metrics']['model']['attempts'],0)
        self.assertEqual(metrics['execution_metrics']['fallback']['success_rate'],1)

    def test_multiple_calls_not_partially_executed(self):
        self.response.tool_calls *= 2
        result = self.invoke()
        self.assertEqual(result['last_tool_result']['validation_reason'],'expected_exactly_one_call')
        self.assertEqual(len(self.events('tool_execution')),1)
        self.assertEqual(self.events('tool_execution')[0]['source'],'fallback')

    def test_bad_arguments_are_replaced_without_retry(self):
        self.response = self.tool_reply(args={'question_id':'q_visible_action','text':'PRIVATE','extra':True})
        self.invoke()
        self.assertEqual(self.events('tool_validation')[0]['validation_reason'],'invalid_arguments')
        self.assertEqual(self.called['interviewer'],1)

    def test_free_forbidden_when_library_has_candidate(self):
        self.response = self.tool_reply('ask_free_question',{'text':'PRIVATE_QUESTION'})
        result = self.invoke()
        self.assertEqual(result['last_tool_result']['validation_reason'],'library_question_available')
        self.assertNotEqual(result['messages'][-1].content,'PRIVATE_QUESTION')

    def test_free_allowed_for_uncovered_target(self):
        self.targets = ['case_evidence']
        self.response = self.tool_reply('ask_free_question',{'text':'Что осталось непонятным?'})
        result = self.invoke()
        self.assertTrue(result['last_tool_result']['model_call_accepted'])
        self.assertEqual(result['asked'],[])
        self.assertEqual(result['messages'][-1].content,'Что осталось непонятным?')

    def test_missing_call_fallback_to_stage_without_candidates(self):
        self.targets = ['case_evidence']
        self.response.tool_calls = []
        result = self.invoke()
        self.assertEqual(result['last_tool_result']['source'],'fallback')
        self.assertTrue(result['last_tool_result']['question_delivered'])
        self.assertEqual(self.events('tool_execution')[0]['tool'],'ask_free_question')

    def test_failed_execution_does_not_mark_question_asked(self):
        broken = Mock()
        broken.invoke.side_effect = RuntimeError('PRIVATE_EXECUTION_ERROR')
        with patch.object(module,'ask_library_question',broken):
            result = self.invoke()
        self.assertEqual(result['asked'],[])
        self.assertEqual(result['pipeline_error'],'question_execution_error')
        self.assertEqual(self.events('tool_execution')[0]['execution_success'],False)
        self.assertNotIn('PRIVATE_EXECUTION_ERROR',self.log_file.read_text())
        self.assertEqual(self.events('request_end')[0]['status'],'handled_error')

    def test_llm_failure_stops_and_does_not_log_error_message(self):
        for role in ['analyst','interviewer']:
            with self.subTest(role=role):
                self.fail_role=role
                result=self.invoke()
                self.assertEqual(result['pipeline_error'],role+'_response_error')
                self.assertNotIn('PRIVATE_SECRET_ERROR',self.log_file.read_text())
                self.assertFalse((Path(self.temp.name)/'maps').exists())
        self.assertEqual(self.events('request_end')[-1]['status'],'handled_error')

    def test_correlation_and_privacy(self):
        self.invoke()
        events=self.events()
        self.assertEqual(len({e['request_id'] for e in events}),1)
        self.assertTrue(all(e['request_id'] for e in events))
        self.assertTrue(all(e['session']==self.session and e['case_id']=='case-1' for e in events))
        text=self.log_file.read_text()
        for secret in ['PRIVATE_REFLECTION','PRIVATE_RAW','PRIVATE_RESPONSE']:
            self.assertNotIn(secret,text)
        for e in events:
            self.assertFalse(set(e) & {'text','args','update','messages','prompt','response','error'})

    def test_confirmations_have_separate_request_and_phase(self):
        self.make_hypothesis=True
        result=self.invoke()
        self.assertIn('__interrupt__',result)
        proposal = result['__interrupt__'][0].value['hypothesis']
        self.assertEqual(proposal['quote'], 'PRIVATE_REFLECTION')
        self.assertEqual(module.cartographer.load_map(self.session), {})
        result = self.graph.invoke(Command(resume='да'), self.config)
        self.assertTrue(result['map_saved'])
        self.assertEqual(module.cartographer.load_map(self.session)[proposal['section']][0]['quote'],
                         proposal['quote'])
        ends=self.events('request_end')
        self.assertEqual([e['phase'] for e in ends],['message','confirmation'])
        self.assertEqual(ends[0]['status'],'awaiting_confirmation')
        self.assertNotEqual(ends[0]['request_id'],ends[1]['request_id'])
        writes=[e for e in self.events('tool_execution') if e['tool']=='save_to_map']
        self.assertEqual(len(writes),1)
        self.assertEqual(writes[0]['source'],'consent')

    def test_rejecting_proposal_keeps_map_empty(self):
        self.make_hypothesis = True
        self.assertIn('__interrupt__', self.invoke())
        result = self.graph.invoke(Command(resume='нет'), self.config)
        self.assertFalse(result['map_saved'])
        self.assertEqual(module.cartographer.load_map(self.session), {})

    def test_retrying_save_keeps_one_entry(self):
        self.make_hypothesis = True
        proposal = self.invoke()['__interrupt__'][0].value['hypothesis']
        self.graph.invoke(Command(resume='да'), self.config)
        module.cartographer.save_to_map(self.session, **proposal)
        card = module.cartographer.load_map(self.session)
        self.assertEqual(len(card[proposal['section']]), 1)

    def test_saving_multiple_quotes_links_each_reflection(self):
        first = self.invoke()
        source = next(message for message in first['messages'] if message.type == 'human')
        self.make_hypothesis = True
        next_message = HumanMessage(content='Вторая рефлексия', id='second-reflection')
        self.forced_quotes = [source.content, next_message.content]
        result = self.graph.invoke({'messages': [next_message]}, self.config)
        proposal = result['__interrupt__'][0].value['hypothesis']
        expected = [{'source_message_id': source.id, 'quote': source.content},
                    {'source_message_id': next_message.id, 'quote': next_message.content}]
        self.assertEqual(proposal['evidence'], expected)
        self.assertEqual(module.cartographer.load_map(self.session), {})
        self.graph.invoke(Command(resume='да'), self.config)
        card = module.cartographer.load_map(self.session)
        self.assertEqual(card[proposal['section']][0]['evidence'], expected)
        self.assertEqual(card[proposal['section']][0]['source_message_id'], source.id)

    def test_one_invalid_quote_rejects_the_whole_proposal(self):
        self.invoke()
        self.make_hypothesis = True
        self.forced_quotes = ['PRIVATE_REFLECTION', 'PRIVATE_REFLECTION Вторая']
        result = self.graph.invoke({'messages': [HumanMessage(content='Вторая рефлексия')]}, self.config)
        self.assertFalse(result.get('__interrupt__'))
        self.assertEqual(self.events('analysis_validation')[-1]['validation_reason'], 'quote_not_found')
        self.assertEqual(module.cartographer.load_map(self.session), {})

    def test_console_previews_quote_and_reads_only_saved_entries(self):
        self.make_hypothesis = True
        self.forced_quotes = ['Первый фрагмент', 'Второй фрагмент']
        revised = 'В этом эпизоде психолог уточнил обстоятельства.'
        answers = ['Первый фрагмент. Второй фрагмент.', 'правка', revised, '/map', 'да', '/map', '']
        with patch('builtins.input', side_effect=answers), patch('builtins.print') as printed:
            run_session(self.graph, self.session)
        messages = [str(call.args[0]) for call in printed.call_args_list if call.args]
        preview = messages.index('Предложение для карты')
        empty = messages.index('В карте текущей сессии пока нет записей.')
        saved = messages.index('Карта профессиональной идентичности')
        self.assertLess(preview, empty)
        self.assertLess(empty, saved)
        self.assertIn(f'Тезис — {revised}', messages[preview:empty])
        self.assertIn(f'Тезис — {revised}', messages[saved:])
        for label in ('Цитата 1 — «Первый фрагмент»', 'Цитата 2 — «Второй фрагмент»'):
            self.assertIn(label, messages[preview:empty])
            self.assertIn(label, messages[saved:])

    def test_revision_requires_a_new_decision_and_preserves_evidence(self):
        self.make_hypothesis = True
        initial = self.invoke()['__interrupt__'][0].value['hypothesis']
        revised = 'Уточнённая формулировка'
        result = self.graph.invoke(
            Command(resume={'action': 'revise', 'statement': revised}), self.config)
        self.assertFalse(result['map_saved'])
        self.assertEqual(self.events('consent'), [])
        self.assertEqual(module.cartographer.load_map(self.session), {})
        self.assertEqual(result['__interrupt__'][0].value['hypothesis'], dict(initial, statement=revised))
        denied = self.graph.invoke(Command(resume='нет'), self.config)
        self.assertFalse(denied['map_saved'])
        self.assertEqual(module.cartographer.load_map(self.session), {})

    def test_risk_in_revision_routes_to_guardrail_and_cannot_save(self):
        self.make_hypothesis = True
        self.invoke()
        with patch.object(module.guardrail, 'classify_detailed',
                          return_value=Decision('risk', {}, 'stub_verdict')) as guard:
            result = self.graph.invoke(
                Command(resume={'action': 'revise', 'statement': 'REFLECTION_REVISION'}), self.config)
        self.assertEqual(guard.call_args.args[0], 'REFLECTION_REVISION')
        self.assertEqual(result['verdict'], 'risk')
        self.assertFalse(result.get('__interrupt__'))
        self.assertEqual(module.cartographer.load_map(self.session), {})
        self.assertEqual(self.events('consent'), [])

    def test_missing_usage_is_null_not_zero(self):
        self.response.usage_metadata=None
        self.invoke()
        metric=summarize(self.events())['llm_metrics']['interviewer']
        self.assertEqual(metric['calls_with_usage'],0)
        self.assertIsNone(metric['known_token_totals']['total_tokens'])

    def test_task_metrics_require_gold_and_ignore_fallback_success(self):
        self.response=self.tool_reply('PRIVATE_BAD_TOOL')
        self.invoke()
        self.assertIsNone(summarize(self.events())['task_evaluation']['expected_tool_match_rate'])
        gold=[{'case_id':'case-1','expected_tool':'ask_library_question','acceptable_question_ids':['q_visible_action']}]
        metric=summarize(self.events(),gold)['task_evaluation']
        self.assertEqual(metric['expected_tool_match_rate'],0)
        self.assertEqual(metric['expected_library_id_match_rate'],0)

    def test_duplicate_events_do_not_double_count(self):
        self.invoke()
        events=self.events()
        original=summarize(events)
        duplicate=summarize(events+events)
        self.assertEqual(original['event_count'],duplicate['event_count'])
        self.assertEqual(duplicate['duplicate_events_ignored'],len(events))
        self.assertEqual(original['proposal_metrics'],duplicate['proposal_metrics'])

    def test_gold_matches_successful_library_selection(self):
        self.invoke()
        gold=[{'case_id':'case-1','expected_tool':'ask_library_question','acceptable_question_ids':['q_visible_action']}]
        scores=summarize(self.events(),gold)['task_evaluation']
        self.assertEqual(scores['expected_tool_match_rate'],1)
        self.assertEqual(scores['expected_library_id_match_rate'],1)

    def test_parse_error_stops_before_interviewer(self):
        self.parse_error=True
        result=self.invoke()
        self.assertEqual(result['pipeline_error'],'analyst_response_error')
        self.assertEqual(self.called['interviewer'],0)
        self.assertEqual(self.events('llm_call')[0]['status'],'parse_error')
        self.assertNotIn('PRIVATE_PARSE',self.log_file.read_text())

    def test_map_error_is_logged_without_claim_of_unchanged_file(self):
        self.make_hypothesis=True
        self.invoke()
        with patch.object(module.cartographer,'save_to_map',side_effect=OSError('PRIVATE_DISK')):
            result=self.graph.invoke(Command(resume='да'),self.config)
        self.assertEqual(result['pipeline_error'],'map_write_error')
        self.assertFalse(result['map_saved'])
        self.assertEqual(self.called['interviewer'],0)
        self.assertFalse(self.events('tool_execution')[0]['execution_success'])
        self.assertNotIn('PRIVATE_DISK',self.log_file.read_text())
        self.assertNotIn('Карта не обновлялась',result['messages'][-1].content)

    def test_gold_id_string_cannot_be_treated_as_substring_match(self):
        self.invoke()
        bad=[{'case_id':'case-1','expected_tool':'ask_library_question',
              'acceptable_question_ids':'q_visible_action_extra'}]
        with self.assertRaises(ValueError):
            summarize(self.events(),bad)

    def test_latency_aggregation_and_empty_data(self):
        from orchestrator_prototype.src.orchestration.evaluation import latency_stats
        self.assertEqual(latency_stats([{'elapsed_ms':10},{'elapsed_ms':30}]),
                         {'count':2,'median_ms':20,'p95_ms':29})
        self.assertIsNone(summarize([])['proposal_metrics']['fully_valid_proposal_rate'])
        self.assertEqual(summarize([{'schema_version':1}])['unsupported_events_ignored'],1)
