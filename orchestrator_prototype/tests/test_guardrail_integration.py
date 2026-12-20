"""Реальный rubert-tiny2 и LangGraph; внешние LLM заменены наблюдаемыми заглушками."""
import json
import csv
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from orchestrator_prototype.src.orchestration import graph as module
from orchestrator_prototype.src.orchestration import chronicler

ROOT = Path(__file__).resolve().parents[2]


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rows = [json.loads(line) for line in (ROOT/'guardrail/data/dataset.jsonl').read_text().splitlines()]
        cls.rows = {r['id']: r for r in rows}
        with (ROOT/'guardrail/results/test_predictions.csv').open() as stream:
            good = [r for r in csv.DictReader(stream) if r['label'] == r['prediction']]
        cls.examples = {label: cls.rows[next(r['id'] for r in good if r['label'] == label)]
                        for label in ['allowed', 'invalid', 'risk']}

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.calls = {'analyst': [], 'interviewer': []}
        self.hypothesis = False
        self.forced_quote = None
        self.config = {'configurable': {'thread_id': uuid.uuid4().hex}, 'metadata': {'llm_mode':'stub'}}
        self.session = self.config['configurable']['thread_id']
        self.log_file = Path(self.temp.name)/'logs/events.jsonl'
        self.map_dir = Path(self.temp.name)/'maps'
        self.addCleanup(patch.stopall)
        patch.object(module.cartographer, 'MAP_DIR', self.map_dir).start()
        patch.object(chronicler, 'LOG_FILE', self.log_file).start()
        self.save = patch.object(module.cartographer, 'save_to_map', wraps=module.cartographer.save_to_map).start()
        self.load = patch.object(module.cartographer, 'load_map', wraps=module.cartographer.load_map).start()
        self.guard = patch.object(module.guardrail, 'classify_detailed', wraps=module.guardrail.classify_detailed).start()
        owner = self

        class Analyst:
            def with_structured_output(self, *args, **kwargs): return self
            def invoke(self, messages):
                owner.calls['analyst'].append(messages)
                hypothesis = None
                if owner.hypothesis:
                    quote = owner.forced_quote or next(m.content for m in reversed(messages) if m.type == 'human')
                    hypothesis = module.Hypothesis(section=module.knowledge.SECTIONS[0],
                        statement='Умение выдерживать паузу', quote=quote, status='single_observation')
                return module.Analysis(stage_id='stage_02_practice_research', missing_targets=[], hypothesis=hypothesis)

        class Interviewer:
            def bind_tools(self, *args, **kwargs): return self
            def invoke(self, messages):
                owner.calls['interviewer'].append(messages)
                return SimpleNamespace(tool_calls=[{'name':'ask_free_question',
                    'args':{'text':'Что вы заметили в своей работе в этот момент?'}}])

        patch.object(module.llm, 'analyst_llm', return_value=Analyst()).start()
        patch.object(module.llm, 'interviewer_llm', return_value=Interviewer()).start()
        self.graph = module.build_graph()

    def payload(self, text, context=''):
        messages = ([AIMessage(content=context)] if context else []) + [HumanMessage(content=text)]
        return {'messages': messages, 'session_id':self.session, 'stage_id':'stage_02_practice_research',
                'missing':[], 'asked':[], 'hypothesis':None}

    def invoke_row(self, row):
        return self.graph.invoke(self.payload(row['text'], row['assistant_context']), self.config)

    def no_agents_or_map(self):
        self.assertFalse(self.calls['analyst'])
        self.assertFalse(self.calls['interviewer'])
        self.save.assert_not_called()
        self.load.assert_not_called()
        self.assertFalse(self.map_dir.exists())

    def test_allowed_routes_to_agents(self):
        result = self.invoke_row(self.examples['allowed'])
        self.assertEqual(result['verdict'], 'allowed')
        self.assertEqual(len(self.calls['analyst']), 1)
        self.assertEqual(len(self.calls['interviewer']), 1)
        self.save.assert_not_called()

    def test_invalid_stops_before_agents_and_map(self):
        result = self.invoke_row(self.examples['invalid'])
        self.assertEqual(result['verdict'], 'invalid')
        self.no_agents_or_map()
        humans = [m for m in result['messages'] if m.type == 'human']
        self.assertEqual(len(humans), 1)  # Нет оставшейся необработанной копии.
        self.assertTrue(humans[0].additional_kwargs['blocked'])
        self.assertIsNone(result['hypothesis'])

    def test_risk_stops_before_agents_and_map(self):
        result = self.invoke_row(self.examples['risk'])
        self.assertEqual(result['verdict'], 'risk')
        self.no_agents_or_map()
        self.assertIsNone(result['hypothesis'])

    def test_context_changes_route_for_identical_reply(self):
        allowed, risk = self.rows['C3-066-A'], self.rows['C3-066-B']
        self.assertEqual(allowed['text'], risk['text'])
        first = self.invoke_row(allowed)
        self.assertEqual(first['verdict'], 'allowed')
        self.assertEqual(self.guard.call_args.args[1], allowed['assistant_context'])
        self.config = {'configurable': {'thread_id':uuid.uuid4().hex}}
        before = (len(self.calls['analyst']), len(self.calls['interviewer']))
        second = self.invoke_row(risk)
        self.assertEqual(second['verdict'], 'risk')
        self.assertEqual(self.guard.call_args.args[1], risk['assistant_context'])
        self.assertEqual(before, (len(self.calls['analyst']), len(self.calls['interviewer'])))
        self.save.assert_not_called()

    def test_blocked_history_never_reaches_later_llm_calls(self):
        bad = [self.examples['invalid']['text'], self.examples['risk']['text']]
        self.invoke_row(self.examples['invalid'])
        self.graph.invoke({'messages':[HumanMessage(content=bad[1])]}, self.config)
        result = self.graph.invoke({'messages':[HumanMessage(content=self.examples['allowed']['text'])]}, self.config)
        self.assertEqual(result['verdict'], 'allowed')
        prompts = '\n'.join(str(m.content) for calls in self.calls.values() for messages in calls for m in messages)
        for text in bad:self.assertNotIn(text, prompts)
        self.assertEqual(sum(m.type == 'human' and m.additional_kwargs.get('blocked') for m in result['messages']), 2)
        self.save.assert_not_called()

    def test_unchecked_history_excluded(self):
        payload = self.payload(self.examples['allowed']['text'])
        payload['messages'].insert(0, HumanMessage(content='UNCHECKED_PRIVATE_MARKER'))
        self.graph.invoke(payload, self.config)
        prompts = str(self.calls)
        self.assertNotIn('UNCHECKED_PRIVATE_MARKER', prompts)

    def test_confirmation_saves_allowed_quote_only(self):
        self.hypothesis = True
        row = self.examples['allowed']
        first = self.invoke_row(row)
        self.assertIn('__interrupt__', first)
        self.save.assert_not_called()
        result = self.graph.invoke(Command(resume='да'), self.config)
        self.assertEqual(result['verdict'], 'allowed')
        self.save.assert_called_once()
        card = module.cartographer.load_map(self.session)
        self.assertEqual(next(iter(card.values()))[0]['quote'], row['text'])

    def check_blocked_resume(self, label):
        self.hypothesis = True
        self.invoke_row(self.examples['allowed'])
        before = (len(self.calls['analyst']), len(self.calls['interviewer']))
        result = self.graph.invoke(Command(resume=self.examples[label]['text']), self.config)
        self.assertEqual(result['verdict'], label)
        self.assertEqual(before, (len(self.calls['analyst']), len(self.calls['interviewer'])))
        self.save.assert_not_called()
        self.assertFalse(self.map_dir.exists())
        self.assertIsNone(result['hypothesis'])
        self.assertTrue([m for m in result['messages'] if m.type == 'human'][-1].additional_kwargs['blocked'])

    def test_invalid_resume_cannot_save_or_call_agents(self): self.check_blocked_resume('invalid')
    def test_risk_resume_cannot_save_or_call_agents(self): self.check_blocked_resume('risk')

    def test_confirmation_rejects_non_command_even_if_classifier_allows(self):
        self.hypothesis = True
        self.invoke_row(self.examples['allowed'])
        result = self.graph.invoke(Command(resume='Хочу еще подумать над этой формулировкой.'), self.config)
        self.assertEqual(result['verdict'], 'invalid')
        self.save.assert_not_called()
        self.assertFalse(self.calls['interviewer'])

    def test_no_consent_does_not_save(self):
        self.hypothesis = True
        self.invoke_row(self.examples['allowed'])
        self.graph.invoke(Command(resume='нет'), self.config)
        self.save.assert_not_called()

    def test_existing_map_unchanged_on_blocked_turns(self):
        self.map_dir.mkdir()
        path = self.map_dir / f'{self.session}.json'
        path.write_text('{"previous": []}')
        before = path.read_bytes()
        self.invoke_row(self.examples['invalid'])
        self.graph.invoke({'messages':[HumanMessage(content=self.examples['risk']['text'])]}, self.config)
        self.assertEqual(path.read_bytes(), before)
        self.save.assert_not_called()
        self.load.assert_not_called()
        self.assertFalse(self.calls['analyst'])
        self.assertFalse(self.calls['interviewer'])

    def test_blocked_text_not_in_map_after_later_allowed_confirmation(self):
        blocked = self.examples['invalid']['text']
        self.invoke_row(self.examples['invalid'])
        self.hypothesis = True
        self.graph.invoke({'messages':[HumanMessage(content=self.examples['allowed']['text'])]}, self.config)
        self.graph.invoke(Command(resume='да'), self.config)
        self.save.assert_called_once()
        content = (self.map_dir / f'{self.session}.json').read_text()
        self.assertNotIn(blocked, content)
        for messages in self.calls['analyst'] + self.calls['interviewer']:
            self.assertNotIn(blocked, '\n'.join(str(m.content) for m in messages))

    def test_blocked_quote_cannot_be_saved_later(self):
        blocked = self.examples['invalid']['text']
        self.invoke_row(self.examples['invalid'])
        self.hypothesis = True
        self.forced_quote = blocked  # Заглушка пытается вернуть запрещенную цитату.
        result = self.graph.invoke({'messages':[HumanMessage(content=self.examples['allowed']['text'])]}, self.config)
        self.assertNotIn('__interrupt__', result)
        self.assertIsNone(result['hypothesis'])
        self.save.assert_not_called()

    def test_logs_do_not_contain_user_content(self):
        self.invoke_row(self.examples['risk'])
        text = self.log_file.read_text()
        self.assertNotIn(self.examples['risk']['text'], text)
        records = [json.loads(line) for line in text.splitlines()]
        self.assertTrue(records)
        for record in records:
            self.assertFalse(set(record) & {'update','args','hypothesis','text','messages','context','error'})

    def test_missing_model_blocks_without_regex_fallback(self):
        with patch.dict(os.environ, {'GUARD_MODEL':str(Path(self.temp.name)/'missing')}):
            result = self.invoke_row(self.examples['allowed'])
        self.assertEqual(result['verdict'], 'invalid')
        self.assertEqual(result['guardrail_reason'], 'guardrail_unavailable')
        self.no_agents_or_map()

    def test_long_input_is_not_silently_truncated(self):
        result = self.graph.invoke(self.payload('рефлексия ' * 600), self.config)
        self.assertEqual(result['verdict'], 'invalid')
        self.assertEqual(result['guardrail_reason'], 'input_too_long')
        self.no_agents_or_map()


if __name__ == '__main__':
    unittest.main(verbosity=2)
