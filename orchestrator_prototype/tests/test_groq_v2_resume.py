"""Проверки возобновления оценки без API и без доступа к ключам."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from orchestrator_prototype.scripts import evaluate_groq_v2 as runner


class ResumeTests(unittest.TestCase):
    def test_resume_reuses_analyst_context_without_repeating_successful_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            inputs = base / 'inputs.jsonl'
            history = [{'turn_id': 'T01', 'question': 'Вопрос', 'reflection': 'Синтетический ответ'}]
            cases = [{'case_id': 'A01', 'role': 'analyst', 'input': {'history': history}},
                     {'case_id': 'I01', 'role': 'interviewer', 'input': {'history': history}}]
            inputs.write_text('\n'.join(json.dumps(c) for c in cases))
            output = base / 'output'
            argv = ['evaluate_groq_v2', '--inputs', str(inputs), '--output-dir', str(output)]
            analysis = {'hypothesis': None, 'missing': ['competency'], 'stage_id': 'stage_02_practice_research'}
            delivered = {'messages': [AIMessage('Что было важно?')],
                         'last_tool_result': {'source': 'model', 'question_delivered': True}}
            with patch('sys.argv', argv), patch.object(runner, 'load_dotenv'), \
                    patch.dict(os.environ, {'GROQ_API_KEY': 'synthetic-test-key'}), \
                    patch.object(runner, 'ChatOpenAI'), patch.object(runner.time, 'sleep'), \
                    patch.object(runner, 'build_state', return_value={'verdict': 'allowed'}), \
                    patch.object(runner.graph, 'analyst_node', return_value=analysis) as analyst, \
                    patch.object(runner.graph, 'interviewer_node', return_value=delivered) as interviewer, \
                    patch.object(runner.chronicler, 'LOG_FILE', base / 'events.jsonl'), \
                    patch.object(runner.cartographer, 'MAP_DIR', base / 'maps'):
                self.assertEqual(runner.main(), 0)
                self.assertEqual(interviewer.call_args.args[0]['missing'], ['competency'])
                # Имитируем обрыв между ролями: остаётся только сохранённый Аналитик.
                responses = output / 'responses.jsonl'
                responses.write_text(responses.read_text().splitlines()[0] + '\n')
                self.assertEqual(runner.main(), 0)
                self.assertEqual(analyst.call_count, 1)
                self.assertEqual(interviewer.call_count, 2)
                self.assertEqual(interviewer.call_args.args[0]['missing'], ['competency'])
                self.assertEqual(runner.main(), 0)
                self.assertEqual(interviewer.call_count, 2)
                self.assertEqual(len(responses.read_text().splitlines()), 2)
                # Изменённые входы нельзя незаметно примешать к старой серии.
                cases[0]['input']['history'][0]['reflection'] = 'Другой ответ'
                inputs.write_text('\n'.join(json.dumps(c) for c in cases))
                with self.assertRaises(SystemExit) as error:
                    runner.main()
                self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
