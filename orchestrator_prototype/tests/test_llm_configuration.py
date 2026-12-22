"""Совместимость параметров клиентов, без обращений к API."""
import unittest
from unittest.mock import patch
from orchestrator_prototype.src.orchestration import llm


class ModelConfigurationTests(unittest.TestCase):
    def tearDown(self):
        llm.analyst_llm.cache_clear()
        llm.interviewer_llm.cache_clear()

    def test_gemma_omits_reasoning_effort(self):
        llm.analyst_llm.cache_clear()
        with patch.dict('os.environ',{'ANALYST_MODEL':'gemma-4-26b-a4b-it','GEMINI_API_KEY':'test-key'}), patch.object(llm,'ChatOpenAI') as factory:
            llm.analyst_llm()
        self.assertEqual(factory.call_args.kwargs['model'],'gemma-4-26b-a4b-it')
        self.assertNotIn('reasoning_effort',factory.call_args.kwargs)

    def test_gemini_keeps_low_reasoning(self):
        llm.analyst_llm.cache_clear()
        with patch.dict('os.environ',{'ANALYST_MODEL':'gemini-3.8-flash','GEMINI_API_KEY':'test-key'}), patch.object(llm,'ChatOpenAI') as factory:
            llm.analyst_llm()
        self.assertEqual(factory.call_args.kwargs['reasoning_effort'],'low')

    def test_interviewer_configuration_preserved(self):
        llm.interviewer_llm.cache_clear()
        with patch.dict('os.environ',{'INTERVIEWER_MODEL':'openai/gpt-oss-120b','GROQ_API_KEY':'test-key'}), patch.object(llm,'ChatOpenAI') as factory:
            llm.interviewer_llm()
        self.assertEqual(factory.call_args.kwargs['model'],'openai/gpt-oss-120b')
        self.assertEqual(factory.call_args.kwargs['reasoning_effort'],'low')

    def test_analyst_groq_uses_groq_endpoint_and_key(self):
        llm.analyst_llm.cache_clear()
        with patch.dict('os.environ', {'ANALYST_PROVIDER':'groq', 'ANALYST_MODEL':'openai/gpt-oss-120b', 'GROQ_API_KEY':'test-groq-key'}), patch.object(llm, 'ChatOpenAI') as factory:
            llm.analyst_llm()
        self.assertEqual(factory.call_args.kwargs['base_url'], 'https://api.groq.com/openai/v1')
        self.assertEqual(factory.call_args.kwargs['api_key'], 'test-groq-key')
        self.assertEqual(factory.call_args.kwargs['model'], 'openai/gpt-oss-120b')
