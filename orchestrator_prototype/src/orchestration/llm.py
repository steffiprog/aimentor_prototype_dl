"""Две роли LLM. Имена моделей меняются в .env без правки кода."""
import os
from functools import lru_cache

from langchain_openai import ChatOpenAI


@lru_cache(maxsize=1)
def analyst_llm():
    model = os.getenv('ANALYST_MODEL', 'gemma-4-26b-a4b-it')
    provider = os.getenv('ANALYST_PROVIDER', 'google')
    if provider not in {'google', 'groq'}:
        raise ValueError('Unknown ANALYST_PROVIDER')
    # Gemma отклоняет thinking/reasoning параметры; для Gemini сохраняем low.
    options = {} if model.startswith('gemma-') else {'reasoning_effort': 'low'}
    return ChatOpenAI(
        base_url=("https://api.groq.com/openai/v1" if provider == "groq"
                  else "https://generativelanguage.googleapis.com/v1beta/openai/"),
        api_key=os.environ["GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"],
        model=model, timeout=30, max_retries=2, **options)


@lru_cache(maxsize=1)
def interviewer_llm():
    return ChatOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        model=os.getenv("INTERVIEWER_MODEL", "openai/gpt-oss-120b"),
        reasoning_effort="low", temperature=0.2, timeout=30, max_retries=2)
