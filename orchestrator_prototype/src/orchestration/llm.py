"""Две роли LLM. Имена моделей меняются в .env без правки кода."""
import os
from functools import lru_cache

from langchain_openai import ChatOpenAI


@lru_cache(maxsize=1)
def analyst_llm():
    # Для Gemini 3.x temperature не передаём
    return ChatOpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ["GEMINI_API_KEY"],
        model=os.getenv("ANALYST_MODEL", "gemini-3.8-flash"),
        reasoning_effort="low", timeout=30, max_retries=2)


@lru_cache(maxsize=1)
def interviewer_llm():
    return ChatOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        model=os.getenv("INTERVIEWER_MODEL", "openai/gpt-oss-120b"),
        reasoning_effort="low", temperature=0.2, timeout=30, max_retries=2)
