"""Консольный запуск: python run.py"""
import uuid
import sys
from pathlib import Path

# Итоговая папка guardrail расположена рядом с рабочей копией прототипа.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langgraph.types import Command

from src.orchestration.graph import build_graph

load_dotenv()
graph = build_graph()
session = uuid.uuid4().hex[:8]
config = {"configurable": {"thread_id": session}, "metadata": {"llm_mode": "api"}}
first = True
print("Расскажите о конкретном эпизоде работы (пустая строка: выход).")

while text := input("> ").strip():
    payload = {"messages": [("user", text)]}
    if first:
        payload |= {"session_id": session, "stage_id": "stage_02_practice_research",
                    "missing": [], "asked": [], "hypothesis": None}
        first = False
    result = graph.invoke(payload, config)
    while "__interrupt__" in result:
        answer = input(result["__interrupt__"][0].value["question"] + " ")
        result = graph.invoke(Command(resume=answer), config)
    print(result["messages"][-1].content)
