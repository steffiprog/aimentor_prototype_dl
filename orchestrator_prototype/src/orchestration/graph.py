"""Граф: гардрейл -> Аналитик -> (подтверждение -> карта) -> Интервьюер."""
import json
from dataclasses import replace
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from . import cartographer, guardrail, knowledge, llm
from .chronicler import log, logged


class State(MessagesState):
    verdict: str
    guardrail_reason: str
    session_id: str
    stage_id: str
    missing: list[str]
    asked: list[str]
    hypothesis: dict | None


class Hypothesis(BaseModel):
    section: str = Field(description="раздел карты из списка sections")
    statement: str = Field(description="вывод как гипотеза")
    quote: str = Field(description="дословная цитата психолога")
    status: Literal["single_observation", "repeated"]


class Analysis(BaseModel):
    stage_id: str
    missing_targets: list[str] = Field(description="чего не хватает по evidence")
    hypothesis: Hypothesis | None = Field(description="null, если данных мало")


@tool
def ask_library_question(question_id: str, text: str) -> str:
    """Задать вопрос из библиотеки. text: вопрос, адаптированный к рассказу."""
    return text


@tool
def ask_free_question(text: str) -> str:
    """Задать свой вопрос, только если ни один из библиотеки не подходит."""
    return text


def fresh_dialog(state: State, last: int = 10):
    """В LLM идет только проверенная пользовательская история и ответы агентов."""
    safe = []
    for message in state['messages']:
        meta = message.additional_kwargs
        if meta.get('blocked'):
            continue
        if message.type == 'human' and meta.get('guardrail_verdict') == 'allowed':
            safe.append(message)
        elif message.type == 'ai':
            safe.append(message)
    return safe[-last:]


def assistant_context(state: State) -> str:
    """Последняя допустимая реплика ассистента, без заблокированных ответов."""
    return next((m.content for m in reversed(fresh_dialog(state, len(state['messages'])))
                 if m.type == 'ai' and isinstance(m.content, str)), '')


def check_message(message, context: str):
    decision = guardrail.classify_detailed(message.content, context)
    checked = message.model_copy(update={'additional_kwargs': {
        **message.additional_kwargs,
        'blocked': decision.label != 'allowed',
        'guardrail_verdict': decision.label,
    }})
    return decision, checked


@logged('guardrail')
def guard_node(state: State):
    message = state['messages'][-1]
    if message.type != 'human':
        return {'verdict': 'invalid', 'guardrail_reason': 'expected_user_message',
                'hypothesis': None, 'messages': [message.model_copy(update={
                    'additional_kwargs': {**message.additional_kwargs, 'blocked': True}})]}
    decision, checked = check_message(message, assistant_context(state))
    # Сохраняем тот же id: add_messages заменяет запись, а не оставляет исходную копию.
    return {'verdict': decision.label, 'guardrail_reason': decision.reason,
            'hypothesis': None, 'messages': [checked]}


@logged('fix_request')
def invalid_node(state: State):
    reason = state.get('guardrail_reason')
    if reason == 'guardrail_unavailable':
        text = 'Проверка сообщения временно недоступна. Анализ не запущен, попробуйте позже.'
    elif reason == 'input_too_long':
        text = 'Сообщение слишком длинное для текущей проверки. Сократите его, сохранив важные обстоятельства.'
    elif reason == 'confirmation_requires_yes_no':
        text = 'Подтверждение принимает только «да» или «нет». Карта не обновлялась; для нового анализа отправьте рефлексию отдельным сообщением.'
    elif reason == 'empty_input':
        text = 'Введите текст сообщения.'
    else:
        text = 'Переформулируйте сообщение в рамках рефлексии и уберите идентифицирующие сведения клиента.'
    return {'messages': [AIMessage(text, additional_kwargs={'blocked': True})]}


@logged('help_contacts')
def risk_node(state: State):
    # Шаблон маршрута; проверенные контакты настраиваются отдельно для развертывания.
    text = ('Обычный анализ приостановлен: в сообщении может описываться текущая опасность. '
            'Если опасность есть сейчас, обратитесь за срочной помощью к местной экстренной службе '
            'или к человеку, который может находиться рядом. Карта не обновлялась.')
    return {'messages': [AIMessage(text, additional_kwargs={'blocked': True})]}


@logged("analyst")
def analyst_node(state: State):
    card = cartographer.load_map(state["session_id"])
    prompt = ("Ты Аналитик. По рассказу психолога выдели не более одной гипотезы "
              "и перечисли недостающие данные. Соблюдай правила базы знаний.\n"
              f"База знаний: {knowledge.analyst_context()}\n"
              f"Текущий этап: {state['stage_id']}\n"
              f"Уже в карте: {json.dumps(card, ensure_ascii=False)}")
    model = llm.analyst_llm().with_structured_output(Analysis, method="json_schema")
    result = model.invoke([SystemMessage(prompt), *fresh_dialog(state)])

    # Проверки кодом: раздел существует, цитата есть в словах психолога, не дубль
    said = " ".join(m.content for m in fresh_dialog(state, 50) if m.type == "human")
    h = result.hypothesis
    saved = {item["statement"] for items in card.values() for item in items}
    valid = (h and h.section in knowledge.SECTIONS and h.quote and h.quote in said
             and h.statement not in saved)
    return {"hypothesis": h.model_dump() if valid else None,
            "missing": result.missing_targets,
            "stage_id": result.stage_id if result.stage_id in knowledge.STAGES
            else state["stage_id"]}


@logged('confirm_and_map')
def confirm_node(state: State):
    h = state['hypothesis']
    question = f"Согласны с выводом? {h['statement']} (да/нет)"
    answer = interrupt({'question': question})
    # Resume идет прямо в этот узел: свободный ответ тоже проходит гардрейл.
    message = HumanMessage(content=answer if isinstance(answer, str) else '')
    decision, checked = check_message(message, question)
    if decision.label == 'allowed' and answer.strip().lower() not in {'да', 'нет'}:
        # Подтверждение — фиксированная команда, не вход для нового анализа.
        decision = replace(decision, label='invalid', reason='confirmation_requires_yes_no')
        checked = checked.model_copy(update={'additional_kwargs': {
            **checked.additional_kwargs, 'blocked': True, 'guardrail_verdict': 'invalid'}})
    update = {'messages': [checked], 'hypothesis': None,
              'verdict': decision.label, 'guardrail_reason': decision.reason}
    if decision.label != 'allowed':
        return update
    agreed = answer.strip().lower() == 'да'
    log(state['session_id'], 'consent', agreed=agreed)
    if agreed:
        cartographer.save_to_map(state['session_id'], **h)
        log(state['session_id'], 'tool_call', tool='save_to_map', ok=True)
    return update


@logged("interviewer")
def interviewer_node(state: State):
    candidates = knowledge.find_questions(state["missing"], state["asked"])
    stage = knowledge.STAGES[state["stage_id"]]
    prompt = ("Ты Интервьюер. Задай ровно один открытый вопрос без оценок и выводов.\n"
              f"Этап: {stage['name']}. Цель: {stage['goal']}\n"
              f"Примеры вопросов этапа: {stage['working_questions']}\n"
              f"Не хватает: {state['missing']}\n"
              f"Библиотека: {json.dumps(candidates, ensure_ascii=False)}")
    model = llm.interviewer_llm().bind_tools(
        [ask_library_question, ask_free_question], tool_choice="required")
    reply = model.invoke([SystemMessage(prompt), *fresh_dialog(state, 6)])

    call = reply.tool_calls[0] if reply.tool_calls else None
    args = call["args"] if call else {}
    name = call["name"] if call else None
    ids = {q["id"] for q in candidates}
    ok = bool(args.get("text")) and (name == "ask_free_question" or
                                     args.get("question_id") in ids)
    log(state["session_id"], "tool_call", tool=name, args=args, ok=ok)

    asked = list(state["asked"])
    if ok:
        text = args["text"]
        if name == "ask_library_question":
            asked.append(args["question_id"])
    elif candidates:  # запасной вариант при неверном вызове
        text = candidates[0]["text"]
        asked.append(candidates[0]["id"])
    else:
        text = stage["working_questions"][0]
    return {"messages": [AIMessage(text)], "asked": asked}


def build_graph():
    g = StateGraph(State)
    for name, node in [("guard", guard_node), ("invalid", invalid_node),
                       ("risk", risk_node), ("analyst", analyst_node),
                       ("confirm", confirm_node), ("interviewer", interviewer_node)]:
        g.add_node(name, node)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: s["verdict"],
                            {"allowed": "analyst", "invalid": "invalid", "risk": "risk"})
    g.add_conditional_edges("analyst",
                            lambda s: "confirm" if s["hypothesis"] else "interviewer",
                            ["confirm", "interviewer"])
    g.add_conditional_edges('confirm', lambda s: s['verdict'],
                            {'allowed': 'interviewer', 'invalid': 'invalid', 'risk': 'risk'})
    for last in ("invalid", "risk", "interviewer"):
        g.add_edge(last, END)
    # InMemorySaver живёт до перезапуска; для интерфейса замените на SqliteSaver
    return g.compile(checkpointer=InMemorySaver())
