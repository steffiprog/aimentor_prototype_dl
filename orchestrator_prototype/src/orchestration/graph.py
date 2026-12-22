"""Граф: гардрейл -> Аналитик -> (подтверждение -> карта) -> Интервьюер."""
import json
import time
import uuid
from types import SimpleNamespace
from dataclasses import replace
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field, model_validator

from . import cartographer, guardrail, knowledge, llm
from .chronicler import log, logged, observe_llm
from .runtime import ObservedGraph
from .tool_validation import LibraryQuestionArgs, FreeQuestionArgs, validate_tool_reply


class State(MessagesState):
    verdict: str
    guardrail_reason: str
    session_id: str
    stage_id: str
    missing: list[str]
    asked: list[str]
    hypothesis: dict | None
    pipeline_error: str | None
    last_tool_result: dict | None
    map_saved: bool


class Hypothesis(BaseModel):
    section: str = Field(description="раздел карты из списка sections")
    statement: str = Field(description="вывод как гипотеза")
    quotes: list[str] = Field(description="дословные фрагменты рефлексий, подтверждающие вывод")
    status: Literal["single_observation", "repeated"]

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_quote(cls, data):
        if isinstance(data, dict) and 'quotes' not in data and 'quote' in data:
            return dict(data, quotes=[data['quote']])
        return data


class Analysis(BaseModel):
    stage_id: str
    missing_targets: list[str] = Field(description="чего не хватает по evidence")
    hypothesis: Hypothesis | None = Field(description="null, если данных мало")


@tool(args_schema=LibraryQuestionArgs)
def ask_library_question(question_id: str, text: str) -> str:
    """Задать вопрос из библиотеки. text: вопрос, адаптированный к рассказу."""
    return text


@tool(args_schema=FreeQuestionArgs)
def ask_free_question(text: str) -> str:
    """Задать свой вопрос, только если ни один из библиотеки не подходит."""
    return text


def fresh_dialog(state: State, last: int = 10):
    """В LLM идет только проверенная пользовательская история и ответы агентов."""
    safe = []
    for message in state['messages']:
        meta = message.additional_kwargs
        if meta.get('blocked') or meta.get('map_revision'):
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
    log(None, 'guardrail_decision', verdict=decision.label, guardrail_reason=decision.reason)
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
                'hypothesis': None, 'pipeline_error': None, 'last_tool_result': None, 'map_saved': False, 'messages': [message.model_copy(update={
                    'additional_kwargs': {**message.additional_kwargs, 'blocked': True}})]}
    decision, checked = check_message(message, assistant_context(state))
    # Сохраняем тот же id: add_messages заменяет запись, а не оставляет исходную копию.
    return {'verdict': decision.label, 'guardrail_reason': decision.reason,
            'hypothesis': None, 'pipeline_error': None, 'last_tool_result': None,
            'map_saved': False, 'messages': [checked]}


@logged('fix_request')
def invalid_node(state: State):
    reason = state.get('guardrail_reason')
    if reason == 'guardrail_unavailable':
        text = 'Проверка сообщения временно недоступна. Анализ не запущен, попробуйте позже.'
    elif reason == 'input_too_long':
        text = 'Сообщение слишком длинное для текущей проверки. Сократите его, сохранив важные обстоятельства.'
    elif reason == 'confirmation_requires_yes_no':
        text = 'Для согласования выберите «да», «нет» или «правка». Карта не обновлялась.'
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
    dialogue = fresh_dialog(state)
    prompt = ("Ты Аналитик. По рассказу психолога выдели не более одной гипотезы "
              "и перечисли недостающие данные. Соблюдай правила базы знаний. "
              "Для hypothesis.section используй только точный код из sections базы знаний. "
              "В hypothesis.quotes приведи один или несколько дословных фрагментов рефлексий, "
              "которые вместе обосновывают тезис. Каждый фрагмент должен целиком содержаться "
              "в одном сообщении психолога, без исправлений, многоточий и склеивания. "
              "Разные цитаты из одного эпизода не подтверждают повторяемость. "
              "Одиночный эпизод допускает только предварительное наблюдение со статусом "
              "single_observation, если это разрешено правилами соответствующей категории. "
              "Не приписывай устойчивые качества по одному эпизоду. Если оснований нет, "
              "верни hypothesis=null и укажи недостающие цели из базы знаний.\n"
              f"База знаний: {knowledge.analyst_context()}\n"
              f"Текущий этап: {state['stage_id']}\n"
              f"Уже в карте: {json.dumps(card, ensure_ascii=False)}")
    try:
        base_model = llm.analyst_llm()
        model = base_model.with_structured_output(Analysis, method='json_schema', include_raw=True)
        response = observe_llm(state['session_id'], 'analyst', base_model,
                               lambda: model.invoke([SystemMessage(prompt), *dialogue]))
        if isinstance(response, dict) and 'parsed' in response:
            if response.get('parsing_error'):
                raise ValueError('Некорректный структурированный ответ')
            response = response['parsed']
        result = response if isinstance(response, Analysis) else Analysis.model_validate(response)
    except Exception as error:
        log(state['session_id'], 'component_error', role='analyst', error_type=type(error).__name__)
        return {'hypothesis': None, 'pipeline_error': 'analyst_response_error'}

    try:
        missing = knowledge.validate_missing_targets(result.missing_targets)
    except ValueError:
        log(state["session_id"], "missing_targets_validation",
            accepted=False, validation_reason="unknown_missing_target")
        return {"hypothesis": None, "missing": [],
                "pipeline_error": "analyst_targets_error"}
    log(state["session_id"], "missing_targets_validation",
        accepted=True, validation_reason="accepted")

    h = result.hypothesis
    evidence = []
    if h:
        reflections = [
            message for message in reversed(dialogue)
            if message.type == 'human' and message.id
            and not message.additional_kwargs.get('map_confirmation')
            and isinstance(message.content, str)
        ]
        for quote in dict.fromkeys(h.quotes):
            source = next((message for message in reflections if quote in message.content),
                          None) if quote.strip() else None
            if source is None:
                # Частичный список не подтверждает исходный тезис.
                evidence.clear()
                break
            evidence.append({'source_message_id': source.id, 'quote': quote})
    saved = {item["statement"] for items in card.values() for item in items}
    reason = ('no_hypothesis' if h is None else
              'unknown_section' if h.section not in knowledge.SECTIONS else
              'quote_not_found' if not evidence else
              'duplicate_statement' if h.statement in saved else 'accepted')
    valid = reason == 'accepted'
    log(state['session_id'], 'analysis_validation', accepted=valid, validation_reason=reason)
    proposal = None
    if valid:
        proposal = dict(h.model_dump(exclude={'quotes'}), **evidence[0], evidence=evidence)
    return {"hypothesis": proposal,
            "missing": missing,
            "stage_id": result.stage_id if result.stage_id in knowledge.STAGES
            else state["stage_id"]}


@logged('confirm_and_map')
def confirm_node(state: State):
    h = state['hypothesis']
    question = f"Согласны с выводом? {h['statement']} (да/нет)"
    answer = interrupt({'question': question, 'hypothesis': h})
    revision = (isinstance(answer, dict) and set(answer) == {'action', 'statement'}
                and answer['action'] == 'revise' and isinstance(answer['statement'], str))
    if revision:
        content = answer['statement'].strip()
        context = f"Уточните формулировку тезиса по приведённым цитатам: {h['statement']}"
    else:
        content = answer if isinstance(answer, str) else ''
        context = question
    # Текст правки проверяется как пользовательский ввод и не служит новой цитатой.
    message = HumanMessage(content=content,
                           additional_kwargs={'map_confirmation': True, 'map_revision': revision})
    decision, checked = check_message(message, context)
    if decision.label == 'allowed' and not revision and content.strip().lower() not in {'да', 'нет'}:
        decision = replace(decision, label='invalid', reason='confirmation_requires_yes_no')
        checked = checked.model_copy(update={'additional_kwargs': {
            **checked.additional_kwargs, 'blocked': True, 'guardrail_verdict': 'invalid'}})
    update = {'messages': [checked], 'hypothesis': None,
              'verdict': decision.label, 'guardrail_reason': decision.reason, 'map_saved': False}
    if decision.label != 'allowed':
        return update
    if revision:
        # Возвращаемся к подтверждению в отдельном шаге графа. Согласия ещё нет.
        update['hypothesis'] = dict(h, statement=content) if content else h
        return update
    agreed = content.strip().lower() == 'да'
    log(state['session_id'], 'consent', agreed=agreed)
    if agreed:
        execution_id = uuid.uuid4().hex
        started = time.perf_counter()
        try:
            cartographer.save_to_map(state['session_id'], **h)
        except Exception as error:
            log(state['session_id'], 'tool_execution', tool='save_to_map', source='consent',
                execution_id=execution_id, execution_success=False, error_type=type(error).__name__,
                elapsed_ms=round((time.perf_counter()-started)*1000,3))
            update['pipeline_error'] = 'map_write_error'
            return update
        log(state['session_id'], 'tool_execution', tool='save_to_map', source='consent',
            execution_id=execution_id, execution_success=True,
            elapsed_ms=round((time.perf_counter()-started)*1000,3))
        update['map_saved'] = True
    return update


def execute_question(state, tool_name, args, source):
    """Исполняем только инструмент из явного реестра, после валидации."""
    registry = {'ask_library_question': ask_library_question, 'ask_free_question': ask_free_question}
    started = time.perf_counter()
    execution_id = uuid.uuid4().hex
    try:
        text = registry[tool_name].invoke(args)
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Пустой результат инструмента')
    except Exception as error:
        log(state['session_id'], 'tool_execution', tool=tool_name, source=source,
            execution_id=execution_id, execution_success=False, error_type=type(error).__name__,
            elapsed_ms=round((time.perf_counter()-started)*1000,3))
        return None
    log(state['session_id'], 'tool_execution', tool=tool_name, source=source,
        execution_id=execution_id, execution_success=True,
        elapsed_ms=round((time.perf_counter()-started)*1000,3))
    return text


@logged('interviewer')
def interviewer_node(state: State):
    candidates = knowledge.find_questions(state['missing'], state['asked'])
    stage = knowledge.STAGES[state['stage_id']]
    prompt = ('Ты Интервьюер. Задай ровно один открытый вопрос без оценок и выводов. '
              'Верни ровно один вызов инструмента. Если библиотека непуста, используй '
              'ask_library_question с одним из показанных question_id. '
              'ask_free_question разрешен только при пустой библиотеке.\n'
              f"Этап: {stage['name']}. Цель: {stage['goal']}\n"
              f"Не хватает: {state['missing']}\n"
              f"Библиотека: {json.dumps(candidates, ensure_ascii=False)}")
    try:
        base_model = llm.interviewer_llm()
        tools = [ask_library_question] if candidates else [ask_free_question]
        model = base_model.bind_tools(tools, tool_choice='required')
        reply = observe_llm(state['session_id'], 'interviewer', base_model,
                            lambda: model.invoke([SystemMessage(prompt), *fresh_dialog(state,6)]))
    except Exception as error:
        log(state['session_id'], 'component_error', role='interviewer', error_type=type(error).__name__)
        return {'pipeline_error':'interviewer_response_error',
                'messages':[AIMessage('Не удалось получить вопрос. Попробуйте позже.', additional_kwargs={'blocked':True})]}

    decision = validate_tool_reply(reply, {q['id'] for q in candidates},
                                   set(state['asked']), set(knowledge.QUESTIONS))
    log(state['session_id'], 'tool_validation', **decision.telemetry())
    source = 'model'
    if decision.accepted:
        name, args = decision.tool, decision.args
    else:
        source = 'fallback'
        if candidates:
            name = 'ask_library_question'
            args = {'question_id':candidates[0]['id'], 'text':candidates[0]['text']}
        else:
            name = 'ask_free_question'
            args = {'text':stage['working_questions'][0]}
        log(state['session_id'], 'tool_fallback', tool=name, source=source,
            validation_reason=decision.reason)
    # Запасное действие проходит те же схемы и правила, а не обходит валидатор.
    checked = validate_tool_reply(SimpleNamespace(tool_calls=[{'name':name,'args':args}], invalid_tool_calls=[]),
                                  {q['id'] for q in candidates}, set(state['asked']), set(knowledge.QUESTIONS))
    text = execute_question(state, name, checked.args, source) if checked.accepted else None
    delivered = text is not None
    log(state['session_id'], 'question_delivery', tool=name, source=source,
        question_id=checked.safe_question_id, fallback_used=source=='fallback', question_delivered=delivered)
    outcome = {'model_call_accepted':decision.accepted, 'validation_reason':decision.reason,
               'source':source, 'question_delivered':delivered}
    if not delivered:
        return {'pipeline_error':'question_execution_error', 'last_tool_result':outcome,
                'messages':[AIMessage('Не удалось подготовить вопрос. Попробуйте позже.', additional_kwargs={'blocked':True})]}
    asked = list(state['asked'])
    if name == 'ask_library_question':
        asked.append(checked.args['question_id'])
    return {'messages':[AIMessage(text)], 'asked':asked, 'last_tool_result':outcome}


@logged('service_error')
def service_error_node(state: State):
    if state.get('pipeline_error') == 'map_write_error':
        text = 'Не удалось подтвердить сохранение. Проверьте текущую карту перед повторной записью.'
    else:
        text = 'Обработка временно недоступна. Новые записи не созданы.'
    return {'messages':[AIMessage(text, additional_kwargs={'blocked':True})]}


def build_graph():
    g = StateGraph(State)
    for name, node in [("guard", guard_node), ("invalid", invalid_node),
                       ("risk", risk_node), ("analyst", analyst_node),
                       ("confirm", confirm_node), ("interviewer", interviewer_node), ("service_error", service_error_node)]:
        g.add_node(name, node)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: s["verdict"],
                            {"allowed": "analyst", "invalid": "invalid", "risk": "risk"})
    g.add_conditional_edges("analyst",
                            lambda s: "service_error" if s.get("pipeline_error") else ("confirm" if s["hypothesis"] else "interviewer"),
                            ["confirm", "interviewer", "service_error"])
    g.add_conditional_edges('confirm',
                            lambda s: 'service_error' if s.get('pipeline_error') else (
                                'confirm' if s.get('hypothesis') else s['verdict']),
                            {'confirm':'confirm', 'allowed':'interviewer', 'invalid':'invalid',
                             'risk':'risk', 'service_error':'service_error'})
    for last in ("invalid", "risk", "interviewer", "service_error"):
        g.add_edge(last, END)
    # InMemorySaver живёт до перезапуска; для интерфейса замените на SqliteSaver
    return ObservedGraph(g.compile(checkpointer=InMemorySaver()))
