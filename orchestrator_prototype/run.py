"""Консольный запуск: python orchestrator_prototype/run.py."""
import sys
import uuid
from pathlib import Path

# Репозиторий нужен в пути импорта и при прямом запуске файла.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langgraph.types import Command

from orchestrator_prototype.src.orchestration import cartographer
from orchestrator_prototype.src.orchestration.graph import build_graph


SECTION_NAMES = {
    'professional_practice': 'Профессиональная практика',
    'competencies': 'Навыки и компетенции',
    'client_results': 'Результаты клиентов',
    'professional_mechanism': 'Профессиональный механизм',
    'qualities': 'Профессионально значимые качества',
    'gift': 'Дар',
    'life_experience': 'Жизненный и профессиональный опыт',
    'values': 'Профессиональные ценности',
    'sustained_interests': 'Устойчивые интересы',
    'specialization': 'Специализация',
    'professional_boundaries': 'Профессиональные границы',
}
STATUS_NAMES = {
    'single_observation': 'Наблюдение по одному эпизоду',
    'repeated': 'Повторяющееся наблюдение',
}


def show_entry(section, entry):
    status = entry['status']
    print(f"Раздел «{SECTION_NAMES.get(section, section)}»")
    print(f"Тезис — {entry['statement']}")
    evidence = entry.get('evidence') or [{'quote': entry['quote']}]
    for index, fragment in enumerate(evidence, 1):
        label = f'Цитата {index}' if len(evidence) > 1 else 'Цитата'
        print(f"{label} — «{fragment['quote']}»")
    print(f"Основание — {STATUS_NAMES.get(status, status)}")


def show_map(session_id):
    try:
        card = cartographer.load_map(session_id)
    except (OSError, ValueError):
        print('Не удалось прочитать карту текущей сессии.')
        return
    if not any(card.values()):
        print('В карте текущей сессии пока нет записей.')
        return
    print('Карта профессиональной идентичности')
    for section, entries in card.items():
        for entry in entries:
            print()
            show_entry(section, entry)


def read_map_decision(session_id):
    while True:
        answer = input('Решение по тезису (да/нет/правка) ').strip()
        if answer == '/map':
            show_map(session_id)
        elif answer.lower() == 'правка':
            statement = input('Введите уточнённый тезис по цитатам. Пустая строка отменяет правку.\n> ').strip()
            if statement == '/map':
                show_map(session_id)
            elif statement:
                return {'action': 'revise', 'statement': statement}
        else:
            return answer


def run_session(graph, session):
    config = {"configurable": {"thread_id": session}, "metadata": {"llm_mode": "api"}}
    first = True
    print('Расскажите о конкретном эпизоде работы. /map показывает карту. Пустая строка завершает сессию.')

    while text := input('> ').strip():
        if text == '/map':
            show_map(session)
            continue
        payload = {"messages": [("user", text)]}
        if first:
            payload.update(session_id=session, stage_id="stage_02_practice_research",
                           missing=[], asked=[], hypothesis=None)
            first = False
        result = graph.invoke(payload, config)
        while result.get('__interrupt__'):
            pending = result['__interrupt__'][0].value
            hypothesis = pending['hypothesis']
            print('Предложение для карты')
            show_entry(hypothesis['section'], hypothesis)
            answer = read_map_decision(session)
            result = graph.invoke(Command(resume=answer), config)
            if result.get('map_saved'):
                print('Тезис сохранён. Откройте /map, чтобы увидеть карту.')
            elif isinstance(answer, str) and answer.lower() == 'нет' and result.get('verdict') == 'allowed':
                print('Тезис отклонён.')
        print(result['messages'][-1].content)


def main():
    load_dotenv()
    try:
        run_session(build_graph(), uuid.uuid4().hex)
    except (EOFError, KeyboardInterrupt):
        print('\nСессия завершена.')


if __name__ == '__main__':
    main()
