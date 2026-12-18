"""Адаптер для оркестратора. Не содержит запасного классификатора на regex."""
import os
from functools import lru_cache

from .inference import DEFAULT_MODEL, Decision, GuardrailClassifier


@lru_cache(maxsize=1)
def _classifier(path: str, device: str):
    return GuardrailClassifier(path, device=device)


def classify_detailed(text: str, assistant_context: str = '') -> Decision:
    path = os.getenv('GUARD_MODEL', str(DEFAULT_MODEL))
    device = os.getenv('GUARD_DEVICE', 'cpu')
    try:
        return _classifier(path, device).predict(text, assistant_context)
    except Exception:
        # При недоступной модели не передаем ввод агентам.
        # Причина техническая, это не предсказание класса по содержанию.
        return Decision('invalid', {}, 'guardrail_unavailable')


def classify(text: str, assistant_context: str = '') -> str:
    """Совместимый интерфейс: allowed | invalid | risk."""
    return classify_detailed(text, assistant_context).label
