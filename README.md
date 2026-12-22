# AI Mentor: прототип ассистента для рефлексий психологов

Ассистент принимает текстовую рефлексию после сессии, задает уточнения и предлагает обоснованную цитатой запись для карты профессиональной идентичности. Запись выполняется после согласия психолога.

## Компоненты

- `guardrail/` — дообученный rubert-tiny2, проверенные синтетические данные, метрики, воспроизводимый notebook и загрузка весов.
- `orchestrator_prototype/` — LangGraph с Аналитиком, Интервьюером, проверкой подтверждения и 17 интеграционными тестами.
- `mentorship_knowledge_base/` — общая база знаний команды; оркестратор использует эти JSON напрямую.
- [План дальнейшей работы](docs/PROJECT_PLAN.md) — оставшиеся задачи по гардрейлу/оркестрации и общий план команды.

## Быстрый запуск

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m guardrail.download_model
python -m guardrail.verify
python -m unittest discover -s orchestrator_prototype/tests -v
```

Для разговора с реальными LLM заполните ключи в локальном `.env` по `.env.example`, задайте доступные модели провайдеров и запустите `python orchestrator_prototype/run.py`. Для локальных тестов внешние ключи не требуются. Модель загружается один раз из [GitHub Release](https://github.com/steffiprog/aimentor_prototype_dl/releases/tag/guardrail-v1); SHA-256 проверяется автоматически, далее предсказания работают локально.

Python 3.12 использовался при проверке. Для `guardrail/training.ipynb` дополнительно установите `guardrail/requirements-training.txt`. Веса, ключи, виртуальные окружения, пользовательские карты и логи исключены из Git; синтетические экспертно проверенные данные включены для воспроизведения эксперимента. Реальных клиентских записей здесь нет.

## Статус

На сохраненном синтетическом test: macro-F1 классификатора **0.983**, baseline **0.967**, одна ложная блокировка allowed, пропусков risk нет. Test ранее использовался при анализе ошибок: нужна отдельная независимая оценка. Маршрутизация проверена с реальным классификатором и заглушками LLM, без обращения к внешним провайдерам. Оценка реальных LLM/инструментов, latency и выполненный сквозной сценарий с ними — следующие задачи.

Для оценки оркестрации добавлены строгие схемы инструментов и события Хронолога v2. [Правила и метрики](orchestrator_prototype/docs/EVALUATION.md); технические проверки на заглушках не заменяют оценку реальных LLM.

Подробности: [гардрейл](guardrail/README.md), [оркестратор](orchestrator_prototype/README.md), [результаты интеграции](orchestrator_prototype/reports/integration_summary.txt).

---

## Knowledge base: mentorship track / professional identity

## Состав
- `mentorship_knowledge_base/knowledge_base/1_concepts/concepts.json` — понятия и определения.
- `mentorship_knowledge_base/knowledge_base/2_procedures/stages.json` — 15 шагов реконструированного протокола.
- `mentorship_knowledge_base/knowledge_base/4_questions_and_examples/questions.json` — стартовый банк вопросов для интервьюера.
- `mentorship_knowledge_base/knowledge_base/3_rules/evidence_criteria.json` — критерии достаточности материала для отдельных выводов.
- `mentorship_knowledge_base/knowledge_base/3_rules/validation_rules.json` — ограничения и принципы интерпретации.
- `mentorship_knowledge_base/knowledge_base/2_procedures/procedures.json` — упражнения и процедуры из исходного модуля.
- `metadata/source.json` — происхождение и статус материала.

## Важное разделение источников
`source_material` — положение непосредственно из учебного материала PDF (в основном страницы 1–24).
`methodological_reconstruction` — положение из рабочего методического протокола (страницы 25–33), который сам документ обозначает как реконструкцию.
`source_material_and_reconstruction` — структура объединяет оба уровня.

## Как использовать
1. Интервьюер получает reflection / рассказ специалиста.
2. По `stages.json` и `concepts.json` выбирается релевантная область исследования.
3. По `questions.json` выбирается уточняющий вопрос, исходя из недостающего evidence target.
4. Извлечённые сведения сопоставляются с `evidence_criteria.json`.
5. `validation_rules.json` ограничивает преждевременные обобщения.
6. Выводы должны сохранять ссылку на исходные фрагменты рассказа и на ID критерия.

