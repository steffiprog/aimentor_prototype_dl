# Method Knowledge Base

Формализованная база знаний менторского протокола (Method Knowledge Base) и синтетические примеры, которые служат опорами для моделей. Все данные синтетические и анонимные.

## Структура репозитория

```
method-kb/
├── knowledge_base/
│   ├── 1_concepts/                  concepts.json, targets.json
│   ├── 2_procedures/                procedures.json, stages.json
│   ├── 3_rules/                     evidence_criteria.json, validation_rules.json
│   └── 4_questions_and_examples/    questions.json, example_chains.json,
│                                    analyst_examples.json, interviewer_examples.json,
│                                    examples_vocab.json
├── scripts/                         build_examples.py, validate_kb.py
├── data/raw/                        исходные xlsx с примерами (не коммитятся)
├── CHANGES.md                       изменения относительно исходной базы
├── requirements.txt
└── .gitignore
```

## Содержимое

| Блок | Файлы | Содержимое |
|---|---|---|
| 1. Методические концепты | `concepts.json`, `targets.json` | 14 понятий профессиональной идентичности, реестр из 22 целей вопросов и критериев |
| 2. Методические процедуры | `procedures.json`, `stages.json` | 4 процедуры, 15 этапов протокола |
| 3. Критерии и правила интерпретации | `evidence_criteria.json`, `validation_rules.json` | 4 критерия достаточности, 7 правил валидации |
| 4. Вопросы и примеры | `questions.json`, `example_chains.json`, `analyst_examples.json`, `interviewer_examples.json`, `examples_vocab.json` | 10 вопросов; 25 цепочек диалогов (100 ходов); 100 примеров для Аналитика и 125 для Интервьюера |

## Примеры

- **Цепочка** (`example_chains.json`): один психолог, 3–5 ходов. В каждом ходу вопрос, рефлексия, разбор Аналитика (фрагменты, интерпретация, черновой тезис, кандидаты) и решение Интервьюера (`ask` или `finish`).
- **Аналитик** (`analyst_examples.json`): на входе вопрос, рефлексия, история и накопленные кандидаты; на выходе фрагменты, интерпретация, тезис и кандидаты.
- **Интервьюер** (`interviewer_examples.json`): на входе история диалога; на выходе действие, следующий вопрос и причина.
- **Разделы** (`section`) совпадают с id понятий: `life_experience`, `client_language`, `competency`, `client_result`, `professional_boundaries` (по 5 цепочек на раздел).
- **Статусы кандидатов:** `insufficient_evidence`, `episode_hypothesis`, `repeated_evidence`, `contradicted`. В 58 ходах из 100 кандидатов нет: это случаи, когда интерпретировать пока нечего.
- **Ссылки на базу:** поле `kb_refs` в кандидатах указывает на этапы, критерии и правила.
- **Идентификаторы:** `C01` — цепочка, `C01-T01` — ход, `C01-A01` и `C01-I01` — примеры Аналитика и Интервьюера, `C01-CAND01` — кандидат.

## Использование

Разбиение сделано по цепочкам: 15 на обучение, 5 на валидацию, 5 на тест. В промпты и индекс RAG берите только `train`, `test` оставьте для оценки.

```bash
pip install -r requirements.txt

# проверка согласованности: все ссылки между файлами ведут на существующие записи
python scripts/validate_kb.py knowledge_base

# пересборка примеров из xlsx в data/raw
python scripts/build_examples.py data/raw knowledge_base
```

## Ограничения

- Примеры синтетические, экспертной проверки пока нет (`expert_validation: pending`), поэтому метрики на них нельзя считать оценкой качества на реальных данных.
- Определения понятий `professional_practice`, `life_experience`, `sustained_interests`, `professional_boundaries`, `client_language`, привязки целей и описания статусов выведены из текстов базы и данных и ожидают проверки авторов (`needs_author_review`).
- Критерии достаточности описаны только для компетенции, результата клиента, специализации и дара.
