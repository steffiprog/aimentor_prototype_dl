# Изменения относительно исходной базы знаний

Проверка согласованности: `python scripts/validate_kb.py knowledge_base`
Пересборка примеров из таблиц: `python scripts/build_examples.py data/raw knowledge_base`

## Изменено в существующих файлах

**concepts.json**
- В `professional_identity.components` исправлены id, которые не совпадали с id понятий:
  `competencies` → `competency`, `client_results` → `client_result`,
  `qualities` → `professional_quality`, `values` → `professional_values`.
- Добавлены 5 понятий, на которые ссылались компоненты идентичности и разделы примеров:
  `professional_practice`, `life_experience`, `sustained_interests`,
  `professional_boundaries`, `client_language`. Определения выведены из этапов, процедур
  и правил самой базы (поле `derived_from`), помечены `needs_author_review: true`
  и новым значением `source_status: "derived_from_kb"`.

## Добавлено

- `targets.json` — реестр целей из `questions.targets` и `evidence_criteria`
  (22 цели). Привязка к понятиям выведена из текстов базы, нужна проверка авторов.
- `example_chains.json`, `analyst_examples.json`, `interviewer_examples.json`,
  `examples_vocab.json` — синтетические примеры (`source_status: "synthetic_example"`,
  `expert_validation: "pending"`). Разбиение на train/validation/test сделано по цепочкам.
- `validate_kb.py`, `build_examples.py` — проверка ссылок и сборка примеров из xlsx.

## Исправлено в примерах при конвертации

- `section` и `primary_section` совпадают с id понятий (`competency`, `client_result`).
- Id кандидатов `C01-A01` → `C01-CAND01`: прежние совпадали с id примеров аналитика.
- Удалены повторяющиеся фрагменты в ходах `C21-T01` и `C22-T01`.
- Пустое `missing_evidence` заменено на `null`.
- Описания статусов уточнены: `repeated_evidence` означает подтверждение минимум
  в двух отдельных случаях, `episode_hypothesis` — гипотезу по одному эпизоду.

## Не менялось

`procedures.json`, `stages.json`, `evidence_criteria.json`, `validation_rules.json`,
`questions.json` идентичны исходным.

## Требуют решения авторов

1. Критерии достаточности есть только для `competency`, `client_result`,
   `specialization` и `gift`. Для `professional_mechanism`, `professional_quality`,
   `professional_values`, `life_experience`, `professional_boundaries`, `client_language`
   и `client_profile` их нет; примеры ссылаются на этапы и правила.
2. `working_questions` в этапах — строки, они не связаны с id из `questions.json`.
3. Проверить определения 5 новых понятий, привязки в `targets.json` и описания статусов.
4. Цель `sustained_interest` (в критериях) и понятие `sustained_interests` называются
   по-разному; в реестре они связаны, но можно унифицировать.
5. У всех примеров `expert_validation: pending`.
