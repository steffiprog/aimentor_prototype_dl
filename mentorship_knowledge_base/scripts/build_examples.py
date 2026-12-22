"""Формализация синтетических примеров менторства: xlsx -> JSON базы знаний.

Источник правды — таблица с цепочками диалогов (dataset). Таблицы аналитика
и интервьюера дают готовые представления для моделей. После сборки вся база
проверяется скриптом validate_kb.py.

При конвертации значения приводятся к словарю базы знаний:
- section совпадает с id понятия (competencies -> competency, client_results -> client_result);
- id кандидатов C01-A01 -> C01-CAND01, чтобы не пересекаться с id примеров аналитика;
- повторяющиеся одинаковые фрагменты внутри хода удаляются;
- пустая строка в missing_evidence заменяется на null.

Запуск:
    python scripts/build_examples.py data/raw knowledge_base
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

import validate_kb

SOURCE_STATUS = "synthetic_example"
TURN_RE = re.compile(r"^(?:\d+\. )?\[(C\d+-T\d+)\] ")
CANDIDATE_ID_RE = re.compile(r"^(C\d+)-A(\d+)$")
SECTION_TO_CONCEPT = {"competencies": "competency", "client_results": "client_result"}

# Описания выведены из закономерностей в данных, а не взяты из методики.
STATUSES = {
    "insufficient_evidence": "Кандидат выделен, но данных мало: есть одна цитата, заполнено missing_evidence, тезиса нет.",
    "episode_hypothesis": "Гипотеза по одному эпизоду: есть черновой тезис, повторения в других случаях пока нет.",
    "repeated_evidence": "Связь подтверждена как минимум в двух отдельных случаях, есть тезис.",
    "contradicted": "Последующий ответ психолога показал, что исходная формулировка неточна или неприменима, тезиса нет.",
}


def none_if_nan(value):
    return None if pd.isna(value) else value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def concept_section(section):
    return SECTION_TO_CONCEPT.get(section, section)


def parse_fragments(text):
    """Строки '[C01-T01] фрагмент' -> список {turn_id, text} без повторов.

    В части строк источника фрагменты пронумерованы ('1. [C11-T01] ...')
    и разделены пустыми строками, поэтому номер необязателен.
    """
    if pd.isna(text):
        return []
    items = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        match = TURN_RE.match(line)
        item = {"turn_id": match.group(1), "text": line[match.end():]}
        if item not in items:
            items.append(item)
    return items


def parse_history(text):
    """Блоки '[turn_id] вопрос\\nответ' через пустую строку -> список ходов."""
    if pd.isna(text):
        return []
    items = []
    for block in text.split("\n\n"):
        head, reflection = block.split("\n", 1)
        match = TURN_RE.match(head)
        items.append({
            "turn_id": match.group(1),
            "question": head[match.end():],
            "reflection": reflection,
        })
    return items


def parse_candidates(raw):
    """Разбирает JSON-аннотации и приводит их к словарю базы знаний."""
    candidates = json.loads(raw)
    for cand in candidates:
        match = CANDIDATE_ID_RE.match(cand["candidate_id"])
        cand["candidate_id"] = f"{match.group(1)}-CAND{match.group(2)}"
        cand["section"] = concept_section(cand["section"])
        if cand["missing_evidence"] == "":
            cand["missing_evidence"] = None
    return candidates


def build_chains(dataset):
    chains = []
    for chain_id, group in dataset.sort_values(["chain_id", "turn_index"]).groupby("chain_id"):
        first = group.iloc[0]
        turns = []
        for _, row in group.iterrows():
            turns.append({
                "turn_id": row.turn_id,
                "turn_index": int(row.turn_index),
                "question": row.question,
                "reflection": row.reflection,
                "analysis": {
                    "reflection_fragments": parse_fragments(row.reflection_fragments),
                    "interpretation": none_if_nan(row.interpretation),
                    "draft_thesis": none_if_nan(row.draft_thesis),
                    "candidates": parse_candidates(row.annotations),
                },
                "interviewer": {
                    "action": row.action,
                    "next_question": none_if_nan(row.next_question),
                    "reason": row.reason,
                    "next_turn_id": none_if_nan(row.next_turn_id),
                },
            })
        chains.append({
            "id": chain_id,
            "psychologist_id": first.psychologist_id,
            "primary_section": concept_section(first.primary_section),
            "split": first.split,
            "source_status": SOURCE_STATUS,
            "expert_validation": first.expert_validation,
            "turns": turns,
        })
    return chains


def build_analyst(table):
    items = []
    for _, row in table.iterrows():
        items.append({
            "id": row.example_id,
            "turn_id": row.after_turn_id,
            "chain_id": row.chain_id,
            "psychologist_id": row.psychologist_id,
            "primary_section": concept_section(row.primary_section),
            "split": row.split,
            "source_status": SOURCE_STATUS,
            "expert_validation": row.expert_validation,
            "input": {
                "question": row.question,
                "reflection": row.reflection,
                "history_before": parse_history(row.history_before),
                "candidates_before": parse_candidates(row.candidates_before),
            },
            "output": {
                "reflection_fragments": parse_fragments(row.reflection_fragments),
                "interpretation": none_if_nan(row.interpretation),
                "draft_thesis": none_if_nan(row.draft_thesis),
                "candidates": parse_candidates(row.annotations),
            },
        })
    return items


def build_interviewer(table):
    items = []
    for _, row in table.iterrows():
        items.append({
            "id": row.example_id,
            "after_turn_id": none_if_nan(row.after_turn_id),
            "chain_id": row.chain_id,
            "psychologist_id": row.psychologist_id,
            "primary_section": concept_section(row.primary_section),
            "split": row.split,
            "source_status": SOURCE_STATUS,
            "expert_validation": row.expert_validation,
            "input": {"history": parse_history(row.history)},
            "output": {
                "action": row.action,
                "next_question": none_if_nan(row.next_question),
                "reason": none_if_nan(row.reason),
                "next_turn_id": none_if_nan(row.next_turn_id),
            },
        })
    return items


def build_vocab(chains, concepts):
    names = {c["id"]: c["name"] for c in concepts}
    refs = defaultdict(set)
    for chain in chains:
        for turn in chain["turns"]:
            for cand in turn["analysis"]["candidates"]:
                refs[cand["section"]].update(cand["kb_refs"])
    chains_per_split = defaultdict(int)
    for chain in chains:
        chains_per_split[chain["split"]] += 1
    return {
        "id": "examples_vocab",
        "source_status": SOURCE_STATUS,
        "note": "Значения section совпадают с id понятий в concepts.json. "
                "Описания статусов выведены из данных и требуют подтверждения авторов датасета.",
        "sections": [
            {"id": s, "name": names[s], "kb_refs": sorted(refs[s])} for s in sorted(refs)
        ],
        "candidate_statuses": [{"id": k, "description": v} for k, v in STATUSES.items()],
        "split_unit": "chain",
        "chains_per_split": dict(chains_per_split),
    }


def main(xlsx_dir, kb_dir):
    xlsx_dir, kb_dir = Path(xlsx_dir), Path(kb_dir)
    dataset = pd.read_excel(next(xlsx_dir.glob("Датасет_менторства*.xlsx")))
    analyst_table = pd.read_excel(xlsx_dir / "mentorship_analyst.xlsx")
    interviewer_table = pd.read_excel(xlsx_dir / "mentorship_interviewer.xlsx")

    chains = build_chains(dataset)
    analyst = build_analyst(analyst_table)
    interviewer = build_interviewer(interviewer_table)
    vocab = build_vocab(chains, read_json(validate_kb.kb_file(kb_dir, "concepts")))

    write_json(validate_kb.kb_file(kb_dir, "example_chains"), chains)
    write_json(validate_kb.kb_file(kb_dir, "analyst_examples"), analyst)
    write_json(validate_kb.kb_file(kb_dir, "interviewer_examples"), interviewer)
    write_json(validate_kb.kb_file(kb_dir, "examples_vocab"), vocab)

    problems = validate_kb.validate_dir(kb_dir)
    if problems:
        print("Найдены проблемы:")
        for line in problems:
            print(" -", line)
        sys.exit(1)
    turns = sum(len(c["turns"]) for c in chains)
    print(f"Цепочек: {len(chains)}, ходов: {turns}, примеров аналитика: {len(analyst)}, "
          f"интервьюера: {len(interviewer)}. База согласована.")


if __name__ == "__main__":
    main(*sys.argv[1:3])
