"""База знаний методики: JSON-файлы. В промпт идут только нужные фрагменты."""
import json
from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[3] / "mentorship_knowledge_base" / "knowledge_base"


LAYOUT = {"targets": "1_concepts", "concepts": "1_concepts", "stages": "2_procedures",
          "evidence_criteria": "3_rules", "validation_rules": "3_rules",
          "questions": "4_questions_and_examples"}


def _load(name: str):
    return json.loads((KB_DIR / LAYOUT[name] / f"{name}.json").read_text(encoding="utf-8"))


TARGETS = {t["id"]: t for t in _load("targets")["targets"]}


def validate_missing_targets(targets: list[str]) -> list[str]:
    """Только точные ID реестра; неизвестные цели не заменяем общим вопросом."""
    if any(target not in TARGETS for target in targets):
        raise ValueError("unknown_missing_target")
    return list(dict.fromkeys(targets))


STAGES = {s["id"]: s for s in _load("stages")}
CONCEPTS = _load("concepts")
EVIDENCE = _load("evidence_criteria")
QUESTIONS = {q["id"]: q for q in _load("questions")}
RULES = _load("validation_rules")["rules"]
# procedures.json пока не используется: его можно добавить к этапам разбора кейса

# Разделы карты берём из компонентов профессиональной идентичности
SECTIONS = next(c for c in CONCEPTS if c["id"] == "professional_identity")["components"]


def analyst_context() -> str:
    """Компактная выжимка для Аналитика (без служебных полей вроде source_pages)."""
    return json.dumps({
        "targets": list(TARGETS.values()),
        "concepts": [{"id": c["id"], "definition": c["definition"]} for c in CONCEPTS],
        "evidence": [{k: e[k] for k in ("target", "required_evidence", "sufficient_when",
                                        "insufficient_when", "follow_up_targets")}
                     for e in EVIDENCE],
        "rules": [r["rule"] for r in RULES],
        "stages": {s["id"]: s["name"] for s in STAGES.values()},
        "sections": SECTIONS,
    }, ensure_ascii=False)


def find_questions(targets: list[str], asked: list[str], limit: int = 3) -> list[dict]:
    """Незаданные вопросы с совпадением целей; без целей — общий стартовый банк."""
    # При явной цели не предлагаем заведомо нерелевантные вопросы с нулевым совпадением.
    requested = set(targets)
    free = [q for q in QUESTIONS.values() if q['id'] not in asked
            and (not requested or requested.intersection(q['targets']))]
    free.sort(key=lambda q: -len(set(q["targets"]) & set(targets)))
    return [{k: q[k] for k in ("id", "text", "purpose", "targets")} for q in free[:limit]]
