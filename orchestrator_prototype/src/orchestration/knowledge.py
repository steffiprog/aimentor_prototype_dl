"""База знаний методики: JSON-файлы. В промпт идут только нужные фрагменты."""
import json
from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[3] / "mentorship_knowledge_base" / "data"


def _load(name: str):
    return json.loads((KB_DIR / f"{name}.json").read_text(encoding="utf-8"))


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
        "concepts": [{"id": c["id"], "definition": c["definition"]} for c in CONCEPTS],
        "evidence": [{k: e[k] for k in ("target", "required_evidence", "sufficient_when",
                                        "insufficient_when", "follow_up_targets")}
                     for e in EVIDENCE],
        "rules": [r["rule"] for r in RULES],
        "stages": {s["id"]: s["name"] for s in STAGES.values()},
        "sections": SECTIONS,
    }, ensure_ascii=False)


def find_questions(targets: list[str], asked: list[str], limit: int = 3) -> list[dict]:
    """Незаданные вопросы, отсортированные по совпадению с недостающими данными."""
    free = [q for q in QUESTIONS.values() if q["id"] not in asked]
    free.sort(key=lambda q: -len(set(q["targets"]) & set(targets)))
    return [{k: q[k] for k in ("id", "text", "purpose", "targets")} for q in free[:limit]]
