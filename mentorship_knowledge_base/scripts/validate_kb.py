"""Проверка согласованности базы знаний.

Каждая ссылка между файлами должна вести на существующую запись, а примеры
должны совпадать между собой и с понятиями базы.

Запуск:
    python scripts/validate_kb.py knowledge_base
"""
import json
import sys
from pathlib import Path

KB_STATUSES = {
    "source_material",
    "methodological_reconstruction",
    "source_material_and_reconstruction",
    "derived_from_kb",
}
EXAMPLE_STATUS = "synthetic_example"
KB_FILES = [
    "concepts", "procedures", "stages", "questions",
    "evidence_criteria", "validation_rules", "targets",
]
EXAMPLE_FILES = ["example_chains", "analyst_examples", "interviewer_examples", "examples_vocab"]

# Папка каждого файла внутри базы знаний (четыре блока методики).
LAYOUT = {
    "concepts": "1_concepts",
    "targets": "1_concepts",
    "procedures": "2_procedures",
    "stages": "2_procedures",
    "evidence_criteria": "3_rules",
    "validation_rules": "3_rules",
    "questions": "4_questions_and_examples",
    "example_chains": "4_questions_and_examples",
    "analyst_examples": "4_questions_and_examples",
    "interviewer_examples": "4_questions_and_examples",
    "examples_vocab": "4_questions_and_examples",
}


def kb_file(kb_dir, name):
    return Path(kb_dir) / LAYOUT[name] / f"{name}.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_kb(kb):
    """Проверяет ссылки внутри базы. Возвращает (проблемы, все id, понятия по id)."""
    problems = []
    concepts = {c["id"]: c for c in kb["concepts"]}
    groups = [
        ("concepts", kb["concepts"]),
        ("procedures", kb["procedures"]),
        ("stages", kb["stages"]),
        ("questions", kb["questions"]),
        ("evidence_criteria", kb["evidence_criteria"]),
        ("validation_rules", kb["validation_rules"]["rules"]),
    ]

    seen = {}
    for file, items in groups:
        for item in items:
            if item["id"] in seen:
                problems.append(f"{file}: id {item['id']} уже есть в {seen[item['id']]}")
            seen[item["id"]] = file
            if item.get("source_status") not in KB_STATUSES:
                problems.append(f"{file}: {item['id']} — неизвестный source_status")
            pages = item.get("source_pages")
            if not pages or not all(isinstance(p, int) for p in pages):
                problems.append(f"{file}: {item['id']} — некорректные source_pages")
    all_ids = set(seen)

    for cid, concept in concepts.items():
        for component in concept.get("components", []):
            if component not in concepts:
                problems.append(f"concepts: {cid}.components ссылается на {component}, понятия нет")
        for ref in concept.get("derived_from", []):
            if ref not in all_ids:
                problems.append(f"concepts: {cid}.derived_from ссылается на {ref}, записи нет")

    numbers = sorted(s["sequence_number"] for s in kb["stages"])
    if numbers != list(range(1, len(numbers) + 1)):
        problems.append("stages: нарушена сквозная нумерация этапов")

    targets = {t["id"]: t for t in kb["targets"]["targets"]}
    if len(targets) != len(kb["targets"]["targets"]):
        problems.append("targets: повторяющиеся id")
    used = set()
    for question in kb["questions"]:
        used |= set(question["targets"])
    for criterion in kb["evidence_criteria"]:
        used.add(criterion["target"])
        used |= set(criterion["follow_up_targets"])
    for target in sorted(used - set(targets)):
        problems.append(f"targets: {target} используется в вопросах или критериях, но не описан")
    for target in sorted(set(targets) - used):
        problems.append(f"targets: {target} описан, но нигде не используется")
    for target in targets.values():
        concept_id = target["concept_id"]
        if concept_id is None:
            continue
        if concept_id not in concepts:
            problems.append(f"targets: {target['id']} ссылается на отсутствующее понятие {concept_id}")
            continue
        subtype = target.get("subtype_id")
        if subtype and subtype not in {s["id"] for s in concepts[concept_id].get("subtypes", [])}:
            problems.append(f"targets: у {concept_id} нет подтипа {subtype}")
        part = target.get("structure_part")
        if part and part not in concepts[concept_id].get("recommended_structure", []):
            problems.append(f"targets: у {concept_id} нет части структуры {part}")
    return problems, all_ids, concepts


def check_examples(ex, concepts, all_ids):
    """Проверяет примеры: связи цепочек, согласованность представлений, ссылки на базу."""
    problems = []
    chains, analyst, interviewer, vocab = (
        ex["example_chains"], ex["analyst_examples"],
        ex["interviewer_examples"], ex["examples_vocab"],
    )
    section_ids = {s["id"] for s in vocab["sections"]}
    for section in vocab["sections"]:
        if section["id"] not in concepts:
            problems.append(f"vocab: раздел {section['id']} не совпадает ни с одним понятием")
        elif section["name"] != concepts[section["id"]]["name"]:
            problems.append(f"vocab: название раздела {section['id']} расходится с понятием")
        for ref in section["kb_refs"]:
            if ref not in all_ids:
                problems.append(f"vocab: kb_ref {ref} отсутствует в базе")

    turns_by_id = {t["turn_id"]: t for c in chains for t in c["turns"]}
    chain_by_id = {c["id"]: c for c in chains}
    if len(turns_by_id) != sum(len(c["turns"]) for c in chains):
        problems.append("example_chains: повторяющиеся turn_id")
    for name, items in [("analyst_examples", analyst), ("interviewer_examples", interviewer)]:
        ids = [x["id"] for x in items]
        if len(ids) != len(set(ids)):
            problems.append(f"{name}: повторяющиеся id")
        for item in items:
            if item["source_status"] != EXAMPLE_STATUS:
                problems.append(f"{name}: {item['id']} — неверный source_status")

    candidate_ids = set()
    for chain in chains:
        if chain["primary_section"] not in section_ids:
            problems.append(f"{chain['id']}: неизвестный раздел {chain['primary_section']}")
        turns = chain["turns"]
        for pos, turn in enumerate(turns):
            nxt = turn["interviewer"]["next_turn_id"]
            last = pos == len(turns) - 1
            if (nxt is None) != last or (not last and nxt != turns[pos + 1]["turn_id"]):
                problems.append(f"{turn['turn_id']}: неверная ссылка next_turn_id")
            if not last and turn["interviewer"]["next_question"] != turns[pos + 1]["question"]:
                problems.append(f"{turn['turn_id']}: next_question не совпадает со следующим вопросом")
            for frag in turn["analysis"]["reflection_fragments"]:
                source = turns_by_id.get(frag["turn_id"])
                if source is None or frag["text"].strip("«».") not in source["reflection"]:
                    problems.append(f"{turn['turn_id']}: фрагмент не найден в {frag['turn_id']}")
            for cand in turn["analysis"]["candidates"]:
                candidate_ids.add(cand["candidate_id"])
                if cand["section"] not in section_ids:
                    problems.append(f"{cand['candidate_id']}: неизвестный раздел {cand['section']}")
                for ref in cand["kb_refs"]:
                    if ref not in all_ids:
                        problems.append(f"{cand['candidate_id']}: kb_ref {ref} отсутствует в базе")
                for ev in cand["evidence"]:
                    source = turns_by_id.get(ev["turn_id"])
                    if source is None or ev["quote"] not in source["reflection"]:
                        problems.append(f"{cand['candidate_id']}: цитата не найдена в {ev['turn_id']}")

    example_ids = set(chain_by_id) | set(turns_by_id)
    example_ids |= {x["id"] for x in analyst} | {x["id"] for x in interviewer}
    for clash in sorted(candidate_ids & example_ids):
        problems.append(f"id {clash} используется и для кандидата, и для примера")

    def history_of(chain, upto):
        return [
            {"turn_id": t["turn_id"], "question": t["question"], "reflection": t["reflection"]}
            for t in chain["turns"][:upto]
        ]

    for item in analyst:
        turn = turns_by_id[item["turn_id"]]
        chain = chain_by_id[item["chain_id"]]
        if item["output"] != turn["analysis"]:
            problems.append(f"{item['id']}: выход аналитика расходится с цепочкой")
        if item["input"]["history_before"] != history_of(chain, turn["turn_index"] - 1):
            problems.append(f"{item['id']}: history_before расходится с цепочкой")
        if item["split"] != chain["split"]:
            problems.append(f"{item['id']}: split расходится с цепочкой")

    for item in interviewer:
        chain = chain_by_id[item["chain_id"]]
        if item["after_turn_id"] is None:
            first = chain["turns"][0]
            expected = {"action": "ask", "next_question": first["question"],
                        "reason": None, "next_turn_id": first["turn_id"]}
            if item["output"] != expected or item["input"]["history"]:
                problems.append(f"{item['id']}: начальная строка интервьюера не совпадает")
            continue
        turn = turns_by_id[item["after_turn_id"]]
        if item["output"] != turn["interviewer"]:
            problems.append(f"{item['id']}: выход интервьюера расходится с цепочкой")
        if item["input"]["history"] != history_of(chain, turn["turn_index"]):
            problems.append(f"{item['id']}: history расходится с цепочкой")
    return problems


def validate_dir(kb_dir):
    kb_dir = Path(kb_dir)
    kb = {name: read_json(kb_file(kb_dir, name)) for name in KB_FILES}
    problems, all_ids, concepts = check_kb(kb)
    ex = {name: read_json(kb_file(kb_dir, name)) for name in EXAMPLE_FILES}
    problems += check_examples(ex, concepts, all_ids)
    return problems


if __name__ == "__main__":
    found = validate_dir(sys.argv[1])
    if found:
        print("Найдены проблемы:")
        for line in found:
            print(" -", line)
        sys.exit(1)
    print("База знаний согласована: все ссылки ведут на существующие записи.")
