"""«Картограф»: хранилище карты идентичности. Интерфейс читает тот же JSON."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

MAP_DIR = Path(__file__).resolve().parents[2] / 'data' / 'identity_maps'


def load_map(session_id: str) -> dict:
    path = MAP_DIR / f"{session_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_to_map(session_id: str, section: str, statement: str,
                quote: str, status: str, source_message_id: str | None = None,
                evidence: list[dict[str, str]] | None = None) -> dict:
    """Пишет в карту только вывод, подтверждённый психологом."""
    card = load_map(session_id)
    entries = card.setdefault(section, [])
    entry = {"statement": statement, "quote": quote, "status": status}
    # Карты, сохранённые до появления ссылки на источник, тоже учитываем.
    if any(item['statement'] == statement and item['quote'] == quote
           and item['status'] == status for item in entries):
        return card
    if source_message_id:
        entry['source_message_id'] = source_message_id
    if evidence:
        entry['evidence'] = evidence
    entries.append(entry)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    destination = MAP_DIR / f"{session_id}.json"
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=MAP_DIR, delete=False) as file:
            temp_path = Path(file.name)
            json.dump(card, file, ensure_ascii=False, indent=2)
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return card
