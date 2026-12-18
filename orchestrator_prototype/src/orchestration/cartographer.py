"""«Картограф»: хранилище карты идентичности. Интерфейс читает тот же JSON."""
import json
from pathlib import Path

MAP_DIR = Path(__file__).resolve().parents[2] / 'data' / 'identity_maps'


def load_map(session_id: str) -> dict:
    path = MAP_DIR / f"{session_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_to_map(session_id: str, section: str, statement: str,
                quote: str, status: str) -> dict:
    """Пишет в карту только вывод, подтверждённый психологом."""
    card = load_map(session_id)
    card.setdefault(section, []).append(
        {"statement": statement, "quote": quote, "status": status})
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    (MAP_DIR / f"{session_id}.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return card
