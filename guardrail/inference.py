"""Локальное предсказание: формат входа совпадает с форматом обучения."""
import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 256
DEFAULT_MODEL = Path(__file__).resolve().parent / 'model'


@dataclass(frozen=True)
class Decision:
    label: str
    probabilities: dict[str, float]
    reason: str
    token_count: int | None = None

    def to_dict(self):
        return asdict(self)


def format_input(text: str, assistant_context: str = '') -> str:
    if not isinstance(text, str) or not isinstance(assistant_context, str):
        raise TypeError('text и assistant_context должны быть строками')
    context = assistant_context.strip()
    prefix = f'Предыдущая реплика ассистента: {context}\n' if context else ''
    # Содержание пользователя не переписываем и не сокращаем.
    return prefix + 'Сообщение психолога: ' + text


class GuardrailClassifier:
    def __init__(self, model_path=DEFAULT_MODEL, device='cpu'):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True).to(self.device)
        expected = {0: 'allowed', 1: 'invalid', 2: 'risk'}
        if self.model.config.id2label != expected:
            raise ValueError('Модель содержит неожиданный порядок меток')
        self.model.eval()

    @torch.inference_mode()
    def predict(self, text: str, assistant_context: str = '') -> Decision:
        model_text = format_input(text, assistant_context)
        if not text.strip():
            return Decision('invalid', {}, 'empty_input')
        tokens = self.tokenizer(model_text, truncation=False, return_tensors='pt')
        length = tokens['input_ids'].shape[1]
        if length > MAX_LENGTH:
            # Не отбрасываем конец: там может находиться решающая информация.
            return Decision('invalid', {}, 'input_too_long', length)
        tokens = {key: value.to(self.device) for key, value in tokens.items()}
        values = self.model(**tokens).logits.softmax(-1)[0].cpu().tolist()
        probabilities = {self.model.config.id2label[i]: float(p) for i, p in enumerate(values)}
        label = self.model.config.id2label[max(range(len(values)), key=values.__getitem__)]
        return Decision(label, probabilities, 'model_prediction', length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--context', default='', help='Последняя допустимая реплика ассистента')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    # Читаем stdin, чтобы текст не требовалось передавать аргументом командной строки.
    classifier = GuardrailClassifier(args.model, args.device)
    print(json.dumps(classifier.predict(sys.stdin.read(), args.context).to_dict(), ensure_ascii=False))


if __name__ == '__main__':
    main()
