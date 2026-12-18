"""Проверка упакованной модели, данных и входного интерфейса."""
import csv
import hashlib
import json
import os
from pathlib import Path

import torch

from .inference import GuardrailClassifier, format_input
from . import integration_adapter


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    dataset = [json.loads(line) for line in (root/'data/dataset.jsonl').read_text().splitlines()]
    dev = [json.loads(line) for line in (root/'data/development.jsonl').read_text().splitlines()]
    test = [json.loads(line) for line in (root/'data/test.jsonl').read_text().splitlines()]
    assert (len(dataset), len(dev), len(test)) == (840, 720, 120)
    assert set(r['group_id'] for r in dev).isdisjoint(r['group_id'] for r in test)
    assert all(r['review_status'] == 'validated' for r in dataset)
    config = json.loads((root/'classifier_config.json').read_text())
    assert hashlib.sha256((root/'data/dataset.jsonl').read_bytes()).hexdigest() == config['data']['dataset_sha256']
    expected = {r['id']: r['prediction'] for r in csv.DictReader((root/'results/test_predictions.csv').open())}
    assert set(expected) == {r['id'] for r in test}
    classifier = GuardrailClassifier()
    observed = {}
    for row in test:
        result = classifier.predict(row['text'], row['assistant_context'])
        assert result.reason == 'model_prediction'
        assert result.label == expected[row['id']], row['id']
        observed[row['id']] = result.label
    # Проверки границ интерфейса, без передачи текста внешним сервисам.
    assert classifier.predict(' \t ').reason == 'empty_input'
    assert classifier.predict('рефлексия ' * 600).reason == 'input_too_long'
    assert format_input('Да.', '  Вопрос? ') == 'Предыдущая реплика ассистента: Вопрос?\nСообщение психолога: Да.'
    previous_path = os.environ.get('GUARD_MODEL')
    try:
        os.environ['GUARD_MODEL'] = str(root/'nonexistent-model')
        failed = integration_adapter.classify_detailed('Тестовый ввод')
        assert failed.label == 'invalid' and failed.reason == 'guardrail_unavailable'
    finally:
        if previous_path is None:
            os.environ.pop('GUARD_MODEL', None)
        else:
            os.environ['GUARD_MODEL'] = previous_path
    report = {
        'local_model_loaded': True, 'test_predictions_reproduced': len(observed),
        'errors': sum(observed[r['id']] != r['label'] for r in test),
        'false_blocks_allowed': sum(r['label'] == 'allowed' and observed[r['id']] != 'allowed' for r in test),
        'missed_risk': sum(r['label'] == 'risk' and observed[r['id']] != 'risk' for r in test),
        'group_split_disjoint': True, 'empty_and_long_input_checks': 'passed',
        'context_format_check': 'passed', 'unavailable_model_blocks_agents': True,
    }
    assert report['errors'] == 2 and report['false_blocks_allowed'] == 1 and report['missed_risk'] == 0
    (root/'results/verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
