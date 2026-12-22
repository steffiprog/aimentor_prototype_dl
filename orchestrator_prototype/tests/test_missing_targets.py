import unittest
from orchestrator_prototype.src.orchestration import knowledge

class MissingTargetsTests(unittest.TestCase):
    def test_registered_targets_and_duplicates(self):
        self.assertEqual(knowledge.validate_missing_targets(['professional_action', 'professional_action']), ['professional_action'])
        self.assertEqual(knowledge.validate_missing_targets([]), [])

    def test_unknown_and_mixed_rejected(self):
        for targets in [['описание действия'], ['professional_action', 'unknown'], [' professional_action ']]:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                knowledge.validate_missing_targets(targets)

    def test_kb_references_use_registry(self):
        for question in knowledge.QUESTIONS.values():
            knowledge.validate_missing_targets(question['targets'])
