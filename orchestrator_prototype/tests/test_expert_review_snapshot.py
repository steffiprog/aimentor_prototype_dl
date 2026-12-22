"""Согласованность опубликованных агрегатов с парными экспертными баллами."""
import json
import unittest
from pathlib import Path
from statistics import mean


class ExpertSnapshotTests(unittest.TestCase):
    def test_aggregate_metrics_match_paired_ratings(self):
        root = Path(__file__).resolve().parents[1] / 'reports/expert_review_v2'
        ratings = json.loads((root / 'paired_ratings.json').read_text())
        report = json.loads((root / 'comparison.json').read_text())
        self.assertEqual(len({r['case_id'] for r in ratings}), 39)
        self.assertNotIn('C09-I01', {r['case_id'] for r in ratings})
        for group, allowed in {'analyst': {'analyst'}, 'interviewer': {'follow_up', 'terminal'},
                               'follow_up': {'follow_up'}, 'terminal': {'terminal'}}.items():
            rows = [r for r in ratings if r['group'] in allowed]
            for criterion in ['relevance', 'context', 'wording']:
                metric = report['paired'][group][criterion]
                self.assertEqual(metric['n'], len(rows))
                for source, field in [('baseline', 'before'), ('revised', 'after')]:
                    values = [r[field][criterion] for r in rows]
                    self.assertTrue(all(v in {0, 0.5, 1} for v in values))
                    self.assertAlmostEqual(metric[source], mean(values))
            errors = report['paired'][group]['errors']
            self.assertEqual(errors['n'], len(rows))
            self.assertEqual(errors['baseline_yes'], sum(r['error_before'] for r in rows))
            self.assertEqual(errors['revised_yes'], sum(r['error_after'] for r in rows))


if __name__ == '__main__':
    unittest.main()
