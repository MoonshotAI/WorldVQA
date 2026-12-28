import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock

import pandas as pd

from eval.eval import WorldVQA


class ScoreTests(unittest.TestCase):
    def test_empty_dataset_uses_the_no_valid_results_path(self):
        benchmark = WorldVQA.__new__(WorldVQA)
        self.assertEqual(benchmark.calculate_overall_score([]), {"Overall": 0.0})

    def test_progress_matches_final_score_with_missing_judgments(self):
        benchmark = WorldVQA.__new__(WorldVQA)
        benchmark.data = pd.DataFrame([{"question": "q", "answer": "a"}] * 50)
        benchmark.build_single_prompt = Mock(return_value=[])
        benchmark.save_results = Mock()
        benchmark.judge_response = Mock(side_effect=[
            {"judge_result": score} for score in [1, 0, None, None, None] * 10
        ])
        model = Mock(model_name="test")
        out = io.StringIO()
        with redirect_stdout(out):
            rows, scores = benchmark.run_evaluation(model)
        self.assertEqual(len(rows), 50)
        self.assertEqual(scores["Overall"], 0.5)
        self.assertIn("Current Accuracy: 50.00%", out.getvalue())
