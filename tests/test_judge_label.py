import unittest
from unittest.mock import Mock

from eval.eval import WorldVQA


class JudgeLabelTests(unittest.TestCase):
    def grade(self, reply):
        benchmark = WorldVQA.__new__(WorldVQA)
        judge = Mock()
        judge.generate.return_value = reply
        return benchmark.judge_response({"question": "Color?", "answer": "blue"}, "red", judge)

    def test_explanation_does_not_override_label(self):
        for label in ("Incorrect", "Unattempted"):
            reply = f"Reason: Correct answer is blue.\nLabel: {label}"
            result = self.grade(reply)
            self.assertEqual(result["judge_result"], 0)
            self.assertEqual(result["answer_category"], label.lower())
            self.assertEqual(result["judge_reason"], reply)

    def test_last_label_and_standalone_answers(self):
        for reply in ("Correct", "**Label**: correct", 'Label: "Correct"', "Label: Incorrect\nLabel: Correct"):
            self.assertEqual(self.grade(reply)["judge_result"], 1)
        self.assertEqual(self.grade("Not Correct")["judge_result"], 0)
