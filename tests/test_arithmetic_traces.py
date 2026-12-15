import csv
from fractions import Fraction
import unittest

from arithmetic_traces import (
    SUPERVISIONS,
    TraceError,
    build_trace,
    derived_subproblems,
    reasoning_lines,
    render_completion,
    research_prompt_template,
)
from data import DATA_DIR, DEFAULT_PROMPT_TEMPLATE, parse_final_answer


class ArithmeticTraceTests(unittest.TestCase):
    def test_precedence_and_canonical_states(self):
        trace = build_trace("54 + 5 * 9", 99)
        self.assertEqual(trace.states, ("54 + 5 * 9", "54 + 45", "99"))
        self.assertEqual(
            reasoning_lines(trace, "steps"), ("5 * 9 = 45", "54 + 45 = 99")
        )
        self.assertEqual(
            reasoning_lines(trace, "simplify"), ("54 + 5 * 9", "= 54 + 45", "= 99")
        )
        self.assertEqual(derived_subproblems(trace), (("5 * 9", 45), ("54 + 45", 99)))

    def test_parentheses_signed_numbers_and_unicode_operators(self):
        trace = build_trace("-2 × (-3 + 7)", -8)
        self.assertEqual(trace.operand_values, (-2, -3, 7))
        self.assertEqual(trace.parenthesis_depth, 1)
        self.assertEqual(trace.states, ("-2 * (-3 + 7)", "-2 * 4", "-8"))
        self.assertEqual(render_completion(trace, "steps"), "-3 + 7 = 4\n-2 * 4 = -8\nFINAL: -8")
        self.assertEqual(build_trace("−(3 - 8)").result, 5)

    def test_associativity_exact_division_and_integer_final(self):
        self.assertEqual(build_trace("16 / 4 / 2").result, 2)
        self.assertEqual(build_trace("16 / (4 / 2)").result, 8)
        self.assertEqual(build_trace("8 - 5 - 1").result, 2)
        trace = build_trace("3 ÷ 2 * 6", 9)
        self.assertEqual(trace.steps[0].result, Fraction(3, 2))
        self.assertEqual(trace.states, ("3 / 2 * 6", "(3/2) * 6", "9"))
        self.assertEqual(render_completion(trace, "steps"), "3 / 2 = 3/2\n(3/2) * 6 = 9\nFINAL: 9")
        with self.assertRaisesRegex(TraceError, "integers"):
            render_completion(build_trace("1 / 3"), "steps")

    def test_malformed_unsafe_or_mismatched_input(self):
        for source in ("", "1.5 + 2", "2 ** 3", "1 / (4 - 4)", "2 +", "1 + (2 * 3", "__import__('os')", "1; 2"):
            with self.subTest(source=source), self.assertRaises(TraceError):
                build_trace(source)
        with self.assertRaisesRegex(TraceError, "does not match supplied label"):
            build_trace("1 + 1", 3)

    def test_place_value_and_mixed_modes(self):
        trace = build_trace("37 + 24 * 13", 349)
        self.assertEqual(
            reasoning_lines(trace, "decompose"),
            ("20 * 13 = 260", "4 * 13 = 52", "260 + 52 = 312", "37 + 312 = 349"),
        )
        self.assertEqual(
            render_completion(trace, "decompose"),
            "20 * 13 = 260\n4 * 13 = 52\n260 + 52 = 312\n37 + 312 = 349\nFINAL: 349",
        )
        for difficulty, mode in (("easy", "final"), ("medium", "steps"), ("hard", "decompose")):
            self.assertEqual(
                render_completion(trace, "mixed", difficulty), render_completion(trace, mode)
            )
        self.assertEqual(
            reasoning_lines(build_trace("-21 * 6"), "decompose"),
            ("-20 * 6 = -120", "-1 * 6 = -6", "-120 + -6 = -126"),
        )
        with self.assertRaisesRegex(TraceError, "requires"):
            render_completion(trace, "mixed")

    def test_fixed_prompt_across_structured_modes(self):
        self.assertEqual(research_prompt_template("final"), DEFAULT_PROMPT_TEMPLATE)
        templates = {research_prompt_template(mode) for mode in SUPERVISIONS if mode != "final"}
        self.assertEqual(len(templates), 1)
        self.assertIn("FINAL: <integer>", templates.pop())

    def test_every_supplied_training_label_and_rendered_mode(self):
        training_rows = DATA_DIR / "train.csv"
        with training_rows.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1800)
        for row in rows:
            with self.subTest(question_id=row["id"]):
                answer = int(row["answer"])
                trace = build_trace(row["expression"], answer)
                for mode in SUPERVISIONS:
                    completion = render_completion(trace, mode, row["difficulty"])
                    self.assertEqual(parse_final_answer(completion), answer)
                for subproblem, subanswer in derived_subproblems(trace):
                    derived = build_trace(subproblem, subanswer)
                    self.assertEqual(len(derived.steps), 1)


if __name__ == "__main__":
    unittest.main()
