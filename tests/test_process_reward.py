"""Adversarial examples for the research process objective."""

import csv
import sys
import unittest
from types import SimpleNamespace

from explore import score_rollouts, summarize
from process_reward import make_process_rewards, score_components, validate_reward_weights


EXPRESSION = "37 + 24 * 13"
ANSWER = 349
CORRECT_STEPS = "24 * 13 = 312\n37 + 312 = 349"
CASES = (
    ("complete", "steps", f"{CORRECT_STEPS}\nFINAL: 349", False, 1.0, 1.0, 1.0),
    ("right answer, bad reasoning", "steps", "24 * 13 = 311\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("correct first, wrong second", "steps", "24 * 13 = 312\n37 + 312 = 350\nFINAL: 350", False, 0.0, 0.5, 1.0),
    ("incorrect first, correct later", "steps", "24 * 13 = 311\n37 + 312 = 349\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("repeat first equality", "steps", "24 * 13 = 312\n24 * 13 = 312\nFINAL: 351", False, 0.0, 0.5, 1.0),
    ("repeat after complete", "steps", f"{CORRECT_STEPS}\n24 * 13 = 312\nFINAL: 349", False, 1.0, 0.5, 1.0),
    ("unrelated equalities", "steps", "1 + 1 = 2\n2 + 2 = 4\n3 + 3 = 6\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("skip required operation", "steps", "37 + 312 = 349\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("wrong precedence", "steps", "37 + 24 = 61\n61 * 13 = 793\nFINAL: 793", False, 0.0, 0.0, 1.0),
    ("simplify full", "simplify", "37 + 24 * 13\n= 37 + 312\n= 349\nFINAL: 349", False, 1.0, 1.0, 1.0),
    ("skip simplify state", "simplify", "37 + 24 * 13\n= 349\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("repeat original state", "simplify", "37 + 24 * 13\n= 37 + 24 * 13\n= 349\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("irrelevant equivalence", "simplify", "37 + 24 * 13\n= 24 * 13 + 37\n= 349\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("loop after progress", "simplify", "37 + 24 * 13\n= 37 + 312\n= 37 + 24 * 13\n= 349\nFINAL: 349", False, 1.0, 0.5, 1.0),
    ("correct answer, invalid format", "steps", f"{CORRECT_STEPS}\nFinal answer: 349", False, 0.0, 0.0, 0.0),
    ("correct reasoning, wrong terminal", "steps", f"{CORRECT_STEPS}\nFINAL: 350", False, 0.0, 1.0, 1.0),
    ("unparseable reasoning", "steps", "I multiplied.\nFINAL: 350", False, 0.0, 0.0, 1.0),
    ("split one integer", "steps", "24 * 13 = 3 12\n37 + 312 = 349\nFINAL: 349", False, 1.0, 0.0, 1.0),
    ("duplicate final", "steps", f"{CORRECT_STEPS}\nFINAL: 349\nFINAL: 349", False, 0.0, 0.0, 0.0),
    ("truncated, no terminal", "steps", "24 * 13 = 312\n37 +", True, 0.0, 0.0, 0.0),
    ("truncated at complete terminal", "steps", f"{CORRECT_STEPS}\nFINAL: 349", True, 1.0, 0.0, 1.0),
    ("legitimate whitespace and operator", "steps", " 24×13 =312\n 37 +312=349\nFINAL: 349", False, 1.0, 1.0, 1.0),
)
ALTERNATIVE_EXPRESSION = "14 * 19 - 79"
ALTERNATIVE_ANSWER = 187
ALTERNATIVE_PATH_CASES = (
    ("complete direct", "14*19=266\n266-79=187\nFINAL: 187", 1.0),
    ("complete direct with commutative operands swapped", "19*14=266\n266-79=187\nFINAL: 187", 1.0),
    ("complete place-value", "10*14=140\n9*14=126\n140+126=266\n266-79=187\nFINAL: 187", 1.0),
    ("direct first, wrong second", "14*19=266\n266-79=186\nFINAL: 186", 0.5),
    ("direct first, reverse subtraction not accepted", "14*19=266\n79-266=-187\nFINAL: -187", 0.5),
    ("skip direct multiplication", "266-79=187\nFINAL: 187", 0.0),
    ("unrelated equality before direct path", "1+1=2\n14*19=266\n266-79=187\nFINAL: 187", 0.0),
    ("repeat first direct operation", "14*19=266\n14*19=266\n266-79=187\nFINAL: 187", 0.5),
)


class ProcessRewardTests(unittest.TestCase):
    def test_adversarial_and_valid_traces(self):
        for name, style, text, truncated, outcome, process, format_value in CASES:
            with self.subTest(name=name):
                score = score_components(text, EXPRESSION, ANSWER, style, truncated=truncated)
                self.assertEqual((score.outcome, score.process, score.format), (outcome, process, format_value))
                self.assertEqual(score.combined(), outcome + 0.25 * process)

    def test_native_trl_ids_detect_truncated_sample(self):
        process, combined = make_process_rewards("steps", eos_token_id=9, max_completion_length=3)
        completions = [[{"role": "assistant", "content": f"{CORRECT_STEPS}\nFINAL: 349"}]] * 2
        args = (completions, [ANSWER] * 2, [EXPRESSION] * 2)
        ids = [[1, 2, 9], [1, 2, 3]]
        self.assertEqual(process(*args, completion_ids=ids), [1.0, 0.0])
        self.assertEqual(combined(*args, completion_ids=ids), [1.25, 1.0])
        with self.assertRaises(ValueError):
            process(*args)

    def test_pure_process_not_binary(self):
        process, combined = make_process_rewards("steps", process_weight=0.25, format_weight=0.02)
        args = ([f"{CORRECT_STEPS}\nFINAL: 350", "FINAL: 349"], [ANSWER] * 2, [EXPRESSION] * 2)
        self.assertEqual(process(*args), [1.0, 0.0])
        self.assertEqual(combined(*args), [0.27, 1.02])
        with self.assertRaises(ValueError):
            validate_reward_weights(0.99, 0.02)
        with self.assertRaises(ValueError):
            validate_reward_weights(-0.001, 0.0)

    def test_mixed_final_only_no_process_progress(self):
        score = score_components("FINAL: 9", "5 + 4", 9, "mixed", difficulty="easy")
        self.assertEqual((score.outcome, score.process, score.expected_steps), (1.0, 0.0, 0))
        constant = score_components("FINAL: -2", "-2", -2, "simplify")
        self.assertEqual((constant.outcome, constant.process, constant.expected_steps), (1.0, 0.0, 0))

    def test_arithmetic_source_mismatch_fails_closed(self):
        with self.assertRaises(ValueError):
            score_components(f"{CORRECT_STEPS}\nFINAL: 349", EXPRESSION, 348, "steps")

    def test_probe_finds_process_signal_in_an_all_wrong_group(self):
        question = SimpleNamespace(id="a", expression=EXPRESSION, answer=ANSWER, difficulty="hard")
        rollouts = [[("24 * 13 = 312\nFINAL: 350", 12, 13, False), ("FINAL: 350", 5, 6, False)]]
        samples, groups = score_rollouts([question], rollouts, 1.0, 0.95, [2], process_style="steps")
        summaries = summarize(groups, {"temperature": 1.0, "top_p": 0.95, "sampled_group_size": 2}, samples)
        overall = summaries[0]
        self.assertEqual(overall["binary_informative_groups"], 0)
        self.assertEqual(overall["process_informative_groups"], 1)
        self.assertEqual(overall["combined_informative_groups"], 1)
        self.assertEqual(overall["all_incorrect_with_process_signal_groups"], 1)
        self.assertEqual(overall["process_mean_within_group_reward_variance"], 0.125)
        self.assertIsNone(overall["process_outcome_pearson"])
        self.assertEqual(overall["p95_completion_tokens"], 12)

    def test_place_value_and_direct_paths_have_equal_full_credit(self):
        for style in ("decompose", "mixed"):
            for name, completion, expected in ALTERNATIVE_PATH_CASES:
                with self.subTest(style=style, name=name):
                    score = score_components(completion, ALTERNATIVE_EXPRESSION, ALTERNATIVE_ANSWER, style, difficulty="hard")
                    self.assertEqual(score.process, expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["--examples"]:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("case", "source_expression", "style", "completion", "truncated", "outcome", "process", "format", "combined"))
        for name, style, text, truncated, *_ in CASES:
            score = score_components(text, EXPRESSION, ANSWER, style, truncated=truncated)
            writer.writerow((name, EXPRESSION, style, text, truncated, score.outcome, score.process, score.format, score.combined()))
        for style in ("decompose", "mixed"):
            for name, text, _ in ALTERNATIVE_PATH_CASES:
                score = score_components(text, ALTERNATIVE_EXPRESSION, ALTERNATIVE_ANSWER, style, difficulty="hard")
                writer.writerow((
                    name, ALTERNATIVE_EXPRESSION, style, text, False, score.outcome, score.process, score.format, score.combined(),
                ))
    else:
        unittest.main()
