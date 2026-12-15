"""Keep research-only label and reward experiments out of the submission path."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

import submit
from train import read_config


class Round4EligibilityTests(unittest.TestCase):
    def test_new_training_signals_require_explicit_research_flag(self):
        for section, setting, value in (
            ("sft", "supervision", "steps"),
            ("sft", "derived_subproblems", True),
            ("grpo", "reward", "process"),
            ("grpo", "reward", "combined"),
        ):
            with self.subTest(setting=setting, value=value), tempfile.TemporaryDirectory() as directory:
                config_path = Path(directory) / "config.yaml"
                config = {"mode": "sft_grpo", section: {setting: value}}
                config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "research_only: true"):
                    read_config(config_path, smoke=False)
                config["research_only"] = True
                config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
                self.assertTrue(read_config(config_path, smoke=False)["research_only"])

    def test_research_flag_in_either_provenance_file_blocks_submission(self):
        for metadata_flag, config_flag in ((True, False), (False, True)):
            with self.subTest(metadata=metadata_flag, config=config_flag), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                adapter = root / "final_adapter"
                adapter.mkdir()
                (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
                (root / "metadata.json").write_text(json.dumps({
                    "status": "completed", "mode": "sft_grpo", "smoke": False,
                    "grpo_completed": True, "research_only": metadata_flag,
                }), encoding="utf-8")
                (root / "resolved_config.yaml").write_text(yaml.safe_dump({
                    "mode": "sft_grpo", "prompt_template": "Calculate {expression}.",
                    "research_only": config_flag,
                }), encoding="utf-8")
                errors = io.StringIO()
                with patch("sys.argv", ["submit.py", "--adapter", str(adapter)]), redirect_stderr(errors):
                    with self.assertRaises(SystemExit) as failure:
                        submit.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("Research-only checkpoints are not eligible", errors.getvalue())
                self.assertFalse((root / "submission.csv").exists())
