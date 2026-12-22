"""Exercise the real runner and graders without calling a model."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_evaluation as runner


class ProtocolTest(unittest.TestCase):
    def test_two_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            previous = Path.cwd()
            os.chdir(tmp)
            try:
                Path("data").mkdir()
                for suffix, update in [("", "Change the given value of 10 to 12."), ("_oracle", "Compute 12 + 5.")]:
                    rows = [
                        dict(seq=1, turn=1, domain="math", prompt="Compute 10 + 5.", answer="15"),
                        dict(seq=1, turn=2, domain="math", prompt=update, answer="17"),
                    ]
                    Path(f"data/dynaeval_dataset_v12{suffix}.jsonl").write_text(
                        "".join(json.dumps(row) + "\n" for row in rows)
                    )
                for mode in ("fh", "oracle", "ost"):
                    with self.subTest(mode=mode):
                        args = ["run_evaluation.py", "--mode", mode, "--model", "offline",
                                "--domain", "math", "--max-sequences", "1", "--max-turns", "2",
                                "--workers", "1", "--runs", "1"]
                        replies = [{"message": f"<FINAL>{n}</FINAL>"} for n in (15, 17)]
                        with patch("sys.argv", args), patch.object(
                            runner, "generate", side_effect=replies
                        ) as generate:
                            runner.main()
                        self.assertEqual(generate.call_count, 2)
                        messages = generate.call_args.kwargs["messages"]
                        history = [m for m in messages if m["role"] == "assistant"]
                        self.assertEqual(len(history), int(mode != "ost"))
                        self.assertEqual("Change the given value" in messages[-1]["content"], mode == "fh")
                        path = Path("results_test/state_pressure_v12/offline") / f"eval_results_{mode}_run_1.jsonl"
                        rows = [json.loads(line) for line in path.read_text().splitlines()]
                        self.assertEqual([r["is_correct"] for r in rows], [True, True])
            finally:
                os.chdir(previous)
