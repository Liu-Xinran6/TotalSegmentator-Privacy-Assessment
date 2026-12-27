import ast
import csv
import tempfile
import unittest
from pathlib import Path


class TestLogIntegration(unittest.TestCase):

    def test_validation_preserves_training_log(self):

        trainer = (
            Path(__file__).resolve().parents[2]
            / "code_early_stopping_v2"
            / "train_early_stopping.py"
        )

        tree = ast.parse(trainer.read_text())

        nodes = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.With)
            and ast.unparse(n.items[0].context_expr)
            == "validation_csv.open('a', newline='')"
        ]

        self.assertEqual(len(nodes), 1)

        code = compile(
            ast.Module(body=nodes, type_ignores=[]),
            str(trainer), "exec"
        )

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            with (root / "train.csv").open("w") as fh:

                ns = {
                    "fh": fh,
                    "csv": csv,
                    "validation_csv": root / "val.csv",
                    "done": 25,
                    "score": 0.084622
                }

                exec(code, ns)

                self.assertIs(ns["fh"], fh)
                self.assertFalse(fh.closed)

                ns["fh"].write("26,1.0\n")
                ns["fh"].flush()

            self.assertEqual(
                (root / "train.csv").read_text(),
                "26,1.0\n"
            )


if __name__ == "__main__":
    unittest.main()
