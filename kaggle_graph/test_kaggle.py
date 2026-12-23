"""Test phần riêng của Kaggle: python kaggle_graph/test_kaggle.py"""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack  # noqa: E402


class KaggleTest(unittest.TestCase):
    def setUp(self):
        book = json.loads((HERE / "kaggle_build_graph.ipynb").read_text(encoding="utf-8"))
        self.cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]

    def test_nothing_outside_depends_on_this_folder(self):
        for part in ("src", "tests"):
            for f in (HERE.parent / part).rglob("*.py"):
                self.assertNotIn("kaggle_graph", f.read_text(encoding="utf-8"), f)

    def test_upload_has_code_and_data_but_no_secret(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pack.main(Path(temp) / "u.zip"), 0)
            with zipfile.ZipFile(Path(temp) / "u.zip") as z:
                names = z.namelist()
        self.assertFalse([n for n in names if ".env" in n or "__pycache__" in n])
        self.assertTrue(any(re.fullmatch(r"graphrag/data/.+\.md", n) for n in names))
        self.assertIn("graphrag/src/graph/ontology.yaml", names)
        # Mọi module notebook gọi phải có trong gói.
        modules = set(re.findall(r'run\("([\w.]+)"', "\n".join(self.cells)))
        self.assertGreaterEqual(modules, {"chunking.cli", "graph.export_csv", "graph.build_from_csv"})
        for m in modules:
            self.assertIn(f"graphrag/src/{m.replace('.', '/')}.py", names)

    def test_cells_compile(self):
        for i, cell in enumerate(self.cells):
            compile(cell, f"ô code {i}", "exec")


if __name__ == "__main__":
    unittest.main()
