from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import export_s90_matrix as matrix


class Matrix(TestCase):
    def setUp(self):
        self.rows = [f"|{n:02} 模块|NOT_RUN|尚无结果|待核|STOP|123abcd|" for n in range(1, 37)]
        self.header = [matrix.HEADER, "|" + "---|" * 6]

    def document(self, rows):
        return "\n".join([*self.header, *rows]).encode()

    def test_order_counts_and_no_implied_switch(self):
        report = matrix.export(self.document(self.rows))
        self.assertEqual(report["counts"], {"NOT_RUN": 36})
        self.assertEqual([row["id"] for row in report["modules"]], [f"{i:02}" for i in range(1,37)])
        self.assertNotIn("enabled", report["modules"][0])

    def test_missing_reordered_duplicate_and_unverified(self):
        for bad in (self.rows[:-1], self.rows + self.rows[:1], self.rows[::-1],
                    [self.rows[1], *self.rows[1:]], self.header + self.rows,
                    *([self.rows[0].replace(old, val), *self.rows[1:]]
                      for old, val in (("123abcd", "latest"), ("NOT_RUN", "OK?"), ("待核", "")))):
            with self.assertRaises(ValueError):
                matrix.export(self.document(bad))

    def test_stale_summary_detected_without_rewriting(self):
        with TemporaryDirectory() as tmp, patch.object(matrix, "ROOT", Path(tmp)):
            raw = self.document(self.rows)
            path = matrix.ROOT / "MATRIX-36.md"
            path.write_bytes(raw + b"\nnew evidence")
            output = matrix.ROOT / "matrix-36.json"
            output.write_bytes(matrix.render(raw))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                matrix.main(["--check"])
            self.assertEqual(output.read_bytes(), matrix.render(raw))

    def test_current_repository_pair(self):
        raw = (matrix.ROOT / "MATRIX-36.md").read_bytes()
        self.assertEqual((matrix.ROOT / "matrix-36.json").read_bytes(), matrix.render(raw))

    def test_failed_publication_leaves_the_previous_file_intact(self):
        with TemporaryDirectory() as tmp, patch.object(matrix, "ROOT", Path(tmp)), redirect_stdout(StringIO()):
            document = matrix.ROOT / "MATRIX-36.md"
            output = matrix.ROOT / "matrix-36.json"
            document.write_bytes(self.document(self.rows))
            output.write_bytes(b"previous")
            with patch.object(Path, "replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                matrix.main([])
            self.assertEqual(output.read_bytes(), b"previous")
            self.assertEqual(set(matrix.ROOT.iterdir()), {document, output})
            matrix.main([])
            self.assertEqual(output.read_bytes(), matrix.render(document.read_bytes()))

    def test_partial_write_cannot_publish_a_truncated_document(self):
        with TemporaryDirectory() as tmp, patch.object(matrix, "ROOT", Path(tmp)), redirect_stdout(StringIO()):
            document = matrix.ROOT / "MATRIX-36.md"
            output = matrix.ROOT / "matrix-36.json"
            document.write_bytes(self.document(self.rows))
            output.write_bytes(b"previous")
            write = Path.write_bytes
            with patch.object(Path, "write_bytes", lambda path, data: write(path, data[:-1])):
                with self.assertRaises(ValueError):
                    matrix.main([])
            self.assertEqual(output.read_bytes(), b"previous")
            self.assertEqual(set(matrix.ROOT.iterdir()), {document, output})

    def test_new_evidence_cannot_overwrite_an_existing_archive(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "archive.json"
            matrix.publish_json(output, b'{"original":true}', create_only=True)
            with self.assertRaises(FileExistsError):
                matrix.publish_json(output, b'{"original":false}', create_only=True)
            self.assertEqual(output.read_bytes(), b'{"original":true}')
            self.assertEqual(list(Path(tmp).iterdir()), [output])
