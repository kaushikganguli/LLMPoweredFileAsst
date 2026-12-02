"""Basic offline smoke tests for fs_tools.py; run with: python -m unittest."""
import tempfile
import unittest
from pathlib import Path
import fs_tools


class FileToolTests(unittest.TestCase):
    def test_write_read_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "sample.txt"
            written = fs_tools.write_file(str(path), "Python and SQL experience")
            self.assertTrue(written["success"])
            read = fs_tools.read_file(str(path))
            self.assertTrue(read["success"])
            self.assertIn("Python", read["content"])
            found = fs_tools.search_in_file(str(path), "python")
            self.assertEqual(found["match_count"], 1)

    def test_list_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            fs_tools.write_file(str(Path(tmp) / "a.txt"), "A")
            fs_tools.write_file(str(Path(tmp) / "b.md"), "B")
            listed = fs_tools.list_files(tmp, ".txt")
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["name"], "a.txt")


if __name__ == "__main__":
    unittest.main()
