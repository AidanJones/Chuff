from pathlib import Path
import unittest


class ResultArchiveIndexTests(unittest.TestCase):
    def test_every_result_directory_is_indexed_with_existing_paper(self):
        root = Path(__file__).resolve().parents[2]
        results = root / "papers" / "results"
        index = (results / "README.md").read_text()
        directories = []
        for parent in ("foreground-novelty", "masked-events", "open-world", "mood-reproducibility"):
            base = results / parent
            if base.exists():
                directories.extend(d.relative_to(results).as_posix()
                                   for d in sorted(base.iterdir()) if d.is_dir())
        self.assertTrue(directories)
        for directory in directories:
            self.assertIn(f"[`{directory}/`]({directory}/)", index, directory)
            self.assertIn(f"`{directory}/README.md`" if (results / directory / "README.md").exists()
                          else f"`{directory}/manifest.json`", index, directory)
        for paper_number in range(0, 16):
            matches = list((root / "papers").glob(f"{paper_number:02d}-*.md"))
            self.assertEqual(len(matches), 1)
            if paper_number:
                self.assertIn(f"[{paper_number:02d}](../{matches[0].name})", index)
        self.assertIn("results/README.md", (root / "papers" / "00-pilot-study.md").read_text())
        self.assertIn("../papers/results/README.md", (root / "shared" / "audio_learning_plan.md").read_text())


if __name__ == "__main__":
    unittest.main()
