"""Release text checks for the Stata citation and the README."""

import unittest

from tools.validate_release_metadata import _capture, _read, _validate_public_text


class ReleasePublicTextTest(unittest.TestCase):
    def setUp(self):
        self.version = _capture("xhdfe/_version.py", r'^__version__\s*=\s*"([^"]+)"')
        self.base = self.version.rsplit(".", 1)[0]
        self.readme = _read("README.md")
        self.stata_help = _read("stata/xhdfe.sthlp")

    def test_release_text(self):
        _validate_public_text(self.readme, self.stata_help, self.version)

    def test_stale_stata_citation(self):
        stale = self.stata_help.replace(f'backend." Version {self.base}.', 'backend." Version 0.1.0.', 1)
        self.assertNotEqual(stale, self.stata_help)
        with self.assertRaisesRegex(RuntimeError, "citation has a stale version"):
            _validate_public_text(self.readme, stale, self.version)

    def test_stale_release_link(self):
        stale = self.readme.replace(f"RELEASE_NOTES_{self.version}.md", "RELEASE_NOTES_0.1.0.20010101.md", 1)
        self.assertNotEqual(stale, self.readme)
        with self.assertRaisesRegex(RuntimeError, "top link 'Release notes'"):
            _validate_public_text(stale, self.stata_help, self.version)

    def test_stale_comparison_header(self):
        stale = self.readme.replace(f"Capabilities outside xhdfe {self.base}", "Capabilities outside xhdfe 0.1.0", 1)
        self.assertNotEqual(stale, self.readme)
        with self.assertRaisesRegex(RuntimeError, "capability comparison has a stale version"):
            _validate_public_text(stale, self.stata_help, self.version)


if __name__ == "__main__":
    unittest.main()
