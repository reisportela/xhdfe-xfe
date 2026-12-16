"""help xhdfe ends with a link to every other help file the two Stata packages install."""

from pathlib import Path, PurePosixPath
import unittest


ROOT = Path(__file__).resolve().parents[1]
HELP = ROOT / "stata" / "xhdfe.sthlp"
MIRROR = ROOT / "share" / "xhdfe_estimation_cpp" / "stata" / "xhdfe.sthlp"
DESCRIPTORS = ("xhdfe.pkg", "xfepout.pkg")
TITLE = "{title:Also see}"


def declared_help_targets():
    """Help files the descriptors install, once each, without xhdfe's own."""
    names = []
    for descriptor in DESCRIPTORS:
        for line in (ROOT / "stata" / descriptor).read_text(encoding="utf-8").splitlines():
            fields = line.split()
            # f and F name one file; g and G end with the name the file is installed under.
            if len(fields) >= 2 and fields[0] in ("f", "F", "g", "G") and fields[-1].endswith(".sthlp"):
                names.append(PurePosixPath(fields[-1]).name[: -len(".sthlp")])
    return [name for name in dict.fromkeys(names) if name != "xhdfe"]


class HelpAlsoSeeTests(unittest.TestCase):
    def test_descriptors_declare_eleven_other_help_files(self):
        targets = declared_help_targets()
        self.assertEqual(len(targets), 11, targets)

    def test_last_also_see_section_links_every_declared_help_file(self):
        text = HELP.read_text(encoding="utf-8")
        self.assertIn(TITLE, text)
        section = text[text.rindex(TITLE) + len(TITLE):]
        missing = [name for name in declared_help_targets() if "{helpb %s}" % name not in section]
        self.assertEqual(missing, [], "the last Also see section of help xhdfe lacks these links")

    def test_share_mirror_is_byte_identical(self):
        self.assertEqual(HELP.read_bytes(), MIRROR.read_bytes(), f"{MIRROR} differs from {HELP}")


if __name__ == "__main__":
    unittest.main()
