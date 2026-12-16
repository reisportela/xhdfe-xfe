"""Path handling of the resident Stata loader, run against a simulated sfi module.

xhdfeupload and _xhdfe_rgpu_load build both loader macros from findfile. Under
Stata's default PLUS directory on Unix, findfile returns a path that starts
with ~, so the loader must expand the home directory before it resolves the
selected package. These tests execute the real loader bytes (or the bytes named
by XHDFE_TEST_RGPU_LOADER) with a minimal bridge written into a temporary
package; they need neither Stata nor a GPU.
"""

import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import types
import unittest


ROOT = Path(__file__).resolve().parents[1]
LOADER = Path(os.environ.get("XHDFE_TEST_RGPU_LOADER") or ROOT / "stata" / "xhdfe_rgpu_loader.py")
LOADER_NAME = "xhdfe_rgpu_loader.py"
BRIDGE = "xhdfe_rgpu_bridge"
PROBE = "_xhdfe_rgpu_loader_test_probe"
OUTSIDE_LOADER = "^" + re.escape("The resident Python loader is outside the selected Stata package.") + "$"
OUTSIDE_BRIDGE = "^" + re.escape("The resident Python bridge is outside the selected Stata package.") + "$"
OTHER_PACKAGE = "^" + re.escape("A different xhdfe resident package is already loaded. Use a fresh Stata session.") + "$"

BRIDGE_SOURCE = f'''"""Minimal resident bridge written by test_rgpu_loader_paths."""
import sys

sys.modules["{PROBE}"].executions.append((__file__, _RGPU_STATA_DIR, sys.dont_write_bytecode))
'''
FAILING_BRIDGE_SOURCE = '''"""Resident bridge that fails while it is imported."""
raise RuntimeError("bridge import failed on purpose")
'''


@unittest.skipUnless(os.name == "posix", "the resident loader targets Linux; ~ expands through HOME on POSIX")
class ResidentLoaderPathTests(unittest.TestCase):
    def setUp(self):
        self.code = compile(LOADER.read_bytes(), str(LOADER), "exec")
        temp = tempfile.TemporaryDirectory(prefix="xhdfe rgpu loader ")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.home = root / "home dir"
        self.work = root / "work dir"
        self.home.mkdir()
        self.work.mkdir()

        old_home = os.environ.get("HOME")
        os.environ["HOME"] = str(self.home)
        self.addCleanup(self._restore_home, old_home)

        saved = {name: sys.modules.get(name) for name in ("sfi", BRIDGE, PROBE)}
        self.addCleanup(self._restore_modules, saved)
        for name in saved:
            sys.modules.pop(name, None)
        self.probe = types.ModuleType(PROBE)
        self.probe.executions = []
        sys.modules[PROBE] = self.probe

        old_bytecode = sys.dont_write_bytecode
        self.addCleanup(setattr, sys, "dont_write_bytecode", old_bytecode)

    @staticmethod
    def _restore_home(old_home):
        if old_home is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = old_home

    @staticmethod
    def _restore_modules(saved):
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    def make_package(self, base, layout, bridge=BRIDGE_SOURCE):
        """Write the files findfile and python script reach in a flat or installed package."""
        ado_dir, py_dir = (base, base) if layout == "flat" else (base / "x", base / "py")
        ado_dir.mkdir(parents=True, exist_ok=True)
        py_dir.mkdir(parents=True, exist_ok=True)
        (ado_dir / "xhdfeupload.ado").write_text("program define xhdfeupload\nend\n")
        shutil.copyfile(LOADER, py_dir / LOADER_NAME)
        if bridge is not None:
            (py_dir / f"{BRIDGE}.py").write_text(bridge)
        return ado_dir, py_dir

    def form(self, path, kind):
        """Spell a path as findfile does: absolute, or relative to ~."""
        if kind == "absolute":
            return str(path)
        return "~/" + path.relative_to(self.home).as_posix()

    def loader_macro(self, ado_dir, py_dir, kind, via_x):
        """The ado falls back to x/../py/ when the loader is not beside it."""
        if via_x:
            return f"{self.form(ado_dir, kind)}/../py/{LOADER_NAME}"
        return self.form(py_dir / LOADER_NAME, kind)

    def run_loader(self, ado_macro, loader_macro, dont_write_bytecode=False):
        """Execute the loader bytes as Stata's python script would, inside an empty directory."""
        sfi = types.ModuleType("sfi")
        values = {"rgpu_ado_file": ado_macro, "rgpu_loader_file": loader_macro}
        sfi.Macro = types.SimpleNamespace(getLocal=lambda name: values.get(name, ""))
        sys.modules["sfi"] = sfi
        old_cwd, old_bytecode = os.getcwd(), sys.dont_write_bytecode
        os.chdir(self.work)
        try:
            path, environ = list(sys.path), dict(os.environ)
            sys.dont_write_bytecode = dont_write_bytecode
            try:
                exec(self.code, {"__name__": "xhdfe_rgpu_loader_under_test"})
            finally:
                bytecode = sys.dont_write_bytecode
                sys.dont_write_bytecode = old_bytecode
                self.assertEqual(os.getcwd(), str(self.work), "the loader changed the working directory")
                self.assertEqual(sys.path, path, "the loader changed sys.path")
                self.assertEqual(dict(os.environ), environ, "the loader changed os.environ")
                self.assertIs(bytecode, dont_write_bytecode, "the loader did not restore sys.dont_write_bytecode")
        finally:
            os.chdir(old_cwd)

    def run_or_fail(self, ado_macro, loader_macro):
        try:
            self.run_loader(ado_macro, loader_macro)
        except Exception as exc:
            self.fail(f"loader raised {type(exc).__name__}: {exc} (ado {ado_macro!r}, loader {loader_macro!r})")

    def assert_loaded(self, ado_dir, py_dir, executions=1):
        module = sys.modules.get(BRIDGE)
        self.assertIsNotNone(module, "the bridge is not in sys.modules")
        self.assertEqual(Path(module.__file__).resolve(), (py_dir / f"{BRIDGE}.py").resolve())
        self.assertEqual(module._RGPU_STATA_DIR, ado_dir.resolve())
        self.assertTrue(module._RGPU_STATA_DIR.is_absolute())
        self.assertNotIn("~", module._RGPU_STATA_DIR.parts)
        self.assertEqual(len(self.probe.executions), executions)
        bridge_file, stata_dir, bytecode = self.probe.executions[0]
        self.assertEqual(stata_dir, ado_dir.resolve())
        self.assertTrue(bytecode, "the bridge was imported while bytecode could be written")
        self.assertFalse((py_dir / "__pycache__").exists(), "the import wrote bytecode into the package")

    def forget_bridge(self):
        sys.modules.pop(BRIDGE, None)
        self.probe.executions.clear()

    def test_layouts_and_macro_forms(self):
        cases = []
        for ado_kind in ("absolute", "tilde"):
            for loader_kind in ("absolute", "tilde"):
                cases.append(("flat", ado_kind, loader_kind, False))
                cases.append(("installed", ado_kind, loader_kind, False))
                cases.append(("installed", ado_kind, loader_kind, True))
        for index, (layout, ado_kind, loader_kind, via_x) in enumerate(cases):
            label = f"{layout} layout, ado {ado_kind}, loader {loader_kind}{' via x/../py/' if via_x else ''}"
            with self.subTest(label):
                self.forget_bridge()
                ado_dir, py_dir = self.make_package(self.home / f"Stata ado {index}" / "plus", layout)
                ado_macro = self.form(ado_dir / "xhdfeupload.ado", ado_kind)
                self.run_or_fail(ado_macro, self.loader_macro(ado_dir, py_dir, loader_kind, via_x))
                self.assert_loaded(ado_dir, py_dir)

    def test_second_execution_reuses_the_loaded_bridge(self):
        for index, (first, second) in enumerate((("absolute", "absolute"), ("tilde", "tilde"),
                                                 ("absolute", "tilde"), ("tilde", "absolute"))):
            with self.subTest(f"first {first}, then {second}"):
                self.forget_bridge()
                ado_dir, py_dir = self.make_package(self.home / f"reuse {index}" / "plus", "installed")
                self.run_or_fail(self.form(ado_dir / "xhdfeupload.ado", first),
                                 self.loader_macro(ado_dir, py_dir, first, True))
                module = sys.modules.get(BRIDGE)
                self.run_or_fail(self.form(ado_dir / "xhdfeupload.ado", second),
                                 self.loader_macro(ado_dir, py_dir, second, True))
                self.assertIs(sys.modules.get(BRIDGE), module)
                self.assert_loaded(ado_dir, py_dir, executions=1)

    def test_missing_files_are_refused(self):
        ado_dir, py_dir = self.make_package(self.home / "missing" / "plus", "installed")
        ado = str(ado_dir / "xhdfeupload.ado")
        loader = str(py_dir / LOADER_NAME)
        with self.subTest("ado file absent"):
            with self.assertRaises(FileNotFoundError):
                self.run_loader(str(ado_dir / "absent.ado"), loader)
        with self.subTest("loader file absent"):
            with self.assertRaises(FileNotFoundError):
                self.run_loader(ado, str(py_dir / "absent" / LOADER_NAME))
        with self.subTest("bridge file absent"):
            bare_x, bare_py = self.make_package(self.home / "no bridge" / "plus", "installed", bridge=None)
            with self.assertRaises(FileNotFoundError):
                self.run_loader(str(bare_x / "xhdfeupload.ado"), str(bare_py / LOADER_NAME))
        self.assertNotIn(BRIDGE, sys.modules)
        self.assertEqual(self.probe.executions, [])

    def test_missing_file_under_tilde_reports_the_expanded_path(self):
        ado_dir, py_dir = self.make_package(self.home / "missing tilde" / "plus", "installed")
        with self.assertRaises(FileNotFoundError) as caught:
            self.run_loader(self.form(ado_dir / "absent.ado", "tilde"), self.form(py_dir / LOADER_NAME, "tilde"))
        self.assertTrue(Path(caught.exception.filename).is_relative_to(self.home),
                        f"the missing path was not expanded: {caught.exception.filename!r}")

    def test_files_outside_the_package_are_refused(self):
        for kind in ("absolute", "tilde"):
            with self.subTest(f"bridge symlink leaving the package, {kind}"):
                self.forget_bridge()
                outside = self.home / f"outside {kind}"
                outside.mkdir()
                (outside / f"{BRIDGE}.py").write_text(BRIDGE_SOURCE)
                ado_dir, py_dir = self.make_package(self.home / f"symlink {kind}" / "plus", "installed", bridge=None)
                os.symlink(outside / f"{BRIDGE}.py", py_dir / f"{BRIDGE}.py")
                with self.assertRaisesRegex(RuntimeError, OUTSIDE_BRIDGE):
                    self.run_loader(self.form(ado_dir / "xhdfeupload.ado", kind),
                                    self.loader_macro(ado_dir, py_dir, kind, True))
                self.assertNotIn(BRIDGE, sys.modules)
            with self.subTest(f"loader with another name, {kind}"):
                ado_dir, py_dir = self.make_package(self.home / f"renamed {kind}" / "plus", "installed")
                shutil.copyfile(py_dir / LOADER_NAME, py_dir / "xhdfe_rgpu_loader_copy.py")
                with self.assertRaisesRegex(RuntimeError, OUTSIDE_LOADER):
                    self.run_loader(self.form(ado_dir / "xhdfeupload.ado", kind),
                                    self.form(py_dir / "xhdfe_rgpu_loader_copy.py", kind))
                self.assertNotIn(BRIDGE, sys.modules)
            with self.subTest(f"loader in another folder, {kind}"):
                ado_dir, py_dir = self.make_package(self.home / f"elsewhere {kind}" / "plus", "installed")
                other = self.home / f"elsewhere {kind}" / "other"
                other.mkdir()
                shutil.copyfile(py_dir / LOADER_NAME, other / LOADER_NAME)
                (other / f"{BRIDGE}.py").write_text(BRIDGE_SOURCE)
                with self.assertRaisesRegex(RuntimeError, OUTSIDE_LOADER):
                    self.run_loader(self.form(ado_dir / "xhdfeupload.ado", kind),
                                    self.form(other / LOADER_NAME, kind))
                self.assertNotIn(BRIDGE, sys.modules)
        self.assertEqual(self.probe.executions, [])

    def test_a_second_package_in_the_same_session_is_refused(self):
        for kind in ("absolute", "tilde"):
            with self.subTest(f"another package, {kind}"):
                self.forget_bridge()
                first_x, first_py = self.make_package(self.home / f"first {kind}" / "plus", "installed")
                self.run_or_fail(self.form(first_x / "xhdfeupload.ado", kind),
                                 self.loader_macro(first_x, first_py, kind, True))
                module = sys.modules[BRIDGE]
                second_x, second_py = self.make_package(self.home / f"second {kind}" / "plus", "installed")
                with self.assertRaisesRegex(RuntimeError, OTHER_PACKAGE):
                    self.run_loader(self.form(second_x / "xhdfeupload.ado", kind),
                                    self.loader_macro(second_x, second_py, kind, True))
                self.assertIs(sys.modules[BRIDGE], module)
                self.assert_loaded(first_x, first_py)
            with self.subTest(f"same bridge reached from another ado folder, {kind}"):
                self.forget_bridge()
                x_dir, py_dir = self.make_package(self.home / f"same bridge {kind}" / "plus", "installed")
                self.run_or_fail(self.form(x_dir / "xhdfeupload.ado", kind),
                                 self.loader_macro(x_dir, py_dir, kind, True))
                (py_dir / "xhdfeupload.ado").write_text("program define xhdfeupload\nend\n")
                with self.assertRaisesRegex(RuntimeError, OTHER_PACKAGE):
                    self.run_loader(self.form(py_dir / "xhdfeupload.ado", kind),
                                    self.form(py_dir / LOADER_NAME, kind))
                self.assert_loaded(x_dir, py_dir)

    def test_failed_bridge_import_leaves_no_module_and_restores_bytecode(self):
        for kind in ("absolute", "tilde"):
            for before in (False, True):
                with self.subTest(f"{kind}, dont_write_bytecode {before}"):
                    self.forget_bridge()
                    ado_dir, py_dir = self.make_package(self.home / f"failing {kind} {before}" / "plus",
                                                        "installed", bridge=FAILING_BRIDGE_SOURCE)
                    with self.assertRaisesRegex(RuntimeError, "^bridge import failed on purpose$"):
                        self.run_loader(self.form(ado_dir / "xhdfeupload.ado", kind),
                                        self.loader_macro(ado_dir, py_dir, kind, True),
                                        dont_write_bytecode=before)
                    self.assertNotIn(BRIDGE, sys.modules)
                    self.assertFalse((py_dir / "__pycache__").exists())

    def test_loader_leaves_working_directory_path_and_environment_unchanged(self):
        # run_loader asserts the three invariants after every execution; this case names them.
        for kind in ("absolute", "tilde"):
            with self.subTest(kind):
                self.forget_bridge()
                ado_dir, py_dir = self.make_package(self.home / f"invariants {kind}" / "plus", "installed")
                self.run_or_fail(self.form(ado_dir / "xhdfeupload.ado", kind),
                                 self.loader_macro(ado_dir, py_dir, kind, True))
                self.assert_loaded(ado_dir, py_dir)


if __name__ == "__main__":
    unittest.main()
