"""Resident loader under Stata's default PLUS, where findfile returns paths that start with ~.

The 2.42.0 validation fixed PLUS with absolute paths, so the ~ that findfile returns under the default
~/ado/plus/ never reached the loader. These sessions install the package into the default PLUS of a
disposable home and check that xhdfeupload and xhdfe, rgpu reach the Python bridge.

A disposable home has no saved Stata preferences. The sessions that need Python give Stata, for that session
only, the interpreter named by XHDFE_TEST_STATA_PYTHON or else the one running this test, symlinks resolved.
The cases that need the bridge are skipped, with the reason, when Stata cannot use that interpreter or it
cannot import NumPy. XHDFE_TEST_RGPU_LOADER replaces the installed loader after net install.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
STATA = shutil.which(os.environ.get("XHDFE_TEST_STATA", "stata-mp"))
PYTHON = os.environ.get("XHDFE_TEST_STATA_PYTHON") or os.path.realpath(sys.executable)
LOADER = os.environ.get("XHDFE_TEST_RGPU_LOADER")
MARKER = "RGPU_LOADER_STATA_TEST_COMPLETE"
NO_SNAPSHOT = "Load the requested columns with xhdfeupload varlist."
NO_CUDA = "Resident CUDA requires"
FAILED_SCRIPT = "failed to execute the specified Python script file"
PROBE = """import sys
print("STATA_PYTHON=" + sys.executable + " " + sys.version.split()[0])
try:
    import numpy
    print("STATA_NUMPY=" + numpy.__version__)
except Exception:
    print("STATA_NUMPY=")
try:
    import cupy
    print("STATA_CUDA_DEVICES=" + str(cupy.cuda.runtime.getDeviceCount()))
except Exception:
    print("STATA_CUDA_DEVICES=0")
"""


@unittest.skipUnless(STATA and sys.platform.startswith("linux"), "requires Linux Stata/MP")
class ResidentLoaderDefaultPlusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="xhdfe rgpu loader stata ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        names = ("home", "personal", "site", "work")
        self.home, self.personal, self.site, self.work = (self.root / name for name in names)
        self.package_site = self.root / "package source"
        for directory in (self.home, self.personal, self.site, self.work):
            directory.mkdir()
        # Stata 19.5's python set exec fails with r(601) when STATATMP contains a space.
        stata_tmp = tempfile.TemporaryDirectory(prefix="xhdfe_rgpu_loader_statatmp_")
        self.addCleanup(stata_tmp.cleanup)
        self.tmp = Path(stata_tmp.name)
        (self.work / "profile.do").write_text("* Isolated regression test.\n")
        self.env = {
            "HOME": str(self.home),
            "STATATMP": str(self.tmp),
            "PATH": os.defpath,
            "LC_ALL": "C",
        }
        self.install()

    def run_stata(self, name, commands, python=False):
        driver = self.work / f"{name}.do"
        interpreter = f'python set exec "{PYTHON}"\n' if python else ""
        driver.write_text(
            # PLUS stays Stata's default, ~/ado/plus/ of the disposable home. Both checks precede any
            # write; without them net install would reach the PLUS of whoever runs the test.
            f'assert `"`: env HOME\'"\' == `"{self.home}"\'\n'
            'assert c(sysdir_plus) == "~/ado/plus/"\n'
            "set more off\n"
            "set linesize 255\n"
            f'sysdir set PERSONAL "{self.personal}"\n'
            f'sysdir set SITE "{self.site}"\n'
            "set processors `=min(4, c(processors_max))'\n"
            f"{interpreter}{commands}\ndisplay \"{MARKER}\"\n"
        )
        process = subprocess.run([STATA, "-q", "-b", "do", driver.name], cwd=self.work,
                                 env=self.env, capture_output=True, text=True, timeout=300)
        log = (self.work / f"{name}.log").read_text(errors="replace")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn(MARKER, log.splitlines(), log)
        self.assertIsNone(re.search(r"^r\(\d+\);", log, re.MULTILINE), log)
        return log

    @staticmethod
    def value(log, key, required=True):
        match = re.search(rf"^{key}=(.*)$", log, re.MULTILINE)
        if match is None:
            if required:
                raise AssertionError(f"{key} is missing from the Stata log:\n{log}")
            return ""
        return match.group(1).strip()

    def report(self, case, **fields):
        details = " ".join(f"{key}={value}" for key, value in fields.items())
        sys.stderr.write(f"\n    {case}: {details} | stata_python={self.python or PYTHON} "
                         f"set_exec_rc={self.set_exec_rc} numpy={self.numpy or '-'} "
                         f"cuda_devices={self.cuda_devices}\n")

    def install(self):
        """Stage the net-install site and install it into the default PLUS of the disposable home."""
        aliases = []
        for command in ("xhdfe", "xfepout"):
            # The cases never load the conventional plug-ins: rgpu reaches the bridge first.
            alias = self.root / f"{command}.plugin"
            alias.write_bytes(f"placeholder {command} plugin\n".encode())
            aliases.append(alias)
        subprocess.run(
            ["bash", str(ROOT / "tools/stage_stata_netinstall_site.sh"), str(self.package_site),
             "--linux-xhdfe", str(aliases[0]), "--linux-xfepout", str(aliases[1])],
            cwd=self.work, env=self.env, check=True, capture_output=True, text=True, timeout=60,
        )
        probe = self.work / "python_probe.py"
        probe.write_text(PROBE)
        # An interpreter Stata cannot use skips the Python cases; it must not stop the install or case 1.
        log = self.run_stata(
            "install",
            f'net install xhdfe, from("{self.package_site}")\n'
            f'capture noisily python set exec "{PYTHON}"\n'
            "local set_exec_rc = _rc\n"
            'display "PYTHON_SET_EXEC_RC=`set_exec_rc\'"\n'
            f'if (`set_exec_rc\' == 0) capture noisily python script "{probe}"\n'
        )
        self.set_exec_rc = int(self.value(log, "PYTHON_SET_EXEC_RC"))
        self.python = self.value(log, "STATA_PYTHON", required=False)
        self.numpy = self.value(log, "STATA_NUMPY", required=False)
        self.cuda_devices = int(self.value(log, "STATA_CUDA_DEVICES", required=False) or 0)
        installed = self.home / "ado" / "plus" / "py" / "xhdfe_rgpu_loader.py"
        self.assertTrue(installed.is_file(), f"net install left no loader at {installed}")
        self.assertEqual(installed.read_bytes(), (ROOT / "stata" / "xhdfe_rgpu_loader.py").read_bytes())
        if LOADER:
            shutil.copyfile(LOADER, installed)

    def require_numpy(self):
        if self.set_exec_rc:
            self.skipTest(f"Stata cannot use {PYTHON} (python set exec r({self.set_exec_rc}))")
        if not self.numpy:
            self.skipTest(f"Stata's Python ({self.python or PYTHON}) cannot import NumPy, which the resident "
                          "bridge imports; set XHDFE_TEST_STATA_PYTHON to one that can")

    def test_findfile_returns_paths_under_the_default_plus(self):
        log = self.run_stata(
            "findfile",
            "quietly findfile xhdfeupload.ado\n"
            "display `\"FINDFILE_UPLOAD=`r(fn)'\"'\n"
            "quietly findfile xhdfe_rgpu.ado\n"
            "display `\"FINDFILE_RGPU=`r(fn)'\"'\n"
        )
        upload, rgpu = self.value(log, "FINDFILE_UPLOAD"), self.value(log, "FINDFILE_RGPU")
        self.report("findfile", xhdfeupload=upload, xhdfe_rgpu=rgpu)
        for path in (upload, rgpu):
            self.assertTrue(path.startswith("~/ado/plus/"), f"findfile did not return a ~ path: {path!r}")

    def test_ram_uses_the_absolute_plugin_path(self):
        plugin = ROOT / "stata" / "xhdfe.plugin"
        if not plugin.is_file():
            self.skipTest("requires the matching Linux xhdfe plugin")
        installed = self.home / "ado" / "plus" / "x" / "xhdfe.plugin"
        shutil.copyfile(plugin, installed)
        log = self.run_stata(
            "ram",
            "sysuse auto, clear\n"
            "xhdfeupload price weight length foreign, ram absorb(foreign) project(price weight length) numthreads(2)\n"
            "assert r(prepared)==1 & r(project_certified)==1\n"
            "xhdfe price weight, absorb(foreign) rcpu numthreads(2) optsettings(rcpu_subsets(on))\n"
            "assert e(rcpu_prepared_hit)==1 & e(iterations)==0\n"
            f'assert "$XHDFE_PLUGIN_PATH_INTERNAL"=="{installed}"\n'
            "xhdfeupload, ram clear\n"
        )
        self.assertNotRegex(log, r"(?m)^r\(\d+\);")

    def test_explicit_rgpu_reaches_the_bridge(self):
        self.require_numpy()
        log = self.run_stata(
            "rgpu",
            "sysuse auto, clear\n"
            "capture noisily xhdfe price mpg, absorb(rep78) rgpu\n"
            'display "RGPU_RC=" _rc\n',
            python=True,
        )
        rc = int(self.value(log, "RGPU_RC"))
        self.report("rgpu", rc=rc)
        self.assertNotIn("Traceback", log)
        self.assertNotIn(FAILED_SCRIPT, log)
        self.assertNotEqual(rc, 7103)
        if self.cuda_devices > 0:
            self.assertEqual(rc, 198)
            self.assertIn(NO_SNAPSHOT, log)
        else:
            # Without CuPy or a device the bridge stops in _cuda() before the snapshot lookup
            # (stata/xhdfe_rgpu_bridge.py:253), so it answers with its CUDA message.
            self.assertEqual(rc, 498)
            self.assertIn(NO_CUDA, log)

    def test_upload_reaches_python_without_traceback(self):
        self.require_numpy()
        log = self.run_stata(
            "upload",
            "sysuse auto, clear\n"
            "capture noisily xhdfeupload price mpg weight\n"
            'display "UPLOAD_RC=" _rc\n'
            "display `\"UPLOAD_STATUS=`r(status)'\"'\n"
            "display `\"UPLOAD_REASON=`r(reason)'\"'\n"
            "local reached = !inlist(`\"`r(reason)'\"', \"no-visible-cuda-device\", "
            "\"unsupported-platform\", \"python-environment-unavailable\")\n"
            "display \"PYTHON_REACHED=`reached'\"\n"
            "if (`\"`r(status)'\"' == \"ready\") xhdfeupload, clear\n",
            python=True,
        )
        rc = int(self.value(log, "UPLOAD_RC"))
        status = self.value(log, "UPLOAD_STATUS", required=False)
        reason = self.value(log, "UPLOAD_REASON", required=False)
        self.report("upload", rc=rc, status=status or "-", reason=reason or "-",
                    python_reached=self.value(log, "PYTHON_REACHED"))
        self.assertNotIn("Traceback", log)
        self.assertNotIn(FAILED_SCRIPT, log)
        self.assertEqual(rc, 0)
        self.assertIn(status, ("unavailable", "ready"))


if __name__ == "__main__":
    unittest.main()
