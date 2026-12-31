"""Cache and profile paths that xhdfe and xfepout hand to the plug-in, under a disposable home.

findfile returns ~ paths under Stata's default PLUS, and users may type ~ themselves. The plug-in opens these
files with the C library, which does not expand ~, so the 2.42.0 ado files skipped the caches without a word.
The same holds for the path controls of xhdfe's optsettings(); xfepout has no optsettings().
Each request runs in fresh Stata sessions and must behave as the same request spelt with an absolute path:
the file appears where ~ points, and e(b), e(V) and the cache rows of e(opt_outcomes) match bit for bit.
XHDFE_TEST_STATA_SOURCE names another tree whose stata/ folder and staging script supply the package.
"""

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("XHDFE_TEST_STATA_SOURCE") or ROOT)
STATA = shutil.which(os.environ.get("XHDFE_TEST_STATA", "stata-mp"))
PLUGINS = tuple(SOURCE / "stata" / f"{name}.plugin" for name in ("xhdfe", "xfepout"))
MARKER = "TILDE_PATH_OPTIONS_STATA_TEST_COMPLETE"
FOLDER = "folder with spaces"
DATA = """clear
set obs 4000
set seed 20261214
generate long worker = ceil(_n / 8)
generate long firm = 1 + floor(runiform() * 60)
generate double x1 = rnormal()
generate double x2 = rnormal()
generate double y = 0.5*x1 - 0.3*x2 + 0.01*worker + 0.02*firm + rnormal()
"""
FIT = "xhdfe y x1 x2, absorb(worker firm) gpubackend(cpu) numthreads(2)"
PARTIAL = "xfepout y x1 x2, absorb(worker firm) gpubackend(cpu) numthreads(2)"
ROWS = ("fe_structure_cache", "absorption_cache", "mobility_profile")
# This test uses |difference| <= 1e-9*max(1, |reference|) for each row of each column across two absorption methods.
# The Comparable precision contract specifies that bound for coefficients. One method gives the same bits here.
LIMIT = "1e-9"
# What _datasignature returns for the three columns of the 4,000 rows, when they are there.
SIGNATURE = re.compile(r"4000:3\(\d+\):\d+:\d+")
SENTINEL = b"written by the test\n"


def hexes(label):
    return (
        f'mata: M = st_matrix("e(b)"); for (j = 1; j <= cols(M); j++) printf("HEX {label} b %g %21x\\n", j, M[1, j])\n'
        f'mata: M = st_matrix("e(V)"); for (i = 1; i <= rows(M); i++) for (j = 1; j <= cols(M); j++) '
        f'printf("HEX {label} V %g %g %21x\\n", i, j, M[i, j])\n'
    )


ROW_LINES = (
    "local outcomes `\"`e(opt_outcomes)'\"'\n"
    "foreach item of local outcomes {\n"
    "    foreach row in " + " ".join(ROWS) + " {\n"
    "        if (strpos(`\"`item'\"', \"`row'=\") == 1) display `\"ROW `item'\"'\n"
    "    }\n"
    "}\n"
)


@unittest.skipUnless(STATA and sys.platform.startswith("linux"), "requires Linux Stata/MP")
@unittest.skipUnless(all(path.is_file() for path in PLUGINS), f"requires the compiled plug-ins in {SOURCE / 'stata'}")
class TildePathOptionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="xhdfe tilde paths ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        names = ("home", "personal", "site", "work")
        self.home, self.personal, self.site, self.work = (self.root / name for name in names)
        self.package_site = self.root / "package source"
        for directory in (self.home, self.personal, self.site, self.work):
            directory.mkdir()
        # The plug-in does not create folders: the cache folder exists before any fit.
        (self.home / FOLDER).mkdir()
        stata_tmp = tempfile.TemporaryDirectory(prefix="xhdfe_tilde_paths_statatmp_")
        self.addCleanup(stata_tmp.cleanup)
        self.tmp = Path(stata_tmp.name)
        (self.work / "profile.do").write_text("* Isolated regression test.\n")
        self.env = {
            "HOME": str(self.home),
            "STATATMP": str(self.tmp),
            "PATH": os.defpath,
            "LC_ALL": "C",
        }
        self.plus = self.home / "ado" / "plus"
        self.install()

    def run_stata(self, name, commands):
        driver = self.work / f"{name}.do"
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
            f"{commands}\ndisplay \"{MARKER}\"\n"
        )
        process = subprocess.run([STATA, "-q", "-b", "do", driver.name], cwd=self.work,
                                 env=self.env, capture_output=True, text=True, timeout=300)
        log = (self.work / f"{name}.log").read_text(errors="replace")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn(MARKER, log.splitlines(), log)
        self.assertIsNone(re.search(r"^r\(\d+\);", log, re.MULTILINE), log)
        return log

    def install(self):
        subprocess.run(
            ["bash", str(SOURCE / "tools/stage_stata_netinstall_site.sh"), str(self.package_site),
             "--linux-xhdfe", str(PLUGINS[0]), "--linux-xfepout", str(PLUGINS[1])],
            cwd=self.work, env=self.env, check=True, capture_output=True, text=True, timeout=60,
        )
        log = self.run_stata(
            "install",
            f'net install xhdfe, from("{self.package_site}")\n'
            "quietly findfile xhdfe.ado\n"
            "display `\"FINDFILE_XHDFE=`r(fn)'\"'\n"
            "quietly findfile xfepout.ado\n"
            "display `\"FINDFILE_XFEPOUT=`r(fn)'\"'\n"
        )
        # Without a ~ path from findfile, festructurecache would not exercise the expansion.
        for key in ("FINDFILE_XHDFE", "FINDFILE_XFEPOUT"):
            found = re.search(rf"^{key}=(.*)$", log, re.MULTILINE).group(1).strip()
            self.assertTrue(found.startswith("~/ado/plus/"), f"{key} is not a ~ path: {found!r}")
        digests = []
        # net install files _xhdfe_optsettings.ado, which reads optsettings(), under _/.
        for name, folder in (("xhdfe.ado", "x"), ("xfepout.ado", "x"), ("_xhdfe_optsettings.ado", "_"),
                             ("xhdfe.plugin", "x"), ("xfepout.plugin", "x")):
            data = (self.plus / folder / name).read_bytes()
            source = SOURCE / "stata" / name
            self.assertEqual(data, source.read_bytes(), f"installed {name} differs from {source}")
            digests.append(f"{name}={hashlib.sha256(data).hexdigest()[:12]}")
        sys.stderr.write(f"\n    source={SOURCE} {' '.join(digests)}\n")

    @staticmethod
    def parse(log):
        hexes_found, rows = {}, {}
        for line in log.splitlines():
            match = re.match(r"HEX (\S+) ([bV]) (.+?) +(\S+)$", line)
            if match:
                hexes_found[(match.group(1), match.group(2), match.group(3))] = match.group(4)
            match = re.match(r"ROW (\S+?)=(\S+)$", line)
            if match:
                rows[match.group(1)] = match.group(2)
        rc = re.search(r"^RC (-?\d+)$", log, re.MULTILINE)
        return hexes_found, rows, int(rc.group(1)) if rc else None

    def fit(self, name, request):
        log = self.run_stata(
            name,
            DATA + f"{FIT}\n" + hexes("nocache")
            + f"capture noisily {FIT} {request}\n" + 'display "RC " _rc\n'
            + "if (_rc == 0) {\n" + hexes("cached") + ROW_LINES + "}\n",
        )
        return self.parse(log)

    def partial(self, name, request):
        log = self.run_stata(
            name,
            DATA + f"{PARTIAL} generate(n_)\n"
            + f"capture noisily {PARTIAL} generate(t_) {request}\n" + 'display "RC " _rc\n'
            + "capture confirm variable t_y t_x1 t_x2\n"
            + 'if (_rc == 0) {\n    quietly count if t_y != n_y | t_x1 != n_x1 | t_x2 != n_x2\n'
            + '    display "DISCORD " r(N)\n    quietly count if '
            + " | ".join(f"abs(t_{v} - n_{v}) > {LIMIT}*max(1, abs(n_{v}))" for v in ("y", "x1", "x2"))
            + '\n    display "BEYOND " r(N)\n    quietly _datasignature t_y t_x1 t_x2\n'
            + '    display "SIGNATURE " r(datasignature)\n}\n',
        )
        found = dict(re.findall(r"^(DISCORD|BEYOND|SIGNATURE) (\S+)$", log, re.MULTILINE))
        return self.parse(log)[2], found.get("DISCORD"), found.get("BEYOND"), found.get("SIGNATURE")

    def assert_written(self, path):
        self.assertTrue(path.is_file(), f"no file at {path}")
        self.assertGreater(path.stat().st_size, 0, f"empty file at {path}")

    def plant_sentinel(self, *paths):
        """In write mode the second session writes the profile again: only then does the sentinel give way to one."""
        for path in paths:
            path.write_bytes(SENTINEL)

    def assert_rewritten(self, *paths):
        for path in paths:
            self.assertTrue(path.read_bytes().startswith(b"xhdfe_mobility_profile_v"), f"{path} was not written again")

    def assert_no_literal_tilde(self):
        # Kept as a guard: neither the old nor the new ado has been seen to create such a folder.
        self.assertEqual([p for p in self.work.rglob("~")], [])

    def check_xhdfe(self, tilde_request, tilde_file, control_request, control_file, reads):
        sessions = {}
        for phase in ("1", "2"):
            if phase == "2" and not reads:
                self.plant_sentinel(tilde_file, control_file)
            for kind, request in (("tilde", tilde_request), ("absolute", control_request)):
                sessions[kind, phase] = self.fit(f"{kind}_{phase}", request)
                if phase == "1":
                    self.assert_written(tilde_file if kind == "tilde" else control_file)
        if not reads:
            self.assert_rewritten(tilde_file, control_file)
        for phase in ("1", "2"):
            tilde, absolute = sessions["tilde", phase], sessions["absolute", phase]
            self.assertEqual(tilde[2], 0, f"the ~ request failed in session {phase}")
            self.assertEqual(absolute[2], 0, f"the absolute request failed in session {phase}")
            cached = {k: v for k, v in tilde[0].items() if k[0] == "cached"}
            self.assertTrue(cached)
            self.assertEqual(cached, {k: v for k, v in absolute[0].items() if k[0] == "cached"})
            self.assertEqual(tilde[1], absolute[1], f"cache rows differ in session {phase}")
            nocache = {("cached",) + k[1:]: v for k, v in tilde[0].items() if k[0] == "nocache"}
            sys.stderr.write(f"\n    session {phase}: rows {tilde[1]} | equal to no cache: {cached == nocache}\n")
        if reads:
            used = sessions["tilde", "2"][1][reads].split("/")[1]
            self.assertEqual(used, "1", f"the second fit did not read the {reads} file")
        self.assert_no_literal_tilde()

    def check_xfepout(self, tilde_request, tilde_file, control_request, control_file, profile=False):
        """The ~ request and the absolute one leave the same columns, bit for bit. So does the call without files, unless a
        profile is asked for: that leaves out the reduced system, to which a call without files goes first since 25dec2026,
        and the columns of the two methods agree within LIMIT. A profile is written again in the second session."""
        for phase in ("1", "2"):
            signatures = {}
            if phase == "2" and profile:
                self.plant_sentinel(tilde_file, control_file)
            for kind, request, path in (("tilde", tilde_request, tilde_file), ("absolute", control_request, control_file)):
                rc, discord, beyond, signatures[kind] = self.partial(f"{kind}_{phase}", request)
                self.assertEqual((rc, beyond if profile else discord), (0, "0"),
                                 f"{kind}, session {phase}: rc {rc}, rows differing from no file {discord}, beyond the limit {beyond}")
                self.assertIsNotNone(signatures[kind], f"{kind}, session {phase}: no signature of the columns")
                self.assertRegex(signatures[kind], SIGNATURE, f"{kind}, session {phase}: invalid signature of the columns")
                if phase == "1":
                    self.assert_written(path)
            self.assertEqual(signatures["tilde"], signatures["absolute"], f"session {phase}: ~ and the absolute path differ")
        if profile:
            self.assert_rewritten(tilde_file, control_file)
        sys.stderr.write(f"\n    {tilde_file.name}: {tilde_file.stat().st_size} bytes | ~ as the absolute path | rows "
                         f"differing from no file {discord}, beyond {LIMIT} {beyond}\n")
        self.assert_no_literal_tilde()

    def test_xhdfe_festructurecache(self):
        self.check_xhdfe("festructurecache", self.plus / "x" / "xhdfe_fe_structure_cache.bin",
                         f'fescache("{self.plus}/x/control_fe.bin")', self.plus / "x" / "control_fe.bin",
                         "fe_structure_cache")

    def test_xhdfe_fescache(self):
        self.check_xhdfe(f'fescache("~/{FOLDER}/fe.bin")', self.home / FOLDER / "fe.bin",
                         f'fescache("{self.home}/{FOLDER}/control_fe.bin")', self.home / FOLDER / "control_fe.bin",
                         "fe_structure_cache")

    def test_xhdfe_absorptioncache(self):
        self.check_xhdfe(f'absorptioncache("~/{FOLDER}/abs.bin")', self.home / FOLDER / "abs.bin",
                         f'absorptioncache("{self.home}/{FOLDER}/control_abs.bin")',
                         self.home / FOLDER / "control_abs.bin", "absorption_cache")

    def test_xhdfe_mobility_profile(self):
        # With mobilityprofile the mode is write: the second fit writes again rather than reads.
        self.check_xhdfe(f'mobfile("~/{FOLDER}/mob.txt") mobilityprofile', self.home / FOLDER / "mob.txt",
                         f'mobfile("{self.home}/{FOLDER}/control_mob.txt") mobilityprofile',
                         self.home / FOLDER / "control_mob.txt", None)

    def test_xhdfe_optsettings_fe_structure_cache(self):
        self.check_xhdfe(f'optsettings(fe_structure_cache("~/{FOLDER}/fe.bin"))', self.home / FOLDER / "fe.bin",
                         f'optsettings(fe_structure_cache("{self.home}/{FOLDER}/control_fe.bin"))',
                         self.home / FOLDER / "control_fe.bin", "fe_structure_cache")

    def test_xhdfe_optsettings_absorption_cache(self):
        self.check_xhdfe(f'optsettings(absorption_cache("~/{FOLDER}/abs.bin"))', self.home / FOLDER / "abs.bin",
                         f'optsettings(absorption_cache("{self.home}/{FOLDER}/control_abs.bin"))',
                         self.home / FOLDER / "control_abs.bin", "absorption_cache")

    def test_xhdfe_optsettings_mobility_profile(self):
        # Without mobility_mode() the mode is auto: the first fit writes the profile and an absorption cache
        # beside it, and the second fit reads that cache.
        self.check_xhdfe(f'optsettings(mobility_profile("~/{FOLDER}/mob.txt"))', self.home / FOLDER / "mob.txt",
                         f'optsettings(mobility_profile("{self.home}/{FOLDER}/control_mob.txt"))',
                         self.home / FOLDER / "control_mob.txt", "absorption_cache")

    def test_xfepout_festructurecache(self):
        self.check_xfepout("festructurecache", self.plus / "x" / "xfepout_fe_structure_cache.bin",
                           f'fescache("{self.plus}/x/control_fe.bin")', self.plus / "x" / "control_fe.bin")

    def test_xfepout_fescache(self):
        self.check_xfepout(f'fescache("~/{FOLDER}/fe.bin")', self.home / FOLDER / "fe.bin",
                           f'fescache("{self.home}/{FOLDER}/control_fe.bin")', self.home / FOLDER / "control_fe.bin")

    def test_xfepout_absorptioncache(self):
        self.check_xfepout(f'absorptioncache("~/{FOLDER}/abs.bin")', self.home / FOLDER / "abs.bin",
                           f'absorptioncache("{self.home}/{FOLDER}/control_abs.bin")',
                           self.home / FOLDER / "control_abs.bin")

    def test_xfepout_mobility_profile(self):
        self.check_xfepout(f'mobfile("~/{FOLDER}/mob.txt") mobilityprofile', self.home / FOLDER / "mob.txt",
                           f'mobfile("{self.home}/{FOLDER}/control_mob.txt") mobilityprofile',
                           self.home / FOLDER / "control_mob.txt", profile=True)


if __name__ == "__main__":
    unittest.main()
