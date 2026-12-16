"""A failed xhdfe or xfepout leaves no output variable of its own, under a disposable home.

Package C (14dec2026, owner decision): when the command fails after it started, it drops each output variable it
created or emptied, by its exact name, keeps the return code and leaves e() empty; a success is unchanged. The
residuals option keeps reghdfe's convention (an earlier _reghdfe_resid is dropped when the command starts) by the
exact name only, and refuses the command when the model uses _reghdfe_resid. xfepout no longer drops a user's
__xfe_ID#__ or __xfe_CL#__: without keepids its identifiers are temporary, and with keepids a name in use is reused
only when an earlier keepids call created it (characteristic xfepout_keepid, type long), so that two calls in a row
work; any other variable under such a name is an error before anything is created, and stays as it was. Package D
(round 07): each failing case requires its own return code and reason. Package E (E3): a variable label holding
double quotes, which stopped xfepout after the rename that publishes its generate() outputs, now passes and is kept. Round 10: residuals is refused with r(198) when _reghdfe_resid is
the time or the panel variable of tsset data, with or without time-series operators (before, it could be replaced by
the residuals or dropped); round 12: also when the older iis or tis declared it. Package G (G1): the cleanup after the
rename that publishes xfepout's outputs, proved by replacing in memory the call's last step with a routine that
fails, and more label cases (lone quotes, Unicode, the empty label). Each case runs in a fresh Stata
session with the package of XHDFE_TEST_STATA_SOURCE/stata (default: this tree) first on the ado-path. Break cannot be
pressed in batch mode; it takes the same exit as an error.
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
SOURCE = Path(os.environ.get("XHDFE_TEST_STATA_SOURCE") or ROOT)
STATA = shutil.which(os.environ.get("XHDFE_TEST_STATA", "stata-mp"))
PLUGINS = tuple(SOURCE / "stata" / f"{name}.plugin" for name in ("xhdfe", "xfepout"))
MARKER = "FAILURE_CLEANUP_STATA_TEST_COMPLETE"
DATA = """clear
set obs 4000
set seed 20261214
generate long worker = ceil(_n / 8)
generate long firm = 1 + floor(runiform() * 60)
generate str8 sworker = "w" + string(worker)
generate double x1 = rnormal()
generate double x2 = rnormal()
generate double w = 0.5 + runiform()
generate double y = 0.5*x1 - 0.3*x2 + 0.01*worker + 0.02*firm + rnormal()
"""
# After a failure: the return code, the variables left, and e(cmd).
REPORT = """local rc = _rc
local left
foreach v in {names} {{
    capture confirm variable `v', exact
    if (!_rc) local left `left' `v'
}}
display "CASE {label} rc=`rc' left=[`left'] cmd=[`e(cmd)']"
"""
# Package D (round 10): a small tsset panel, 20 panels of 20 periods; {panel} and {time} name the two variables, and
# ps0 and ts0 keep their values for the comparison after the refused calls.
TSSET_DATA = """clear
set obs 400
set seed 20261214
generate long {panel} = ceil(_n / 20)
bysort {panel}: generate long {time} = _n
generate long ps0 = {panel}
generate long ts0 = {time}
generate double z = rnormal()
generate double x = rnormal()
generate double y = x + 0.5*z + rnormal()
quietly tsset {panel} {time}
"""
# Package D (round 12): the older declarations, iis (panel) and tis (time), which write only _dta[iis] and _dta[tis];
# {name} becomes _reghdfe_resid and kept keeps its values.
OLD_DECLARATION = """clear
set obs 400
set seed 20261215
generate long id = ceil(_n / 20)
bysort id: generate long tt = _n
generate double x = rnormal()
generate double y = x + rnormal()
rename {name} _reghdfe_resid
generate long kept = _reghdfe_resid
quietly {declaration} _reghdfe_resid
"""


@unittest.skipUnless(STATA and sys.platform.startswith("linux"), "requires Linux Stata/MP")
@unittest.skipUnless(all(path.is_file() for path in PLUGINS), f"requires the compiled plug-ins in {SOURCE / 'stata'}")
class FailureCleanupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="xhdfe failure cleanup ")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.home, self.personal, self.site, self.work = (root / n for n in ("home", "personal", "site", "work"))
        for directory in (self.home, self.personal, self.site, self.work):
            directory.mkdir()
        stata_tmp = tempfile.TemporaryDirectory(prefix="xhdfe_failure_cleanup_statatmp_")
        self.addCleanup(stata_tmp.cleanup)
        (self.work / "profile.do").write_text("* Isolated regression test.\n")
        self.env = {"HOME": str(self.home), "STATATMP": stata_tmp.name, "PATH": os.defpath, "LC_ALL": "C"}

    def run_stata(self, name, commands):
        driver = self.work / f"{name}.do"
        driver.write_text(
            f'assert `"`: env HOME\'"\' == `"{self.home}"\'\n'
            'assert c(sysdir_plus) == "~/ado/plus/"\n'
            "set more off\n"
            "set linesize 255\n"
            f'sysdir set PERSONAL "{self.personal}"\n'
            f'sysdir set SITE "{self.site}"\n'
            f'adopath ++ "{SOURCE / "stata"}"\n'
            "set processors `=min(2, c(processors_max))'\n"
            f"{DATA}{commands}\ndisplay \"{MARKER}\"\n"
        )
        process = subprocess.run([STATA, "-q", "-b", "do", driver.name], cwd=self.work,
                                 env=self.env, capture_output=True, text=True, timeout=600)
        log = (self.work / f"{name}.log").read_text(errors="replace")
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn(MARKER, log.splitlines(), log)
        self.assertIsNone(re.search(r"^r\(\d+\);", log, re.MULTILINE), log)
        return {m.group(1): m.group(2) for m in re.finditer(r"^CASE (\S+) (.*)$", log, re.MULTILINE)}, log

    @staticmethod
    def case(label, command, names):
        return f"capture noisily {command}\n" + REPORT.format(label=label, names=" ".join(names))

    def test_xhdfe_failures_leave_no_output(self):
        outputs = ("r1", "g1", "fa", "fb", "__hdfe1__", "__hdfe2__", "_reghdfe_resid")
        commands = "".join((
            self.case("maxiter", "xhdfe y x1 x2, absorb(fa=worker fb=firm) residuals(r1) groupvar(g1) maxiter(1) "
                      "absorptionmethod(gauss-seidel)", outputs),
            self.case("lsmr_savefe", "xhdfe y x1 x2, absorb(worker firm, savefe) residuals absorptionmethod(lsmr)",
                      outputs),
            self.case("schwarz_weights", "xhdfe y x1 x2 [aw=w], absorb(worker firm) residuals(r1) "
                      "absorptionmethod(schwarz)", outputs),
            # An earlier automatic output, emptied by the failing call, goes too; the data sorted by it send the
            # call through the sortpreserve runner, which hands the names on.
            "quietly xhdfe y x1 x2, absorb(worker firm, savefe)\n",
            "sort __hdfe1__\n",
            self.case("emptied", "xhdfe y x1 x2, absorb(worker firm, savefe) maxiter(1) "
                      "absorptionmethod(gauss-seidel)", outputs),
        ))
        cases, log = self.run_stata("xhdfe_failures", commands)
        self.assertEqual(cases.get("maxiter"), "rc=498 left=[] cmd=[]", log)
        # Package D (round 07): the expected code and the expected reason, not any error.
        self.assertEqual(cases.get("lsmr_savefe"), "rc=198 left=[] cmd=[]", log)
        self.assertIn("absorptionmethod(lsmr/mlsmr) does not yet support savefe/retain_fixed_effects", log)
        self.assertEqual(cases.get("schwarz_weights"), "rc=198 left=[] cmd=[]", log)
        self.assertEqual(cases.get("emptied"), "rc=498 left=[] cmd=[]", log)

    def test_reghdfe_resid_exact_and_protected(self):
        commands = "".join((
            # A user variable whose name begins like the output survives residuals.
            "generate double _reghdfe_resid_copia = 1\n",
            self.case("similar", "xhdfe y x1 x2, absorb(worker firm) residuals",
                      ("_reghdfe_resid", "_reghdfe_resid_copia")),
            "quietly summarize _reghdfe_resid_copia\n",
            'display "COPY mean=" r(mean) " N=" r(N)\n',
            "drop _reghdfe_resid\n",
            # A model variable named _reghdfe_resid is refused before anything changes.
            "generate double _reghdfe_resid = rnormal()\n",
            "quietly summarize _reghdfe_resid\n",
            "scalar before = r(sum)\n",
            self.case("model_var", "xhdfe y x1 _reghdfe_resid, absorb(worker) residuals", ("_reghdfe_resid",)),
            "quietly summarize _reghdfe_resid\n",
            'display "MODEL_VAR same=" (r(sum) == scalar(before))\n',
            # Package D (round 07): the weight by an abbreviation, and the base variable of a time-series slope
            # term of absorb(), are model variables too (the copy goes first, so that the abbreviation is unique).
            "drop _reghdfe_resid_copia\n",
            "replace _reghdfe_resid = 1 + runiform()\n",
            "quietly summarize _reghdfe_resid\n",
            "scalar before = r(sum)\n",
            self.case("weight_abbrev", "xhdfe y x1 [aw=_reghdfe_res], absorb(worker) residuals",
                      ("_reghdfe_resid",)),
            "bysort worker: generate long t = _n\n",
            "tsset worker t\n",
            self.case("ts_slope", "xhdfe y x1, absorb(firm##c.L._reghdfe_resid) residuals", ("_reghdfe_resid",)),
            "quietly summarize _reghdfe_resid\n",
            'display "PROTECTED same=" (r(sum) == scalar(before))\n',
            # Package D (round 10): the time or the panel variable of the tsset data named _reghdfe_resid is refused
            # too, with or without time-series operators. Before, absorb(id##c.L.z) replaced the time variable with
            # the residuals (rc 0), and L.x dropped it, time or panel, before failing with r(5).
            TSSET_DATA.format(panel="id", time="_reghdfe_resid"),
            self.case("ts_time_absorb", "xhdfe y x, absorb(id##c.L.z) residuals", ("_reghdfe_resid",)),
            self.case("ts_time_regressor", "xhdfe y L.x, absorb(id) residuals", ("_reghdfe_resid",)),
            self.case("ts_time_plain", "xhdfe y x, absorb(id) residuals", ("_reghdfe_resid",)),
            'capture assert _reghdfe_resid == ts0\n',
            'display "TS_TIME same=" (_rc == 0)\n',
            TSSET_DATA.format(panel="_reghdfe_resid", time="tt"),
            self.case("ts_panel_regressor", "xhdfe y L.x, absorb(tt) residuals", ("_reghdfe_resid",)),
            'capture assert _reghdfe_resid == ps0\n',
            'display "TS_PANEL same=" (_rc == 0)\n',
            # Round 12: the same with the older declarations (before, rc 0 and the variable held the residuals).
            OLD_DECLARATION.format(name="id", declaration="iis"),
            self.case("iis_panel", "xhdfe y x, absorb(tt) residuals", ("_reghdfe_resid",)),
            'capture assert _reghdfe_resid == kept\n',
            'display "IIS_PANEL same=" (_rc == 0)\n',
            OLD_DECLARATION.format(name="tt", declaration="tis"),
            self.case("tis_time", "xhdfe y x, absorb(id) residuals", ("_reghdfe_resid",)),
            'capture assert _reghdfe_resid == kept\n',
            'display "TIS_TIME same=" (_rc == 0)\n',
        ))
        cases, log = self.run_stata("reghdfe_resid", commands)
        self.assertEqual(cases.get("similar"), "rc=0 left=[_reghdfe_resid _reghdfe_resid_copia] cmd=[xhdfe]", log)
        self.assertIn("COPY mean=1 N=4000", log)
        self.assertEqual(cases.get("model_var"), "rc=198 left=[_reghdfe_resid] cmd=[]", log)
        self.assertIn("MODEL_VAR same=1", log)
        self.assertEqual(cases.get("weight_abbrev"), "rc=198 left=[_reghdfe_resid] cmd=[]", log)
        self.assertEqual(cases.get("ts_slope"), "rc=198 left=[_reghdfe_resid] cmd=[]", log)
        self.assertIn("PROTECTED same=1", log)
        for label in ("ts_time_absorb", "ts_time_regressor", "ts_time_plain", "ts_panel_regressor",
                      "iis_panel", "tis_time"):
            self.assertEqual(cases.get(label), "rc=198 left=[_reghdfe_resid] cmd=[]", log)
        declaration = "variable of the data (tsset, xtset, iis or tis); rename it or specify residuals(newvar)"
        self.assertEqual(log.count("residuals: _reghdfe_resid is the time " + declaration), 4, log)
        self.assertEqual(log.count("residuals: _reghdfe_resid is the panel " + declaration), 2, log)
        for flag in ("TS_TIME", "TS_PANEL", "IIS_PANEL", "TIS_TIME"):
            self.assertIn(f"{flag} same=1", log)

    def test_xfepout_identifiers_and_failures(self):
        commands = "".join((
            # Without keepids a user's __xfe_ID1__ is left alone (the identifiers are temporary).
            "generate double __xfe_ID1__ = 7\n",
            self.case("no_keepids", "xfepout y x1 x2, absorb(sworker firm) generate(r_)",
                      ("__xfe_ID1__", "r_y", "r_x1", "r_x2")),
            "quietly summarize __xfe_ID1__\n",
            'display "USER_ID mean=" r(mean)\n',
            "drop r_y r_x1 r_x2\n",
            # With keepids the name in use is an error before anything is created.
            self.case("keepids_taken", "xfepout y x1 x2, absorb(worker firm) clear keepids", ("__xfe_ID1__",)),
            "quietly summarize __xfe_ID1__\n",
            'display "USER_ID_AFTER mean=" r(mean) " N=" r(N)\n',
            "drop __xfe_ID1__\n",
            # A failure after keepids created its identifiers drops them; the data are not replaced.
            "quietly summarize y\n",
            "scalar y_sum = r(sum)\n",
            self.case("keepids_failure", "xfepout y x1 x2, absorb(worker firm) clear keepids maxiter(1)",
                      ("__xfe_ID1__", "__xfe_ID2__")),
            "quietly summarize y\n",
            'display "Y_SAME same=" (r(sum) == scalar(y_sum)) " N=" r(N)\n',
            self.case("generate_failure", "xfepout y x1 x2, absorb(worker firm) generate(s_) maxiter(1)",
                      ("s_y", "s_x1", "s_x2")),
            # Two keepids calls in a row: the second reuses the identifiers the first left (they carry
            # xfepout's mark); a late failure of a third drops the identifiers it recreated.
            "preserve\n",
            self.case("keepids_first", "xfepout y x1 x2, absorb(worker firm) clear keepids",
                      ("__xfe_ID1__", "__xfe_ID2__")),
            'display "KEEPID_MARK `: char __xfe_ID1__[xfepout_keepid]\' `: type __xfe_ID1__\'"\n',
            self.case("keepids_second", "xfepout y x1 x2, absorb(worker firm) clear keepids",
                      ("__xfe_ID1__", "__xfe_ID2__")),
            # Package D (round 07): an identifier kept by keepids, given as the weight by an abbreviation, is an
            # input; the call is refused before anything changes.
            self.case("keepids_weight", "xfepout y x1 x2 [aw=__xfe_ID1], absorb(worker firm) clear keepids",
                      ("__xfe_ID1__", "__xfe_ID2__")),
            # y is residualised by now: a fresh response makes one iteration fall short.
            "replace y = rnormal() + 0.05*worker + 0.1*firm\n",
            self.case("keepids_reuse_failure", "xfepout y x1 x2, absorb(worker firm) clear keepids maxiter(1)",
                      ("__xfe_ID1__", "__xfe_ID2__")),
            "restore\n",
            # Package E (E3): a variable label holding double quotes. xfepout labels its generate() outputs after
            # the rename that publishes them; until package E that step stopped the call with r(132) on such a
            # label (and the renamed outputs went: package D used it as the failure after the rename). Now the call
            # succeeds and each new label keeps the text. Nothing else in that step can fail, so the cleanup after
            # the rename has no natural trigger left (package E's report).
            "label variable x1 `\"a\"b\"'\n",
            self.case("label_quotes", "xfepout y x1 x2, absorb(worker firm) generate(u_)", ("u_y", "u_x1", "u_x2")),
            "local label_out : variable label u_x1\n",
            "display `\"LABEL_OUT [`label_out']\"'\n",
            'label variable x1 ""\n',
            "drop u_y u_x1 u_x2\n",
            # Package E (volta 2): the label is never expanded as a macro. Labels set and compared in Mata (no
            # macro carries them here either): a double quote; the closing delimiter of compound quotes; a local
            # reference and a global reference, with x defined as a local and as a global; 80 characters (the
            # output keeps 80, as label variable does).
            "local x EXPANDED_LOCAL\n",
            "global x EXPANDED_GLOBAL\n",
            *(f'mata: st_varlabel("x1", {text})\n' +
              self.case(f"label_{name}", "xfepout y x1 x2, absorb(worker firm) generate(u_)",
                        ("u_y", "u_x1", "u_x2")) +
              f'mata: printf("LABEL_CHECK {name} %f\\n", st_varlabel("u_x1") == usubstr("Residuals: " + ({text}), 1, 80))\n'
              "drop u_y u_x1 u_x2\n"
              for name, text in (("quote", '"a" + char(34) + "b"'), ("compound", "char(34) + char(39)"),
                                 ("localref", '"a" + char(96) + "x" + char(39) + "b"'),
                                 ("globalref", '"a" + char(36) + "x b"'), ("long80", '"abcdefghij" * 8'),
                                 # Package G (G1): a lone single quote and a lone left quote, the opening delimiter
                                 # of compound quotes, and Unicode beyond 80 characters (cut at 80 characters).
                                 ("single", '"a" + char(39) + "b"'), ("leftquote", '"a" + char(96) + "b"'),
                                 ("opencompound", "char(96) + char(34)"),
                                 ("unicode", 'ustrunescape("\\u00e7\\u00e3o \\u0394y ") * 12'))),
            # Package G (G1): an empty label gives the variable's name.
            'mata: st_varlabel("x1", "")\n',
            self.case("label_empty", "xfepout y x1 x2, absorb(worker firm) generate(u_)", ("u_y", "u_x1", "u_x2")),
            'mata: printf("LABEL_CHECK empty %f\\n", st_varlabel("u_x1") == "Residuals: x1")\n',
            "drop u_y u_x1 u_x2\n",
            'label variable x1 ""\n',
        ))
        cases, log = self.run_stata("xfepout_identifiers", commands)
        self.assertEqual(cases.get("no_keepids"), "rc=0 left=[__xfe_ID1__ r_y r_x1 r_x2] cmd=[xfepout]", log)
        self.assertIn("USER_ID mean=7", log)
        self.assertEqual(cases.get("keepids_taken"), "rc=110 left=[__xfe_ID1__] cmd=[]", log)
        self.assertIn("USER_ID_AFTER mean=7 N=4000", log)
        # Package D (round 07): the expected code and reason (one iteration falls short), not any error.
        self.assertEqual(cases.get("keepids_failure"), "rc=198 left=[] cmd=[]", log)
        self.assertIn("Y_SAME same=1 N=4000", log)
        self.assertEqual(cases.get("generate_failure"), "rc=198 left=[] cmd=[]", log)
        self.assertEqual(cases.get("keepids_first"), "rc=0 left=[__xfe_ID1__ __xfe_ID2__] cmd=[xfepout]", log)
        self.assertIn("KEEPID_MARK 1 long", log)
        self.assertEqual(cases.get("keepids_second"), "rc=0 left=[__xfe_ID1__ __xfe_ID2__] cmd=[xfepout]", log)
        self.assertEqual(cases.get("keepids_weight"), "rc=198 left=[__xfe_ID1__ __xfe_ID2__] cmd=[]", log)
        self.assertIn("keepids output __xfe_ID1__ is also an input variable", log)
        self.assertEqual(cases.get("keepids_reuse_failure"), "rc=198 left=[] cmd=[]", log)
        self.assertEqual(log.count("HDFE partial-out: did not converge; iterations=1/1;"), 3, log)
        # Package E (E3): the label with double quotes no longer stops the call.
        self.assertEqual(cases.get("label_quotes"), "rc=0 left=[u_y u_x1 u_x2] cmd=[xfepout]", log)
        self.assertIn('LABEL_OUT [Residuals: a"b]', log.splitlines())
        # Package E (volta 2): every label kept literally, the long one cut at 80 characters; package G (G1): the
        # single and left quotes, the opening delimiter of compound quotes, Unicode cut at 80 characters, and the
        # empty label (the variable's name).
        for name in ("quote", "compound", "localref", "globalref", "long80", "single", "leftquote", "opencompound",
                     "unicode", "empty"):
            self.assertEqual(cases.get(f"label_{name}"), "rc=0 left=[u_y u_x1 u_x2] cmd=[xfepout]", log)
            self.assertIn(f"LABEL_CHECK {name} 1", log.splitlines(), log)

    def test_xfepout_late_failure_cleanup(self):
        """Package G (G1, 15dec2026): an independent proof of xfepout's cleanup after the rename that publishes its
        outputs, with no hook in the production code. The session loads xfepout.ado and replaces, in memory only,
        _xfepout_package_version, the last step of a successful call (the outputs published and e() posted), by a
        routine that confirms the outputs, records e(N) and exits with 459: the call must end with r(459), the outputs
        and the sample marker gone, e() empty and every other variable as it was. The control replaces it by the same
        routine without the exit: the call succeeds and keeps the outputs and e()."""
        probe = (
            'findfile xfepout.ado\n'
            'run "`r(fn)\'"\n'
            "capture program drop _xfepout_package_version\n"
            "program define _xfepout_package_version, rclass\n"
            "    confirm variable u_y u_x1 u_x2 u_s, exact\n"
            "    global G1_EN = e(N)\n"
            '    if ("$G1_FAIL" == "1") exit 459\n'
            '    return local package_version "probe"\n'
            "end\n"
        )
        outputs = ("u_y", "u_x1", "u_x2", "u_s")
        state = ('quietly datasignature\n'
                 'display "G1_STATE {label} data=" cond("`r(datasignature)\'" == "`before\'", "same", "changed") '
                 '" seen_eN=$G1_EN eN=" e(N)\n')
        commands = "".join((
            probe,
            "quietly datasignature\n",
            "local before `r(datasignature)'\n",
            "global G1_FAIL 1\n",
            self.case("late_failure", "xfepout y x1 x2, absorb(worker firm) generate(u_) sample(u_s)", outputs),
            state.format(label="late_failure"),
            "global G1_EN\n",
            "global G1_FAIL 0\n",
            self.case("late_control", "xfepout y x1 x2, absorb(worker firm) generate(u_) sample(u_s)", outputs),
            state.format(label="late_control"),
        ))
        cases, log = self.run_stata("xfepout_late_failure", commands)
        self.assertEqual(cases.get("late_failure"), "rc=459 left=[] cmd=[]", log)
        self.assertIn("G1_STATE late_failure data=same seen_eN=4000 eN=.", log.splitlines(), log)
        self.assertEqual(cases.get("late_control"), "rc=0 left=[u_y u_x1 u_x2 u_s] cmd=[xfepout]", log)
        self.assertIn("G1_STATE late_control data=changed seen_eN=4000 eN=4000", log.splitlines(), log)

    def test_success_unchanged(self):
        commands = "".join((
            self.case("success", "xhdfe y x1 x2, absorb(fa=worker fb=firm) residuals(r1) groupvar(g1)",
                      ("r1", "g1", "fa", "fb")),
            self.case("savefe", "xhdfe y x1 x2, absorb(worker firm, savefe) residuals", ("__hdfe1__", "__hdfe2__",
                                                                                          "_reghdfe_resid")),
        ))
        cases, log = self.run_stata("success", commands)
        self.assertEqual(cases.get("success"), "rc=0 left=[r1 g1 fa fb] cmd=[xhdfe]", log)
        self.assertEqual(cases.get("savefe"), "rc=0 left=[__hdfe1__ __hdfe2__ _reghdfe_resid] cmd=[xhdfe]", log)


if __name__ == "__main__":
    unittest.main()
