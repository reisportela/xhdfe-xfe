"""Text-only checks of the corrections of 15dec2026 (and of package H): no build, no Stata, no R.

They pin what can be read in the sources. The behaviour is checked by tests/stata/empty_sample_team_contract.sh,
tests/stata/xfepout_environment_contract.sh, tests/stata/mlsmr_batch_controls_contract.sh,
tests/stata/runs_trace_geometry_contract.sh, tests/stata/optimisation_diagnostics.do and
r/xhdfe/tests/testthat/test-reduced-pcg-joint-runs.R.
"""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

# Stata keeps a plugin loaded until it closes: discard does not unload it, so it is never the advice.
RELOAD_ADVICE = (
    "stata/xhdfe.ado", "stata/xfepout.ado", "stata/xhdfeakm.ado", "stata/xhdfeconnected.ado",
    "stata/xhdfegelbach.ado", "stata/xhdfe.sthlp", "stata/xfepout.sthlp", "stata/README.md",
    "stata/BUILD_CUDA.md", "docs/quickstart.md", "docs/gpu.md", "stata/xhdfe_hetero.ado",
)
TIER_REQUESTS = ("reduced_pcg", "reduced_pcg_cuda", "reduced_pcg_joint", "reduced_pcg_runs",
                 "reduced_pcg_apply_fine", "reduced_pcg_split")
EMPTY_SAMPLE = "no observations left for estimation (all observations may have been dropped as singletons)"


def read(path):
    return (ROOT / path).read_text()


def bad_reload_advice(text):
    """The places that name discard without saying that it does not unload the plugin."""
    flat = re.sub(r"\s+", " ", re.sub(r"\{cmd:([^}]*)\}|`", r"\1", text))
    return [flat[m.start():m.start() + 60] for m in re.finditer(r"\bdiscard\b", flat)
            if not re.match(r"discard (does not unload|\(with)", flat[m.start():])
            and "even after the file is replaced and" not in flat[max(0, m.start() - 45):m.start()]
            ] + re.findall(r"run discard[^.;\"]{0,40}", flat)


def branch(text, opening):
    """A Stata block from its opening line to the line that closes it at the same indentation."""
    start = text.index(opening)
    indent = re.search(r"[ \t]*$", text[:start]).group()
    return text[start:text.index("\n" + indent + "}", start)]


class PreReleaseText(unittest.TestCase):
    def test_a_changed_plugin_asks_for_a_new_stata_session(self):
        for path in RELOAD_ADVICE:
            with self.subTest(path=path):
                text = read(path)
                self.assertEqual(bad_reload_advice(text), [])
                self.assertRegex(text, r"(?i)(restart|close and reopen|reopen|new|fresh) Stata")
        # Negative control: the advice these files gave before.
        self.assertTrue(bad_reload_advice('di as err "run discard (with no arguments) and rerun the command"'))
        self.assertTrue(bad_reload_advice("Run `discard` after a rebuild."))

    def test_an_empty_sample_is_named_by_both_commands(self):
        xhdfe, xfepout = read("stata/xhdfe.ado"), read("stata/xfepout.ado")
        self.assertIn(EMPTY_SAMPLE, branch(xhdfe, "else if (`rc' == 2001) {"))
        self.assertIn(EMPTY_SAMPLE, branch(xfepout, "if (`empty_sample') {"))
        # The refusal of a GPU request that ran on the CPU does not apply to a call with nothing to absorb.
        gate = [line for line in xfepout.splitlines() if "scalar(`sGpuUsed') < 0.5" in line]
        self.assertEqual(len(gate), 1)
        self.assertIn("& !`empty_sample'", gate[0])
        self.assertIn("{cmd:empty_sample}", read("stata/xfepout.sthlp"))
        self.assertIn("require_cuda_execution(cuda_execution_required && results_.nobs > 0, absorption);",
                      read("src/hdfe_regressor_v11.cpp"))

    def test_xfepout_reads_the_environment_only_on_request(self):
        ado, plugin = read("stata/xfepout.ado"), read("stata/src/xfe_plugin.cpp")
        self.assertIn("runtime_environment=`runtime_environment';", ado)
        self.assertIn('get_optional("runtime_environment")', plugin)
        reads = re.findall(r": environment (\w+)", ado)
        inside = re.findall(r": environment (\w+)", branch(ado, "if (`runtime_environment') {"))
        self.assertEqual([name for name in reads if name.startswith("XHDFE_")], inside)
        # Package H: the default is xhdfe's mechanism (RuntimeControls without the environment, in a
        # ScopedAuditEnvironment); the six dedicated settings are written into the environment (ScopedEnvVar) only on
        # the path of 1.14.10, and nothing hides or rewrites the other variables of the process.
        controls = plugin[plugin.index("if (!runtime_environment) {"):plugin.index("const int k = parse_int")]
        # Volta de acerto (A1): not keyed, so the cache key of the default is the one of 1.14.10.
        self.assertIn("runtime_controls.emplace(std::move(choices), false, nullptr, false);", controls)
        self.assertIn("runtime_scope.emplace(*runtime_controls);", controls)
        self.assertEqual(len(re.findall(r"RuntimeOrigin::Option", controls)), 1)
        self.assertEqual(len(re.findall(r'\{"[a-z_]+", "XHDFE_[A-Z_]+"\}', controls)), 6)
        self.assertEqual(len(re.findall(r"if \(runtime_environment && !val->empty\(\)\) \{", plugin)), 6)
        self.assertEqual(len(re.findall(r"\.emplace\(\"XHDFE_", plugin)), 6)
        for gone in ("ScopedHiddenEnvironment", "process_settings", "session_environment", "environ;"):
            self.assertNotIn(gone, plugin)
        # The capability, and the ado's refusal of a plugin without it.
        self.assertIn('SF_macro_save(const_cast<char*>("_xfepout_buildinfo_compat"), const_cast<char*>("1"))', plugin)
        probe = branch(ado, "if (!`plugin_bind_rc' | `\"$XFEPOUT_COMPAT_PLUGIN_INTERNAL\"' != `\"`plugin_path'\"') {")
        self.assertIn('capture plugin call `plugin_prog\', "task=buildinfo"', probe)
        self.assertIn("\"`xfepout_buildinfo_compat'\" != \"1\"", probe)
        self.assertIn("exit 498", probe)
        self.assertLess(ado.index("global XFEPOUT_COMPAT_PLUGIN_INTERNAL"),
                        ado.index("capture noisily plugin call `plugin_prog' `plugin_varlist'"))

    def auxiliary_call(self, command, ado):
        """Locate the guarded task call and check the return code survives scalar restoration."""
        arguments = {
            "xhdfeakm": "`y' `worker_use' `firm_use' `fw_var' `control_vars' `effect_vars' `keepvar'",
            "xhdfeconnected": "`worker_use' `firm_use' `fw_var' `keepvar'",
            "xhdfegelbach": "`y' `x1' `x2vars' `commonfes_use' `fes_use' `cluster_use' `wpass' `samplepass'",
        }
        call = f"plugin call `plugin_prog' {arguments[command]} if `touse', \"`cfg'\""
        lines = [line.strip() for line in re.sub(r"[ \t]*///\s*\n\s*", " ", ado).splitlines()
                 if line.strip() and not line.lstrip().startswith(("//", "*"))]
        # The two buildinfo probes are separate from the sole call that processes the data.
        task = [i for i, line in enumerate(lines) if "plugin call " in line and '"task=buildinfo"' not in line]
        self.assertEqual(len(task), 1)
        start = task[0]
        self.assertEqual(lines[start - 2:start + 1], ["nobreak {", "capture noisily break {", call])

        # Gelbach's nested blocks share the indentation of the capture. Match the closing brace
        # by depth, ignoring SMCL strings such as "{hline 78}".
        depth = 1
        for end in range(start + 1, len(lines)):
            code = lines[end].split("//", 1)[0].strip()
            depth += code.endswith("{") - code.startswith("}")
            if depth == 0:
                break
        self.assertEqual(depth, 0)
        prefix = "__xgel" if command == "xhdfegelbach" else "__xakm"
        cleanup = [
            "local rc = _rc",
            "foreach name of local plugin_scalars {",
            f'if ("`saved_`name\'\'" != "") scalar {prefix}_`name\' = scalar(`saved_`name\'\')',
            f"else capture scalar drop {prefix}_`name'",
            "}",
        ]
        if command == "xhdfegelbach":
            cleanup.extend([
                'if (!`rc\' & "`generate\'" != "") {',
                "capture rename `sample_kept' `generate'",
                "local rc = _rc",
                "}",
            ])
        else:
            cleanup.append("}")
        cleanup.extend(["if (`rc') {", "return clear", "exit `rc'", "}"])
        self.assertEqual(lines[end + 1:end + 1 + len(cleanup)], cleanup)
        return ado.index("plugin call `plugin_prog' " + arguments[command].split()[0])

    def test_the_ados_and_the_plugins_share_a_revision(self):
        # A plugin of an earlier revision must be refused, not used under the new ado's version. Behaviour:
        # tests/stata/plugin_revision_contract.do.
        header = read("stata/include/xhdfe_stata_buildinfo.hpp")
        revision = re.search(r'kPluginRevision = "(\d{8})";', header).group(1)
        self.assertIn('{"_xhdfe_buildinfo_revision", kPluginRevision},', header)
        for command in ("xhdfe", "xfepout", "xhdfeakm", "xhdfeconnected", "xhdfegelbach"):
            with self.subTest(command=command):
                ado = read(f"stata/{command}.ado")
                name = "XFEPOUT" if command == "xfepout" else "XHDFE"
                probe = branch(ado, f"if (!`plugin_bind_rc' | `\"${name}_PLUGIN_REVISION_INTERNAL\"' != "
                                    f"`\"{revision} `plugin_path'\"') {{")
                self.assertIn(f"if (_rc | \"`xhdfe_buildinfo_revision'\" != \"{revision}\") {{", probe)
                self.assertIn("exit 498", probe)
                if command in ("xhdfe", "xfepout"):
                    call = ado.index("capture noisily plugin call `plugin_prog' `plugin_varlist'")
                else:
                    call = self.auxiliary_call(command, ado)
                self.assertLess(ado.index(f"global {name}_PLUGIN_REVISION_INTERNAL"), call)

    def test_the_mlsmr_batch_borrows_the_settings_of_the_fit(self):
        source = read("src/fe_absorption.cpp")
        start = source.index("const AuditEnvironment* const batch_audit_environment = active_audit_environment();")
        loop = source[start:source.index("timed_mlsmr_solve(result.y_tilde, \"y\", rhs_it,", start)]
        self.assertIn("#pragma omp parallel for schedule(static, 1) num_threads(batch_threads)", loop)
        self.assertIn("ScopedBorrowedAuditEnvironment audit_scope(batch_audit_environment);", loop)

    def test_the_empty_sample_note_names_what_is_left(self):
        note = branch(read("stata/xfepout.ado"), "if (`empty_sample') {")
        self.assertIn("missing in every observation.", note)
        self.assertIn('"Note: `sample\' is 0 in every observation."', note)
        self.assertNotIn("the new variables are missing", note)
        # Volta de acerto (A5): a device asked for by XHDFE_GPU_BACKEND under compatibility(environment) counts.
        self.assertIn('cond("`gpu_backend\'" != "", "`gpu_backend\'", lower(ustrtrim(`"`__xfe_gpu_env\'"\')))', note)
        self.assertIn('if (inlist("`requested_backend\'", "cuda", "metal")) local gpu_status "empty_sample"', note)

    def test_the_cache_key_of_xfepout_is_the_one_of_1_14_10(self):
        # Volta de acerto (A1): RuntimeControls that are not keyed add nothing to the key; the environment summary
        # still stays out whenever controls are active; the help no longer describes another key.
        header, source = read("include/hdfe/audit_environment.hpp"), read("src/hdfe_regressor_v11.cpp")
        self.assertIn("Observe observe = nullptr, bool keyed = true)", header)
        self.assertIn("bool keyed() const noexcept { return keyed_; }", header)
        hashing = source[source.index("void hash_runtime_controls(const Update& update) {"):]
        self.assertIn("if (!controls || !controls->keyed()) return;", hashing[:300])
        direct = source[source.index("void hash_direct_environment(const Update& update) {"):]
        self.assertIn("if (detail::active_runtime_controls()) return;", direct[:120])
        self.assertNotIn("mobility-profile options of", read("stata/xfepout.sthlp"))
        self.assertNotIn("compatibility(", read("tests/stata/part1/xfepout-cache.do").split(
            "XFEPOUT_CACHE_HIT_RECEIPT_PASS")[0])

    def test_two_more_teams_borrow_the_settings_of_the_fit(self):
        # Volta de acerto (A2, A3): MLSMR's reference preconditioner and the pairs of the degrees of freedom.
        absorption = read("src/fe_absorption.cpp")
        start = absorption.index("const AuditEnvironment* const fit_audit_environment =")
        builder = absorption[start:absorption.index("built_domains.reserve(components.size());", start)]
        self.assertIn("ScopedBorrowedAuditEnvironment audit_scope(fit_audit_environment);", builder)
        self.assertIn("std::vector<std::exception_ptr> component_failures(components.size());", builder)
        self.assertIn("if (failure) std::rethrow_exception(failure);", builder)
        regressor = read("src/hdfe_regressor_v11.cpp")
        start = regressor.index("const detail::AuditEnvironment* const fit_audit_environment =")
        pairs = regressor[start:regressor.index("region_groups[idx] = count_bipartite_components(", start)]
        self.assertIn("#pragma omp parallel for schedule(static) num_threads(use_threads)", pairs)
        self.assertIn("detail::ScopedBorrowedAuditEnvironment audit_scope(fit_audit_environment);", pairs)

    def test_the_help_says_what_the_code_does(self):
        # Volta de acerto (A4).
        flat = lambda path: re.sub(r"\s+", " ", read(path))
        sthlp = flat("stata/xfepout.sthlp")
        self.assertIn("the call ignores process environment settings for the command", sthlp)
        self.assertIn("0 not requested, or requested with no observation left to absorb", sthlp)
        self.assertIn("498 when the command refuses the result, or 198 when the backend itself refuses", sthlp)
        for path in ("r/xhdfe/R/docs.R", "r/xhdfe/man/xhdfe.Rd", "python/py_hdfe_v11.cpp", "xhdfe/help/xhdfe.md"):
            with self.subTest(path=path):
                text = re.sub(r"#' ?|`|\\code\{([^}]*)\}", r"\1", read(path))
                self.assertIn("Asking for it keeps the runs of reduced_pcg_runs out of the fit, also when the split "
                              "then does not apply.", re.sub(r"\s+", " ", text))
        for path in ("r/xhdfe/R/docs.R", "r/xhdfe/man/xhdfe_fit.Rd"):
            with self.subTest(path=path):
                self.assertIn("asking for the operator keeps the runs out of the fit, also when it then does not "
                              "apply", re.sub(r"\s+", " ", re.sub(r"#' ?", "", read(path))))

    def test_r_and_python_take_the_same_tier_requests(self):
        python, binding = read("python/py_hdfe_v11.cpp"), read("r/xhdfe/src/rcpp_xhdfe.cpp")
        for name in TIER_REQUESTS:
            with self.subTest(name=name):
                self.assertRegex(python, rf'py::arg\("{name}"\)')
                self.assertIn(f'(opts, "{name}")', binding)
                self.assertRegex(read("r/xhdfe/R/estimate.R"), rf"{name} = NULL")
                for function in ("xhdfe", "xhdfe_fit"):
                    source, manual = read(f"r/xhdfe/R/{function}.R"), read(f"r/xhdfe/man/{function}.Rd")
                    self.assertEqual(len(re.findall(rf"\b{name} = NULL", source)), 1)
                    self.assertEqual(len(re.findall(rf"\b{name} = {name}\b", source)), 1)
                    self.assertEqual(len(re.findall(rf"\b{name} = NULL", manual.split("\\arguments{")[0])), 1)
                    self.assertRegex(manual, rf"\\item\{{[^}}]*\b{name}\b[^}}]*\}}")

    def test_the_auxiliary_tasks_read_the_environment_only_on_request(self):
        # Package I (2.43.0): xhdfeakm, xhdfeconnected and xhdfegelbach take compatibility(stata|environment), as
        # xfepout in package H. Behaviour: tests/stata/aux_environment_contract.sh.
        plugin, core = read("stata/src/xhdfe_plugin.cpp"), read("src/akm_kss.cpp")
        self.assertIn('SF_macro_save(const_cast<char*>("_xhdfe_buildinfo_aux_compat"),', plugin)
        start = plugin.index('if (*task == "akm_kss" || *task == "akm_leave_out_set" || *task == "gelbach") {')
        dispatch = plugin[start:plugin.index('"unknown task: "', start)]
        self.assertIn("runtime_controls.emplace(hdfe::detail::RuntimeControls::Values{}, false, nullptr, false);",
                      dispatch)
        self.assertIn("runtime_scope.emplace(*runtime_controls);", dispatch)
        self.assertLess(dispatch.index("runtime_scope.emplace"), dispatch.index("return run_akm_kss(args);"))
        # The ten switches of the three tasks obey the call's controls; none reads the process directly.
        self.assertNotIn('std::getenv("XHDFE_', core)
        for name in ("AKM_PROFILE", "AKM_TEAM", "AKM_SE_BLOCK", "AKM_JLA_BLOCK", "AKM_SCATTER_CSR", "GELBACH_TEAM",
                     "GELBACH_FAST_FIT", "GELBACH_NEAR_COLLINEAR_WARN", "GELBACH_WARM_RECOVERY",
                     "GELBACH_WITHIN_BATCH"):
            self.assertEqual(core.count(f'detail::runtime_value("XHDFE_{name}")'), 1, name)
        for command in ("xhdfeakm", "xhdfeconnected", "xhdfegelbach"):
            with self.subTest(command=command):
                ado, sthlp = read(f"stata/{command}.ado"), read(f"stata/{command}.sthlp")
                self.assertIn("COMPATibility(string)", ado)
                self.assertIn("runtime_environment=`runtime_environment';", ado)
                self.assertIn("return local compatibility \"`compatibility'\"", ado)
                probe = branch(ado, "if (!`plugin_bind_rc' | `\"$XHDFE_AUX_COMPAT_PLUGIN_INTERNAL\"' != "
                                    "`\"`plugin_path'\"') {")
                self.assertIn('capture plugin call `plugin_prog\', "task=buildinfo"', probe)
                self.assertIn("\"`xhdfe_buildinfo_aux_compat'\" != \"1\"", probe)
                self.assertIn("exit 498", probe)
                self.assertLess(ado.index("global XHDFE_AUX_COMPAT_PLUGIN_INTERNAL"),
                                self.auxiliary_call(command, ado))
                self.assertIn("{opt compat:ibility(mode)}", sthlp)
                self.assertIn("{cmd:r(compatibility)}", sthlp)
        # A refused plugin must leave the existing target intact. Publish only the completed
        # temporary flag, swapping the old target into a temporary name in a single rename.
        connected = read("stata/xhdfeconnected.ado")
        call = self.auxiliary_call("xhdfeconnected", connected)
        self.assertLess(connected.index("tempvar keepvar"), call)
        self.assertLess(connected.index("quietly gen byte `keepvar' = . if `touse'"), call)
        self.assertLess(connected.index("local oldname `generate'"), call)
        self.assertLess(connected.index("tempvar backup"), call)
        self.assertNotRegex(connected, r"(?m)^[^/\n]*\bdrop\b[^\n]*`(?:generate|oldname)'")
        publish = branch(connected, "capture `output' {")
        self.assertLess(connected.index("exit `rc'", call), connected.index("capture `output' {"))
        self.assertEqual(publish.strip().splitlines()[-2:], [
            '        if ("`oldname\'" == "") quietly rename `keepvar\' `generate\'',
            "        else quietly rename (`oldname' `keepvar') (`backup' `generate')",
        ])
        self.assertEqual(re.findall(r"(?m)^\s*[^/\n]*\brename\b[^\n]*", connected),
                         re.findall(r"(?m)^\s*[^/\n]*\brename\b[^\n]*", publish))
        boot = read("stata/xhdfegelbachbootstrap.ado")
        for options in ("point_options", "replicate_options"):
            self.assertIn(f"local {options} \"`{options}' compatibility(`compatibility')\"", boot)


if __name__ == "__main__":
    unittest.main()
