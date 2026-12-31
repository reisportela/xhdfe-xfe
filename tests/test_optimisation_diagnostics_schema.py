"""Metadata contract shared by the xhdfe plugin and the Stata front ends."""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class OptimisationDiagnosticsSchema(unittest.TestCase):
    def setUp(self):
        self.ado = (ROOT / "stata/xhdfe.ado").read_text()
        self.help = (ROOT / "stata/xhdfe.sthlp").read_text()
        self.header = (ROOT / "src/fit_optimisation_log.hpp").read_text()
        row_macro = self.header.split("#define XHDFE_OPTIMISATION_ROWS(X)", 1)[1]
        row_macro = row_macro.split("enum class Feature", 1)[0]
        self.rows = re.findall(r"\bX\(\w+,\s*(\w+)\)", row_macro)

    def test_native_rows_match_the_stata_decoder(self):
        schema = self.ado.split("string rowvector _xhdfe_optimisation_rows()", 1)[1]
        schema = schema.split("void _xhdfe_optimisation_source", 1)[0]
        rows = " ".join(re.findall(r'"([^"]+)"', schema)).split()
        self.assertEqual(self.rows, rows)
        self.assertEqual(len(rows), len(set(rows)))
        self.assertTrue(all(re.fullmatch(r"[a-z_][a-z_0-9]{0,31}", row) for row in rows))
        self.assertIn("request source eligible attempts rejected used effective reason fallback", self.ado)

    def test_later_rows_extend_the_runtime_registry_and_native_schema(self):
        controls = (ROOT / "stata/_xhdfe_optsettings.ado").read_text()
        registry = controls.split("string matrix _xhdfe_runtime_registry()", 1)[1]
        registry = registry.split("void _xhdfe_runtime_show_catalogue", 1)[0]
        keys = re.findall(r'"([a-z][a-z_0-9]*)", "[^"]+"', registry)
        self.assertEqual(len(keys), 204)
        self.assertEqual(len(set(keys)), 204)
        self.assertEqual(len({name[:32] for name in keys}), 204)
        for key in ("rcpu_structure", "rcpu_projection", "rcpu_subsets", "rgpu_projection_cache",
                    "rgpu_project_once", "experiment_panel", "experiment_panel_audit", "experiment_periodic_proof"):
            self.assertIn(key, keys)
        self.assertIn('"reduced_pcg_rhs_groups", "switch"', registry)
        self.assertIn('"reduced_pcg_ssor_setup", "switch"', registry)
        self.assertIn("lists the 204 runtime setting definitions", self.help)
        self.assertIn("runtime catalogue} has 204 definitions", self.help)
        self.assertIn('"cluster_columns", "switch"', registry)
        self.assertIn("{cmd:optsettings(cluster_columns(on))}", self.help)
        self.assertNotIn("cluster_columns", self.rows)
        self.assertIn('"hc_columns", "switch"', registry)
        self.assertIn("{cmd:optsettings(hc_columns(on))}", self.help)
        self.assertNotIn("hc_columns", self.rows)
        self.assertIn("{cmd:reduced_pcg_rhs_groups(off)}", self.help)
        self.assertIn("{cmd:reduced_pcg_ssor_setup(off)}", self.help)
        self.assertNotIn("reduced_pcg_ssor_setup", self.rows)
        for key in ("reduced_pcg_full_diagonal", "certificate_compact", "singleton_rank"):
            with self.subTest(key=key):
                self.assertIn("{cmd:" + key + "(off)}", self.help)
        self.assertIn('"reduced_pcg_joint_cuda", "switch"', registry)
        self.assertIn('"reduced_pcg_runs", "switch"', registry)
        # Schema 2 appended the CUDA joint row to the 85 of schema 1, and schema 3 the runs row.
        self.assertEqual(len(self.rows), 87)
        self.assertEqual(self.rows[85:], ["reduced_pcg_joint_cuda", "reduced_pcg_runs"])
        self.assertIn("reduced_pcg_joint_cpu_used", self.help)

    def test_the_switches_of_the_2440_routes_are_in_the_catalogue(self):
        # Stata reads no XHDFE_ variable outside the catalogue: tests/stata/route_settings_contract.do.
        controls = (ROOT / "stata/_xhdfe_optsettings.ado").read_text()
        sources = "".join(path.read_text() for path in (*ROOT.glob("src/*.cpp"), ROOT / "stata/src/xhdfe_plugin.cpp"))
        for key in ("comparable_full_scope", "cuda_finish", "fused_passes", "parallel_read_twice", "reduced_pcg_fixed_loops",
                    "reduced_pcg_joint_blocks", "reduced_pcg_joint_null", "reduced_pcg_narrow", "reduced_pcg_weights",
                    "savefe_projection_first", "slow_sweep_retry", "weighted_sweep_finish",
                    "reduced_pcg_rhs_groups", "reduced_pcg_ssor_setup",
                    "reduced_pcg_full_diagonal", "certificate_compact", "singleton_rank",
                    "cluster_columns", "cluster_fixed_sum", "fit_stats_beside", "gram_reuse_narrow", "residuals_move", "hc_columns",
                    "cuda_slope_slow_refine"):
            with self.subTest(key=key):
                self.assertIn(f'"{key}", "switch"', controls)
                self.assertIn(f'"XHDFE_{key.upper()}"', sources)

    def test_stata_input_settings_are_registered_and_documented(self):
        controls = (ROOT / "stata/_xhdfe_optsettings.ado").read_text()
        python_help = (ROOT / "xhdfe/help/xhdfe.md").read_text()
        modes = ("fe_read_facts", "retained_fe_codes")
        for key, source in (
            ("parallel_read_dynamic", "stata/src/xhdfe_plugin.cpp"),
            ("wide_id_code_in_read", "stata/src/xhdfe_plugin.cpp"),
            ("cuda_warmup", "stata/src/xhdfe_plugin.cpp"),
            ("fe_read_facts", "src/fe_read_facts.hpp"),
            ("cluster_view", "src/tier_buffers.hpp"),
            ("singleton_counts_fused", "src/hdfe_regressor_v11.cpp"),
            ("singleton_waves_team", "src/hdfe_regressor_v11.cpp"),
            ("retained_fe_codes", "src/retained_fe_codes.hpp"),
            ("filter_runs", "src/hdfe_regressor_v11.cpp"),
        ):
            with self.subTest(key=key):
                kind = "mode:off on verify" if key in modes else "switch"
                self.assertIn(f'"{key}", "{kind}"', controls)
                self.assertIn(f'"XHDFE_{key.upper()}"', (ROOT / source).read_text())
                self.assertIn("{cmd:" + key + "(off)}", self.help)
                self.assertIn(f"`{key}`", python_help)
                if key in modes:
                    self.assertIn("{cmd:" + key + "(verify)}", self.help)

    def test_the_runs_are_switched_in_the_command_and_never_by_the_environment(self):
        engine = [path.read_text() for path in (*ROOT.glob("src/*.cpp"), *ROOT.glob("src/*.hpp"))]
        self.assertFalse(any('"XHDFE_TEST_REDUCED_PCG_RUNS"' in text for text in engine))
        for text in engine:
            for line in text.splitlines():
                if '"XHDFE_REDUCED_PCG_RUNS"' in line:
                    self.assertNotRegex(line, r"getenv|runtime_value|exact_switch")

    def test_documented_options_and_aliases_follow_the_estimator_syntax(self):
        syntax = self.ado.split("syntax varlist(min=1 fv ts numeric)", 1)[1]
        syntax = syntax.split("// The reduced-system tier for this fit", 1)[0].lower()
        rows_for_options = {
            "absorptionmethod": "absorption_method",
            "symmetricsweep": "symmetric_sweep",
            "jacobirelaxation": "jacobi_relaxation",
            "reducedpcg": "reduced_pcg",
            "reducedpcgcuda": "reduced_pcg_cuda",
            "reducedpcgfine": "reduced_pcg_fine",
            "reducedpcgjoint": "reduced_pcg_joint",
            "reducedpcgsplit": "reduced_pcg_split",
            "reducedpcgruns": "reduced_pcg_runs",
            "reducedpcgdevice": "reduced_pcg_device",
            "tilednormal": "tiled_normal",
            "slopesolver": "slope_solver",
            "slopescores": "slope_scores",
            "slopecsrowner": "slope_csr_owner",
            "slopecgaccept": "slope_cg_accept",
            "gpubackend": "gpu_backend",
            "weightedcpuroute": "weighted_cpu_route",
            "numthreads": "threads",
            "readpretouch": "read_pretouch",
            "absorptioncache": "absorption_cache",
            "abscachemode": "absorption_cache",
            "festructurecache": "fe_structure_cache",
            "fescache": "fe_structure_cache",
            "fecachemode": "fe_structure_cache",
            "mobilityprofile": "mobility_profile",
            "mobfile": "mobility_profile",
            "ferecoverymethod": "fe_recovery",
            "savefes": "fe_recovery",
            "residuals": "stored_residuals",
            "residuals2": "stored_residuals",
            "quietdisplay": "quiet_display",
        }
        diagnostic_help = self.help.split("{marker opt_diagnostics}", 1)[1]
        for option, row in rows_for_options.items():
            with self.subTest(option=option):
                self.assertRegex(syntax, rf"\b{option}\b")
                self.assertIn(row, self.rows + ["quiet_display"])
                self.assertIn("{cmd:" + row + "}", diagnostic_help)
        aliases = {
            "absorptioncachemode": "abscachemode",
            "fescachemode": "fecachemode",
            "festructurecachefile": "fescache",
            "mobilityprofilefile": "mobfile",
            "mobilityfile": "mobfile",
            "minparallelrows": "minparrows",
            "targetrowsperthread": "targetrpt",
            "prec": "preconditioner",
            "par": "parallel",
        }
        # The estimator passes 0 for the full table. Replay uses a different branch.
        code = re.sub(r"/\*.*?\*/", "", self.ado, flags=re.S)
        code = re.sub(r"(?m)^[ \t]*(?://|\*).*$", "", code)
        estimate = code.partition("\nprogram define _xhdfe_estimate, eclass\n")[2].partition("\nend\n")[0]
        self.assertRegex(
            estimate.partition("capture syntax")[0],
            r'(?m)^\s*mata: st_local\("optline", _xhdfe_aliases\(st_local\("optline"\), 0\)\)\s*$',
        )
        helper = code.partition("\nstring scalar _xhdfe_aliases(")[2].partition("\nend\n")[0]
        table = re.search(r"(?m)^\s*else aliases = \(([^)]*)\)", helper)
        self.assertIsNotNone(table)
        actual = dict(re.findall(r'(?m)^\s*"(\w+)", "(\w+)"', table.group(1)))
        for alias, parser in aliases.items():
            with self.subTest(alias=alias):
                self.assertEqual(actual.get(alias), parser)

    def test_optimisation_help_has_distinct_entry_points(self):
        self.assertEqual(self.help.count("{marker opt_diagnostics}"), 1)
        self.assertEqual(self.help.count("{marker optimisation_results}"), 1)
        self.assertIn("xhdfe##optimisation_results", self.help)
        for result in ("opt_used", "opt_outcomes"):
            self.assertIn("{cmd:e(" + result + ")}", self.help)

    def test_tuning_prefixes_do_not_collide(self):
        paths = (
            *ROOT.glob("src/*.cpp"),
            *ROOT.glob("src/*.cu"),
            *ROOT.glob("src/*.hpp"),
            ROOT / "stata/src/xhdfe_plugin.cpp",
        )
        keys = set()
        for path in paths:
            keys.update(re.findall(r'"XHDFE_([A-Z][A-Z_0-9]+)"', path.read_text()))
        seen = {}
        for key in sorted(keys):
            if any(part in key for part in ("TRACE", "DIAG", "TEST_")):
                continue
            shortened = key[:32]
            self.assertNotIn(shortened, seen, f"{key} collides with {seen.get(shortened)}")
            seen[shortened] = key


if __name__ == "__main__":
    unittest.main()
