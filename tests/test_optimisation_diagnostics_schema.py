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
        self.assertEqual(len(keys), 163)
        self.assertEqual(len(set(keys)), 163)
        self.assertIn('"reduced_pcg_joint_cuda", "switch"', registry)
        self.assertIn('"reduced_pcg_runs", "switch"', registry)
        # Schema 2 appended the CUDA joint row to the 85 of schema 1, and schema 3 the runs row.
        self.assertEqual(len(self.rows), 87)
        self.assertEqual(self.rows[85:], ["reduced_pcg_joint_cuda", "reduced_pcg_runs"])
        self.assertIn("reduced_pcg_joint_cpu_used", self.help)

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
        for alias, parser in aliases.items():
            with self.subTest(alias=alias):
                self.assertIn(f'" {alias}(" " {parser}("', self.ado)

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
