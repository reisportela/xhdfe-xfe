#!/usr/bin/env python3
"""Discriminate the catalogue's actual weight requests on small exact fixtures."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from cases import generate
from run import catalogue, write_json
from run_r import library_record, sha


HERE = Path(__file__).resolve().parent
WEIGHTS = {"aweights": ("aw", "analytic"), "fweights": ("fw", "frequency"),
           "pweights": ("pw", "probability"), "iweights": ("iw", "importance")}
INTERFACES = ("native", "r-matrix", "r-formula")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--r-library", type=Path, required=True)
    parser.add_argument("--dependency-library", type=Path, action="append", default=[])
    parser.add_argument("--rscript", default="/usr/bin/Rscript")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(HERE.parents[1])
    out.mkdir()
    csv = out / "csv"
    csv.mkdir()
    tmp = out / "tmp"
    tmp.mkdir()
    backend = args.backend
    library = library_record(args.r_library)
    module = args.module.resolve()
    module_sha = sha(module)
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_THREAD_LIMIT="4", OMP_WAIT_POLICY="passive",
               XHDFE_MOBILITY_MODE="off", XHDFE_FE_STRUCTURE_MODE="off", XHDFE_ABSORPTION_CACHE_MODE="off",
               TMPDIR=str(tmp), CUDA_CACHE_PATH=str(tmp / "cuda"), R_USER_CACHE_DIR=str(tmp / "R"))

    def run(command, log):
        with log.open("x") as handle:
            subprocess.run(command, cwd=out, env=env, stdout=handle, stderr=subprocess.STDOUT,
                           timeout=120, check=True)

    designs = [(name, name, "fixture") for name in WEIGHTS]
    designs.extend((name, "pweights", vce) for name, vce in
                   (("pw_default", None), ("pw_unadjusted", "unadjusted")))
    jobs, expected = [], {}
    for name, source, request in designs:
        case = generate(source)
        fixture = out / name
        if source == "iweights":
            for frame in (case.frame, case.group_frame):
                frame["weight"] = .73 + (frame.g1 + 2 * frame.g2) % 7 / 13
        roster = catalogue(case, ("native",), ("cpu", "cuda"))
        assert {j["backend"] for j in roster if j["method"] == "auto" and j["precision"] == "default"} == {"cpu", "cuda"}
        schwarz, = (j for j in roster if j["backend"] == "cpu" and j["method"] == "schwarz")
        assert schwarz["expected_rejection"] and "CPU Schwarz requires no weights" in schwarz["reject_pattern"]
        meta, oracle = case.write(fixture)
        if request != "fixture":
            # Use the independent robust oracle for the R default, but omit
            # the VCE on the actual call. The classical PW request must fail.
            meta["vce"] = request
            (fixture / "case.json").write_text(json.dumps(meta))
        case.frame.to_csv(csv / f"{name}.csv", index=False, float_format="%.17g")
        total = math.fsum(case.frame.weight)
        n = math.floor(total) if case.weight in ("fw", "iw") else len(case.frame)
        df_unadj = (total if case.weight in ("fw", "iw") else n) - oracle["k_contract"]
        if source == "iweights":
            assert total != n  # Unrounded variance/RMSE denominator and integer displayed DoF.
        for interface in INTERFACES:
            methods = ("auto", "schwarz") if backend == "cpu" and request == "fixture" else ("auto",)
            for method in methods:
                label = f"{name}__{interface}__{method}"
                jobs.append(dict(id=label, case=name, fixture=str(fixture), interface=interface,
                                 backend=backend, method=method, precision="default"))
                rejected = None
                if method == "schwarz":
                    rejected = "CPU Schwarz requires no weights"
                elif name == "pw_unadjusted" or (name == "pw_default" and interface == "native"):
                    rejected = "pweights require" if interface == "native" else "probability weights require"
                expected[label] = (WEIGHTS[source], meta["vce"], n, n - oracle["k_contract"], df_unadj, oracle, rejected)

    for job in jobs:
        if job["interface"] == "native":
            directory = out / job["id"]
            directory.mkdir()
            path = directory / "job.json"
            write_json(path, dict(job, module=str(module), module_sha256=module_sha))
            run([sys.executable, "-B", str(HERE / "native.py"), str(path)], directory / "run.log")
    manifest = out / "r_jobs.json"
    write_json(manifest, dict(output=str(out), csv=str(csv), jobs=[j for j in jobs if j["interface"] != "native"]))
    deps = os.pathsep.join(str(path.resolve()) for path in args.dependency_library)
    run([args.rscript, "--vanilla", str(HERE / "r_cases.R"), library["library"], deps, str(manifest),
         backend, library["package"], library["dll"]], out / "run_R.log")

    verdicts = {}
    for job in jobs:
        label = job["id"]
        raw = json.loads((out / label / "raw.json").read_text())
        (kind, r_kind), requested_vce, n, df, df_unadj, oracle, rejected = expected[label]
        native = job["interface"] == "native"
        if native:
            flags = {"fweights": kind == "fw", "pweights": kind == "pw", "iweights": kind == "iw"}
            assert raw["weight_flags"] == flags and raw["module"] == str(module), label
        else:
            assert raw["requested_weights_type"] == r_kind and raw["module"] == library["dll"], label
        assert raw.get("requested_vce") == requested_vce, label
        if rejected:
            assert raw["rc"] != 0 and rejected in raw["error"], (label, raw)
            assert not any(np.isfinite(raw.get(field, [])).any() for field in ("beta", "V", "residuals")), label
            verdicts[label] = "UNSUPPORTED_EXPECTED"
            continue
        assert raw["rc"] == 0 and raw["converged"] == raw["certified"] == 1, (label, raw)
        assert raw["gpu_used"] == (backend == "cuda"), label
        if backend == "cuda":
            assert raw["gpu_status"] == 1, label
        assert raw["groups"] == list(range(oracle["groups"])), label
        assert raw["N"] == n and raw["df_r"] == df, label
        assert math.isclose(raw["df_r_unadj"], df_unadj, rel_tol=1e-13), label
        assert math.isclose(raw["rss"], oracle["rss"], rel_tol=1e-10), label
        if not native:
            assert raw["weights_type"] == r_kind and raw["se_type"] == (requested_vce or "robust"), label
            assert math.isclose(raw["rmse"], math.sqrt(oracle["rss"] / df_unadj), rel_tol=1e-10), label
        np.testing.assert_allclose(raw["parameters"], oracle["parameters"], atol=1e-9, rtol=0, err_msg=label)
        np.testing.assert_allclose(raw["covariance_full"], oracle["covariance_full"], atol=1e-12, rtol=1e-7, err_msg=label)
        verdicts[label] = "PASS"
    assert sha(module) == module_sha and library_record(args.r_library) == library
    write_json(out / "result.json", dict(backend=backend, module_sha256=module_sha, dll_sha256=library["dll_sha256"], jobs=verdicts))
    print("CATALOGUE_WEIGHTS_CONTRACT_PASS", backend, len(verdicts), flush=True)


if __name__ == "__main__":
    main()
