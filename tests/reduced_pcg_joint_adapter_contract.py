"""S1 (the joint factor of the CPU reduced-system tier): the adapter's contract on synthetic data, one fresh process
per fit (the switches are read once per process). Lessons 1 and 2 of docs/LICOES_FATOR_CONJUNTO_20261130.md.

    python3 -B tests/reduced_pcg_joint_adapter_contract.py --module <py_hdfe_v11 .so>

The design is a 200 x 200 grid of firms linked by movers, one per edge (the tier's Jacobi recurrence needs hundreds of
iterations; the joint factor is a sparse grid factor), with y and ten regressors (two groups of columns):
  1. S1 on (the default) against XHDFE_REDUCED_PCG_JOINT=0: within the precision contract, few iterations.
  2. A memory decline after the factor exists (test hook memory_after_build): the bits without S1, the attempt
     discarded for memory and repeated without S1, marked transient; no repetition on the coarse blocks.
  3. A failed count (test hook count_fail): the bits without S1, marked transient, no cache entry written.
  4. The absorption cache across fresh processes: entries with and without S1 never serve each other.
  5. The three values of the process switch: nothing (on by default) and 1 give the same bits; 0 is the reference.
  6. Round 03 (Astra): the engine of the coarse repetition cannot be created (test hook second_engine_fail after a
     memory decline of the finer blocks, XHDFE_TEST_REDUCED_PCG_DECLINE=fine_memory): the repetition runs without
     S1, with the bits of the same repetition without S1, marked transient.
  7. Round 03 (Astra): a transient failure of the finer blocks in the joint attempt only (fine_alloc_once), then
     a discard (force, fail:restart): the repetition without S1 gives the bits without S1 and stays transient.

Package G (G3, 15dec2026): with --log-fixture (tests/optimisation_log_fixture.cpp, design joint, linked to the library
under test; alone or after the cases above), what the optimisation log keeps of a joint attempt that is discarded and
repeated without the factor, at one and at four threads. The tier's codes take the sparse index (sparse_rank):
  8. A discarded attempt (force, memory_after_build): the bits without the factor; its acceptances of the index leave
     the log, one rejection each (memory, with the attempt without the factor as the alternative), and the
     repetition's stay: accepted, use and effective value are those without the factor.
  9. An attempt that stands (force) keeps its acceptances, the factor's included.
 10. Both attempts decline (the same and XHDFE_TEST_REDUCED_PCG_DECLINE=certificate): the bits without the tier, and
     what stays accepted is what the fit without the tier accepts.
--log-negative-control: the fixture is linked to a library before package G; in case 8 the discarded attempt's
acceptances must stay, and everything else must hold.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def data():
    import numpy as np
    rng = np.random.default_rng(20261130)
    side = 200  # firms on a side x side grid; one mover per edge of the grid, two rows (years 0 and 1)
    f = np.arange(side * side).reshape(side, side)
    edges = np.concatenate([np.stack([f[:, :-1].ravel(), f[:, 1:].ravel()], 1),
                            np.stack([f[:-1, :].ravel(), f[1:, :].ravel()], 1)])
    movers = edges.shape[0]
    worker = np.repeat(np.arange(movers), 2)
    firm = edges.ravel().astype(np.int64)
    year = np.tile(np.array([0, 1]), movers)
    n = worker.size
    fw = rng.normal(size=movers)
    ff = rng.normal(size=side * side)
    y = fw[worker] + ff[firm] + 0.1 * year + 0.3 * rng.normal(size=n)
    X = np.asfortranarray(rng.normal(size=(n, 10)) + 0.5 * ff[firm][:, None])
    fes = [worker.astype(np.int32), firm.astype(np.int32), year.astype(np.int32)]
    return y, X, fes


def worker_main(module):
    import numpy as np
    sys.path.insert(0, str(Path(module).resolve().parent))
    import py_hdfe_v11 as mod
    y, X, fes = data()
    m = mod.HdfeRegressor(se_type="cluster", num_threads=8, tol=1e-8, max_iter=100000,
                          tolerance_mode="reghdfe-comparable", absorption_method="auto", retain_fes=False,
                          drop_singletons=True, reduced_pcg=True, reduced_pcg_cuda=False,
                          reduced_pcg_apply_fine=8)  # the finer blocks, so that the coarse repetition is exercised
    m.fit(y, X, fes=fes, clusters=fes[0])
    print("RESULT " + json.dumps(dict(
        coef=[float(v).hex() for v in np.asarray(m.coef_, dtype=np.float64)],
        cov=[float(v).hex() for v in np.asarray(m.covariance_, dtype=np.float64).ravel()],
        nobs=int(m.nobs_), iterations=int(m.num_iterations_), rpcg=int(m.reduced_pcg_status_),
        cache_hit=bool(m.reduced_pcg_cache_hit_), fine_used=int(m.reduced_pcg_fine_used_))))


def fit(module, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update({"XHDFE_GPU_BACKEND": "cpu", "XHDFE_REDUCED_PCG_TRACE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    env.update(env_extra)
    p = subprocess.run([sys.executable, "-B", __file__, "--worker", "--module", module], env=env,
                       capture_output=True, text=True)
    res = next((json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
    if res is None:
        raise SystemExit(f"fit failed ({p.returncode}): {p.stderr[-2000:]}")
    return res, p.stderr


def within_contract(a, b):
    ba = [float.fromhex(v) for v in a["coef"]]
    bb = [float.fromhex(v) for v in b["coef"]]
    Va = [float.fromhex(v) for v in a["cov"]]
    Vb = [float.fromhex(v) for v in b["cov"]]
    k = len(ba)
    if len(bb) != k or len(Va) != k * k or len(Vb) != k * k or a["nobs"] != b["nobs"]:
        return False
    if not all(math.isfinite(v) for v in ba + bb + Va + Vb):
        return False
    if any(abs(x - z) > 1e-9 * max(1.0, abs(x)) for x, z in zip(ba, bb)):
        return False
    for i in range(k):
        for j in range(k):
            scale = math.sqrt(abs(Va[i * k + i] * Va[j * k + j]))
            if abs(Va[i * k + j] - Vb[i * k + j]) > 1e-8 * scale:
                return False
    return True


def stamp(path):
    try:
        st = os.stat(path)
        return st.st_size, st.st_mtime_ns
    except FileNotFoundError:
        return None


def log_fit(fixture, threads, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_")) and k != "LD_LIBRARY_PATH"}
    env.update(env_extra)
    p = subprocess.run([fixture, "joint", str(threads)], env=env, capture_output=True, text=True)
    rows, res = {}, None
    for line in p.stdout.splitlines():
        if line.startswith("LOG "):
            row = json.loads(line[4:])
            rows[row["name"]] = row
        elif line.startswith("RESULT "):
            res = json.loads(line[7:])
    if p.returncode != 0 or res is None or "error" in res:
        raise SystemExit(f"fit failed ({p.returncode}): {p.stdout[-400:]} {p.stderr[-800:]}")
    return rows, res


def log_cases(fixture, negative, check):
    """Cases 8 to 10 (package G, G3)."""
    none = dict(attempts=0, accepted=0, rejected=0, used=0, effective=None, detail="none", fallback=0)
    discard = "force,memory_after_build"
    for threads in (1, 4):
        legs = {name: log_fit(fixture, threads, env) for name, env in dict(
            nofactor={"XHDFE_REDUCED_PCG_JOINT": "0"}, notier={"XHDFE_REDUCED_PCG": "0"},
            stands={"XHDFE_TEST_REDUCED_PCG_JOINT": "force"}, discarded={"XHDFE_TEST_REDUCED_PCG_JOINT": discard},
            declined={"XHDFE_TEST_REDUCED_PCG_JOINT": discard, "XHDFE_TEST_REDUCED_PCG_DECLINE": "certificate"},
        ).items()}
        index = {name: rows.get("sparse_rank", none) for name, (rows, _) in legs.items()}
        joint = {name: rows.get("reduced_pcg_joint", none) for name, (rows, _) in legs.items()}
        bits = {name: (res["b"], res["V"]) for name, (_, res) in legs.items()}
        for name in legs:
            print(f"log, {threads} threads, {name}: sparse_rank " +
                  "{attempts}/{accepted}/{rejected}/{used} {detail}".format(**index[name]) + ", joint " +
                  "{attempts}/{accepted}/{rejected}/{used} {detail}".format(**joint[name]))
        where = f", {threads} threads: "
        got, ref = index["discarded"], index["nofactor"]
        extra = got["attempts"] - ref["attempts"]  # what the discarded attempt took of the index
        check(bits["discarded"] == bits["nofactor"] and legs["discarded"][1]["tier_status"] == 1,
              "8" + where + "the bits of the fit without the factor, and the tier published")
        check(extra >= 1 and joint["discarded"]["rejected"] == 1 and not joint["discarded"]["used"],
              "8" + where + "the discarded attempt took the index and the factor is not used")
        if negative:
            check(got["accepted"] == ref["accepted"] + extra and got["rejected"] == ref["rejected"],
                  "8" + where + "before package G the discarded attempt's acceptances stay")
        else:
            check(got["accepted"] == ref["accepted"] and got["rejected"] == ref["rejected"] + extra and
                  got["detail"] == "memory" and got["fallback"] == 6,
                  "8" + where + "the discarded attempt's acceptances leave, one rejection each")
        check(got["used"] == ref["used"] == 1 and got["effective"] == ref["effective"],
              "8" + where + "the repetition's use and effective value stay")
        check(joint["stands"]["used"] == 1 and index["stands"]["accepted"] == index["stands"]["attempts"] >= 1 and
              index["stands"]["rejected"] == 0, "9" + where + "an attempt that stands keeps its acceptances")
        got, ref = index["declined"], index["notier"]
        check(bits["declined"] == bits["notier"] and legs["declined"][1]["tier_status"] == 2,
              "10" + where + "the bits of the fit without the tier")
        check(got["accepted"] == ref["accepted"] and got["used"] == ref["used"] and
              got["effective"] == ref["effective"] and got["rejected"] == got["attempts"] - got["accepted"] and
              got["rejected"] >= 2, "10" + where + "nothing of either attempt stays accepted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--log-fixture")
    ap.add_argument("--log-negative-control", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker_main(a.module)
        return 0
    if not a.module and not a.log_fixture:
        ap.error("give --module, --log-fixture or both")
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)
            print("FAIL", msg)

    if a.module:
        factor_cases(a, check)
    if a.log_fixture:
        log_cases(a.log_fixture, a.log_negative_control, check)
    print(f"S1_JOINT_ADAPTER_CONTRACT {'PASS' if not fails else 'FAIL'} {len(fails)} failures")
    return 1 if fails else 0


def factor_cases(a, check):
    """Cases 1 to 7."""
    off, _ = fit(a.module, {"XHDFE_REDUCED_PCG_JOINT": "0"})
    on, trace_on = fit(a.module, {})
    check(on["rpcg"] == 1 and "event=joint " in trace_on and
          ("decision=built" in trace_on or "decision=reused" in trace_on),
          "1: the joint factor is used by default on the chain")
    check(within_contract(off, on), "1: S1 on against off within the precision contract")
    print(f"off: {off['iterations']} iterations; on: {on['iterations']} iterations; fine factor {on['fine_used']}")

    check(on["fine_used"] > 1, "the design must take the finer blocks (the coarse repetition is exercised)")
    one, _ = fit(a.module, {"XHDFE_REDUCED_PCG_JOINT": "1"})
    check(one["coef"] == on["coef"] and one["cov"] == on["cov"], "5: nothing and 1 give the same bits")

    ref6, _ = fit(a.module, {"XHDFE_REDUCED_PCG_JOINT": "0", "XHDFE_TEST_REDUCED_PCG_DECLINE": "fine_memory"})
    r6, trace6 = fit(a.module, {"XHDFE_TEST_REDUCED_PCG_DECLINE": "fine_memory",
                                "XHDFE_TEST_REDUCED_PCG_JOINT": "second_engine_fail"})
    check(r6["coef"] == ref6["coef"] and r6["cov"] == ref6["cov"] and r6["rpcg"] == ref6["rpcg"],
          "6: without the second engine the coarse repetition gives the bits of the repetition without S1")
    check("fine_retry=1" in trace6 and "transient=1" in trace6, "6: the coarse repetition ran, marked transient")

    r7, trace7 = fit(a.module, {"XHDFE_TEST_REDUCED_PCG_JOINT": "force,fail:restart,fine_alloc_once"})
    check(r7["coef"] == off["coef"] and r7["cov"] == off["cov"], "7: the repetition without S1 gives the bits without S1")
    check("apply_fine_alloc_failed=1" in trace7 and "event=joint_retry transient=1" in trace7,
          "7: the finer blocks failed in the discarded attempt and the repetition stays transient")

    mem, trace = fit(a.module, {"XHDFE_TEST_REDUCED_PCG_JOINT": "memory_after_build"})
    check(mem["coef"] == off["coef"] and mem["cov"] == off["cov"], "2: a memory decline after Built gives the bits without S1")
    check("event=joint_discarded reason=memory" in trace and "event=joint_retry transient=1" in trace,
          "2: discarded for memory, repeated without S1, transient")
    check("fine_retry=1" not in trace, "2: no repetition on the coarse blocks with the factor built")

    with tempfile.TemporaryDirectory() as tmp:
        cache = str(Path(tmp) / "joint.absorption_cache")
        C = {"XHDFE_ABSORPTION_CACHE": cache, "XHDFE_ABSORPTION_CACHE_MODE": "auto"}
        c1, _ = fit(a.module, dict(C, XHDFE_REDUCED_PCG_JOINT="0"))
        check(not c1["cache_hit"] and stamp(cache) is not None, "4: without S1 the first fit writes")
        c2, _ = fit(a.module, C)
        check(not c2["cache_hit"] and c2["coef"] == on["coef"], "4: with S1 the entry without S1 is not read")
        c3, _ = fit(a.module, C)
        check(c3["cache_hit"] and c3["coef"] == on["coef"], "4: with S1 its own entry is read")
        before = stamp(cache)
        c4, trace = fit(a.module, dict(C, XHDFE_TEST_REDUCED_PCG_JOINT="count_fail"))
        check(c4["coef"] == off["coef"] and c4["cov"] == off["cov"], "3: a failed count gives the bits without S1")
        check("transient=1" in trace and stamp(cache) == before, "3: transient, and no cache entry written")
        c5, _ = fit(a.module, C)
        check(c5["cache_hit"] and c5["coef"] == on["coef"], "4: the entry with S1 survives the transient fit")


if __name__ == "__main__":
    sys.exit(main())
