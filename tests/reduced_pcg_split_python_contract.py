#!/usr/bin/env python3
"""Package H (15dec2026): reduced_pcg_split, the experimental short-effect operator of the CPU reduced-system tier,
as a request of the Python regressor (Stata's reducedpcgsplit(); R has the same argument). Offline; synthetic data.

The design is the split mode of tests/stata/optimisation_diagnostics.do (19 200 rows; worker, firm of 96 levels and
year of 12; four regressors; one thread; the tier on and its joint factor off), where the operator acts. One fresh
process per fit, every XHDFE_ variable of the caller removed:
  - None, the default, is off (no XHDFE_REDUCED_PCG_SPLIT): the bits of False;
  - True acts (the tier's trace, XHDFE_REDUCED_PCG_TRACE=1, says split=used) and stays within the precision of the
    mode against False: coefficients 1e-9 max(1, |b|), covariance 1e-8 sqrt(V_jj V_kk);
  - any other value raises TypeError.

    python3 -B tests/reduced_pcg_split_python_contract.py --module CPU.so

Exit 0 PASS, 1 FAIL.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys


def load(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def child(spec):
    import numpy as np
    c = json.loads(spec)
    core = load(c["module"])
    i = np.arange(19200)
    worker = i // 12
    visit = i % 12
    year = (visit + worker) % 12
    firm = (worker + (1 + worker // 96) * (visit >= 6)) % 96
    rng = np.random.default_rng(20261215)
    X = rng.normal(size=(i.size, 4))
    y = X @ np.array([1.0, -0.5, 0.75, 0.25]) + np.sin(worker) + np.cos(firm) + year / 10 + rng.normal(size=i.size)
    kwargs = dict(num_threads=1, tolerance_mode="reghdfe-comparable", reduced_pcg=True, reduced_pcg_joint=False)
    if c["split"] is not None:
        kwargs["reduced_pcg_split"] = c["split"]
    model = core.HdfeRegressor(**kwargs)
    model.fit(y, X, [worker.astype(np.int32), firm.astype(np.int32), year.astype(np.int32)])
    print("RESULT " + json.dumps(dict(b=[float.hex(float(v)) for v in np.asarray(model.coef_)],
                                      V=[float.hex(float(v)) for v in np.asarray(model.covariance_).ravel()],
                                      status=str(model.reduced_pcg_status_))), flush=True)


def run(module, split, trace=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(XHDFE_GPU_BACKEND="cpu", OMP_WAIT_POLICY="passive")
    if trace:
        env["XHDFE_REDUCED_PCG_TRACE"] = "1"
    spec = json.dumps(dict(module=module, split=split))
    p = subprocess.run([sys.executable, "-I", "-B", __file__, "--child", spec], capture_output=True, text=True, env=env)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
    if p.returncode != 0 or line is None:
        raise RuntimeError(f"child split={split} failed ({p.returncode}): {p.stderr[-2000:]}")
    out = json.loads(line[7:])
    out["stderr"] = p.stderr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module")
    ap.add_argument("--child")
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return 0
    module = os.path.abspath(a.module)
    failures = []
    core = load(module)
    for bad in ("on", 1, 1.0, [True]):
        try:
            core.HdfeRegressor(reduced_pcg_split=bad)
        except TypeError:
            continue
        failures.append(f"reduced_pcg_split={bad!r} accepted")
    for good in (None, True, False):
        core.HdfeRegressor(reduced_pcg_split=good)
    default, off, on = run(module, None), run(module, False), run(module, True, trace=True)
    if default["b"] != off["b"] or default["V"] != off["V"]:
        failures.append("None is not the fit of False")
    used = [l for l in on["stderr"].splitlines() if "split=used" in l]
    print(f"True: status {on['status']}; trace lines with split=used: {len(used)}")
    if not used:
        failures.append("True: the trace does not say split=used")
    import numpy as np
    b_on, b_off = (np.array([float.fromhex(v) for v in r["b"]]) for r in (on, off))
    V_on, V_off = (np.array([float.fromhex(v) for v in r["V"]]).reshape(b_on.size, b_on.size) for r in (on, off))
    db = float(np.max(np.abs(b_on - b_off) / np.maximum(1.0, np.abs(b_off))))
    scale = np.sqrt(np.outer(np.diag(V_off), np.diag(V_off)))
    dV = float(np.max(np.abs(V_on - V_off) / scale))
    print(f"True against False: b {db:.2e} (limit 1e-9), V {dV:.2e} (limit 1e-8); same bits {b_on.tobytes() == b_off.tobytes()}")
    if not (db <= 1e-9 and dV <= 1e-8):
        failures.append(f"True outside the precision of the mode: b {db:.2e}, V {dV:.2e}")
    for f in failures:
        print("FAIL", f)
    print("REDUCED_PCG_SPLIT_PYTHON_CONTRACT " + ("PASS" if not failures else "FAIL"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
