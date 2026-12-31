#!/usr/bin/env python3
"""slopesolver(auto) (G7 stage 3): trajectory, budget and hand-over of the CPU sweeps' one network attempt.

Three CPU modules, each in a child process of its own: --module (the candidate), --hooks-module (the same sources built
with -DXHDFE_SLOPE_AUTO_TEST_HOOKS=ON, whose _slope_auto_test_hooks() reaches what a small panel and the rule cannot)
and --frozen-module (the reference build, without slopesolver(auto)). The panels are generated here with the
benchmark's DGP (Kyle Butts' fixest_benchmarks, as vendored by pyfixest: ten periods per worker, 23 workers per firm;
"difficult": firm = row mod F; "simple": firm drawn at random): absorb(worker period firm##c.z), one regressor, at
100 000 rows (the plain loop), 199 990 rows (the plain loop, just below the 200 000-row boundary) and 200 000 rows (the
accelerated loop), the last two with 869 firms (870, a multiple of the 10 periods, would nest each firm in one period),
24 threads, tol 1e-8, reghdfe-comparable.

  identity    off: the candidate equals the frozen module bit for bit (coef, covariance, residuals, sample,
              iterations, convergence and certificate);
  natural     auto on the product: when the trigger fires and the network accepts, the result equals slopesolver(schur)
              at entry bit for bit, iterations included; when it does not fire, it equals off; the diagnostics agree;
              the simple design never fires (status not_triggered); a two-way cluster fit consumes the scores;
  four        (25dec2026) the four-effect form, absorb(worker period firm##c.z firm#c.z2), follows the same rule on the CPU;
              with z2 nearly constant in one firm the attempt declines (nearly_constant_slope) and the sweeps go on, with the bits of off;
  at rest     the hooks module with its controls at rest equals the product on the same fits;
  declined    forced at the first reading with k >= 25 of phase 1 (plain and accelerated loops): a decline before
              assembly, after assembly, after 20 iterations, from a worker's std::bad_alloc in the assembly and from a
              std::logic_error of the network (network_error); auto equals off bit for bit, iterations included, with
              the reason and J reported apart;
  second      a second dispatch in the same fit, its result published (after an accepted attempt, a declined one,
              none): status, used and reason describe the published result, the attempt's record stays the first's;
  explicit    schur explicit with a worker's std::bad_alloc or the network's std::logic_error: an error of the fit
              (MemoryError, RuntimeError), and the next fit of the same process runs;
  observer    the test observer (record=1, the trigger kept closed): readings on both loops, sqrt(d1sq) only in the
              accelerated one, the bits of off;
  budget     maxiter one below, at and one above the iterations off needs, with a decline after 20 iterations: auto
              behaves as off at each (the same failure below, the same bits at and above);
  accelerated the same hand-over accepted in the accelerated loop: equals schur at entry;
  refinement  the trigger armed from phase 2 only: accepted (equals schur; trigger phase 2, P = phase 1 + k) and
              declined (equals off through the end); armed never: the fit reaches the refinement and equals off;
  genuine     maxiter 80: off fails within the budget, and so does auto, with off's refusal word for word (a refused
              fit resets the solver's diagnostics, so this shows the same refusal, not the attempt); and a firm whose
              z is nearly constant, in the plain loop (100 000 rows) and in the accelerated loop (200 000 rows): since
              C1 (8dec2026) its slope is eliminated with zeros in the effective variable, so the network never
              declines for the rank: auto accepts within the release's contract of off (b 1e-9, V 1e-8, off's
              df_a), or declines for another reason with off's bits; off itself is the frozen module's;
  explicit    schur and direct: the candidate equals the frozen module bit for bit and in the existing diagnostics;
  vetoes      weights (a vector of ones), xhdfe-fast, saved effects, a forced method and an explicit criterion:
              ineligible with their reasons and the bits of off;
  ordinary    a fit without slopes, comparable and fast: the candidate equals the frozen module bit for bit.

    python3 -B slope_auto_contract.py --module <..so> --hooks-module <..so> --frozen-module <..so> --output <new json>

Every check is recorded; the run exits 1 if any failed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np

ARRAYS = ("coef_", "covariance_", "residuals_", "sample_index_")
SCALARS = ("num_iterations_", "converged_", "precision_certified_", "nobs_", "df_a_", "df_resid_",
           "slope_accuracy_retry_stages_", "slope_accuracy_retry_iterations_", "reduced_pcg_reason_")
DIAGNOSTICS = ("request", "source", "used", "status", "reason", "discarded_iters", "scores_used", "csr_owner_used",
               "tried", "network_iters", "trigger_phase", "trigger_iter", "trigger_phase_iter")
OLD_DIAGNOSTICS = DIAGNOSTICS[:8]
HOOKS_AT_REST = dict(fire_at=0, first_phase=1, decline_stage=0, decline_iterations=0, second_dispatch=0, record=0)


# ------------------------------------------------------------------------------------------------ panels
def panel(kind, n, seed, firms=None):
    """The benchmark DGP (dgp_functions.base_dgp, k = 1): z is the second regressor of that design. firms overrides
    its count of firms: with 10 periods a count that is a multiple of 10 nests every firm in one period and the
    "difficult" design converges in a few iterations (870 at 200 000 rows), so the boundary panels take 869.
    "difficult_rank" is "difficult" with z = 1 + 2^-22 u (u = +-1) on the rows of firm 0: that slope is eliminated
    (css <= 1e-12 szz), and since C1 every route receives zeros there (no single_slope_rank_mismatch)."""
    rng = np.random.default_rng(seed)
    nb_year = 10
    nb_indiv = round(n / nb_year)
    nb_firm = round(nb_indiv / 23) if firms is None else firms
    rows = nb_indiv * nb_year
    worker = np.repeat(np.arange(nb_indiv), nb_year)
    period = np.tile(np.arange(nb_year), nb_indiv)
    if kind == "simple":
        firm = rng.integers(0, nb_firm, size=rows)
    else:
        firm = np.tile(np.arange(nb_firm), rows // nb_firm + 1)[:rows]
    x = rng.standard_normal((rows, 2))
    y = (x[:, 0] + rng.standard_normal(nb_firm)[firm] + rng.standard_normal(nb_indiv)[worker]
         + rng.standard_normal(nb_year)[period] + rng.standard_normal(rows))
    z = np.ascontiguousarray(x[:, 1])
    if kind == "difficult_rank":
        near = firm == 0
        z[near] = 1.0 + np.ldexp(rng.choice([-1.0, 1.0], int(near.sum())), -22)
    return dict(worker=worker.astype(np.int32), period=period.astype(np.int32), firm=firm.astype(np.int32),
                z=z, X=np.asfortranarray(x[:, :1]), y=y)


PANELS = {
    "simple_100k": ("simple", 100000, 20261206),
    "difficult_100k": ("difficult", 100000, 20261207),
    "difficult_100k_rank": ("difficult_rank", 100000, 20261207),
    "difficult_199990": ("difficult", 199990, 20261208, 869),
    "difficult_200k": ("difficult", 200000, 20261209, 869),
    "difficult_200k_rank": ("difficult_rank", 200000, 20261209, 869),
    "difficult_20k": ("difficult", 20000, 20261210),
}


# ------------------------------------------------------------------------------------------------ child process
def run_child(module_path, cases_path, out_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module_path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    assert Path(native.__file__).resolve() == Path(module_path).resolve()
    cases = json.loads(Path(cases_path).read_text())
    cache = {}

    def data(name):
        if name not in cache:
            cache[name] = panel(*PANELS[name])
        return cache[name]

    def one(case):
        p = data(case["panel"])
        opts = dict(se_type="unadjusted", num_threads=24, tol=1e-8, max_iter=100000,
                    tolerance_mode="reghdfe-comparable", absorption_method="auto", reduced_pcg=True,
                    reduced_pcg_cuda=False, slope_solver=case["solver"])
        opts.update(case.get("options", {}))
        if opts["se_type"] == "cluster":
            opts.update(ssc_k_adj=False, ssc_g_adj=True, ssc_g_df="conventional")
        if case["solver"] is None:
            opts.pop("slope_solver")
        if "hooks" in case:
            native._slope_auto_test_hooks(**case["hooks"])
        fes = [p["worker"], p["period"], p["firm"]]
        slopes = [dict(fe_index=2, include_intercept=True, values=p["z"])]
        kw = {}
        shape = case.get("shape", "single")
        if shape.startswith("four"):
            fes = fes + [p["firm"].copy()]
            z2 = p["z"] ** 2
            if shape == "four_near":
                near = p["firm"] == 0
                z2[near] = 1.0 + np.ldexp(np.random.default_rng(1).choice([-1.0, 1.0], int(near.sum())), -22)
            slopes = slopes + [dict(fe_index=3, include_intercept=False, values=z2)]
        elif shape == "none":
            slopes = None
        if case.get("weights"):
            kw["weights"] = np.ones_like(p["y"])
        if case.get("clusters"):
            kw["clusters"] = [p["worker"], p["firm"]]
        start = time.perf_counter()
        row = dict(name=case["name"], ok=True)
        try:
            m = native.HdfeRegressor(**opts)
            m.fit(p["y"], p["X"], fes=fes, slopes=slopes, **kw)
            # Each array by its shape, type and the SHA-256 of its bytes: equal digests, equal bits.
            for k in ARRAYS:
                a = np.ascontiguousarray(np.asarray(getattr(m, k)))
                row[k] = (list(a.shape), str(a.dtype), hashlib.sha256(a.tobytes()).hexdigest())
            row["coef_values"] = np.asarray(m.coef_).tolist()
            row["cov_values"] = np.asarray(m.covariance_).tolist()
            row.update({k: getattr(m, k) for k in SCALARS})
            if hasattr(m, "slope_solver_tried_"):
                row["diag"] = {k: getattr(m, "slope_solver_" + k + "_") for k in DIAGNOSTICS}
            else:
                row["diag"] = {k: getattr(m, "slope_solver_" + k + "_") for k in OLD_DIAGNOSTICS}
            if case.get("hooks", {}).get("record"):
                readings = native._slope_auto_test_readings()
                row["readings"] = dict(count=len(readings), phases=sorted({r[0] for r in readings}),
                                       accelerated=sorted({r[2] for r in readings}),
                                       defect_nan=sorted({bool(np.isnan(r[5])) for r in readings}),
                                       u_finite=bool(all(np.isfinite(r[4]) for r in readings)),
                                       iters_rise=bool(all(a[1] < b[1] for a, b in zip(readings, readings[1:])
                                                           if a[0] == b[0])))
        except Exception as exc:  # the outcome is compared between arms
            row.update(ok=False, error=f"{type(exc).__name__}: {exc}")
            try:  # the slope solver's diagnostics, where a refused fit leaves them readable
                row["diag"] = {k: getattr(m, "slope_solver_" + k + "_") for k in DIAGNOSTICS}
            except Exception:
                pass
        finally:
            if "hooks" in case:
                native._slope_auto_test_hooks(**HOOKS_AT_REST)
        row["seconds"] = time.perf_counter() - start
        return row

    results = {}
    for case in cases:
        if case.get("kind") == "budget":
            # The off fit gives S, the iterations off needs; then off and auto at S - 1, S and S + 1.
            base = one(dict(case, name=case["name"] + "/off_full", solver="off", hooks=HOOKS_AT_REST))
            results[base["name"]] = base
            s = int(base["num_iterations_"])
            for delta in (-1, 0, 1):
                for solver in ("off", "auto"):
                    sub = dict(case, name=f"{case['name']}/{solver}_{delta:+d}", solver=solver,
                               options=dict(case.get("options", {}), max_iter=s + delta))
                    if solver == "off":
                        sub["hooks"] = HOOKS_AT_REST
                    results[sub["name"]] = one(sub)
            continue
        results[case["name"]] = one(case)
    with open(out_path, "wb") as handle:
        pickle.dump(results, handle)


# ------------------------------------------------------------------------------------------------ parent
class Checks:
    def __init__(self):
        self.rows, self.failures = [], []

    def __call__(self, name, ok, **detail):
        ok = bool(ok)
        self.rows.append(dict(check=name, ok=ok, **detail))
        if not ok:
            self.failures.append(name)
        return ok


def same_bits(a, b):
    if not (a["ok"] and b["ok"]):
        return False
    return all(a[k] == b[k] for k in (*ARRAYS, "num_iterations_", "converged_", "precision_certified_", "nobs_",
                                      "df_a_"))


def same_outcome(a, b):
    """The same bits, or the same failure."""
    if a["ok"] != b["ok"]:
        return False
    return same_bits(a, b) if a["ok"] else a["error"] == b["error"]


def child_cases():
    product, hooks, frozen = [], [], []
    rest = HOOKS_AT_REST
    for p in ("difficult_100k", "difficult_199990", "difficult_200k"):
        for solver in ("off", "auto", "schur"):
            product.append(dict(name=f"{p}/{solver}", panel=p, solver=solver))
        for solver in ("off", "schur", "direct"):
            frozen.append(dict(name=f"{p}/{solver}", panel=p, solver=solver))
        product.append(dict(name=f"{p}/direct", panel=p, solver="direct"))
    product += [dict(name="simple_100k/off", panel="simple_100k", solver="off"),
                dict(name="simple_100k/auto", panel="simple_100k", solver="auto")]
    for solver in ("auto", "schur"):
        product.append(dict(name=f"difficult_100k/cluster_{solver}", panel="difficult_100k", solver=solver,
                            clusters=True, options=dict(se_type="cluster")))
    for solver in ("off", "auto"):
        product.append(dict(name=f"difficult_100k/maxiter80_{solver}", panel="difficult_100k", solver=solver,
                            options=dict(max_iter=80)))
        product.append(dict(name=f"difficult_100k_rank/{solver}", panel="difficult_100k_rank", solver=solver))
        product.append(dict(name=f"difficult_200k_rank/{solver}", panel="difficult_200k_rank", solver=solver))
    frozen.append(dict(name="difficult_100k_rank/off", panel="difficult_100k_rank", solver="off"))
    frozen.append(dict(name="difficult_200k_rank/off", panel="difficult_200k_rank", solver="off"))
    for solver in ("off", "auto", "schur"):
        for p in ("difficult_100k", "simple_100k"):
            product.append(dict(name=f"{p}_four/{solver}", panel=p, solver=solver, shape="four"))
        product.append(dict(name=f"difficult_20k_four_near/{solver}", panel="difficult_20k", solver=solver, shape="four_near"))
    # Vetoes on the small difficult panel, each against off with the same options.
    vetoes = {"weights": dict(weights=True),
              "fast": dict(options=dict(tolerance_mode="xhdfe-fast")), "savefe": dict(options=dict(retain_fes=True)),
              "method": dict(options=dict(absorption_method="gauss-seidel")),
              "criterion": dict(options=dict(convergence="reghdfe"))}
    for name, extra in vetoes.items():
        for solver in ("auto", "off"):
            product.append(dict(name=f"veto/{name}/{solver}", panel="difficult_20k", solver=solver, **extra))
    for mode in ("reghdfe-comparable", "xhdfe-fast"):
        for target in (product, frozen):
            target.append(dict(name=f"ordinary/{mode}", panel="difficult_100k", solver=None, shape="none",
                               options=dict(tolerance_mode=mode)))
    frozen.append(dict(name="simple_100k/off", panel="simple_100k", solver="off"))
    # The hooks module: at rest, the forced hand-overs, the budget, the refinement.
    for solver in ("off", "auto", "schur"):
        hooks.append(dict(name=f"difficult_100k/{solver}", panel="difficult_100k", solver=solver, hooks=rest))
        hooks.append(dict(name=f"difficult_200k/{solver}", panel="difficult_200k", solver=solver, hooks=rest))
    for p in ("difficult_100k", "difficult_200k"):
        for stage, j in ((1, 0), (2, 0), (3, 20), (4, 0), (5, 0)):
            hooks.append(dict(name=f"{p}/decline_{stage}", panel=p, solver="auto",
                              hooks=dict(rest, fire_at=25, decline_stage=stage, decline_iterations=j)))
        hooks.append(dict(name=f"{p}/forced_accept", panel=p, solver="auto", hooks=dict(rest, fire_at=25)))
    # A second dispatch in the same fit, its result published: after an accepted attempt, a declined one, none.
    hooks.append(dict(name="simple_100k/off", panel="simple_100k", solver="off", hooks=rest))
    hooks.append(dict(name="difficult_100k/second_accept", panel="difficult_100k", solver="auto",
                      hooks=dict(rest, second_dispatch=1)))
    hooks.append(dict(name="difficult_100k/second_decline", panel="difficult_100k", solver="auto",
                      hooks=dict(rest, fire_at=25, decline_stage=3, decline_iterations=20, second_dispatch=1)))
    hooks.append(dict(name="simple_100k/second_untriggered", panel="simple_100k", solver="auto",
                      hooks=dict(rest, second_dispatch=1)))
    # The explicit modes: an exception of a worker (std::bad_alloc in the assembly) or of the network
    # (std::logic_error) is an error of the fit, not the end of the process; the next fit runs.
    for stage in (4, 5):
        hooks.append(dict(name=f"difficult_100k/explicit_schur_stage_{stage}", panel="difficult_100k", solver="schur",
                          hooks=dict(rest, decline_stage=stage)))
    hooks.append(dict(name="difficult_100k/explicit_schur_after", panel="difficult_100k", solver="schur", hooks=rest))
    hooks.append(dict(kind="budget", name="budget/difficult_100k", panel="difficult_100k",
                      hooks=dict(rest, fire_at=25, decline_stage=3, decline_iterations=20)))
    hooks.append(dict(name="difficult_100k/refine_accept", panel="difficult_100k", solver="auto",
                      hooks=dict(rest, first_phase=2)))
    hooks.append(dict(name="difficult_100k/refine_decline", panel="difficult_100k", solver="auto",
                      hooks=dict(rest, first_phase=2, decline_stage=3, decline_iterations=20)))
    hooks.append(dict(name="difficult_100k/never", panel="difficult_100k", solver="auto",
                      hooks=dict(rest, first_phase=99)))
    # The test observer (Emenda 1, point 4): readings on both loops, bits untouched.
    for p in ("difficult_100k", "difficult_200k"):
        hooks.append(dict(name=f"{p}/observer", panel=p, solver="auto", hooks=dict(rest, first_phase=99, record=1)))
    return product, hooks, frozen


def spawn(module, cases, folder, label):
    cases_path = folder / f"casos_{label}.json"
    out_path = folder / f"resultados_{label}.pkl"
    cases_path.write_text(json.dumps(cases, indent=1))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_"))}
    start = time.time()
    subprocess.run([sys.executable, "-B", __file__, "--child", str(module), str(cases_path), str(out_path)],
                   env=env, check=True)
    with open(out_path, "rb") as handle:
        results = pickle.load(handle)
    return results, time.time() - start


def compare(product, hooks, frozen, check):
    summary = {}
    d = lambda row: row.get("diag", {})
    # identity of off and of the explicit modes against the frozen module
    for p in ("difficult_100k", "difficult_199990", "difficult_200k"):
        for solver in ("off", "schur", "direct"):
            a, b = product[f"{p}/{solver}"], frozen[f"{p}/{solver}"]
            candidate_diag, frozen_diag = d(a), d(b)
            fields = DIAGNOSTICS if "tried" in frozen_diag else OLD_DIAGNOSTICS
            diagnostics_match = (set(candidate_diag) == set(DIAGNOSTICS) and
                                 set(frozen_diag) == set(fields) and
                                 all(candidate_diag[k] == frozen_diag[k] for k in fields))
            check(f"identity/{p}/{solver}", same_outcome(a, b) and diagnostics_match,
                  iterations=a.get("num_iterations_"), status=candidate_diag.get("status"),
                  reason=candidate_diag.get("reason"), frozen_diagnostics=len(frozen_diag))
    check("identity/simple_100k/off", same_outcome(product["simple_100k/off"], frozen["simple_100k/off"]))
    for mode in ("reghdfe-comparable", "xhdfe-fast"):
        check(f"identity/ordinary/{mode}", same_outcome(product[f"ordinary/{mode}"], frozen[f"ordinary/{mode}"]))
    # natural auto on the product
    for p in ("difficult_100k", "difficult_199990", "difficult_200k", "difficult_100k_four", "simple_100k_four"):
        a, off, schur = product[f"{p}/auto"], product[f"{p}/off"], product[f"{p}/schur"]
        diag = d(a)
        fired = diag["trigger_phase"] > 0
        if diag["status"] == "accepted":
            ok = (same_bits(a, schur) and diag["used"] == "schur" and diag["tried"] == "schur" and
                  diag["network_iters"] == schur["num_iterations_"] and diag["discarded_iters"] == diag["trigger_iter"]
                  and fired and a["reduced_pcg_reason_"] == "separate_mixed_network")
        elif diag["status"] == "not_triggered":
            ok = same_bits(a, off) and not fired and diag["tried"] == "none"
        else:  # declined
            ok = same_bits(a, off) and fired and diag["tried"] == "schur"
        check(f"natural/{p}", ok and diag["request"] == "auto" and diag["source"] == "option", **diag,
              iterations=a.get("num_iterations_"), off_iterations=off.get("num_iterations_"))
        summary[f"natural/{p}"] = dict(diag, seconds_auto=a["seconds"], seconds_off=off["seconds"],
                                       seconds_schur=schur["seconds"], off_iterations=off["num_iterations_"])
    check("natural/four_accepted", d(product["difficult_100k_four/auto"])["status"] == "accepted",
          **d(product["difficult_100k_four/auto"]))
    a, off = product["difficult_20k_four_near/auto"], product["difficult_20k_four_near/off"]
    check("natural/four_near", same_bits(a, off) and d(a)["status"] == "declined" and d(a)["reason"] == "nearly_constant_slope", **d(a))
    a = product["simple_100k/auto"]
    check("natural/simple_100k", same_bits(a, product["simple_100k/off"]) and d(a)["status"] == "not_triggered" and
          d(a)["reason"] == "not_triggered" and d(a)["trigger_phase"] == 0, **d(a))
    # Two-way clusters by worker and firm: the network's captured scores serve the covariance in both arms.
    a, schur = product["difficult_100k/cluster_auto"], product["difficult_100k/cluster_schur"]
    check("natural/cluster", same_bits(a, schur) and d(a)["status"] == "accepted" and
          d(a)["scores_used"] and d(schur)["scores_used"], **d(a), schur_scores_used=d(schur)["scores_used"])
    # genuine declines on the product: a budget too short for the network (both fits then fail as off does); and a
    # firm whose nearly constant z has its slope eliminated, which since C1 every route receives as zeros, so the
    # network never declines for the rank (accepted within the release's contract of off, or another reason with
    # off's bits)
    a, off = product["difficult_100k/maxiter80_auto"], product["difficult_100k/maxiter80_off"]
    check("genuine/maxiter80", same_outcome(a, off) and (not a["ok"] or d(a)["status"] == "declined"),
          auto_ok=a["ok"], off_ok=off["ok"], diag=d(a), error=a.get("error"))
    summary["genuine/maxiter80"] = dict(auto_ok=a["ok"], off_ok=off["ok"], error=a.get("error"), diag=d(a))

    def within_contract(a, ref):
        b, b_ref = np.asarray(a["coef_values"]), np.asarray(ref["coef_values"])
        v, v_ref = np.asarray(a["cov_values"]), np.asarray(ref["cov_values"])
        se = np.sqrt(np.diag(v_ref))
        return (b.shape == b_ref.shape and v.shape == v_ref.shape and a["df_a_"] == ref["df_a_"] and
                float(np.max(np.abs(b - b_ref) / np.maximum(1.0, np.abs(b_ref)))) <= 1e-9 and
                float(np.max(np.abs(v - v_ref) / np.outer(se, se))) <= 1e-8)

    for p, label in (("difficult_100k_rank", "rank_mismatch"), ("difficult_200k_rank", "rank_mismatch_accelerated")):
        a, off = product[f"{p}/auto"], product[f"{p}/off"]
        diag = d(a)
        if a["ok"] and diag["status"] == "accepted":
            outcome = off["ok"] and within_contract(a, off)
        else:
            outcome = same_bits(a, off)
        check(f"genuine/{label}", outcome and diag["reason"] != "single_slope_rank_mismatch" and
              same_outcome(off, frozen[f"{p}/off"]), **diag,
              iterations=a.get("num_iterations_"), off_iterations=off.get("num_iterations_"))
        summary[f"genuine/{label}"] = dict(diag, seconds_auto=a["seconds"], seconds_off=off["seconds"],
                                           off_iterations=off.get("num_iterations_"))
    # vetoes
    reasons = {"weights": "weights", "fast": "tolerance_mode", "savefe": "savefe",
               "method": "method", "criterion": "criterion"}
    for name, reason in reasons.items():
        a, off = product[f"veto/{name}/auto"], product[f"veto/{name}/off"]
        check(f"veto/{name}", a["ok"] and same_bits(a, off) and d(a)["status"] == "ineligible" and
              d(a)["reason"] == reason and d(a)["trigger_phase"] == 0, status=d(a).get("status"),
              reason=d(a).get("reason"), error=a.get("error"))
    # the hooks module at rest equals the product
    for p in ("difficult_100k", "difficult_200k"):
        for solver in ("off", "auto", "schur"):
            check(f"at_rest/{p}/{solver}", same_outcome(hooks[f"{p}/{solver}"], product[f"{p}/{solver}"]) and
                  d(hooks[f"{p}/{solver}"]) == d(product[f"{p}/{solver}"]))
    # forced declines: auto equals off
    expected = {1: ("test_before_assembly", 0), 2: ("test_after_assembly", 0), 3: ("test_after_iterations", 20),
                4: ("memory", 0), 5: ("network_error", 0)}
    for p in ("difficult_100k", "difficult_200k"):
        off = hooks[f"{p}/off"]
        for stage, (reason, j) in expected.items():
            a = hooks[f"{p}/decline_{stage}"]
            diag = d(a)
            check(f"declined/{p}/{stage}", same_bits(a, off) and diag["status"] == "declined" and
                  diag["reason"] == reason and diag["network_iters"] == j and diag["discarded_iters"] == j and
                  diag["tried"] == "schur" and diag["used"] == "none" and diag["trigger_phase"] == 1 and
                  diag["trigger_phase_iter"] == 25 and diag["trigger_iter"] == 25,
                  **diag, iterations=a.get("num_iterations_"), off_iterations=off.get("num_iterations_"))
        a, schur = hooks[f"{p}/forced_accept"], hooks[f"{p}/schur"]
        check(f"accelerated_or_plain/{p}/forced_accept", same_bits(a, schur) and d(a)["status"] == "accepted" and
              d(a)["trigger_phase_iter"] == 25 and d(a)["discarded_iters"] == 25, **d(a))
    # a second dispatch in the same fit: status, used and reason describe the published (second) result; the record
    # of the fit's one attempt stays as the first dispatch left it
    record = ("tried", "network_iters", "discarded_iters", "csr_owner_used", "trigger_phase", "trigger_iter",
              "trigger_phase_iter")
    off = hooks["difficult_100k/off"]
    for name, single, attempt_status in (("second_accept", "difficult_100k/auto", "accepted"),
                                         ("second_decline", "difficult_100k/decline_3", "declined")):
        a, first = hooks[f"difficult_100k/{name}"], d(hooks[single])
        diag = d(a)
        check(f"second_dispatch/after_{attempt_status}", first["status"] == attempt_status and same_bits(a, off) and
              diag["status"] == "ineligible" and diag["reason"] == "auto_attempted" and diag["used"] == "none" and
              not diag["scores_used"] and first["tried"] == "schur" and
              all(diag[k] == first[k] for k in record), **diag, first=first)
        summary[f"second_dispatch/{attempt_status}"] = dict(published=diag, single_dispatch=first)
    a = hooks["simple_100k/second_untriggered"]
    diag = d(a)
    check("second_dispatch/after_not_triggered", same_bits(a, hooks["simple_100k/off"]) and
          diag["status"] == "not_triggered" and diag["reason"] == "not_triggered" and diag["used"] == "none" and
          diag["tried"] == "none" and all(diag[k] in (0, False, "none") for k in record), **diag)
    # the explicit modes: a worker's std::bad_alloc (assembly) or the network's std::logic_error is an error of the
    # fit, not the end of the process; the next fit of the same process runs
    a = hooks["difficult_100k/explicit_schur_stage_4"]
    check("explicit/worker_bad_alloc_is_a_fit_error", not a["ok"] and a["error"].startswith("MemoryError"),
          error=a.get("error"))
    a = hooks["difficult_100k/explicit_schur_stage_5"]
    check("explicit/network_error_is_a_fit_error", not a["ok"] and "test network error" in a["error"],
          error=a.get("error"))
    check("explicit/process_goes_on",
          same_bits(hooks["difficult_100k/explicit_schur_after"], hooks["difficult_100k/schur"]) and
          d(hooks["difficult_100k/explicit_schur_after"]) == d(hooks["difficult_100k/schur"]))
    # the test observer: one reading per convergence check of every phase, sqrt(d1sq) in the accelerated loop only
    for p, accelerated in (("difficult_100k", 0), ("difficult_200k", 1)):
        a = hooks[f"{p}/observer"]
        r = a.get("readings", {})
        check(f"observer/{p}", same_bits(a, hooks[f"{p}/off"]) and r.get("count", 0) > 0 and
              r.get("accelerated") == [accelerated] and r.get("defect_nan") == [not accelerated] and
              r.get("u_finite") and r.get("iters_rise") and r.get("phases", [])[:1] == [1], **r)
    # budget
    s = int(hooks["budget/difficult_100k/off_full"]["num_iterations_"])
    for delta in (-1, 0, 1):
        a, off = hooks[f"budget/difficult_100k/auto_{delta:+d}"], hooks[f"budget/difficult_100k/off_{delta:+d}"]
        check(f"budget/maxiter_S{delta:+d}", same_outcome(a, off) and (a["ok"] == (delta >= 0)) and
              (not a["ok"] or (d(a)["status"] == "declined" and d(a)["network_iters"] == 20)),
              S=s, auto_ok=a["ok"], off_ok=off["ok"], error=a.get("error"), off_error=off.get("error"))
    summary["budget"] = dict(S=s)
    # refinement
    off, schur = hooks["difficult_100k/off"], hooks["difficult_100k/schur"]
    phase1 = int(off["num_iterations_"]) - int(off["slope_accuracy_retry_iterations_"])
    a = hooks["difficult_100k/refine_accept"]
    diag = d(a)
    check("refinement/accept", same_bits(a, schur) and diag["status"] == "accepted" and diag["trigger_phase"] == 2 and
          diag["trigger_iter"] == phase1 + diag["trigger_phase_iter"] and off["slope_accuracy_retry_stages_"] >= 1,
          **diag, phase1=phase1)
    a = hooks["difficult_100k/refine_decline"]
    diag = d(a)
    check("refinement/decline", same_bits(a, off) and diag["status"] == "declined" and diag["trigger_phase"] == 2 and
          diag["network_iters"] == 20 and diag["trigger_iter"] == phase1 + diag["trigger_phase_iter"], **diag)
    a = hooks["difficult_100k/never"]
    check("refinement/never_armed", same_bits(a, off) and d(a)["status"] == "not_triggered" and
          a["slope_accuracy_retry_stages_"] >= 1, **d(a))
    summary["refinement"] = dict(phase1=phase1, stages=off["slope_accuracy_retry_stages_"])
    return summary


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--child":
        run_child(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--hooks-module", type=Path, required=True)
    parser.add_argument("--frozen-module", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = args.output.parent / (args.output.stem + "_trabalho")
    folder.mkdir()
    product_cases, hooks_cases, frozen_cases = child_cases()
    product, t1 = spawn(args.module.resolve(), product_cases, folder, "produto")
    hooks, t2 = spawn(args.hooks_module.resolve(), hooks_cases, folder, "ganchos")
    frozen, t3 = spawn(args.frozen_module.resolve(), frozen_cases, folder, "congelado")
    check = Checks()
    summary = compare(product, hooks, frozen, check)
    seconds = {name: {k: round(v["seconds"], 3) for k, v in r.items()}
               for name, r in (("product", product), ("hooks", hooks), ("frozen", frozen))}
    record = dict(modules=dict(product=str(args.module), hooks=str(args.hooks_module), frozen=str(args.frozen_module)),
                  child_seconds=dict(product=t1, hooks=t2, frozen=t3), summary=summary, seconds=seconds,
                  checks=check.rows, failures=check.failures, passed=not check.failures)
    with args.output.open("x") as handle:
        json.dump(record, handle, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        handle.write("\n")
    print(f"SLOPE_AUTO_CONTRACT {'PASS' if not check.failures else 'FAIL'} {len(check.rows)} checks, "
          f"{len(check.failures)} failures")
    for name in check.failures:
        print("FAIL", name)
    sys.exit(1 if check.failures else 0)


if __name__ == "__main__":
    main()
