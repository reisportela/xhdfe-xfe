#!/usr/bin/env python3
"""Single-slope mixed network (G7): absorb(worker period firm##c.z) with slope_solver direct or schur.

Three parts, on the CPU module given with --module:
  rank    the design review's counterexample (round 7, section 2) and both sides of the
          rank threshold. With z = 1 + 2^-p u in a fully crossed panel where u, v
          and e are balanced in every cell, x = u + v and y = u + e, a firm keeps its
          slope only for p <= 19 (css > 1e-12 szz); with the slope eliminated u stays and
          b = 1/2, absorbing the centred slope gives b = 0. Since C1 (8dec2026) the fit takes
          one decision per firm and gives every route the effective slope (zeros where it is
          eliminated), so the network agrees with the sweeps and accepts in every case.
  oracle  a well-connected panel and a cyclic one built like the "difficult" benchmark
          generator (firm and period advance together, gcd(15, 10) = 5 common classes):
          an explicit oracle (worker, period and firm dummies and the firm-by-z
          interactions, SVD) for the sample, the rank, b, the residuals, df_a and every
          entry of V, unadjusted, robust, one- and two-way cluster, and the fit with the
          solver off (release contract: |db| <= 1e-9 max(1, |b|), |dV| <= 1e-8 sqrt(VjjVkk)).
  vetoes  network mode, weights (also on a ring where auto fires), saved effects, a pure slope, two slopes; and the same
          vetoes under slope_solver auto (G7 stage 3).
With a module built with the slopesolver(auto) test controls (_slope_auto_test_hooks), the oracle part adds an
auto arm whose one attempt is forced at the first reading: schur's result bit for bit and the same oracle.

  python3 -B single_slope_network_contract.py --module <py_hdfe_v11...so> --output <new json>

Every check is recorded; the run exits 1 if any failed.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

B_LIMIT = 1e-9
V_LIMIT = 1e-8
AUTO_FORCED = dict(fire_at=1, first_phase=1, decline_stage=0, decline_iterations=0)
AUTO_REST = dict(fire_at=0, first_phase=1, decline_stage=0, decline_iterations=0)
SOLVERS = ("direct", "schur")
SIGNATURE = ("coef_", "covariance_", "residuals_", "sample_index_")
DOF = ("df_a_", "df_resid_", "nobs_", "fe_num_levels_", "fe_base_levels_", "fe_base_redundant_",
       "fe_redundant_", "fe_num_coefs_")
DIAGNOSTICS = ("request", "source", "used", "status", "reason", "discarded_iters", "scores_used",
               "csr_owner_used")


def load_native(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path
    return module


class Checks:
    def __init__(self):
        self.rows, self.failures = [], []

    def __call__(self, name, ok, **detail):
        ok = bool(ok)
        self.rows.append(dict(check=name, ok=ok, **detail))
        if not ok:
            self.failures.append(name)
        return ok


def diagnostics(m):
    return {key: getattr(m, "slope_solver_" + key + "_") for key in DIAGNOSTICS}


def dof(m):
    return {key: np.asarray(getattr(m, key)).tolist() for key in DOF}


def same_bits(a, b):
    return all(np.asarray(getattr(a, k)).tobytes() == np.asarray(getattr(b, k)).tobytes() and
               np.asarray(getattr(a, k)).shape == np.asarray(getattr(b, k)).shape for k in SIGNATURE)


def contract_gap(model, coef, cov):
    """Coefficient and scaled-covariance distances of a fit to a reference."""
    b, v = np.asarray(model.coef_), np.asarray(model.covariance_)
    se = np.sqrt(np.diag(cov))
    db = float(np.max(np.abs(b - coef) / np.maximum(1.0, np.abs(coef))))
    dv = float(np.max(np.abs(v - cov) / np.outer(se, se)))
    return db, dv


def fit(native, panel, solver, *, z=None, se_type="unadjusted", clusters=None, weights=None,
        slopes=None, fes=None, hooks=None, **options):
    opts = dict(se_type=se_type, num_threads=4, tol=1e-8, max_iter=100000,
                tolerance_mode="reghdfe-comparable", absorption_method="auto", reduced_pcg=True,
                reduced_pcg_cuda=False, slope_solver=solver)
    if se_type == "cluster":
        opts.update(ssc_k_adj=False, ssc_g_adj=True, ssc_g_df="conventional")
    opts.update(options)
    m = native.HdfeRegressor(**opts)
    z = panel["z"] if z is None else z
    if hooks is not None:
        native._slope_auto_test_hooks(**hooks)
    try:
        m.fit(panel["y"], panel["X"],
              fes=fes or [panel["worker"], panel["period"], panel["firm"]],
              clusters=clusters, weights=weights,
              slopes=slopes or [dict(fe_index=2, include_intercept=True, values=z)])
    finally:
        if hooks is not None:
            native._slope_auto_test_hooks(**AUTO_REST)
    return m


# ---------------------------------------------------------------- rank contract

def crossed_panel():
    row = np.arange(288)
    k = row % 8
    u = np.where(k % 2, 1.0, -1.0)
    v = np.where((k // 2) % 2, 1.0, -1.0)
    e = np.where((k // 4) % 2, 1.0, -1.0)
    return dict(worker=(row // 72).astype(np.int32), period=((row // 24) % 3).astype(np.int32),
                firm=((row // 8) % 3).astype(np.int32), u=u, X=np.asfortranarray((u + v)[:, None]),
                y=u + e, z=None)


def rank_cases(u, firm):
    near = lambda p: 1.0 + np.ldexp(u, -p)
    return (  # name, z, the sweeps' coefficient, decline (none since C1: one decision per firm)
        ("p22", near(22), 0.5, False),
        ("p20", near(20), 0.5, False),
        ("p19", near(19), 0.0, False),
        ("p10", near(10), 0.0, False),
        ("const1", np.ones_like(u), 0.5, False),
        ("zero", np.zeros_like(u), 0.5, False),
        ("mix_decline", np.where(firm == 0, near(22), near(10)), 0.25, False),
        ("mix_accept", np.where(firm == 0, 1.0, near(10)), 0.25, False),
    )


def rank_contract(native, check):
    panel = crossed_panel()
    rows = {}
    for name, z, want, decline in rank_cases(panel["u"], panel["firm"]):
        off = fit(native, panel, "off", z=z)
        b_off = float(np.asarray(off.coef_)[0])
        check(f"rank/{name}/off", abs(b_off - want) <= B_LIMIT and
              diagnostics(off)["status"] == "off", b=b_off, want=want)
        rows[name] = dict(off=b_off)
        for solver in (*SOLVERS, "network"):
            m = fit(native, panel, solver, z=z)
            result = diagnostics(m)
            b = float(np.asarray(m.coef_)[0])
            # The decisive check first: the coefficient of the sweeps' projection.
            check(f"rank/{name}/{solver}/b", abs(b - want) <= B_LIMIT, b=b, want=want)
            if solver == "network":
                expected = ("ineligible", "single_slope_network")
            elif decline:
                expected = ("declined", "single_slope_rank_mismatch")
            else:
                expected = ("accepted", "none")
            check(f"rank/{name}/{solver}/status", (result["status"], result["reason"]) == expected,
                  status=result["status"], reason=result["reason"], expected=list(expected))
            if expected[0] == "accepted":
                check(f"rank/{name}/{solver}/method", int(m.absorption_method_used) == 9 and
                      m.precision_certified_ and result["used"] == solver,
                      method=int(m.absorption_method_used))
                db, dv = contract_gap(m, np.asarray(off.coef_), np.asarray(off.covariance_))
                check(f"rank/{name}/{solver}/contract", db <= B_LIMIT and dv <= V_LIMIT, db=db, dv=dv)
            else:
                check(f"rank/{name}/{solver}/bits", same_bits(m, off))
                check(f"rank/{name}/{solver}/discarded", result["discarded_iters"] == 0 and
                      not result["scores_used"] and not result["csr_owner_used"], **result)
            check(f"rank/{name}/{solver}/dof", dof(m) == dof(off), dof=dof(m), dof_off=dof(off))
            rows[name][solver] = dict(b=b, **result)
    return rows


# --------------------------------------------------------------- oracle contract

def connected_panel(seed=20261206):
    rng = np.random.default_rng(seed)
    workers, periods, firms = 40, 6, 8
    worker = np.repeat(np.arange(workers), periods)
    period = np.tile(np.arange(periods), workers)
    firm = np.empty(worker.size, dtype=np.int64)
    for w in range(workers):
        current = rng.integers(firms)
        for t in range(periods):
            if t and rng.random() < 0.35:
                current = rng.integers(firms)
            firm[w * periods + t] = current
    return finish_panel(rng, worker, period, firm)


def cyclic_panel(seed=20261207):
    # The rows of a worker run through consecutive firms, firm = row mod F, as in the
    # benchmark's difficult generator: firm and period share gcd(15, 10) = 5 classes.
    rng = np.random.default_rng(seed)
    workers, periods, firms = 30, 10, 15
    row = np.arange(workers * periods)
    return finish_panel(rng, row // periods, row % periods, row % firms)


def ring_panel(firms=16, per_firm=12, periods=6, seed=7):
    # Firms on a ring, one mover in twelve workers, to the next firm: thousands of sweeps, so slope_solver auto fires.
    rng = np.random.default_rng(seed)
    worker, period = np.divmod(np.arange(firms * per_firm * periods), periods)
    home = worker // per_firm
    moves = (worker % per_firm == 0) & (period >= periods // 2)
    return finish_panel(rng, worker, period, np.where(moves, (home + 1) % firms, home))


def finish_panel(rng, worker, period, firm):
    n = worker.size
    z = rng.normal(size=n)
    x = rng.normal(size=(n, 2))
    x[:, 1] += 0.5 * z
    effect = lambda codes: rng.normal(size=codes.max() + 1)[codes]
    y = (x @ np.array([0.5, -0.3]) + effect(worker) + effect(period) + effect(firm)
         + effect(firm) * z + rng.normal(size=n))
    # A new worker at a new firm in an existing period: a singleton in both, dropped.
    worker = np.r_[worker, worker.max() + 1]
    firm = np.r_[firm, firm.max() + 1]
    period = np.r_[period, 0]
    z = np.r_[z, 0.3]
    x = np.vstack([x, [1.0, 2.0]])
    y = np.r_[y, 1.5]
    return dict(worker=worker.astype(np.int32), period=period.astype(np.int32),
                firm=firm.astype(np.int32), z=z, X=np.asfortranarray(x), y=y)


def retained(panel):
    """Iterative singleton removal over the three effects."""
    keep = np.ones(panel["y"].size, dtype=bool)
    while True:
        drop = np.zeros_like(keep)
        for name in ("worker", "period", "firm"):
            codes = panel[name]
            counts = np.bincount(codes[keep], minlength=codes.max() + 1)
            drop |= keep & (counts[codes] == 1)
        if not drop.any():
            return np.flatnonzero(keep)
        keep &= ~drop


def dummies(codes):
    _, index = np.unique(codes, return_inverse=True)
    return np.eye(index.max() + 1)[index]


def explicit_oracle(panel):
    keep = retained(panel)
    w, t, f, z = (panel[name][keep] for name in ("worker", "period", "firm", "z"))
    x, y = panel["X"][keep], panel["y"][keep]
    firm = dummies(f)
    design = np.column_stack([dummies(w), dummies(t), firm, firm * z[:, None]])
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    rank = int(np.count_nonzero(s > np.finfo(float).eps * max(design.shape) * s[0]))
    basis = u[:, :rank]
    raw = np.column_stack([y, x])
    within = raw - basis @ (basis.T @ raw)
    yr, xr = within[:, 0], within[:, 1:]
    beta, _, xrank, _ = np.linalg.lstsq(xr, yr, rcond=None)
    assert xrank == x.shape[1], "a regressor is unidentified in the fixture"
    residual = yr - xr @ beta
    coef = np.r_[beta, y.mean() - x.mean(axis=0) @ beta]
    # Sequential rank of the intercept dummies (worker, period, firm): what each dimension adds.
    blocks, added, before = (dummies(w), dummies(t), firm), {}, 0
    for name, upto in zip(("worker", "period", "firm"), range(1, 4)):
        now = int(np.linalg.matrix_rank(np.column_stack(blocks[:upto])))
        added[name], before = now - before, now
    return dict(keep=keep, rank=rank, coef=coef, residual=residual, yr=yr, xr=xr, x=x,
                codes=dict(worker=w, firm=f), added=added)


def cluster_meat(scores, labels):
    _, codes = np.unique(labels, axis=0, return_inverse=True)
    codes = codes.reshape(-1)
    count = codes.max() + 1
    sums = np.zeros((count, scores.shape[1]))
    np.add.at(sums, codes, scores)
    return (count / (count - 1)) * (sums.T @ sums)


def positive_part(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    if values[0] < 0:
        matrix = (vectors * np.maximum(values, 0)) @ vectors.T
    return matrix, values, vectors


def oracle_covariance(o, kind):
    """The release's conventions: unadjusted RSS/(N - K - df_a); robust HC0 times
    N/(N - K - df_a); cluster with G/(G - 1) per dimension (conventional multiway, no K
    adjustment) and the published positive-semidefinite repair. The constant is
    recovered as mean(y) - mean(x)'b."""
    xr, e, x = o["xr"], o["residual"], o["x"]
    n, p = xr.shape
    df_r = n - p - o["rank"]
    bread = np.zeros((p + 1, p + 1))
    bread[:p, :p] = np.linalg.inv(xr.T @ xr)
    bread[p, p] = 1.0 / n
    transport = np.eye(p + 1)
    transport[p, :p] = -x.mean(axis=0)
    if kind == "unadjusted":
        return (e @ e / df_r) * transport @ bread @ transport.T
    scores = np.column_stack([xr, np.ones(n)]) * e[:, None]
    if kind == "robust":
        meat = (n / df_r) * (scores.T @ scores)
    elif kind == "cluster_worker":
        meat = cluster_meat(scores, o["codes"]["worker"][:, None])
    else:
        a, b = o["codes"]["worker"][:, None], o["codes"]["firm"][:, None]
        meat = cluster_meat(scores, a) + cluster_meat(scores, b)
        meat -= cluster_meat(scores, np.column_stack([a, b]))
    raw = transport @ bread @ meat @ bread @ transport.T
    if kind != "cluster_two_way":
        return raw
    scale = np.r_[np.maximum(x.std(axis=0, ddof=1), 1e-3), 1.0]
    standardised = raw * scale[:, None] * scale[None, :]
    full, full_eigenvalues, _ = positive_part(standardised)
    slope, eigenvalues, eigenvectors = positive_part(standardised[:p, :p])
    if full_eigenvalues[0] < 0 or eigenvalues[0] < 0:
        full[:p, :p] = slope
        positive = eigenvalues > 0
        active = eigenvectors[:, positive]
        coordinates = active.T @ full[:p, p]
        cross = active @ coordinates
        full[:p, p] = cross
        full[p, :p] = cross
        full[p, p] = max(full[p, p], np.sum(coordinates**2 / eigenvalues[positive]))
    return full / scale[:, None] / scale[None, :]


VCE = {
    "unadjusted": dict(se_type="unadjusted"),
    "robust": dict(se_type="robust"),
    "cluster_worker": dict(se_type="cluster"),
    "cluster_two_way": dict(se_type="cluster"),
}
# reghdfe's e(df_a) leaves out the intercepts of the effects nested in a cluster variable.
NESTED = {"unadjusted": (), "robust": (), "cluster_worker": ("worker",), "cluster_two_way": ("worker", "firm")}


def oracle_contract(native, check):
    rows = {}
    for label, panel in (("connected", connected_panel()), ("cyclic", cyclic_panel())):
        o = explicit_oracle(panel)
        rows[label] = dict(n=int(o["keep"].size), rank=o["rank"])
        scale = float(np.linalg.norm(o["yr"]))
        for kind, opts in VCE.items():
            clusters = None
            if kind == "cluster_worker":
                clusters = [panel["worker"]]
            elif kind == "cluster_two_way":
                clusters = [panel["worker"], panel["firm"]]
            expected_v = oracle_covariance(o, kind)
            off = None
            schur = None
            # slopesolver(auto), with its attempt forced at the first reading, in a module built with the test
            # controls: schur's result bit for bit, and the same oracle.
            arms = ("off", *SOLVERS) + (("auto",) if hasattr(native, "_slope_auto_test_hooks") else ())
            for solver in arms:
                m = fit(native, panel, solver, clusters=clusters,
                        hooks=AUTO_FORCED if solver == "auto" else None, **opts)
                tag = f"oracle/{label}/{kind}/{solver}"
                result = diagnostics(m)
                want = ("off", "off") if solver == "off" else ("accepted", "none")
                check(f"{tag}/status", (result["status"], result["reason"]) == want and
                      (solver == "off" or int(m.absorption_method_used) == 9),
                      status=result["status"], reason=result["reason"],
                      method=int(m.absorption_method_used))
                check(f"{tag}/certified", m.converged_ and m.precision_certified_)
                check(f"{tag}/sample", np.array_equal(m.sample_index_, o["keep"]))
                want_df_a = o["rank"] - sum(o["added"][name] for name in NESTED[kind])
                check(f"{tag}/df_a", int(m.df_a_) == want_df_a, df_a=float(m.df_a_), rank=o["rank"],
                      expected=want_df_a, nested=float(m.df_a_nested_))
                db, dv = contract_gap(m, o["coef"], expected_v)
                check(f"{tag}/b", db <= B_LIMIT, db=db)
                check(f"{tag}/V", dv <= V_LIMIT, dv=dv)
                residual = np.asarray(m.residuals_)
                if residual.size != o["residual"].size:
                    residual = residual[o["keep"]]
                gap = float(np.linalg.norm(residual - o["residual"]) / scale)
                check(f"{tag}/residuals", gap <= 1e-8, relative_l2=gap)
                if solver == "off":
                    off = m
                else:
                    db_off, dv_off = contract_gap(m, np.asarray(off.coef_), np.asarray(off.covariance_))
                    check(f"{tag}/against_off", db_off <= B_LIMIT and dv_off <= V_LIMIT and
                          dof(m) == dof(off), db=db_off, dv=dv_off)
                    if kind == "cluster_two_way":
                        check(f"{tag}/scores", bool(result["scores_used"]), scores=result["scores_used"])
                if solver == "schur":
                    schur = m
                if solver == "auto":
                    check(f"{tag}/same_bits_as_schur", same_bits(m, schur) and dof(m) == dof(schur) and
                          int(m.slope_solver_trigger_phase_) == 1 and int(m.slope_solver_trigger_phase_iter_) == 1,
                          trigger_phase=int(m.slope_solver_trigger_phase_))
                rows[label][f"{kind}/{solver}"] = dict(db=db, dv=dv, residual=gap, df_a=float(m.df_a_),
                                                       iterations=int(m.num_iterations_), **result)
    return rows


# ---------------------------------------------------------------------- vetoes

def veto_contract(native, check):
    panel = connected_panel()
    rows = {}
    weights = 1.0 + np.arange(panel["y"].size) % 3
    cases = (
        ("network", "network", "single_slope_network", {}),
        ("weights", "schur", "weights", dict(weights=weights)),
        ("savefe", "schur", "savefe", dict(retain_fes=True)),
        ("pure_slope", "schur", "shape",
         dict(slopes=[dict(fe_index=2, include_intercept=False, values=panel["z"])])),
        ("two_slopes", "schur", "shape",
         dict(slopes=[dict(fe_index=2, include_intercept=True, values=panel["z"]),
                      dict(fe_index=1, include_intercept=False, values=panel["z"])])),
        # slopesolver(auto) keeps the same vetoes (G7 stage 3).
        ("auto_weights", "auto", "weights", dict(weights=weights)),
        ("auto_savefe", "auto", "savefe", dict(retain_fes=True)),
        ("auto_pure_slope", "auto", "shape",
         dict(slopes=[dict(fe_index=2, include_intercept=False, values=panel["z"])])),
        ("auto_two_slopes", "auto", "shape",
         dict(slopes=[dict(fe_index=2, include_intercept=True, values=panel["z"]),
                      dict(fe_index=1, include_intercept=False, values=panel["z"])])),
    )
    for name, solver, reason, extra in cases:
        m = fit(native, panel, solver, **extra)
        off = fit(native, panel, "off", **extra)
        result = diagnostics(m)
        check(f"veto/{name}", result["status"] == "ineligible" and result["reason"] == reason and
              same_bits(m, off) and dof(m) == dof(off), status=result["status"], reason=result["reason"])
        rows[name] = result
    # The solver knows no weights and must not take a weighted fit, whatever refuses it first: on 24 December 2026 the
    # reduced tier began to take weights, this veto stood only in the tier's list, and slopesolver(schur) published
    # b 0.18 standard errors away. On the ring the solver takes the unweighted fit under every mode.
    # Whether its certificate passes depends on the last digits of the build (24dec2026: seed 7 leaves 1.2e-9 at iteration
    # 32 with gcc 16 and 3.0e-10 with clang, for a limit of 1e-9): the first of four rings that every mode takes.
    for seed in (7, 8, 9, 10):
        ring = ring_panel(seed=seed)
        plain = {solver: diagnostics(fit(native, ring, solver))["status"] for solver in ("schur", "direct", "auto")}
        if set(plain.values()) == {"accepted"}:
            break
    ones = np.ones_like(ring["y"])
    for solver in ("schur", "direct", "auto"):
        check(f"veto/ring_{solver}_unweighted", plain[solver] == "accepted", status=plain[solver], seed=seed)
        for tag, w in (("ones", ones), ("weights", 1.0 + np.arange(ones.size) % 3)):
            m, off = fit(native, ring, solver, weights=w), fit(native, ring, "off", weights=w)
            result = diagnostics(m)
            check(f"veto/ring_{solver}_{tag}", result["status"] == "ineligible" and result["reason"] == "weights" and
                  same_bits(m, off) and dof(m) == dof(off), status=result["status"], reason=result["reason"])
            rows[f"ring_{solver}_{tag}"] = result
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", default="rank,oracle,vetoes")
    args = parser.parse_args()
    for key in tuple(os.environ):
        if key.startswith("XHDFE_"):
            del os.environ[key]
    os.environ.update(XHDFE_GPU_BACKEND="cpu", XHDFE_ABSORPTION_CACHE_MODE="off",
                      XHDFE_FE_STRUCTURE_MODE="off", XHDFE_MOBILITY_MODE="off")
    path = args.module.resolve(strict=True)
    native = load_native(path)
    check = Checks()
    parts = {}
    runners = dict(rank=rank_contract, oracle=oracle_contract, vetoes=veto_contract)
    for part in args.parts.split(","):
        parts[part] = runners[part](native, check)
    status = "FAIL" if check.failures else "PASS"
    payload = dict(status=status, module=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   failures=check.failures, checks=check.rows, parts=parts)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, default=float)
        stream.write("\n")
    print(f"G7_SINGLE_SLOPE_{status} checks={len(check.rows)} failures={len(check.failures)}", flush=True)
    for name in check.failures:
        print("FAILED", name, flush=True)
    return 1 if check.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
