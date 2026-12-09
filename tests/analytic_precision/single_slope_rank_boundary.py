#!/usr/bin/env python3
"""The single-slope rank decision at the threshold, on random panels (C1, 8dec2026: one decision per group).

Each panel has three effects (worker, period, firm). One or more firms carry z = c (1 + delta u), u = +-1,
with delta drawn about the value that puts the firm's ratio css/szz at 1e-12, on both sides (a third of these
within 1e-3 relative of it); c and the firm sizes are drawn (2 to 3000 rows), so that the sums accumulate
rounding. The other firms have a clearly varying or a constant z. x and y load on u, so including the
near-constant slope of a firm or not moves b.

The rule (ENCOMENDA_C1_POSTO_DECLIVES.md, version 3): a firm keeps its slope if and only if css > 1e-12 szz,
with css = sum (z - mean)^2 and szz = sum z^2 over its retained rows, evaluated here in exact rational
arithmetic on the represented z; a firm whose exact ratio is within 1e-9 relative of the threshold accepts
both decisions. For each panel:
  off     the fit concludes (a refusal fails the panel); b and V equal, within 1e-9 max(1, |b|) and
          1e-8 sqrt(Vjj Vkk), the explicit OLS of the model without the slopes of the eliminated firms
          (worker means removed, then the period and firm dummies and the firm-by-(z - firm mean) columns of
          the kept firms, SVD; unadjusted V = RSS / (N - K - df_a)); df_a equals the oracle's (the workers plus
          the rank of that design);
  direct, schur
          the fit concludes; no decline for single_slope_rank_mismatch; a declined attempt gives off's b and
          V bit for bit, an accepted one is within the same limits of off with off's df_a.
With a module built with the slopesolver(auto) test controls (G7 stage 3; _slope_auto_test_hooks), an auto arm
with its one network attempt forced at the first reading of the first phase: where schur at entry accepts, auto
accepts with schur's b and V bit for bit; where schur declines, auto declines for the same reason and keeps off's
bits; a fit that converges before the first reading equals off. Without the controls, slope_solver auto as it
runs: accepted within the limits of off, otherwise off's bits, and never declined for the rank.

  python3 -B single_slope_rank_boundary.py --module <py_hdfe_v11...so> --output <new json>
      [--panels 500] [--first k --count m] [--seed 20261206] [--export <new folder> --export-count 50]
  python3 -B single_slope_rank_boundary.py --merge <run json>... --output <new json>

--export writes the first panels as .dta files (w t f z x y) for the Stata leg. Exits 1 when a check fails.
"""
import argparse
from fractions import Fraction
import hashlib
from itertools import product
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np

B_LIMIT = 1e-9
V_LIMIT = 1e-8
THRESHOLD = 1e-12
NEAR = Fraction(1, 10**9)  # relative distance of the exact ratio to the threshold where both decisions stand
SOLVERS = ("direct", "schur")
SIGNATURE = ("coef_", "covariance_", "residuals_", "sample_index_")
AUTO_FORCED = dict(fire_at=1, first_phase=1, decline_stage=0, decline_iterations=0)
AUTO_REST = dict(fire_at=0, first_phase=1, decline_stage=0, decline_iterations=0)


def load_native(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path
    return module


def make_panel(rng):
    firms = int(rng.integers(3, 7))
    sizes = np.exp(rng.uniform(np.log(2), np.log(3000), firms)).astype(int)
    sizes[rng.integers(firms)] = int(np.exp(rng.uniform(np.log(200), np.log(3000))))
    sizes = np.maximum(sizes, 2)
    n = int(sizes.sum())
    firm = np.repeat(np.arange(firms), sizes)
    u = rng.choice([-1.0, 1.0], n)
    near = rng.random(firms) < 0.5
    near[rng.integers(firms)] = True
    z = np.empty(n)
    regimes = []
    for f in range(firms):
        rows = firm == f
        c = rng.choice([-1.0, 1.0]) * np.exp(rng.uniform(np.log(1e-3), np.log(1e3)))
        if near[f]:
            variance = 1.0 - u[rows].mean() ** 2
            target = np.sqrt(THRESHOLD / variance) if variance > 0 else 1e-6
            draw = rng.random()
            if draw < 1 / 3:
                regime, delta = "edge", target * (1 + rng.uniform(-5e-4, 5e-4))
            elif draw < 2 / 3:
                regime, delta = "band", target * (1 + rng.uniform(-0.15, 0.15))
            else:
                regime, delta = "wide", target * np.exp(rng.uniform(np.log(0.5), np.log(2)))
            z[rows] = c * (1.0 + delta * u[rows])
        elif rng.random() < 0.2:
            regime = "constant"
            z[rows] = c
        else:
            regime = "varying"
            z[rows] = c * (1.0 + 0.3 * rng.normal(size=int(rows.sum())))
        regimes.append(regime)
    # Workers: the shuffled rows in groups of 2 to 8, so that workers move between firms.
    order = rng.permutation(n)
    worker = np.empty(n, dtype=np.int64)
    start, w = 0, 0
    while start < n:
        size = int(rng.integers(2, 9))
        if n - start - size < 2:
            size = n - start
        worker[order[start:start + size]] = w
        start, w = start + size, w + 1
    periods = int(rng.integers(3, 9))
    period = rng.integers(0, periods, n)
    v, e = rng.normal(size=n), rng.normal(size=n)
    effect = lambda codes: rng.normal(size=int(codes.max()) + 1)[codes]
    x = u + v
    y = 0.3 * x + u + e + effect(worker) + effect(period) + effect(firm)
    return dict(worker=worker.astype(np.int32), period=period.astype(np.int32), firm=firm.astype(np.int32),
                z=z, X=np.asfortranarray(x[:, None]), y=y, regimes=regimes)


def fit(native, panel, solver, hooks=None):
    """The model, the error of a refused fit (None on success) and the seconds; the diagnostics of the
    slope solver stay readable after a refused fit."""
    m = native.HdfeRegressor(se_type="unadjusted", num_threads=4, tol=1e-8, max_iter=100000,
                             tolerance_mode="reghdfe-comparable", absorption_method="auto", reduced_pcg=True,
                             reduced_pcg_cuda=False, slope_solver=solver)
    started = time.perf_counter()
    if hooks is not None:
        native._slope_auto_test_hooks(**hooks)
    try:
        m.fit(panel["y"], panel["X"], fes=[panel["worker"], panel["period"], panel["firm"]],
              slopes=[dict(fe_index=2, include_intercept=True, values=panel["z"])])
        error = None
    except Exception as caught:  # a refusal of the fit is an outcome to record
        error = f"{type(caught).__name__}: {caught}"
    finally:
        if hooks is not None:
            native._slope_auto_test_hooks(**AUTO_REST)
    return m, error, time.perf_counter() - started


def same_bits(a, b):
    return all(np.asarray(getattr(a, k)).tobytes() == np.asarray(getattr(b, k)).tobytes() for k in SIGNATURE)


def scaled_v_gap(v, v_ref):
    """max |V - V_ref| / sqrt(Vref_jj Vref_kk) over every entry (the release's covariance contract)."""
    v, v_ref = np.asarray(v), np.asarray(v_ref)
    se = np.sqrt(np.maximum(np.diag(v_ref), 0.0))
    scale = np.outer(se, se)
    if v.shape != v_ref.shape or not np.all(scale > 0):
        return float("inf")
    return float(np.max(np.abs(v - v_ref) / scale))


def b_gap(b, b_ref):
    b, b_ref = np.asarray(b), np.asarray(b_ref)
    if b.shape != b_ref.shape:
        return float("inf")
    return float(np.max(np.abs(b - b_ref) / np.maximum(1.0, np.abs(b_ref))))


def firm_decisions(panel, keep):
    """Per firm on the retained rows, in exact rational arithmetic on the represented z: css/szz, the rule's
    decision, whether the ratio is within NEAR of the threshold, and the firm's mean (for the oracle)."""
    rows = []
    z, firm = panel["z"][keep], panel["firm"][keep]
    for f in np.unique(firm):
        values = z[firm == f]
        exact = [Fraction(value) for value in values.tolist()]
        sz, szz = sum(exact), sum(q * q for q in exact)
        css = szz - sz * sz / len(exact)
        ratio = css / szz if szz else Fraction(0)
        threshold = Fraction(THRESHOLD)
        rows.append(dict(firm=int(f), rows=int(values.size), regime=panel["regimes"][int(f)], ratio=float(ratio),
                         kept=bool(css > threshold * szz), near=bool(abs(ratio - threshold) < NEAR * threshold),
                         varies=bool(np.any(values != values[0])), mean=float(sz / len(exact))))
    return rows


def oracle(panel, keep, kept_firms, means):
    """b (x and the constant), unadjusted V and df_a of y on x after the worker means and then the period and
    firm dummies and the firm-by-(z - firm mean) columns of the kept firms."""
    w, t, f, z = (panel[k][keep] for k in ("worker", "period", "firm", "z"))
    x, y = panel["X"][keep], panel["y"][keep]
    dummies = lambda codes: np.eye(int(codes.max()) + 1)[codes]
    firm = dummies(f)
    centred = z - np.array([means.get(code, 0.0) for code in f.tolist()])
    slopes = [firm[:, code] * centred for code in sorted(kept_firms)]
    design = np.column_stack([dummies(t), firm, *slopes])
    _, worker = np.unique(w, return_inverse=True)
    counts = np.bincount(worker).astype(float)

    def demean(matrix):
        sums = np.zeros((counts.size, matrix.shape[1]))
        np.add.at(sums, worker, matrix)
        return matrix - (sums / counts[:, None])[worker]

    raw = np.column_stack([y, x])
    design, within = demean(design), demean(raw)
    norms = np.linalg.norm(design, axis=0)
    design = design[:, norms > 0] / norms[norms > 0]
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    rank = int(np.count_nonzero(s > np.finfo(float).eps * max(design.shape) * s[0]))
    basis = u[:, :rank]
    within = within - basis @ (basis.T @ within)
    yr, xr = within[:, 0], within[:, 1:]
    beta, *_ = np.linalg.lstsq(xr, yr, rcond=None)
    residual = yr - xr @ beta
    n, p = xr.shape
    df_a = int(counts.size) + rank
    bread = np.zeros((p + 1, p + 1))
    bread[:p, :p] = np.linalg.inv(xr.T @ xr)
    bread[p, p] = 1.0 / n
    transport = np.eye(p + 1)
    transport[p, :p] = -x.mean(axis=0)
    cov = (residual @ residual / (n - p - df_a)) * transport @ bread @ transport.T
    return dict(coef=np.r_[beta, y.mean() - x.mean(axis=0) @ beta], cov=cov, df_a=df_a)


def export(panel, path):
    import pandas as pd
    pd.DataFrame(dict(w=panel["worker"], t=panel["period"], f=panel["firm"], z=panel["z"],
                      x=panel["X"][:, 0], y=panel["y"])).to_stata(path, write_index=False, version=118)


def judge_off(panel, keep, off, decisions):
    """off against the oracle of each admissible mask (the rule's, and the flips of firms within NEAR)."""
    kept = {d["firm"] for d in decisions if d["kept"]}
    near = [d["firm"] for d in decisions if d["near"]][:4]
    means = {d["firm"]: d["mean"] for d in decisions}
    best = None
    for flips in product((False, True), repeat=len(near)):
        mask = kept.symmetric_difference({f for f, flip in zip(near, flips) if flip})
        o = oracle(panel, keep, mask, means)
        entry = dict(db=b_gap(off.coef_, o["coef"]), dv=scaled_v_gap(off.covariance_, o["cov"]),
                     df_a=o["df_a"], df_a_off=float(off.df_a_), kept=sorted(mask), flipped=int(sum(flips)))
        entry["ok"] = entry["db"] <= B_LIMIT and entry["dv"] <= V_LIMIT and entry["df_a"] == entry["df_a_off"]
        if best is None or (entry["ok"] and not best["ok"]):
            best = entry
        if entry["ok"]:
            break
    best["near_firms"] = len(near)
    return best


def evaluate(native, panel, index):
    """One panel: off against the oracle; direct and schur (and auto) against off."""
    failures = []
    row = dict(index=index, n=int(panel["y"].size), firms=len(panel["regimes"]))
    off, off_error, row["off_seconds"] = fit(native, panel, "off")
    keep = np.asarray(off.sample_index_) if off_error is None else np.arange(panel["y"].size)
    decisions = firm_decisions(panel, keep)
    row.update(firms_detail=decisions, near_edge=any(d["near"] for d in decisions),
               eliminated_varying=sum(d["varies"] and not d["kept"] for d in decisions))
    if off_error is None:
        row.update(b_off=np.asarray(off.coef_).tolist(), off_iterations=int(off.num_iterations_),
                   df_a_off=float(off.df_a_))
        row["oracle"] = judge_off(panel, keep, off, decisions)
        if not row["oracle"]["ok"]:
            failures.append(f"{index}/off/oracle")
    else:
        row["off_error"] = off_error
        failures.append(f"{index}/off/refused")
    models = {}
    for solver in SOLVERS:
        m, error, seconds = fit(native, panel, solver)
        status, reason = m.slope_solver_status_, m.slope_solver_reason_
        entry = dict(status=status, reason=reason, seconds=seconds,
                     discarded=int(m.slope_solver_discarded_iters_),
                     rank_decline=status == "declined" and reason == "single_slope_rank_mismatch")
        if error is not None or off_error is not None:
            entry.update(error=error, ok=False)
        elif entry["rank_decline"]:
            entry["ok"] = False
        elif status == "declined":
            entry.update(b=np.asarray(m.coef_).tolist(), iterations=int(m.num_iterations_))
            entry["ok"] = same_bits(m, off)
        elif status == "accepted":
            entry.update(b=np.asarray(m.coef_).tolist(), iterations=int(m.num_iterations_),
                         method=int(m.absorption_method_used), db=b_gap(m.coef_, off.coef_),
                         dv=scaled_v_gap(m.covariance_, off.covariance_), df_a=float(m.df_a_))
            entry["ok"] = entry["db"] <= B_LIMIT and entry["dv"] <= V_LIMIT and entry["df_a"] == float(off.df_a_)
        else:
            entry["ok"] = False
        row[solver] = entry
        models[solver] = (m, error)
    hooks = hasattr(native, "_slope_auto_test_hooks")
    m, error, seconds = fit(native, panel, "auto", hooks=AUTO_FORCED if hooks else None)
    entry = dict(forced=hooks, status=m.slope_solver_status_, reason=m.slope_solver_reason_, seconds=seconds,
                 trigger_phase=int(m.slope_solver_trigger_phase_), network_iters=int(m.slope_solver_network_iters_))
    schur, schur_error = models["schur"]
    if error is not None or off_error is not None:
        entry.update(error=error, ok=False)
    elif entry["status"] == "declined" and entry["reason"] == "single_slope_rank_mismatch":
        entry["ok"] = False
    elif hooks and row["schur"]["status"] == "accepted" and entry["status"] == "accepted":
        entry.update(ok=schur_error is None and same_bits(m, schur), same_as="schur")
    elif hooks and entry["status"] in ("declined", "not_triggered") and (
            entry["status"] == "not_triggered" or row["schur"]["status"] == "declined"):
        entry.update(ok=same_bits(m, off) and (entry["status"] == "not_triggered" or
                                               entry["reason"] == row["schur"]["reason"]), same_as="off")
    elif not hooks and entry["status"] == "accepted":
        entry.update(db=b_gap(m.coef_, off.coef_), dv=scaled_v_gap(m.covariance_, off.covariance_),
                     df_a=float(m.df_a_), same_as="contract")
        entry["ok"] = entry["db"] <= B_LIMIT and entry["dv"] <= V_LIMIT and entry["df_a"] == float(off.df_a_)
    elif not hooks and entry["status"] in ("declined", "not_triggered"):
        entry.update(ok=same_bits(m, off), same_as="off")
    else:
        entry["ok"] = False
    row["auto"] = entry
    for solver in (*SOLVERS, "auto"):
        entry = row[solver]
        if not entry["ok"]:
            kind = ("refused" if entry.get("error") else "rank_decline" if entry.get("rank_decline") or
                    entry["reason"] == "single_slope_rank_mismatch" else f"{entry['status']}_{entry['reason']}")
            failures.append(f"{index}/{solver}/{kind}")
    return row, failures


def summarise(panels):
    summary = {}
    for solver in (*SOLVERS, "auto"):
        entries = [p[solver] for p in panels]
        reasons = {}
        for e in entries:
            if e["status"] == "declined":
                reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
        accepted = [e for e in entries if e["status"] == "accepted" and "db" in e]
        summary[solver] = dict(
            fits=len(entries), accepted=sum(e["status"] == "accepted" for e in entries),
            declined=sum(e["status"] == "declined" for e in entries), declined_by_reason=reasons,
            not_triggered=sum(e["status"] == "not_triggered" for e in entries),
            rank_declines=sum(e["status"] == "declined" and e["reason"] == "single_slope_rank_mismatch"
                              for e in entries),
            refused=sum(bool(e.get("error")) for e in entries),
            max_db_accepted=max((e["db"] for e in accepted), default=None),
            max_dv_accepted=max((e["dv"] for e in accepted), default=None),
            failed=sum(not e["ok"] for e in entries), seconds=sum(e["seconds"] for e in entries))
    summary["auto"]["forced"] = any(p["auto"]["forced"] for p in panels)
    oracle_rows = [p["oracle"] for p in panels if "oracle" in p]
    summary.update(
        panels=len(panels), off_refused=sum("off_error" in p for p in panels),
        off_seconds=sum(p["off_seconds"] for p in panels),
        oracle_panels=len(oracle_rows), oracle_failed=sum(not o["ok"] for o in oracle_rows),
        oracle_max_db=max((o["db"] for o in oracle_rows), default=None),
        oracle_max_dv=max((o["dv"] for o in oracle_rows), default=None),
        df_a_mismatches=sum(o["df_a"] != o["df_a_off"] for o in oracle_rows),
        panels_with_near_firms=sum(o["near_firms"] > 0 for o in oracle_rows),
        panels_decided_by_a_near_flip=sum(o["flipped"] > 0 for o in oracle_rows),
        panels_near_edge=sum(p["near_edge"] for p in panels),
        firms_total=sum(len(p["firms_detail"]) for p in panels),
        firms_eliminated_varying=sum(p["eliminated_varying"] for p in panels),
        firms_kept=sum(d["kept"] for p in panels for d in p["firms_detail"]))
    return summary


def write(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=1, default=float)
        stream.write("\n")
    print(f"G7_RANK_BOUNDARY_{payload['status']} " + json.dumps(payload["summary"], default=float), flush=True)
    for name in payload["failures"][:40]:
        print("FAILED", name, flush=True)
    return 1 if payload["failures"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panels", type=int, default=500)
    parser.add_argument("--first", type=int, default=0, help="the first panel of this run")
    parser.add_argument("--count", type=int, help="panels in this run (default: to --panels)")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--export-count", type=int, default=50)
    parser.add_argument("--merge", type=Path, nargs="+", help="join the outputs of runs on disjoint panels")
    args = parser.parse_args()
    if args.merge:
        parts = [json.loads(p.read_text()) for p in args.merge]
        assert len({(p["sha256"], p["seed"]) for p in parts}) == 1, "runs of different modules or seeds"
        panels = sorted((row for p in parts for row in p["panels"]), key=lambda row: row["index"])
        assert len({row["index"] for row in panels}) == len(panels), "overlapping runs"
        failures = [f for p in parts for f in p["failures"]]
        return write(args.output, dict(status="FAIL" if failures else "PASS", module=parts[0]["module"],
                                       sha256=parts[0]["sha256"], seed=parts[0]["seed"], merged=list(map(str, args.merge)),
                                       failures=failures, summary=summarise(panels), panels=panels))
    for key in tuple(os.environ):
        if key.startswith("XHDFE_"):
            del os.environ[key]
    os.environ.update(XHDFE_GPU_BACKEND="cpu", XHDFE_ABSORPTION_CACHE_MODE="off",
                      XHDFE_FE_STRUCTURE_MODE="off", XHDFE_MOBILITY_MODE="off")
    path = args.module.resolve(strict=True)
    native = load_native(path)
    if args.export:
        args.export.mkdir()
    last = args.panels if args.count is None else min(args.panels, args.first + args.count)
    panels, failures = [], []
    for index in range(args.first, last):
        panel = make_panel(np.random.default_rng([args.seed, index]))
        if args.export and index < args.export_count:
            export(panel, args.export / f"painel_{index:03d}.dta")
        row, failed = evaluate(native, panel, index)
        panels.append(row)
        failures += failed
    return write(args.output, dict(status="FAIL" if failures else "PASS", module=str(path),
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seed=args.seed,
                                   first=args.first, last=last, failures=failures, summary=summarise(panels),
                                   panels=panels))


if __name__ == "__main__":
    raise SystemExit(main())
