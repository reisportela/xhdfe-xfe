"""Check resident absorption and clustered inference after in-place snapshot edits."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_array_equal


def fixture():
    worker = np.r_[np.repeat(np.arange(8.0), 20), 8.0, 0.0]
    firm = np.r_[np.tile(np.repeat(np.arange(5.0), 4), 8), 5.0, 5.0]
    cluster = np.r_[worker[:-2], 0.0, 1.0]
    rng = np.random.default_rng(391021)
    x = rng.normal(size=(worker.size, 3)) + [2.0, -3.0, 0.0]
    x[:, 2] = 12.0 + 2.0 * worker - 1.5 * firm
    x[-2:, 2] = [18.0, -23.0]
    y = 1.3 + x @ [0.6, -1.1, 0.4] + worker * 0.2 - firm * 0.5
    y += rng.normal(size=y.size)
    return y, x, worker, firm, cluster


def explicit_cluster(y, x, worker, firm, cluster, selected, retained, nested_worker):
    """Fit full OLS with centred FE columns and score its complete sandwich."""
    n = int(selected.sum())
    p = x.shape[1]
    slopes = x[selected][:, retained]
    y = y[selected]
    cluster = cluster[selected]
    centred_dummies = []
    levels = []
    for effect in (worker[selected], firm[selected]):
        ids = np.unique(effect)
        levels.append(ids.size)
        indicators = (effect[:, None] == ids[None, 1:]).astype(float)
        centred_dummies.append(indicators - indicators.mean(axis=0))
    design = np.column_stack((slopes, np.ones(n), *centred_dummies))
    fitted, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    assert rank == design.shape[1]
    residual = y - design @ fitted
    q, r = np.linalg.qr(design, mode="reduced")
    influence = np.linalg.solve(r, q.T) * residual
    groups = np.unique(cluster)
    scores = np.stack([influence[:, cluster == group].sum(axis=1) for group in groups])

    # The connected design loses one FE direction to the common intercept.
    # The command's cluster adjustment exempts worker levels if workers nest.
    df_a = levels[1] - 1 if nested_worker else sum(levels) - 1
    k = len(retained)
    scale = (groups.size / (groups.size - 1)) * (n - 1) / (n - k - df_a - int(nested_worker))
    b = np.zeros(p + 1)
    v = np.zeros((p + 1, p + 1))
    public = [*retained, p]
    b[public] = fitted[: k + 1]
    v[np.ix_(public, public)] = scale * (scores[:, : k + 1].T @ scores[:, : k + 1])
    assert np.all(np.diag(v)[public] > 0.0)
    assert abs(v[-1, 0]) > 1e-6
    return b, v, (n, groups.size, df_a, levels[0] if nested_worker else 0, tuple(levels))


def check_fit(result, prepared, columns, selected, retained, nested_worker, singleton_waves):
    b, v, counts = explicit_cluster(*columns, selected, retained, nested_worker)
    n, groups, df_a, nested, levels = counts
    p = columns[1].shape[1]
    assert_array_equal(prepared.keep.get(), selected)
    assert_array_equal(prepared.rows.get(), np.flatnonzero(selected))
    assert prepared.n_singletons == selected.size - n
    assert prepared.geometry.singleton_waves == singleton_waves
    assert (result["n_obs"], result["n_clusters"], result["df_a"], result["df_a_nested"],
            result["df_a_j"]) == counts
    assert result["df_a_m_nested"] == (nested_worker, False)
    assert result["df_a_m"] == (levels[0] if nested_worker else 0, 1)
    assert result["df_r"] == min(n - len(retained) - df_a, groups - 1)
    assert result["cluster_constant_structural"] == nested_worker
    assert result["gpu_inference"] and result["original_moments"]["passed"]
    assert_array_equal(result["omit_reason"], [int(j not in retained) for j in range(p)] + [0])

    b_error = np.abs(result["b"] - b) / np.maximum(1.0, np.abs(b))
    delta_v = np.abs(result["v"] - v)
    v_scale = np.sqrt(np.outer(np.diag(v), np.diag(v)))
    assert np.all(b_error <= 1e-9), b_error
    assert np.all(delta_v <= 1e-8 * v_scale), delta_v
    identified = v_scale > 0
    return {"n_obs": n, "singletons": prepared.n_singletons, "singleton_waves": singleton_waves,
            "df_a": df_a, "df_a_nested": nested, "omit_reason": result["omit_reason"],
            "max_scaled_b": float(b_error.max()), "max_scaled_v": float((delta_v[identified] / v_scale[identified]).max())}


def not_run(reason):
    print(json.dumps({"status": "NOT_RUN", "reason": reason}))
    return 77


def main():
    try:
        import cupy as cp
    except ImportError as error:
        return not_run(f"CuPy unavailable: {error}")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            return not_run("no visible CUDA device")
        capability = cp.cuda.Device().compute_capability
    except cp.cuda.runtime.CUDARuntimeError as error:
        return not_run(f"CUDA unavailable: {error}")
    if capability != "90":
        return not_run(f"the rgpu absorption build requires SM90, found SM{capability}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stata"))
    from xhdfe_rgpu_absorb import AbsorptionError, absorb, prepare, preload
    from xhdfe_rgpu_inference import infer

    try:
        preload()
    except AbsorptionError as error:
        return not_run(f"CUDA absorption build unavailable: {error}")

    columns = fixture()
    y, x, worker, firm, cluster = columns
    d_y, d_worker, d_firm, d_cluster = map(cp.asarray, (y, worker, firm, cluster))
    d_x = tuple(cp.asarray(x[:, j]) for j in range(x.shape[1]))
    cache = {}
    selected = np.ones(y.size, dtype=bool)
    selection = cp.ones(y.size, dtype=cp.bool_)
    cache_key = ("synthetic snapshot", 1, "y x0 x1 x2", ("worker", "firm"), "cluster")

    def prepare_current():
        return prepare(d_y, d_x, (d_worker, d_firm), d_cluster, selection=selection,
                       geometry_cache=cache, cache_key=cache_key)

    def run_fit(prepared, kept, retained, nested_worker, singleton_waves):
        projected = absorb(prepared)
        assert projected.converged and projected.certificate["precision_certified"]
        result = infer(prepared, projected, vce="cluster")
        return check_fit(result, prepared, columns, kept, retained, nested_worker, singleton_waves)

    # The new worker is a leaf. Its removal exposes the new firm's leaf and
    # removes the only row in which worker zero crosses the cluster boundary.
    selected[-2:] = False
    cold = prepare_current()
    assert not cold.geometry_cache_hit
    nested_after_peel = run_fit(cold, selected, [0, 1], True, 2)
    hot = prepare_current()
    assert hot.geometry_cache_hit and hot.geometry is cold.geometry
    run_fit(hot, selected, [0, 1], True, 2)

    # Change a previously removed key through the same device vector. Both
    # rows now survive, x2 has within variation and worker zero crosses.
    worker[-2] = d_worker[-2] = 0.0
    selected[-2:] = True
    edited_worker = prepare_current()
    assert not edited_worker.geometry_cache_hit
    crossed_after_edit = run_fit(edited_worker, selected, [0, 1, 2], False, 0)

    # A cluster edit changes adjustment and the full covariance at fixed N.
    cluster[-1] = d_cluster[-1] = 0.0
    edited_cluster = prepare_current()
    assert not edited_cluster.geometry_cache_hit
    nested_after_cluster_edit = run_fit(edited_cluster, selected, [0, 1, 2], True, 0)

    print(json.dumps({"status": "PASS", "compute_capability": capability, "cache_hit": True,
                      "nested_after_peel": nested_after_peel, "crossed_after_worker_edit": crossed_after_edit,
                      "nested_after_cluster_edit": nested_after_cluster_edit}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
