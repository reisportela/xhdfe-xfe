"""Run with python3 -B akm_simulation_contract.py --module /path/to/py_hdfe_v11.so."""

import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import warnings

import numpy as np


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_contract(akm):
    x = np.arange(1., 121.)
    y = x + 2 * (x / 20 + np.sin(x)) + np.cos(2 * x)
    worker = np.ceil(x / 4).astype(np.int32)
    firm = (1 + (x - 1) % 4).astype(np.int32)

    def fit(outcome=y, **options):
        return akm.akm_kss(outcome, worker, firm, num_threads=2, **options)

    def reject(parameter, **options):
        try:
            fit(**options)
        except RuntimeError as error:
            assert parameter in str(error), error
        else:
            raise AssertionError(f"accepted invalid {parameter}: {options}")

    for count in (1, 0, -1):
        reject("se_nsim", compute_se=True, se_nsim=count)
    for count in (0, -1):
        reject("eig_trace_nsim", eigen_diagnostics=True, se_nsim=20, eig_trace_nsim=count)

    point = fit(se_nsim=0, eig_trace_nsim=0)
    assert point["converged"] and "component_se" not in point
    two = fit(compute_se=True, se_nsim=2, seed=3, eig_trace_nsim=0)
    assert two["converged"] and two["kss"] == point["kss"]
    assert np.isclose(two["component_se"]["se_var_psi"], 0.3791075838755525,
                      rtol=0, atol=1e-10)
    trace = fit(eigen_diagnostics=True, se_nsim=20, eig_trace_nsim=1)
    assert np.isclose(trace["weak_id"]["var_psi"]["eig_share1"], 0.75,
                      rtol=0, atol=1e-10)
    projected = fit(sigma_centering="person_year", eigen_diagnostics=True,
                    se_nsim=0, eig_trace_nsim=0)
    assert projected["projection_inference"]["method"] == "worker_projection"
    assert np.isfinite(projected["component_se"]["se_var_psi"])

    overflow = fit(y * 1e80, compute_se=True, se_nsim=200)
    assert np.isnan(overflow["component_se"]["se_var_psi"])
    assert "var(psi) was non-finite" in overflow["notes"]
    negative = fit((-1.) ** (worker + firm), compute_se=True, se_nsim=2, seed=3)
    assert negative["component_se"]["se_var_psi"] == 0
    assert "var(psi) was negative" in negative["notes"]
    zero = fit(np.zeros_like(y), compute_se=True, se_nsim=2, seed=3)
    assert zero["component_se"]["se_var_psi"] == 0
    assert "var(psi) was" not in zero["notes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", type=Path, required=True)
    path = parser.parse_args().module.resolve(strict=True)
    native = load("py_hdfe_v11", path)
    frontend = load("akm_frontend", Path(__file__).resolve().parents[2] / "xhdfe" / "akm.py")
    print("BINARY", native.__file__, hashlib.sha256(path.read_bytes()).hexdigest())
    check_contract(native)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        check_contract(frontend)
        assert any("var(psi) was non-finite" in str(w.message) for w in caught)
    print("AKM_SIMULATION_PYTHON_CONTRACT PASS")


if __name__ == "__main__":
    main()
