#!/usr/bin/env python3
"""Check the unweighted OLS origin correction and report its unit-weight scope."""

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

from ols_response_origin_contract import exact_ols, fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True, type=Path)
    module = parser.parse_args().module.resolve(strict=True)
    os.environ.update(XHDFE_GPU_BACKEND="cpu", XHDFE_CERTIFY="0")
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", module)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    x, y = fixture()
    reference, _, _ = exact_ols(x, y)
    reference_constant = float(reference[-1])
    limit = 1e-9 * max(1.0, abs(reference_constant))
    options = dict(num_threads=1, se_type="unadjusted", fit_intercept=True,
                   tolerance_mode="reghdfe-comparable")
    design = np.asfortranarray(x, dtype=np.float64)
    response = y.astype(np.float64)

    ordinary = core.HdfeRegressor(**options)
    ordinary.fit(response, design)
    weighted = core.HdfeRegressor(**options)
    weighted.fit(response, design, weights=np.ones_like(response))
    for fit in (ordinary, weighted):
        assert fit.converged_ and not fit.gpu_used_ and fit.nobs_ == len(response)
        assert fit.coef_.shape == reference.shape and np.isfinite(fit.coef_).all()

    ordinary_constant = float(ordinary.coef_[-1])
    weighted_constant = float(weighted.coef_[-1])
    assert abs(ordinary_constant - reference_constant) <= limit
    # Unit weights give the same rational OLS problem. A pass on the weighted
    # path signals a scope change and calls for updating the documented limit.
    weighted_pass = abs(weighted_constant - reference_constant) <= limit
    print(json.dumps({
        "module": str(module),
        "module_sha256": sha256(module.read_bytes()).hexdigest(),
        "reference_constant": reference_constant,
        "absolute_limit": limit,
        "unweighted": {"status": "PASS", "constant": ordinary_constant},
        "unit_weights": {
            "status": "XPASS" if weighted_pass else "XFAIL",
            "constant": weighted_constant,
        },
        "update_scope_note": weighted_pass,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
