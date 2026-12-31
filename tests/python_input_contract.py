#!/usr/bin/env python3
"""Inputs of the Python module that were ignored or misread (2.45.2). Synthetic data.

    python3 -B tests/python_input_contract.py --module <py_hdfe_v11 .so>

  1. `individual` without `group` is an error: it was ignored, and the fit went on without it;
  2. 64-bit unsigned identifiers from 2^63 on, in either byte order, are labels: they give the fit of small codes. In
     the byte order that is not the machine's they were refused as negative.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


def load(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["py_hdfe_v11"] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    core = load(parser.parse_args().module)
    row = np.arange(128)
    g, h = (row // 8).astype(np.int32), (row % 7).astype(np.int32)
    x = np.sin(row) + .15 * g
    y = 1 + .8 * x + g + np.cos(row)

    def fit(fes, **options):
        model = core.HdfeRegressor(num_threads=2, **({"se_type": "cluster"} if "clusters" in options else {}))
        model.fit(y, x[:, None], fes, **options)
        return model.coef_[0], model.covariance_[0, 0], model.df_a_

    try:
        fit([g], individual=h)
    except RuntimeError as error:
        assert "individual requires group" in str(error), error
    else:
        raise AssertionError("individual without group was accepted")

    reference = fit([g, h]), fit([h], clusters=g[:, None])
    top = g.astype(np.uint64) + np.uint64(2**63)
    for order in ("<u8", ">u8"):
        ids = top.astype(order)
        assert fit([ids, h]) == reference[0], order
        for clusters in (ids, [ids], ids[:, None]):
            assert fit([h], clusters=clusters) == reference[1], order
    for ids in (np.where(g == 1, -1, g), np.where(g == 1, -1, g).astype(">i8")):
        try:
            fit([ids])
        except RuntimeError as error:
            assert "nonnegative" in str(error), error
        else:
            raise AssertionError("a negative identifier was accepted")
    print("PYTHON_INPUT_CONTRACT PASS")


if __name__ == "__main__":
    main()
