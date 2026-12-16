#!/usr/bin/env python3
"""Package B (14dec2026): the explicit Schwarz request and the provenance of code 4 (offline; synthetic data).

An explicit Schwarz request (absorption_method schwarz, pcg or schwarz-pcg; Stata's absorptionmethod()) produces a
transform made by the CPU Schwarz absorber or ends in an informative error with no estimates; auto keeps choosing
and changing routes. Code 4 (schwarz) is declared when, and only when, the Schwarz absorber produced the published
transform, whatever the internal method; a fit whose automatic attempt was abandoned declares the sweep selected for it.

Python arm (--module, a CPU module; --cuda-module adds the device cases): one fresh process per case.
  1. eligible CPU designs (a six-row tree, two and three effects, 16 columns with the outcome) declare 4, converge,
     pass the certificate and print route=schwarz; b and the full V agree with auto (|db| <= 1e-9 max(1,|b|),
     |dV| <= 1e-8 sqrt(Vjj Vkk)); the spellings pcg, schwarz-pcg and SCHWARZ declare 4;
  2. refusals: one effect, no effects, weights, 17 columns, a slope, retain_fes, XHDFE_USE_KRYLOV=1, each with its
     message and no estimates, the next fit of the process valid; on CUDA, every design with the CPU-only message,
     weights with weighted_cpu_route=True with the CPU's weighted message; CUDA requested on the CPU module keeps
     the unavailable-backend error;
  3. an eligible explicit request that exhausts its budget (crossed panel, max_iter=2) is an error with no estimates,
     the next fit valid; provenance in auto (the gate forced open on the crossed panel, its decision printed): with
     max_iter=2 the gate opens, Schwarz is tried and abandoned and the sweeps publish, declaring 1; with the full
     budget Schwarz publishes, declaring 4; the method benchmark (mobility profile in write mode) adopts its first
     candidate served by the gate (package C): one absorption, one route schwarz, a profile suggesting auto with
     zeros, and the fit declares 4 although the adopted candidate's internal code is a sweep's (its record: that
     code with flags 9; the hit declares 4); on the ring design the gate's MLSMR in both bands (after the
     Jacobi-PCG bail, and below the switch) likewise: one MLSMR absorption, code 6 declared, the record a sweep's
     code with flags 129, the hit declaring 6 with the same b and V;
  4. absorption cache: a record written by an explicit Schwarz fit (code 4, flags 9) is read back (cache_hit=1) and
     declares 4; the record written after the abandoned attempt (code 4 with the selected sweep's state, flags 17 or
     33, the gate seen open in the fresh fit) is read back too and the hit declares what the fresh fit declared, with
     the same coefficients and covariance: 1, and 2 with symmetric_sweep=True;
  5. a Gauss-Seidel record of the same data under the explicit request's key (key replaced, digest rebuilt by an
     independent implementation checked against xhdfe's records) does not serve the explicit request: a miss, and
     the fit runs Schwarz.
Stata arm (--stata-package, a folder with xhdfe.ado and its plugin; one disposable home): eligible fits declare 4,
the spellings are accepted, refusals return r(198) with no e(). R arm (--r-library): xhdfe_fit() and
xhdfe_demean() with Schwarz on the CPU declare schwarz (xhdfe_demean also written to and read back from the
absorption cache, schwarz_used TRUE on the hit); a slope is refused.

    python3 -B tests/schwarz_request_contract.py --module CPU.so [--cuda-module CUDA.so]
        [--stata-package DIR] [--r-library DIR] [--workdir DIR]

--workdir keeps every file (nothing deleted); without it a temporary folder is used. Exit 0 PASS, 1 FAIL.
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GATE = {"XHDFE_AUTO_MLSMR_DEFAULT_MAX_FES": "1", "XHDFE_SCHWARZ_NMIN": "1", "XHDFE_SCHWARZ_MSWITCH": "0",
        "XHDFE_GATE_KRYLOV": "0", "XHDFE_GATE_MLSMR_ON_PCG_BAIL": "0", "XHDFE_SCHWARZ_DIAG": "1"}
CPU_REFUSAL = "CPU Schwarz requires no weights, no FE recovery, at least two FE dimensions"
SLOPE_REFUSAL = "absorptionmethod(schwarz) does not support heterogeneous slopes"
KRYLOV_REFUSAL = "absorptionmethod(schwarz) conflicts with the forced Krylov-PCG route"
CUDA_REFUSAL = "absorptionmethod(schwarz) is CPU-only"
UNAVAILABLE = "Requested GPU backend is unavailable"
MARKER = "SCHWARZ_REQUEST_STATA_COMPLETE"


def data(kind):
    import numpy as np
    rng = np.random.default_rng(20261214)
    if kind == "tree":
        f1 = np.array([0, 0, 0, 0, 1, 1], dtype=np.int32)
        f2 = np.array([0, 0, 1, 1, 1, 1], dtype=np.int32)
        x = np.array([[0.3], [1.7], [-0.4], [2.2], [0.9], [-1.1]])
        y = 2.0 * x[:, 0] + 0.5 * f1 - 0.25 * f2 + np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.03])
        return dict(y=y, X=x, fes=[f1, f2])
    if kind == "crossed":
        a = np.repeat(np.arange(64), 64 * 4).astype(np.int32)
        b = np.tile(np.repeat(np.arange(64), 4), 64).astype(np.int32)
        x = rng.normal(size=(a.size, 2))
        y = x.sum(axis=1) + rng.normal(size=64)[a] + rng.normal(size=64)[b] + rng.normal(size=a.size)
        return dict(y=y, X=x, fes=[a, b])
    if kind == "ring":
        # Package C: 32 groups in a ring, eight rows each (slow sweeps; the gate measures a finite projection).
        g = np.repeat(np.arange(32), 8)
        j = np.tile(np.arange(8), 32)
        f1 = g.astype(np.int32)
        f2 = np.where(j % 2 == 0, g, (g + 1) % 32).astype(np.int32)
        x = rng.normal(size=(g.size, 2))
        y = x.sum(axis=1) + rng.normal(size=32)[f1] + rng.normal(size=32)[f2] + rng.normal(size=g.size)
        return dict(y=y, X=x, fes=[f1, f2])
    n = 4000
    worker = rng.integers(0, 400, n).astype(np.int32)
    firm = rng.integers(0, 50, n).astype(np.int32)
    k = {"p16": 15, "p17": 16}.get(kind, 2)
    x = rng.normal(size=(n, k)) + rng.normal(size=400)[worker, None]
    y = x.sum(axis=1) + rng.normal(size=400)[worker] + rng.normal(size=50)[firm] + rng.normal(size=n)
    out = dict(y=y, X=x, fes=[worker, firm])
    if kind == "three":
        out["fes"].append(rng.integers(0, 8, n).astype(np.int32))
    if kind == "nofe":
        out["fes"] = None
    if kind == "onefe":
        out["fes"] = [worker]
    if kind == "slope":
        z = rng.normal(size=n)
        out["y"] = y + 0.3 * z * rng.normal(size=50)[firm]
        out["slopes"] = [(1, z, True)]
    if kind == "weights":
        out["weights"] = rng.uniform(0.5, 2.0, n)
    return out


def fit_one(core, spec):
    import numpy as np
    d = data(spec["design"])
    options = dict(num_threads=2, **spec.get("options", {}))
    if spec.get("method") is not None:
        options["absorption_method"] = spec["method"]
    model = core.HdfeRegressor(**options)
    kw = {k: d[k] for k in ("weights", "slopes") if k in d}
    out = dict(name=spec["name"])
    try:
        if d["fes"] is None:
            model.fit(d["y"], d["X"], **kw)
        else:
            model.fit(d["y"], d["X"], d["fes"], **kw)
    except Exception as exc:  # noqa: BLE001
        out.update(refused=True, error=str(exc), lifecycle=str(model.lifecycle_state_),
                   estimates=int(np.asarray(model.coef_).size + np.asarray(model.covariance_).size))
        return out
    out.update(refused=False, method=int(model.absorption_method_used), converged=bool(model.converged_),
               certified=bool(model.precision_certified_), gpu_used=bool(model.gpu_used_),
               b=[float(v) for v in np.asarray(model.coef_)],
               V=np.asarray(model.covariance_).tolist())
    return out


def child(spec_path):
    specs = json.loads(Path(spec_path).read_text())
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", specs[0]["module"])
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    for i, s in enumerate(specs):
        if i:
            os.environ["XHDFE_GPU_BACKEND"] = s.get("backend", "cpu")
            for key in s.get("unset", []):
                os.environ.pop(key, None)
        print("RESULT " + json.dumps(fit_one(core, s)), flush=True)


class Runner:
    def __init__(self, workdir):
        self.workdir = workdir
        self.count = 0

    def run(self, module, specs, backend="cpu", env=None):
        self.count += 1
        for s in specs:
            s["module"] = str(module)
        path = self.workdir / f"case_{self.count:03d}.json"
        path.write_text(json.dumps(specs))
        e = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
        e.update(XHDFE_GPU_BACKEND=backend, XHDFE_MOBILITY_MODE="off", XHDFE_ABSORPTION_CACHE_MODE="off",
                 XHDFE_FE_STRUCTURE_MODE="off", XHDFE_AUTO_TEAM_COORDINATION="0",
                 XHDFE_EARLY_ROUTING_TRACE="1", XHDFE_DEBUG_SOLVER="1", OMP_WAIT_POLICY="passive")
        e.update(env or {})
        done = subprocess.run([sys.executable, "-B", "-I", __file__, "--child", str(path)], env=e,
                              capture_output=True, text=True, timeout=900)
        rows = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
        if len(rows) != len(specs):
            return [dict(name=s["name"], crash=f"rc={done.returncode} {done.stderr[-600:]}") for s in specs]
        routes = [l.split("route=", 1)[1].split()[0] for l in done.stderr.splitlines()
                  if "early_routing_trace" in l and "route=" in l]
        hits = [l for l in done.stderr.splitlines() if l.startswith("xhdfe solver:") and "cache_hit=1" in l]
        # The automatic gate's decision (XHDFE_SCHWARZ_DIAG=1): an attempt exists only after "-> SCHWARZ".
        gate_lines = [l for l in done.stderr.splitlines() if l.startswith("[schwarz-gate]")]
        gates = [l for l in gate_lines if "-> SCHWARZ" in l]
        for r in rows:
            r["routes"], r["cache_hits"], r["gate_opened"] = routes, len(hits), len(gates)
            r["gate_lines"] = gate_lines
        return rows


def record_header(path):
    """Method code and flags of an absorption-cache record (32-byte magic, the four key words, then six int32)."""
    import struct
    data = Path(path).read_bytes()
    return struct.unpack_from("<i", data, 76)[0], struct.unpack_from("<i", data, 84)[0]


def record_digest(data):
    """The digest of a v6 absorption-cache record without a saved-effects publication, rebuilt independently of
    xhdfe (absorption_cache_digest; the saved-effects variant is tests/savefe_cache_publication_contract.py). Used
    only to forge negative controls; checked first against records xhdfe wrote."""
    import hashlib
    import struct
    pos = 32
    words = [0x5848444645414253]

    def read(fmt):
        nonlocal pos
        values = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return values

    def blob(size):
        nonlocal pos
        value = bytes(data[pos:pos + size])
        pos += size
        return value

    def vector():
        size, = read("i")
        words.extend((size, *read(f"{size}i")))

    words.extend(read("4Q"))
    meta = read("6i4d3?3idi2d")
    nobs, cols = meta[:2]
    words.extend(meta)
    vector()
    vector()
    size, = read("q")
    words.extend((size, blob(8 * size)))
    size, = read("Q")
    words.extend((nobs, cols, size, blob(8 * size)))
    words.extend((0x5848444645563600, 0))
    if pos != len(data) - 32:
        raise ValueError("not a v6 record without a saved-effects publication")

    def to_word(value):
        if isinstance(value, float):
            value, = struct.unpack("<Q", struct.pack("<d", value))
        return struct.pack("<Q", int(value) % 2**64)

    out = hashlib.sha256(b"xhdfe-cache-sha256-blocks-v1")
    out.update(to_word(0x58484446454f5554) + to_word(len(words)))
    for node in words:
        if isinstance(node, bytes):
            leaves = [node[i:i + (1 << 20)] for i in range(0, len(node), 1 << 20)] or [b""]
            out.update(b"\1" + to_word(len(node)) + to_word(len(leaves)))
            for block in leaves:
                out.update(hashlib.sha256(b"C" + to_word(len(block)) + block).digest())
        else:
            out.update(b"\0" + to_word(node))
    return out.digest()


def close(a, b):
    import numpy as np
    a, b = np.asarray(a["b"]), np.asarray(b["b"])
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 1e-9 * np.maximum(1.0, np.abs(b))))


def close_v(a, b):
    import numpy as np
    va, vb = np.asarray(a["V"]), np.asarray(b["V"])
    if va.shape != vb.shape:
        return False
    d = np.sqrt(np.abs(np.outer(np.diag(vb), np.diag(vb))))
    return bool(np.all(np.abs(va - vb) <= 1e-8 * d))


def python_arm(args, runner, fail, info):
    mod = args.module
    after = dict(name="next_valid", design="two", method="auto")
    for design in ("tree", "two", "three", "p16"):
        s, a = runner.run(mod, [dict(name=f"schwarz_{design}", design=design, method="schwarz")])[0], \
            runner.run(mod, [dict(name=f"auto_{design}", design=design, method="auto")])[0]
        if s.get("crash") or s.get("refused") or s.get("method") != 4 or not s.get("converged") or \
                not s.get("certified") or "schwarz" not in s.get("routes", []):
            fail(f"python eligible {design}: {s}")
        elif a.get("refused") or not close(s, a) or not close_v(s, a):
            fail(f"python eligible {design}: b or V outside the limits against auto ({a.get('error')})")
        info(f"python eligible {design}: method {s.get('method')} routes {sorted(set(s.get('routes', [])))}")
    for spelling in ("pcg", "schwarz-pcg", "SCHWARZ"):
        s = runner.run(mod, [dict(name=spelling, design="two", method=spelling)])[0]
        if s.get("refused") or s.get("method") != 4 or "schwarz" not in s.get("routes", []):
            fail(f"python spelling {spelling}: {s}")
    refusals = [("onefe", {}, {}, CPU_REFUSAL), ("nofe", {}, {}, CPU_REFUSAL), ("weights", {}, {}, CPU_REFUSAL),
                ("p17", {}, {}, CPU_REFUSAL), ("slope", {}, {}, SLOPE_REFUSAL),
                ("two", {"retain_fes": True}, {}, CPU_REFUSAL),
                ("two", {}, {"XHDFE_USE_KRYLOV": "1"}, KRYLOV_REFUSAL)]
    for design, options, env, message in refusals:
        name = f"refuse_{design}_{'_'.join(options) or '_'.join(env) or 'plain'}"
        rows = runner.run(mod, [dict(name=name, design=design, method="schwarz", options=options),
                                dict(after, unset=list(env))], env=env)
        r, nxt = rows[0], rows[-1]
        if not r.get("refused") or message not in r.get("error", "") or r.get("estimates") or \
                r.get("lifecycle") != "failed" or "No estimates returned" not in r.get("error", ""):
            fail(f"python refusal {name}: {r}")
        if nxt.get("refused") or not nxt.get("converged"):
            fail(f"python refusal {name}: the next fit failed: {nxt}")
        info(f"python refusal {name}: {r.get('error', '')[:110]}")
    rows = runner.run(mod, [dict(name="cuda_on_cpu_module", design="two", method="schwarz"),
                            dict(after, backend="cpu")], backend="cuda")
    if not rows[0].get("refused") or UNAVAILABLE not in rows[0].get("error", "") or rows[1].get("refused"):
        fail(f"python CUDA on the CPU module: {rows}")
    if args.cuda_module:
        dev_after = dict(after, backend="cuda")
        for design, options, message in (("two", {}, CUDA_REFUSAL), ("tree", {}, CUDA_REFUSAL),
                                         ("slope", {}, CUDA_REFUSAL),
                                         ("weights", {"weighted_cpu_route": False}, CUDA_REFUSAL),
                                         ("weights", {"weighted_cpu_route": True}, CPU_REFUSAL)):
            name = f"cuda_refuse_{design}_{'route_' + str(options['weighted_cpu_route']) if options else 'plain'}"
            rows = runner.run(args.cuda_module, [dict(name=name, design=design, method="schwarz", options=options),
                                                 dev_after], backend="cuda")
            r, nxt = rows
            if not r.get("refused") or message not in r.get("error", "") or r.get("estimates"):
                fail(f"python {name}: {r}")
            if nxt.get("refused") or not nxt.get("gpu_used"):
                fail(f"python {name}: the next device fit: {nxt}")
            info(f"python {name}: {r.get('error', '')[:110]}")
    # An eligible explicit request that exhausts its budget: an error, no estimates, the next fit valid.
    rows = runner.run(mod, [dict(name="schwarz_budget", design="crossed", method="schwarz",
                                 options=dict(max_iter=2)), after])
    r, nxt = rows
    # Package C: the count is the iterations done (2/2), not one past the budget.
    if not r.get("refused") or "did not converge" not in r.get("error", "") or r.get("estimates") or \
            r.get("lifecycle") != "failed" or "No estimates returned" not in r.get("error", "") or \
            "iterations=2/2" not in r.get("error", ""):
        fail(f"python explicit Schwarz out of budget: {r}")
    if nxt.get("refused") or not nxt.get("converged"):
        fail(f"python explicit Schwarz out of budget: the next fit failed: {nxt}")
    info(f"python explicit Schwarz out of budget: {r.get('error', '')[:110]}")
    abandon = runner.run(mod, [dict(name="auto_gate_abandoned", design="crossed", method="auto",
                                    options=dict(max_iter=2, reduced_pcg=False))], env=GATE)[0]
    published = runner.run(mod, [dict(name="auto_gate_published", design="crossed", method="auto",
                                      options=dict(reduced_pcg=False))], env=GATE)[0]
    # The gate opened and Schwarz was tried, then abandoned (no route=schwarz): the selected sweep is declared.
    if abandon.get("refused") or abandon.get("method") != 1 or "schwarz" in abandon.get("routes", []) or \
            not abandon.get("gate_opened"):
        fail(f"python auto, Schwarz abandoned: declared {abandon.get('method')} ({abandon})")
    if published.get("refused") or published.get("method") != 4 or "schwarz" not in published.get("routes", []) or \
            not published.get("gate_opened"):
        fail(f"python auto, Schwarz published: declared {published.get('method')}")
    info(f"python auto provenance: abandoned declared {abandon.get('method')}, published {published.get('method')}")
    # The method benchmark (a mobility profile in write mode). Package C: its first candidate (plain Gauss-Seidel),
    # served by the open gate with a published projection, is adopted and the benchmark ends: one absorption (one
    # route schwarz), a profile that suggests auto with no symmetric, sparse or Krylov route; the candidate keeps a
    # sweep's internal code, its record stores that code with the Schwarz mark, and the hit declares 4 again.
    # The same with the gate's MLSMR in both bands (after the Jacobi-PCG bail, and the band below the switch):
    # one MLSMR absorption, code 6 declared, a sweep's code stored with the MLSMR state (128), the hit declaring 6.
    benchmarks = (("schwarz", "crossed", GATE, 4, 9, "-> SCHWARZ"),
                  ("mlsmr_bail", "ring", {**GATE, "XHDFE_GATE_MLSMR_ON_PCG_BAIL": "1"}, 6, 129, "-> MLSMR (PCG-bail"),
                  ("mlsmr_band", "ring", {**GATE, "XHDFE_SCHWARZ_MSWITCH": "100000000", "XHDFE_MLSMR_AUTO_MIN_PROJ": "1"},
                   6, 129, "-> MLSMR (proj"))
    for tag, design, gate_env, want, want_flags, gate_line in benchmarks:
        bench_cache = runner.workdir / f"benchmark_{tag}.cache"
        bench = {}
        for step in ("write", "read"):
            profile = runner.workdir / f"benchmark_{tag}_{step}.profile"
            bench[step] = runner.run(mod, [dict(name=f"auto_gate_benchmark_{tag}_{step}", design=design,
                                                method="auto", options=dict(reduced_pcg=False))],
                                     env={**gate_env, "XHDFE_MOBILITY_MODE": "write",
                                          "XHDFE_MOBILITY_PROFILE": str(profile),
                                          "XHDFE_ABSORPTION_CACHE": str(bench_cache),
                                          "XHDFE_ABSORPTION_CACHE_MODE": step})[0]
        write = bench["write"]
        routes, gates = write.get("routes", []), write.get("gate_lines", [])
        decisions = [l for l in gates if "proj_iters=" in l]  # one per absorption the gate saw
        if write.get("refused") or write.get("method") != want or len(decisions) != 1 or \
                sum(1 for l in gates if gate_line in l) != 1 or (tag == "schwarz" and routes != ["schwarz"]):
            fail(f"python auto, method benchmark ({tag}): declared {write.get('method')}, routes {routes}, "
                 f"gate {gates}")
        profile = runner.workdir / f"benchmark_{tag}_write.profile"
        suggestion = dict(l.split("=", 1) for l in profile.read_text().splitlines()
                          if l.startswith("suggest_")) if profile.exists() else {}
        if suggestion != {"suggest_symmetric": "0", "suggest_method": "auto", "suggest_sparse": "0",
                          "suggest_krylov": "0"}:
            fail(f"python method benchmark ({tag}): profile suggestion {suggestion}")
        header = record_header(bench_cache) if bench_cache.exists() else None
        if header is None or header[0] not in (1, 2, 3) or header[1] != want_flags:
            fail(f"python method benchmark ({tag}): record (method, flags) {header}, "
                 f"want a sweep's code with flags {want_flags}")
        if bench["read"].get("method") != want or bench["read"].get("cache_hits") != 1 or \
                bench["read"].get("b") != write.get("b") or bench["read"].get("V") != write.get("V"):
            fail(f"python method benchmark ({tag}): the hit {bench['read']}")
        info(f"python method benchmark ({tag}): declared {write.get('method')}, routes {routes}, "
             f"gate {[l.split('->', 1)[1].strip() for l in gates]}, record {header}, profile auto")
    cache = runner.workdir / "schwarz.cache"
    for step in ("write", "read"):
        r = runner.run(mod, [dict(name=f"cache_schwarz_{step}", design="two", method="schwarz")],
                       env={"XHDFE_ABSORPTION_CACHE": str(cache), "XHDFE_ABSORPTION_CACHE_MODE": step})[0]
        if r.get("refused") or r.get("method") != 4 or (step == "read") != (r.get("cache_hits") == 1):
            fail(f"python cache {step} of a Schwarz record: {r}")
    if not cache.exists() or record_header(cache) != (4, 9):
        fail(f"python Schwarz record (method, flags): {record_header(cache) if cache.exists() else None}")
    # The record written after an abandoned attempt is read back: the hit declares the selected sweep, as the fresh
    # fit did, with the same coefficients and covariance. The fresh fit shows the gate opened; the record carries
    # the abandoned attempt's state (16 with Gauss-Seidel selected, 32 with symmetric Gauss-Seidel).
    sizes = []
    for symmetric, want, flags in ((False, 1, 17), (True, 2, 33)):
        tag = "sgs" if symmetric else "gs"
        abandoned = runner.workdir / f"abandoned_{tag}.cache"
        options = dict(max_iter=2, reduced_pcg=False, symmetric_sweep=symmetric)
        rows = {}
        for step in ("write", "read"):
            rows[step] = runner.run(mod, [dict(name=f"cache_abandoned_{tag}_{step}", design="crossed", method="auto",
                                               options=options)],
                                    env={**GATE, "XHDFE_ABSORPTION_CACHE": str(abandoned),
                                         "XHDFE_ABSORPTION_CACHE_MODE": step})[0]
            r = rows[step]
            if r.get("refused") or r.get("method") != want or (step == "read") != (r.get("cache_hits") == 1):
                fail(f"python cache {step} of the abandoned attempt's record ({tag}): {r}")
        if not rows["write"].get("gate_opened") or "schwarz" in rows["write"].get("routes", []):
            fail(f"python cache write of the abandoned attempt ({tag}): the gate did not open, or Schwarz published")
        if not abandoned.exists() or record_header(abandoned) != (4, flags):
            fail(f"python abandoned attempt's record ({tag}): (method, flags) "
                 f"{record_header(abandoned) if abandoned.exists() else None}, want (4, {flags})")
        if rows["read"].get("b") != rows["write"].get("b") or rows["read"].get("V") != rows["write"].get("V"):
            fail(f"python cache hit of the abandoned attempt's record ({tag}): b or V differ from the fresh fit")
        sizes.append(abandoned.stat().st_size if abandoned.exists() else 0)
    info(f"python cache: files {cache.stat().st_size if cache.exists() else 0} and {sizes} bytes")
    # A record without the Schwarz mark under the explicit request's key (a Gauss-Seidel record of the same data,
    # its key replaced and its digest rebuilt) must not serve that request: a miss, and the fit runs Schwarz.
    gs_cache = runner.workdir / "gauss_seidel.cache"
    r = runner.run(mod, [dict(name="cache_gs_write", design="two", method="gauss-seidel")],
                   env={"XHDFE_ABSORPTION_CACHE": str(gs_cache), "XHDFE_ABSORPTION_CACHE_MODE": "write"})[0]
    if r.get("refused") or not gs_cache.exists() or not cache.exists():
        fail(f"python forged record: the Gauss-Seidel record was not written: {r}")
        return
    original, keyed = gs_cache.read_bytes(), cache.read_bytes()
    if record_digest(original) != original[-32:] or record_digest(keyed) != keyed[-32:]:
        fail("python forged record: the independent digest does not reproduce xhdfe's records")
        return
    forged = bytearray(original)
    forged[32:64] = keyed[32:64]
    forged[-32:] = record_digest(forged)
    forged_path = runner.workdir / "gauss_seidel_under_schwarz_key.cache"
    forged_path.write_bytes(bytes(forged))
    r = runner.run(mod, [dict(name="cache_forged_read", design="two", method="schwarz")],
                   env={"XHDFE_ABSORPTION_CACHE": str(forged_path), "XHDFE_ABSORPTION_CACHE_MODE": "read"})[0]
    if r.get("refused") or r.get("cache_hits") or r.get("method") != 4 or "schwarz" not in r.get("routes", []):
        fail(f"python forged record (Gauss-Seidel content under the explicit key): {r}")
    info(f"python forged record: cache_hits {r.get('cache_hits')}, declared {r.get('method')}, "
         f"routes {sorted(set(r.get('routes', [])))}")


STATA_DO = r"""
assert `"`: env HOME'"' == `"{home}"'
assert c(sysdir_plus) == "~/ado/plus/"
set more off
set linesize 255
sysdir set PERSONAL "{home}/personal"
sysdir set SITE "{home}/site"
adopath ++ "{pkg}"
set processors 2
clear
set seed 20261214
set obs 4000
gen long f1 = floor(runiform() * 400)
gen long f2 = floor(runiform() * 50)
gen double x1 = rnormal()
gen double x2 = rnormal()
gen double z = rnormal()
gen double w = 0.5 + 1.5 * runiform()
gen double y = x1 + x2 + rnormal()
foreach m in schwarz pcg schwarz-pcg SCHWARZ {{
    xhdfe y x1 x2, absorb(f1 f2) absorptionmethod(`m')
    display "STATA_METHOD `m' " e(absorption_method_used) " " e(converged)
}}
local refused 0
capture noisily xhdfe y x1 x2, absorb(f1) absorptionmethod(schwarz)
display "STATA_REFUSAL onefe " _rc " [`e(cmd)']"
capture noisily xhdfe y x1 x2 [aw=w], absorb(f1 f2) absorptionmethod(schwarz)
display "STATA_REFUSAL weights " _rc " [`e(cmd)']"
capture noisily xhdfe y x1 x2, absorb(f1 f2##c.z) absorptionmethod(schwarz)
display "STATA_REFUSAL slope " _rc " [`e(cmd)']"
capture noisily xhdfe y x1 x2, absorb(f1 f2, savefe) absorptionmethod(schwarz)
display "STATA_REFUSAL savefe " _rc " [`e(cmd)']"
{cuda}
display "{marker}"
"""

STATA_CUDA = """capture noisily xhdfe y x1 x2, absorb(f1 f2) absorptionmethod(schwarz) gpubackend(cuda)
display "STATA_REFUSAL cuda " _rc " [`e(cmd)']\""""


def stata_arm(args, workdir, fail, info):
    stata = shutil.which(args.stata)
    if not stata:
        fail("Stata arm requested but stata-mp was not found")
        return
    home, tmp = workdir / "stata_home", workdir / "stata_tmp"
    for d in (home, home / "personal", home / "site", tmp):
        d.mkdir(parents=True, exist_ok=True)
    if " " in str(tmp):
        fail("STATATMP must not contain spaces")
        return
    do = workdir / "schwarz_request.do"
    do.write_text(STATA_DO.format(home=home, pkg=Path(args.stata_package).resolve(), marker=MARKER,
                                  cuda=STATA_CUDA if args.stata_cuda else ""))
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    env.update(HOME=str(home), STATATMP=str(tmp))
    done = subprocess.run([stata, "-q", "-b", "do", do.name], cwd=workdir, env=env, capture_output=True,
                          text=True, timeout=900)
    log = (workdir / "schwarz_request.log").read_text(errors="replace")
    if done.returncode or MARKER not in log.splitlines():
        fail(f"Stata session incomplete: {log[-1500:]}")
        return
    for m in ("schwarz", "pcg", "schwarz-pcg", "SCHWARZ"):
        if not re.search(rf"^STATA_METHOD {re.escape(m)} 4 1$", log, re.M):
            fail(f"Stata absorptionmethod({m}) did not declare 4")
    names = ["onefe", "weights", "slope", "savefe"] + (["cuda"] if args.stata_cuda else [])
    for name in names:
        if not re.search(rf"^STATA_REFUSAL {name} 198 \[\]$", log, re.M):
            fail(f"Stata refusal {name}: not r(198) with an empty e()")
    for message in (CPU_REFUSAL, SLOPE_REFUSAL) + ((CUDA_REFUSAL,) if args.stata_cuda else ()):
        if message not in log:
            fail(f"Stata: message absent from the log: {message}")
    info(f"Stata arm: {len(names)} refusals and four spellings checked in {workdir / 'schwarz_request.log'}")


R_SCRIPT = r"""
library(xhdfe, lib.loc = "{lib}")
set.seed(20261214)
n <- 4000
d <- data.frame(f1 = sample.int(400, n, TRUE), f2 = sample.int(50, n, TRUE), x1 = rnorm(n), x2 = rnorm(n), z = rnorm(n))
d$y <- d$x1 + d$x2 + rnorm(n)
m <- xhdfe_fit(d$y, as.matrix(d[c("x1", "x2")]), fes = as.list(d[c("f1", "f2")]), absorption_method = "schwarz",
               threads = 2, backend = "cpu")
cat("R_FIT", m$absorption_method_used, m$absorption_method_code, "\n")
dm <- xhdfe_demean(y ~ x1 + x2 | f1 + f2, d, absorption_method = "schwarz", threads = 2, backend = "cpu")
cat("R_DEMEAN", dm$absorption_method_used, dm$schwarz_used, "\n")
# partial_out through the absorption cache: the hit reports the Schwarz transform it reads back.
Sys.setenv(XHDFE_ABSORPTION_CACHE = "{cache}", XHDFE_DEBUG_SOLVER = "1")
for (step in c("write", "read")) {{
  Sys.setenv(XHDFE_ABSORPTION_CACHE_MODE = step)
  dc <- xhdfe_demean(y ~ x1 + x2 | f1 + f2, d, absorption_method = "schwarz", threads = 2, backend = "cpu")
  cat("R_DEMEAN_CACHE", step, dc$absorption_method_used, dc$schwarz_used, identical(dc$demeaned, dm$demeaned), "\n")
}}
Sys.unsetenv(c("XHDFE_ABSORPTION_CACHE", "XHDFE_ABSORPTION_CACHE_MODE", "XHDFE_DEBUG_SOLVER"))
e <- tryCatch({{xhdfe_fit(d$y, as.matrix(d[c("x1", "x2")]), fes = as.list(d[c("f1", "f2")]), absorption_method = "schwarz",
                          slopes = list(list(fe = 2L, values = d$z, include_intercept = TRUE)), threads = 2,
                          backend = "cpu"); "estimates"}}, error = function(e) conditionMessage(e))
cat("R_SLOPE", e, "\n")
"""


def r_arm(args, workdir, fail, info):
    rscript = shutil.which(args.rscript)
    if not rscript:
        fail("R arm requested but Rscript was not found")
        return
    script = workdir / "schwarz_request.R"
    script.write_text(R_SCRIPT.format(lib=Path(args.r_library).resolve(), cache=workdir / "demean_schwarz.cache"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_")}
    done = subprocess.run([rscript, str(script)], env=env, capture_output=True, text=True, timeout=900)
    out = done.stdout + done.stderr
    (workdir / "schwarz_request.Rout").write_text(out)
    if not re.search(r"^R_FIT schwarz 4\s*$", done.stdout, re.M):
        fail(f"R xhdfe_fit with Schwarz: {out[-800:]}")
    if not re.search(r"^R_DEMEAN schwarz TRUE\s*$", done.stdout, re.M):
        fail(f"R xhdfe_demean with Schwarz: {out[-800:]}")
    # The write is a fresh partial_out and the read a hit; both report the Schwarz transform, equal to the fresh one.
    for step in ("write", "read"):
        if not re.search(rf"^R_DEMEAN_CACHE {step} schwarz TRUE TRUE\s*$", done.stdout, re.M):
            fail(f"R xhdfe_demean through the absorption cache ({step}): {out[-800:]}")
    hits = re.findall(r"xhdfe partial_out: cache_hit=(\d)", done.stderr)
    if hits[-2:] != ["0", "1"]:
        fail(f"R xhdfe_demean through the absorption cache: the read was not a hit ({hits})")
    if SLOPE_REFUSAL not in done.stdout:
        fail(f"R slope refusal: {out[-800:]}")
    info("R arm: xhdfe_fit, xhdfe_demean (fresh and through the cache) and the slope refusal checked")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--child")
    ap.add_argument("--module", type=Path)
    ap.add_argument("--cuda-module", type=Path)
    ap.add_argument("--stata-package", type=Path)
    ap.add_argument("--stata-cuda", action="store_true", help="add the CUDA refusal to the Stata arm")
    ap.add_argument("--stata", default="stata-mp")
    ap.add_argument("--r-library", type=Path)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--workdir", type=Path)
    a = ap.parse_args()
    if a.child:
        child(a.child)
        return 0
    if not a.module:
        ap.error("--module is required")
    failures = []

    def fail(message):
        failures.append(message)
        print("FAIL", message, flush=True)

    def info(message):
        print("INFO", message, flush=True)

    holder = None
    if a.workdir:
        workdir = a.workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=False)
    else:
        holder = tempfile.TemporaryDirectory(prefix="schwarz_request_")
        workdir = Path(holder.name)
    runner = Runner(workdir)
    python_arm(a, runner, fail, info)
    if a.stata_package:
        stata_arm(a, workdir, fail, info)
    if a.r_library:
        r_arm(a, workdir, fail, info)
    print("SCHWARZ_REQUEST_CONTRACT_PASS" if not failures else
          f"SCHWARZ_REQUEST_CONTRACT_FAIL {len(failures)} failures", flush=True)
    if holder:
        holder.cleanup()
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
