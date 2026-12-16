#!/usr/bin/env python3
"""The team pass of the degrees-of-freedom components (package A, item A3;
corrections M2 and M4 of 23 November 2026): count_pairs_on_team in
src/hdfe_regressor_v11.cpp, against counts known by construction.

Builds nothing; never run during a timing campaign. Synthetic data only, made in each
child process from fixed seeds; nothing is read from disk but the module.

    python3 -I tests/dof_team_components_contract.py --module <module> [--only counts|alloc]

The data. Every design has more than 2^20 rows (the pass needs 2^20), three or four
effects coded so that the core takes Dense, DenseMap and Rows lookups, pairs above and
below 2^28 cells, and component counts known by construction: each effect's levels lie
in disjoint blocks ("worlds") of hidden labels, two effects meet only inside the
worlds they share, and spanning chains of rows connect every world inside. The
redundancy of an effect is the largest count over its pairs with the effects before it,
so every design is fitted in several orders of the effects: each pair is the first pair
of one order, where its count is the redundancy of the second effect itself, and a
wrong count cannot hide behind a larger one.
  tri     A (Rows, 36 000 levels in 6 worlds x,y), B (Dense, 15 000 in 3 worlds x), C
          (DenseMap, 600 in 2 worlds y): counts AB 3 (5.4e8 cells), AC 2, BC 1.
  quad    the same with a world z and D (Dense, 100 levels in 4 worlds z): AB 3, AC 2,
          AD 4, BC 1, BD 1, CD 1.
  bridge  P (Rows) and Q (Dense) in two worlds joined only by the last row: PQ is 1 with
          that row and 2 without it, and stays open to the end of the pass; R and S
          (DenseMap and Dense, few levels) form a pair that closes in the first block;
          runs of repeated rows. Fitted, with and without the last row, in all six
          orders, so that PR, PS, QR and QS are each the first pair once too.

The scenarios.
  counts  every design and order at 1 (today's loop), 2, 3, 4, 8, 16, 24 and 48 threads,
          five times at 16 and 48, in three fresh processes: plain, with
          XHDFE_PROFILE_CPU=1, and with XHDFE_SPARSE_RANK_VERIFY=1 too. Every fit must
          publish the known redundancies, the levels of every effect as built, and the
          df_a they give (levels less redundancies; 36 000 + 15 000 + 600 - 3 - 2 = 51 595
          for tri in the order A, B, C). Under the profile (the
          positive control) a fit must print one "site=components path=team" line per pair,
          one "site=components_pass" line and no line of today's paths where the pass runs
          (two or more threads), and no path=team line at one thread. Under the verify
          mode today's function recounts every pair the pass counted: no
          "sparse_rank_verify ... ok=0" line anywhere, and an "ok=1" line for the
          components where the pass ran.
  alloc   XHDFE_TEST_DOF_TEAM_ALLOC_FAIL=k, one fresh process each (the switch is read
          once): the k-th allocation of every pass fails. The pass has ALLOCATIONS (7)
          allocations: for k = 1 to 7 every fit must fall back, publishing what the fit
          without the switch publishes (redundancies, df_a, coefficients, standard
          errors, by bytes) and showing today's loop (no path=team line); at k = 8 every
          fit must show path=team again with the same numbers; the fit without the
          switch must show path=team.
--only takes counts or alloc. In every process of both scenarios (the three of counts; the
base and each k of alloc) the fits planned are the fits judged: the plan must have a fit and
the labels the child returns must be exactly the labels planned, each once. Prints
DOF_TEAM_CONTRACT_PASS, or DOF_TEAM_CONTRACT_FAIL with the failed checks (a run that made no
check fails).
"""
import argparse
import contextlib
from collections import Counter
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def run_child(*args, **kwargs):
    """subprocess.run of one child fit; with XHDFE_TEST_LOCK naming a lock file (read by this parent only), the
    child runs holding that file's flock, one hold per child (package D, 24nov2026: a machine shared with timing
    measurements)."""
    path = os.environ.get("XHDFE_TEST_LOCK")
    if not path:
        return subprocess.run(*args, **kwargs)
    import fcntl
    with open(path) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return subprocess.run(*args, **kwargs)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)

# The counts each design was built with (the bridge design with and without its last row).
EXPECTED = {
    "tri": {("A", "B"): 3, ("A", "C"): 2, ("B", "C"): 1},
    "quad": {("A", "B"): 3, ("A", "C"): 2, ("B", "C"): 1, ("A", "D"): 4, ("B", "D"): 1, ("C", "D"): 1},
    "bridge": {("P", "Q"): 1, ("P", "R"): 1, ("P", "S"): 1, ("Q", "R"): 1, ("Q", "S"): 1, ("R", "S"): 1},
    "bridge_cut": {("P", "Q"): 2, ("P", "R"): 1, ("P", "S"): 1, ("Q", "R"): 1, ("Q", "S"): 1, ("R", "S"): 1},
}
THREADS = [1, 2, 3, 4, 8, 16, 24, 48]
REPEATS = {16: 5, 48: 5}
ALLOC_THREADS = [4, 16]
# The allocations of count_pairs_on_team (src/hdfe_regressor_v11.cpp): the plan, first,
# up, open, done, partial and the counts. Whoever adds an allocation to the pass (and its
# injection point) updates this number.
ALLOCATIONS = 7
# The levels each effect was built with.
LEVELS = {"A": 36000, "B": 15000, "C": 600, "D": 100, "P": 30000, "Q": 20000, "R": 60, "S": 30}
TEAM = "site=components path=team "
PASS = "site=components_pass path=team "


def load(path):
    spec = importlib.util.spec_from_file_location("py_hdfe_v11", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def captured_stderr(path):
    """Route file descriptor 2 (where the C++ core writes) to `path`."""
    sys.stderr.flush()
    saved = os.dup(2)
    with open(path, "w") as sink:
        os.dup2(sink.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)


# --- Synthetic data -------------------------------------------------------------------

def rows_coding(codes, rng, ratio=9.0):
    """Distinct raw values spread over about ratio * n (a range above 2n that the bitmap
    index takes on a team: a Rows lookup), in a random order of the levels."""
    levels = int(codes.max()) + 1
    span = int(ratio * codes.size)
    values = np.sort(rng.choice(span, size=levels, replace=False))
    return values[rng.permutation(levels)][codes].astype(np.int32)


def dense_coding(codes):
    """Every level of a compact range: a Dense lookup."""
    return codes.astype(np.int32)


def densemap_coding(codes):
    """A compact range with holes: a DenseMap lookup."""
    return (2 * codes + 1).astype(np.int32)


class Worlds:
    """Effects whose levels lie in worlds of hidden labels: name -> (the labels it is
    confined to, levels per world). A level's code is its world (the labels in mixed
    radix) times the levels per world plus its index in the world."""

    def __init__(self, labels, effects, rng):
        self.labels = labels            # label -> number of values
        self.effects = effects          # name -> (tuple of labels, levels per world)
        self.rng = rng

    def levels(self, name):
        labs, per = self.effects[name]
        return int(np.prod([self.labels[l] for l in labs], dtype=np.int64)) * per

    def code(self, name, hidden, local):
        labs, per = self.effects[name]
        world = np.zeros_like(local)
        for l in labs:
            world = world * self.labels[l] + hidden[l]
        return world * per + local

    def labels_of(self, name, codes):
        labs, per = self.effects[name]
        world = codes // per
        out = {}
        for l in reversed(labs):
            out[l] = world % self.labels[l]
            world = world // self.labels[l]
        return out

    def rows(self, hidden, fixed):
        """Complete rows: the levels in `fixed`, and every other effect at random inside
        its world; hidden labels not given are drawn at random."""
        count = next(iter(fixed.values())).size
        hidden = dict(hidden)
        for l, v in self.labels.items():
            if l not in hidden:
                hidden[l] = self.rng.integers(0, v, size=count)
        out = dict(fixed)
        for name, (_, per) in self.effects.items():
            if name not in out:
                out[name] = self.code(name, hidden, self.rng.integers(0, per, size=count))
        return out

    def random_rows(self, count):
        hidden = {l: self.rng.integers(0, v, size=count) for l, v in self.labels.items()}
        return self.rows(hidden, {name: self.code(name, hidden, self.rng.integers(0, per, size=count))
                                  for name, (_, per) in self.effects.items()})

    def chain_rows(self, e1, e2):
        """Rows that connect all the levels of e1 and e2 inside every world of the labels
        they share, and nothing across: in each such world, with L1 and L2 its levels of
        e1 and e2, rows (L1[t], L2[t]) and (L1[t], L2[t + 1]) (indices modulo the sizes)
        for t up to the larger size. Every level of L2 is a partner, consecutive partners
        meet through a level of L1, and every level of L1 hangs on them."""
        shared = [l for l in self.effects[e1][0] if l in self.effects[e2][0]]
        all1 = np.arange(self.levels(e1))
        all2 = np.arange(self.levels(e2))
        lab1, lab2 = self.labels_of(e1, all1), self.labels_of(e2, all2)
        key1 = np.zeros(all1.size, dtype=np.int64)
        key2 = np.zeros(all2.size, dtype=np.int64)
        for l in shared:
            key1 = key1 * self.labels[l] + lab1[l]
            key2 = key2 * self.labels[l] + lab2[l]
        parts = []
        for key in np.unique(key1):
            l1, l2 = all1[key1 == key], all2[key2 == key]
            t = np.arange(max(l1.size, l2.size))
            a = np.repeat(l1[t % l1.size], 2)
            b = np.empty(2 * t.size, dtype=np.int64)
            b[0::2] = l2[t % l2.size]
            b[1::2] = l2[(t + 1) % l2.size]
            hidden = {}
            hidden.update(self.labels_of(e1, a))
            hidden.update(self.labels_of(e2, b))
            parts.append(self.rows(hidden, {e1: a, e2: b}))
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def components(a, b):
    """Connected components of the bipartite graph of two coded effects (a check of the
    generator only; the expected counts are those of the construction)."""
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        return None
    na, nb = int(a.max()) + 1, int(b.max()) + 1
    graph = coo_matrix((np.ones(a.size), (a, na + b)), shape=(na + nb, na + nb))
    return int(connected_components(graph, directed=False)[0])


def assemble(parts, rng):
    names = list(parts[0].keys())
    out = {k: np.concatenate([p[k] for p in parts]) for k in names}
    order = rng.permutation(out[names[0]].size)
    return {k: v[order] for k, v in out.items()}


def design(kind):
    rng = np.random.default_rng({"tri": 20261123, "quad": 20261124, "bridge": 20261125}[kind])
    if kind in ("tri", "quad"):
        labels = {"x": 3, "y": 2}
        effects = {"A": (("x", "y"), 6000), "B": (("x",), 5000), "C": (("y",), 300)}
        pairs = [("A", "B"), ("A", "C"), ("B", "C")]
        coding = {"A": "rows", "B": "dense", "C": "densemap"}
        if kind == "quad":
            labels["z"] = 4
            effects = {"A": (("x", "y", "z"), 1500), "B": (("x",), 5000), "C": (("y",), 300),
                       "D": (("z",), 25)}
            pairs += [("A", "D"), ("B", "D"), ("C", "D")]
            coding["D"] = "dense"
        w = Worlds(labels, effects, rng)
        chains = [w.chain_rows(e1, e2) for (e1, e2) in pairs]
        chained = sum(c["A"].size for c in chains)
        n = 2 ** 20 + 4099
        data = assemble(chains + [w.random_rows(n - chained)], rng)
    else:
        labels = {"x": 2}
        effects = {"P": (("x",), 15000), "Q": (("x",), 10000), "R": ((), 60), "S": ((), 30)}
        coding = {"P": "rows", "Q": "dense", "R": "densemap", "S": "dense"}
        w = Worlds(labels, effects, rng)
        head = w.chain_rows("R", "S")  # the first rows: R and S close in the first block
        middle = [w.chain_rows(e1, e2) for (e1, e2) in
                  [("P", "Q"), ("P", "R"), ("P", "S"), ("Q", "R"), ("Q", "S")]]
        chained = head["P"].size + sum(c["P"].size for c in middle)
        n = 2 ** 20 + 2053
        body = assemble(middle + [w.random_rows(n - 1 - chained - 30000)], rng)
        # repeated rows: 15 000 rows each written three times in a row
        reps = np.ones(body["P"].size, dtype=np.int64)
        reps[rng.choice(body["P"].size, size=15000, replace=False)] = 3
        body = {k: np.repeat(v, reps) for k, v in body.items()}
        # the bridge, the last row: a level of P of world 0 and one of Q of world 1
        # (both in other rows too, so neither is a singleton)
        bridge = {"P": np.array([0]), "Q": np.array([10000]), "R": np.array([0]), "S": np.array([0])}
        data = {k: np.concatenate([head[k], body[k], bridge[k]]) for k in effects}
    names = list(effects)
    out = {}
    for name in names:
        codes = data[name].astype(np.int64)
        out[name] = (rows_coding(codes, rng) if coding[name] == "rows" else
                     dense_coding(codes) if coding[name] == "dense" else densemap_coding(codes))
    n = out[names[0]].size
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(size=n)
    for name in names:
        y = y + rng.normal(size=int(data[name].max()) + 1)[data[name]]
    return {"y": y, "X": np.asfortranarray(x.reshape(-1, 1)), "fes": out, "codes": data, "names": names}


def orders(names, expected):
    """One order of the effects per pair, with that pair first (the others after it in
    their order), and the redundancies it must publish."""
    count = {}
    for (a, b), c in expected.items():
        count[(a, b)] = count[(b, a)] = c
    out = []
    for (a, b) in expected:
        order = [a, b] + [e for e in names if e not in (a, b)]
        red = [0] + [max(count[(order[j], order[d])] for j in range(d)) for d in range(1, len(order))]
        out.append((order, red))
    return out


# --- Child: fits of one process ---------------------------------------------------------

def child(args):
    core = load(args.module)
    out_dir = Path(args.out)
    plan = json.loads(args.plan)
    designs = {}
    for item in plan:
        kind = item["design"]
        if kind not in designs:
            designs[kind] = design(kind)
            d = designs[kind]
            found = {}
            for variant in ([kind, "bridge_cut"] if kind == "bridge" else [kind]):
                cut = slice(0, -1) if variant == "bridge_cut" else slice(None)
                for (a, b) in EXPECTED[variant]:
                    got = components(d["codes"][a][cut], d["codes"][b][cut])
                    if got is not None:
                        found[f"{variant}:{a}{b}"] = got
            print("GENERATOR " + json.dumps({"design": kind, "n": int(d["y"].size), "components": found}),
                  flush=True)
    for item in plan:
        d = designs[item["design"]]
        last = d["y"].size - (1 if item.get("cut") else 0)
        fes = [d["fes"][name][:last] for name in item["order"]]
        log = out_dir / f"{item['label']}.stderr"
        rec = {"label": item["label"]}
        try:
            reg = core.HdfeRegressor(se_type="unadjusted", tol=1e-8, num_threads=item["threads"],
                                     drop_singletons=True, tolerance_mode="reghdfe-comparable")
            with captured_stderr(log):
                reg.fit(d["y"][:last], np.asfortranarray(d["X"][:last]), fes=fes)
            rec.update(redundant=[int(v) for v in np.asarray(reg.fe_redundant_)],
                       levels=[int(v) for v in np.asarray(reg.fe_num_levels_)],
                       df_a=int(reg.df_a_), n=int(reg.nobs_) if hasattr(reg, "nobs_") else None,
                       singletons=int(reg.num_singletons_) if hasattr(reg, "num_singletons_") else None,
                       threads_used=int(reg.threads_used_),
                       coef=np.asarray(reg.coef_).tobytes().hex(), stderr=np.asarray(reg.stderr_).tobytes().hex())
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
        lines = log.read_text().splitlines() if log.exists() else []
        rec["team"] = sum(TEAM in l for l in lines)
        rec["pass"] = sum(PASS in l for l in lines)
        rec["other_paths"] = sum("site=components path=" in l and TEAM not in l for l in lines)
        rec["modes"] = sorted({tok for l in lines if TEAM in l for tok in l.split() if tok.startswith(("base=", "other="))})
        rec["ok0"] = sum("sparse_rank_verify" in l and " ok=0" in l for l in lines)
        rec["ok1_components"] = sum("sparse_rank_verify site=components ok=1" in l for l in lines)
        print("RESULT " + json.dumps(rec), flush=True)
    return 0


def launch(script, module, out, plan, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("XHDFE_") and k not in (
        "LD_LIBRARY_PATH", "OMP_THREAD_LIMIT", "OMP_PLACES", "OMP_PROC_BIND", "OMP_NUM_THREADS")}
    env.update(XHDFE_GPU_BACKEND="cpu", XHDFE_ABSORPTION_CACHE_MODE="off", XHDFE_FE_STRUCTURE_MODE="off",
               XHDFE_AUTO_TEAM_COORDINATION="0", OMP_WAIT_POLICY="passive")
    env.update(env_extra)
    done = run_child([sys.executable, "-B", "-I", str(script), "--module", str(module), "--child",
                           "--out", str(out), "--plan", json.dumps(plan)],
                          env=env, capture_output=True, text=True)
    results, generator = [], []
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            results.append(json.loads(line[7:]))
        elif line.startswith("GENERATOR "):
            generator.append(json.loads(line[10:]))
    return done.returncode, results, generator, done.stderr[-2000:]


# --- Parent ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--only", choices=["counts", "alloc"], default=None)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--plan", default="")
    args = ap.parse_args()
    if args.child:
        return child(args)
    script = Path(__file__).resolve()
    failures = []
    checks = 0

    def check(ok, what):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(what)
            print("FAIL " + what, flush=True)

    def judged(results, plan, tag):
        """The fits planned are the fits judged: the plan has a fit and no label twice, and the
        child returned exactly the labels planned, each once. Returns the results by label."""
        planned = Counter(item["label"] for item in plan)
        returned = Counter(r.get("label") for r in results)
        check(len(plan) > 0 and len(planned) == len(plan), f"{tag}: the plan has no fit or repeats a label")
        check(returned == planned,
              f"{tag}: {len(results)} results with {len(returned)} labels for {len(plan)} fits planned; missing "
              f"{sorted(set(planned) - set(returned))[:3]}, unplanned or repeated "
              f"{sorted(str(k) for k, c in returned.items() if c > planned.get(k, 0))[:3]}")
        return {r["label"]: r for r in results if "label" in r}

    names = {"tri": ["A", "B", "C"], "quad": ["A", "B", "C", "D"], "bridge": ["P", "Q", "R", "S"]}
    cases = []  # (label, design, cut, order, redundancies)
    for kind in ("tri", "quad", "bridge", "bridge_cut"):
        base = "bridge" if kind.startswith("bridge") else kind
        for order, red in orders(names[base], EXPECTED[kind]):
            cases.append((f"{kind}_{''.join(order)}", base, kind == "bridge_cut", order, red))

    with tempfile.TemporaryDirectory(prefix="dof_team_contract_") as tmp:
        tmp = Path(tmp)
        if args.only in (None, "counts"):
            plan = []
            for t in THREADS:
                for rep in range(REPEATS.get(t, 1)):
                    for label, base, cut, order, red in cases:
                        plan.append({"label": f"{label}_t{t}_r{rep}", "design": base, "cut": cut,
                                     "order": order, "threads": t, "red": red})
            for variant, env_extra in (("plain", {}), ("profile", {"XHDFE_PROFILE_CPU": "1"}),
                                       ("verify", {"XHDFE_SPARSE_RANK_VERIFY": "1", "XHDFE_PROFILE_CPU": "1"})):
                out = tmp / variant
                out.mkdir()
                rc, results, generator, err = launch(script, args.module, out, plan, env_extra)
                check(rc == 0, f"counts/{variant}: child rc={rc}, {len(results)} of {len(plan)} fits; {err[-300:]}")
                for g in generator:
                    for key, found in g["components"].items():
                        built, pair = key.split(":")
                        want = EXPECTED[built][(pair[0], pair[1])]
                        check(found == want, f"generator {built} {pair}: {found} components, built {want}")
                by_label = judged(results, plan, f"counts/{variant}")
                for item in plan:
                    r = by_label.get(item["label"], {"error": "missing"})
                    tag = f"counts/{variant}/{item['label']}"
                    if "error" in r:
                        check(False, f"{tag}: {r['error']}")
                        continue
                    check(r["redundant"] == item["red"], f"{tag}: redundancies {r['redundant']}, built {item['red']}")
                    built_levels = [LEVELS[e] for e in item["order"]]
                    check(r["levels"] == built_levels, f"{tag}: levels {r['levels']}, built {built_levels}")
                    check(r["df_a"] == sum(built_levels) - sum(item["red"]),
                          f"{tag}: df_a {r['df_a']}, built {sum(built_levels) - sum(item['red'])}")
                    check(r["singletons"] in (0, None), f"{tag}: {r['singletons']} singletons dropped")
                    team = item["threads"] >= 2
                    npairs = len(item["order"]) * (len(item["order"]) - 1) // 2
                    if variant == "profile":  # the positive control: which path counted
                        if team:
                            check(r["team"] == npairs and r["pass"] == 1 and r["other_paths"] == 0,
                                  f"{tag}: {r['team']} path=team lines (want {npairs}), {r['pass']} pass lines, "
                                  f"{r['other_paths']} lines of today's paths")
                        else:
                            check(r["team"] == 0 and r["pass"] == 0 and r["other_paths"] >= 1,
                                  f"{tag}: one thread printed {r['team']} path=team lines, {r['other_paths']} of today's")
                    if variant == "verify":  # today's function recounts every pair the pass counted
                        check(r["ok0"] == 0, f"{tag}: {r['ok0']} verify lines with ok=0")
                        if team:
                            check(r["team"] == npairs and r["pass"] == 1 and r["ok1_components"] >= 1,
                                  f"{tag}: {r['team']} path=team lines (want {npairs}), {r['pass']} pass lines, "
                                  f"{r['ok1_components']} verify ok=1 lines for the components")
                # the same df_a across every team and repetition of a case
                for label, base, cut, order, red in cases:
                    seen = {by_label[i["label"]]["df_a"] for i in plan
                            if i["label"].startswith(label + "_t") and "df_a" in by_label.get(i["label"], {})}
                    check(len(seen) == 1, f"counts/{variant}/{label}: df_a {sorted(seen)} across teams")
                modes = sorted({m for r in results for m in r.get("modes", [])})
                if variant == "profile":
                    for mode in ("rows", "dense", "densemap"):
                        check(any(m.endswith("=" + mode) for m in modes), f"counts: no path=team line with a {mode} lookup")
                print(f"counts/{variant}: {len(results)} fits, lookups on path=team: {' '.join(modes)}", flush=True)

        if args.only in (None, "alloc"):
            alloc_cases = [c for c in cases if c[0] in ("tri_ABC", "bridge_PQRS")]
            plan = []
            for t in ALLOC_THREADS:
                for label, base, cut, order, red in alloc_cases:
                    plan.append({"label": f"{label}_t{t}", "design": base, "cut": cut, "order": order,
                                 "threads": t, "red": red})
            out = tmp / "alloc_base"
            out.mkdir()
            rc, base_results, _, err = launch(script, args.module, out, plan, {"XHDFE_PROFILE_CPU": "1"})
            check(rc == 0 and all("error" not in r for r in base_results), f"alloc/base: rc={rc}; {err[-300:]}")
            base = judged(base_results, plan, "alloc/base")
            check(all(base.get(item["label"], {}).get("team", 0) > 0 for item in plan),
                  "alloc/base: the pass did not run without the switch")
            for k in range(1, ALLOCATIONS + 2):
                out = tmp / f"alloc_k{k}"
                out.mkdir()
                rc, results, _, err = launch(script, args.module, out, plan,
                                             {"XHDFE_PROFILE_CPU": "1", "XHDFE_TEST_DOF_TEAM_ALLOC_FAIL": str(k)})
                check(rc == 0, f"alloc/k={k}: child rc={rc}, {len(results)} of {len(plan)} fits; {err[-300:]}")
                got = judged(results, plan, f"alloc/k={k}")
                back = k > ALLOCATIONS  # k past the last allocation: nothing fails, the pass counts
                for item in plan:
                    tag = f"alloc/k={k}/{item['label']}"
                    r = got.get(item["label"], {"error": "missing"})
                    b = base.get(item["label"], {"error": "missing"})
                    if "error" in r or "error" in b:
                        check(False, f"{tag}: {r.get('error') or 'the fit without the switch: ' + b['error']}")
                        continue
                    if back:
                        check(r["team"] > 0 and r["pass"] == 1,
                              f"{tag}: {r['team']} path=team lines, {r['pass']} pass lines (want the pass back)")
                    else:
                        check(r["team"] == 0 and r["pass"] == 0 and r["other_paths"] >= 1,
                              f"{tag}: {r['team']} path=team lines, {r['other_paths']} of today's (want today's loop)")
                    check(all(r[f] == b[f] for f in ("redundant", "df_a", "coef", "stderr")),
                          f"{tag}: publishes other numbers than the fit without the switch")
                errors = sum("error" in r for r in results)
                way = "through the pass" if back else "through today's loop"
                print(f"alloc/k={k}: {len(results) - errors} fits {way}, {errors} with an error", flush=True)
            print(f"alloc: allocations of the pass asserted: {ALLOCATIONS}", flush=True)

    if checks == 0:
        failures.append("no check was made")
    print(f"{'DOF_TEAM_CONTRACT_FAIL' if failures else 'DOF_TEAM_CONTRACT_PASS'} {checks} checks, "
          f"{len(failures)} failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
