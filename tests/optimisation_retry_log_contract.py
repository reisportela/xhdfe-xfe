"""Package G (G2, 15 December 2026): what the optimisation log keeps of an ordinary CPU absorption and of its cold
MLSMR retry (auto_retry), on Astra's pair of round 15 (tests/optimisation_log_fixture.cpp, design retry; every gate of
the pair is opened below). Only what the published projection used may stay accepted. One fresh process per fit, at one
and at four threads:

    python3 -B tests/optimisation_retry_log_contract.py --fixture <optimisation_log_fixture> [--negative-control]

  off       no retry (XHDFE_AUTO_ROUTING_RETRY=0): the primary stands, with its krylov_probe used;
  replaced  the retry is certified and published (status 2, MLSMR): krylov_probe leaves the log (one rejection,
            auto_retry, with MLSMR as the alternative; no use and no effective value), and what the retry accepted
            (its preconditioner) stays;
  failed    the retry runs and fails (XHDFE_TEST_AUTO_ROUTING_RETRY_FAIL=1; status 3): the primary is published, with
            the bits, the method and the iterations of off and its krylov_probe used, and the retry's preconditioner
            leaves the log (mlsmr_certificate, the baseline as the alternative).

--negative-control: the fixture is linked to a library before package G. Then krylov_probe must stay used in replaced
and preconditioner in failed, and everything else must hold.
"""
import argparse
import json
import os
import subprocess
import sys

GATES = {"XHDFE_AUTO_MLSMR_DEFAULT_MAX_FES": "1", "XHDFE_SCHWARZ_NMIN": "1", "XHDFE_SCHWARZ_MSWITCH": "0",
         "XHDFE_GATE_KRYLOV": "1"}
LEGS = {"off": {"XHDFE_AUTO_ROUTING_RETRY": "0"}, "replaced": {},
        "failed": {"XHDFE_TEST_AUTO_ROUTING_RETRY_FAIL": "1"}}
MLSMR, BASELINE, REPLACED_BY_MLSMR = 6, 1, 9  # the method's code; the alternatives of fit_optimisation_log.hpp


def fit(fixture, threads, extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_")) and k != "LD_LIBRARY_PATH"}
    env.update(GATES)
    env.update(extra)
    p = subprocess.run([fixture, "retry", str(threads)], env=env, capture_output=True, text=True)
    rows, result = {}, None
    for line in p.stdout.splitlines():
        if line.startswith("LOG "):
            row = json.loads(line[4:])
            rows[row["name"]] = row
        elif line.startswith("RESULT "):
            result = json.loads(line[7:])
    if p.returncode != 0 or result is None or "error" in result:
        raise SystemExit(f"fit failed ({p.returncode}): {p.stdout[-400:]} {p.stderr[-800:]}")
    return rows, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--negative-control", action="store_true")
    a = ap.parse_args()
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)
            print("FAIL", msg)

    # Every row below has one attempt; the counts are exact (never more rejections than attempts).
    def counts(row):
        return row and (row["attempts"], row["accepted"], row["rejected"], row["used"])

    def kept(row, rejected=0):
        return counts(row) == (1, 1, rejected, 1) and row["effective"] is not None

    def withdrawn(row, reason, alternative):
        return (counts(row) == (1, 0, 1, 0) and row["effective"] is None and row["detail"] == reason and
                row["fallback"] == alternative)

    for threads in (1, 4):
        legs = {name: fit(a.fixture, threads, extra) for name, extra in LEGS.items()}
        for name, (rows, result) in legs.items():
            shown = {k: "{attempts}/{accepted}/{rejected}/{used} {detail}".format(**rows[k])
                     for k in ("auto_retry", "krylov_probe", "preconditioner") if k in rows}
            print(f"{threads} threads {name}: status {result['retry_status']} method {result['method']} "
                  f"iterations {result['iterations']} {shown}")
        off, off_result = legs["off"]
        rows, result = legs["replaced"]
        where = f"{threads} threads, "
        check(off_result["retry_status"] == 0 and kept(off.get("krylov_probe")), where + "off: the probe is the primary's")
        check(result["retry_status"] == 2 and result["method"] == MLSMR and kept(rows.get("auto_retry")),
              where + "replaced: the retry is published")
        # (one attempt that refuses the Schwarz blocks, no_eligible_blocks, and accepts the alternative)
        check(kept(rows.get("preconditioner"), rejected=1), where + "replaced: what the retry accepted stays")
        probe = rows.get("krylov_probe")
        check(kept(probe) if a.negative_control else withdrawn(probe, "auto_retry", REPLACED_BY_MLSMR),
              where + "replaced: the primary's probe " + ("stays (before package G)" if a.negative_control else "leaves"))
        rows, result = legs["failed"]
        check(result["retry_status"] == 3 and kept(rows.get("krylov_probe")) and
              withdrawn(rows.get("auto_retry"), "mlsmr_certificate", BASELINE),
              where + "failed: the primary stands, with its probe")
        check(all(result[k] == off_result[k] for k in ("b", "V", "method", "iterations")),
              where + "failed: the bits, the method and the iterations without the retry")
        pre = rows.get("preconditioner")
        check(kept(pre, rejected=1) if a.negative_control else withdrawn(pre, "mlsmr_certificate", BASELINE),
              where + "failed: the retry's preconditioner " +
              ("stays (before package G)" if a.negative_control else "leaves"))
    name = "OPTIMISATION_RETRY_LOG_CONTRACT" + (" NEGATIVE_CONTROL" if a.negative_control else "")
    print(f"{name} {'PASS' if not fails else 'FAIL'} {len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
