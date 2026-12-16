#!/usr/bin/env bash
# The finer blocks of the reduced tier and the first touch of the read as requests of the fit, through
# the Stata ado and plugin (package D, 23nov2026): reducedpcgfine(auto|#) and readpretouch(on|off), the
# Stata globals XHDFE_REDUCED_PCG_APPLY_FINE and XHDFE_PARALLEL_READ_PRETOUCH, the environment variables
# of the same names, and the e() results reduced_pcg_fine_* / reduced_pcg_hinted_applies /
# reduced_pcg_cache_hit / read_*. Synthetic data only (reduced_pcg_fine_request_data.do).
#
# usage: bash tests/stata/reduced_pcg_fine_request_contract.sh <ado dir> <work dir>
#   <ado dir>   a folder holding xhdfe.ado and the xhdfe.plugin it binds (the plugin next to the ado)
#   <work dir>  a new or empty folder for the data, the logs and the receipts
# env: FR_LOCK  a lock file each Stata session holds while it runs (flock), optional
#      FR_CUDA=1  also the session with a CUDA fit (gpubackend(cuda) reducedpcgcuda(on)) between CPU fits
#
# Each Stata session runs with no XHDFE_*, OMP_*, GOMP_* or KMP_* variable but those its step names and
# without LD_LIBRARY_PATH; one receipt per fit. Checks (one FAIL line each; the last line is
# FINE_REQUEST_STATA_PASS with the number of checks, or FINE_REQUEST_STATA_FAIL):
#   1. fresh sessions at reducedpcgfine(1), (8) and (auto): 1 and 8 differ in the last bits; e() reports
#      the factors and blocks; auto gives the bits of a fresh session at the explicit factor it chose;
#   2. one session 1 -> 8 -> 1 -> auto -> 1 and one 8 -> 1 -> 8 -> auto -> 8: each fit equals the fresh
#      session of its request; with FR_CUDA=1, one session 8 -> CUDA (reducedpcgcuda(on)) -> 8 -> 1: the
#      CPU fits equal their fresh sessions and the CUDA fit used the GPU (gpu_used 1, cuda, used);
#   3. precedence of the finer blocks: the option against a contradicting global and a contradicting
#      environment, the global against the environment, the environment alone; e(reduced_pcg_fine_source)
#      says which (option, global, environment);
#   4. precedence of the first touch, likewise, and the bits do not depend on it; with nothing set the
#      source is built-in and the value is kParallelReadPretouchBuiltIn as written in this test's tree
#      (stata/src/xhdfe_plugin.cpp), and a global that is no request leaves the finer blocks at
#      kReducedPcgApplyFineBuiltIn (src/reduced_schur_pcg_entry.hpp), source built-in (round 11: derived
#      from the constants, so that a flipped constant passes and a mis-wired one fails);
#   5. invalid requests stop the command with r(198) and leave no fit: reducedpcgfine(9), (0), (auto8),
#      readpretouch(maybe), in a session with no estimates, leave e() without estimates (e(N) missing,
#      which %21x writes as +1.0000000000000X+3ff); and (round 09, E.3) after a fit, reducedpcgfine(9) and
#      readpretouch(maybe) leave in e() what the existing invalid request reducedpcg(maybe) leaves: the same
#      command name, presence of e(b), N and first coefficient (these four fields are compared, not the whole
#      of e()). A fresh, successful fit immediately precedes each invalid request. Since 2.34.2 every
#      estimation attempt starts from an empty e() (xhdfe.ado, "A new estimation
#      attempt owns a fresh e() lifecycle"), so the precedent leaves e() empty; round 11 corrects the
#      expectation of round 09, which asked the precedent for e(b) present. A global that is no request (9)
#      leaves the process value;
#   6. (round 09, E.5) the first-touch helper call: with XHDFE_PROFILE_CPU=1, read_parallel_mode
#      reports pretouch=1 and a nonzero software count from the helper at readpretouch(on), and
#      pretouch=0 and a zero count at readpretouch(off). The count is computed once outside the
#      loop, so the check proves the call and its reported count, without observing individual stores.
# Package T (16dec2026): since 2.42.0 (5f3d632db) xhdfe reads XHDFE_* variables only under
# optsettings(compatibility(environment)). A session's settings come in FR_SETTINGS, which the do-file
# makes the session list of optsettings(): that mode in precfine_env and prectouch_env, whose environment
# requests are what checks 3 and 4 test, and profile_cpu(on) in touchproof (check 6) in place of
# XHDFE_PROFILE_CPU=1.
export LC_ALL=C
ADO="$(cd "$1" && pwd)" || exit 2
WORK="$2"
mkdir -p "$WORK" && WORK="$(cd "$WORK" && pwd)" || exit 2
[ -f "$ADO/xhdfe.ado" ] && [ -f "$ADO/xhdfe.plugin" ] || { echo "no xhdfe.ado and xhdfe.plugin in $ADO"; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
DO="$HERE/reduced_pcg_fine_request_contract.do"
OUT="$WORK/receipts"
mkdir -p "$OUT"
DATA="$WORK/fine_request_panel.dta"
STRIP=$(env | grep -E '^(XHDFE_|OMP_|GOMP_|KMP_)' | cut -d= -f1 | sed 's/^/-u /' | tr '\n' ' ')

session() {  # tag dofile steps [VAR=value ...]   (skipped when its receipts exist: a rerun completes a work dir)
  local tag=$1 dofile=$2 steps=$3; shift 3
  local base; base=$(basename "$dofile" .do)
  compgen -G "$OUT/${tag}_1_*.txt" > /dev/null && return 0
  if [ -n "${FR_LOCK:-}" ]; then
    ( flock 9; cd "$WORK" && env -u LD_LIBRARY_PATH -u FR_SETTINGS $STRIP "$@" FR_XHDFE_ADO="$ADO" FR_DATA="$DATA" \
        FR_OUT="$OUT" FR_TAG="$tag" FR_STEPS="$steps" stata-mp -q -b do "$dofile" > /dev/null 2> "$WORK/$tag.stderr" ) \
        9< "$FR_LOCK"
  else
    ( cd "$WORK" && env -u LD_LIBRARY_PATH -u FR_SETTINGS $STRIP "$@" FR_XHDFE_ADO="$ADO" FR_DATA="$DATA" FR_OUT="$OUT" \
        FR_TAG="$tag" FR_STEPS="$steps" stata-mp -q -b do "$dofile" > /dev/null 2> "$WORK/$tag.stderr" )
  fi
  cp "$WORK/$base.log" "$WORK/$tag.log" 2>/dev/null
}

[ -f "$DATA" ] || session data "$HERE/reduced_pcg_fine_request_data.do" "-"
[ -f "$DATA" ] || { echo "FINE_REQUEST_STATA_FAIL the data were not written (see $WORK/data.log)"; exit 1; }
F1='reducedpcgfine(1)'; F8='reducedpcgfine(8)'; FA='reducedpcgfine(auto)'
session fresh1 "$DO" "f!$F1!-!-"
session fresh8 "$DO" "f!$F8!-!-"
session freshA "$DO" "f!$FA!-!-"
# the explicit factor the automatic rule chose, when it is neither 1 nor 8
CHOSEN=$(awk '$1 == "reduced_pcg_fine_used" {print $2}' "$OUT/freshA_1_f.txt" 2>/dev/null)
case "$CHOSEN" in 2|3|4|5|6|7) session "fresh$CHOSEN" "$DO" "f!reducedpcgfine($CHOSEN)!-!-" ;; esac
session seq181 "$DO" "a!$F1!-!-;b!$F8!-!-;c!$F1!-!-;d!$FA!-!-;e!$F1!-!-"
session seq818 "$DO" "a!$F8!-!-;b!$F1!-!-;c!$F8!-!-;d!$FA!-!-;e!$F8!-!-"
if [ "${FR_CUDA:-0}" = "1" ]; then
  session seqcuda "$DO" "a!$F8!-!-;b!$F8~gpubackend(cuda)~reducedpcgcuda(on)!-!-;c!$F8!-!-;d!$F1!-!-"
fi
session precfine "$DO" "opt_vs_global!$F1!8!-;global!-!1!-;global_auto!-!auto!-;global_none!-!9!-"
session precfine_env "$DO" "opt_vs_env!$F1!-!-;global_vs_env!-!1!-;env!-!-!-" \
  "FR_SETTINGS=compatibility(environment)" XHDFE_REDUCED_PCG_APPLY_FINE=8
session prectouch_env "$DO" "opt_vs_env!readpretouch(on)!-!-;global_vs_env!-!-!1;env!-!-!-" \
  "FR_SETTINGS=compatibility(environment)" XHDFE_PARALLEL_READ_PRETOUCH=0
session prectouch "$DO" "opt_vs_global!readpretouch(off)!-!1;global!-!-!0;builtin!-!-!-"
session invalid "$DO" "fine9!reducedpcgfine(9)!-!-;fine0!reducedpcgfine(0)!-!-;fineauto8!reducedpcgfine(auto8)!-!-;touch!readpretouch(maybe)!-!-"
session invalidfit "$DO" "fpcg!$F1!-!-;pcgmaybe!reducedpcg(maybe)!-!-;ffine!$F1!-!-;fine9!reducedpcgfine(9)!-!-;ftouch!$F1!-!-;touchmaybe!readpretouch(maybe)!-!-"
session touchproof "$DO" "on!readpretouch(on)!-!-;off!readpretouch(off)!-!-" "FR_SETTINGS=profile_cpu(on)"

PYTHON=${PYTHON:-python3}
"$PYTHON" -I - "$OUT" "${FR_CUDA:-0}" "$WORK" "$HERE/../.." <<'EOF'
import re
import sys
from pathlib import Path
out, cuda, work, root = Path(sys.argv[1]), sys.argv[2] == "1", Path(sys.argv[3]), Path(sys.argv[4])
def constant(relative, name):
    """A built-in constant of package D as written in this test's tree (round 11, 24nov2026)."""
    m = re.search(r"constexpr\s+\w+\s+" + name + r"\s*=\s*([^;]+);", (root / relative).read_text())
    if m is None:
        raise SystemExit(f"FINE_REQUEST_STATA_FAIL cannot read {name} in {relative}")
    return m.group(1).strip()
_fine = constant("src/reduced_schur_pcg_entry.hpp", "kReducedPcgApplyFineBuiltIn")
FINE_BUILT_IN = "auto" if _fine in ("kReducedPcgApplyFineAuto", "-1") else str(int(_fine))
TOUCH_BUILT_IN = {"true": "1", "false": "0"}[constant("stata/src/xhdfe_plugin.cpp", "kParallelReadPretouchBuiltIn")]
checks = failures = 0
def check(ok, what):
    global checks, failures
    checks += 1
    if not ok:
        failures += 1
        print(f"FAIL {what}")
def receipt(name):
    p = out / f"{name}.txt"
    if not p.exists():
        return None
    lines = p.read_text().splitlines()
    num, diag = [], {}
    part = num
    for line in lines:
        if line == "== diagnostics":
            part = None
            continue
        if part is not None:
            num.append(line)
        else:
            k, _, v = line.partition(" ")
            diag[k] = v
    head = dict(l.partition(" ")[::2] for l in num[:6])
    return {"num": [l for l in num if not l.startswith(("gpu_",))], "diag": diag, "rc": head.get("rc"), "head": head}
def stata_hex(text):
    """A number Stata wrote with %21x ("+1.24edc80000000X+015"): hexadecimal mantissa and hexadecimal exponent
    (round 11: reading the exponent as decimal gave 37 495 for N = 2 399 673)."""
    m = re.match(r"^([+-])([0-9a-f])\.([0-9a-f]*)X([+-])([0-9a-f]+)$", text.strip())
    if m is None:
        raise ValueError(f"not a %21x number: {text!r}")
    sign, lead, frac, esign, exponent = m.groups()
    return float.fromhex(f"{sign}0x{lead}.{frac or '0'}p{esign}{int(exponent, 16)}")
def stata_missing(text):
    """Whether a value Stata wrote is missing: "." or, through %21x, a value at or above 2^1023 (".", ".a" ...)."""
    text = text.strip()
    return text.startswith(".") or stata_hex(text) >= 2.0 ** 1023
def same(a, b):
    return a is not None and b is not None and a["rc"] == "0" and b["rc"] == "0" and a["num"] == b["num"]
fresh = {"1": receipt("fresh1_1_f"), "8": receipt("fresh8_1_f"), "auto": receipt("freshA_1_f")}
for factor in "234567":
    if receipt(f"fresh{factor}_1_f") is not None:
        fresh[factor] = receipt(f"fresh{factor}_1_f")
for r, f in fresh.items():
    check(f is not None and f["rc"] == "0" and f["head"].get("status") == "1",
          f"fresh session at {r}: rc {None if f is None else f['rc']}, tier status {None if f is None else f['head'].get('status')}")
if all(f is not None and f["rc"] == "0" for f in fresh.values()):
    f1, f8, fa = fresh["1"], fresh["8"], fresh["auto"]
    check(f1["num"] != f8["num"], "the design separates the factors 1 and 8 (equal results)")
    check(f1["diag"]["reduced_pcg_fine_used"] == "1" and f8["diag"]["reduced_pcg_fine_used"] == "8" and
          int(f8["diag"]["reduced_pcg_fine_parts"]) == 8 * int(f1["diag"]["reduced_pcg_fine_parts"]) and
          int(f8["diag"]["reduced_pcg_hinted_applies"]) > 0,
          f"factors and blocks in e(): {f1['diag']} {f8['diag']}")
    for r, f in fresh.items():
        check(f["diag"]["fine_request"] == r and f["diag"]["fine_source"] == "option",
              f"fresh {r}: e(reduced_pcg_fine_request) {f['diag']['fine_request']} from {f['diag']['fine_source']}")
    chosen = fa["diag"]["reduced_pcg_fine_used"]
    ref = fresh.get(chosen)
    check(ref is not None and same(fa, ref),
          f"auto chose factor {chosen}: the bits of the fresh explicit factor (reference available: {ref is not None})")
    for tag, seq in (("seq181", "1 8 1 auto 1"), ("seq818", "8 1 8 auto 8")):
        for i, (label, r) in enumerate(zip("abcde", seq.split())):
            got = receipt(f"{tag}_{i + 1}_{label}")
            check(same(got, fresh[r]) and got["diag"]["fine_request"] == r,
                  f"{tag} fit {i + 1} (request {r}) differs from its fresh session")
    if cuda:
        for i, (label, r) in enumerate(zip("abcd", ("8", "cuda", "8", "1"))):
            got = receipt(f"seqcuda_{i + 1}_{label}")
            if r == "cuda":
                ok = got is not None and got["rc"] == "0" and got["head"].get("gpu_used") == "1" and \
                     got["head"].get("gpu_backend") == "cuda" and got["head"].get("gpu_status") == "used" and \
                     got["head"].get("method") == "8"
                check(ok, f"seqcuda fit {i + 1}: the CUDA tier fit used the GPU ({None if got is None else got['head']})")
            else:
                check(same(got, fresh[r]), f"seqcuda fit {i + 1} (CPU, request {r}) differs from its fresh session")
    expect = (("precfine_1_opt_vs_global", "1", "option"), ("precfine_2_global", "1", "global"),
              ("precfine_3_global_auto", "auto", "global"),
              ("precfine_env_1_opt_vs_env", "1", "option"), ("precfine_env_2_global_vs_env", "1", "global"),
              ("precfine_env_3_env", "8", "environment"))
    for name, r, source in expect:
        got = receipt(name)
        check(same(got, fresh[r]) and got["diag"]["fine_request"] == r and got["diag"]["fine_source"] == source,
              f"{name}: request {None if got is None else got['diag'].get('fine_request')} from "
              f"{None if got is None else got['diag'].get('fine_source')}, expected {r} from {source}")
    none = receipt("precfine_4_global_none")
    check(none is not None and none["rc"] == "0" and none["diag"]["fine_source"] == "built-in" and
          none["diag"]["fine_request"] == FINE_BUILT_IN and
          (fresh.get(FINE_BUILT_IN) is None or same(none, fresh[FINE_BUILT_IN])),
          f"a global that is no request leaves the process value, the built-in {FINE_BUILT_IN}: "
          f"{None if none is None else none['diag']}")
    touch = (("prectouch_env_1_opt_vs_env", "1", "option"), ("prectouch_env_2_global_vs_env", "1", "global"),
             ("prectouch_env_3_env", "0", "environment"), ("prectouch_1_opt_vs_global", "0", "option"),
             ("prectouch_2_global", "0", "global"), ("prectouch_3_builtin", TOUCH_BUILT_IN, "built-in"))
    for name, value, source in touch:
        got = receipt(name)
        ok = got is not None and got["rc"] == "0" and got["diag"]["read_pretouch_source"] == source and \
             (value is None or got["diag"]["read_pretouch"] == value)
        ref = fresh.get(got["diag"]["fine_request"]) if got is not None else None
        check(ok and (ref is None or same(got, ref)),
              f"{name}: read_pretouch {None if got is None else got['diag'].get('read_pretouch')} from "
              f"{None if got is None else got['diag'].get('read_pretouch_source')}, expected {value} from {source}; "
              f"bits of the fresh session of its request {None if ref is None else same(got, ref)}")
    builtin = receipt("prectouch_3_builtin")
    if builtin is not None:
        print(f"  built-in values (constants: finer blocks {FINE_BUILT_IN}, first touch {TOUCH_BUILT_IN}) reported: "
              f"finer blocks {builtin['diag'].get('fine_request')} "
              f"({builtin['diag'].get('fine_source')}), first touch {builtin['diag'].get('read_pretouch')} "
              f"({builtin['diag'].get('read_pretouch_source')}); parallel read {builtin['diag'].get('read_parallel')} "
              f"({builtin['diag'].get('read_parallel_reason')})")
def estate(got):
    return [l for l in got["num"] if l.startswith("e_")] if got is not None else None
for i, name in enumerate(("fine9", "fine0", "fineauto8", "touch")):
    got = receipt(f"invalid_{i + 1}_{name}")
    state = estate(got)
    check(got is not None and got["rc"] == "198" and "e_cmd " in state and "e_b none" in state and
          any(l.split()[0] == "e_N" and len(l.split()) == 2 and stata_missing(l.split()[1]) for l in state),
          f"invalid {name} with no estimates before: rc {None if got is None else got['rc']}, e() {state}")
# round 09, E.3: after a fit, the new invalid requests leave e() as the existing reducedpcg(maybe) does
precedent = receipt("invalidfit_2_pcgmaybe")
check(same(receipt("invalidfit_1_fpcg"), fresh["1"]) and precedent is not None and precedent["rc"] == "198" and
      "e_b none" in estate(precedent),
      f"the precedent reducedpcg(maybe) after a fit: rc {None if precedent is None else precedent['rc']}, "
      f"e() {estate(precedent)}")
for before, name in (("3_ffine", "4_fine9"), ("5_ftouch", "6_touchmaybe")):
    check(same(receipt(f"invalidfit_{before}"), fresh["1"]),
          f"invalidfit {name}: the immediately preceding fit must equal a fresh fit")
    got = receipt(f"invalidfit_{name}")
    check(got is not None and got["rc"] == "198" and estate(got) == estate(precedent),
          f"invalidfit {name}: rc {None if got is None else got['rc']}, e() {estate(got)} (as the precedent: "
          f"{estate(precedent)})")
# round 09, E.5: call evidence from the profile lines of the two fits of the touchproof session
modes = [l for l in (work / "touchproof.stderr").read_text(errors="replace").splitlines()
         if l.startswith("plugin_profile label=read_parallel_mode")] if (work / "touchproof.stderr").exists() else []
fields = [dict(f.split("=", 1) for f in l.split()[1:] if "=" in f) for l in modes]
on_fit, off_fit = receipt("touchproof_1_on"), receipt("touchproof_2_off")
n_rows = None
if on_fit is not None:
    for line in on_fit["num"]:
        if line.startswith("N "):
            n_rows = int(round(stata_hex(line.split()[1])))
min_count = (n_rows or 0) * 8 // 4096
check(len(fields) == 2 and same(on_fit, off_fit) and fields[0].get("pretouch") == "1" and
      fields[0].get("read") == fields[1].get("read") == "1" and
      int(fields[0].get("pretouch_stores", "0")) >= max(1, min_count) and
      fields[1].get("pretouch") == "0" and fields[1].get("pretouch_stores") == "0",
      f"the touch: {len(fields)} profile lines; on: pretouch {fields[0].get('pretouch') if fields else None} "
      f"counter {fields[0].get('pretouch_stores') if fields else None} (at least {min_count}); off: "
      f"pretouch {fields[1].get('pretouch') if len(fields) > 1 else None} counter "
      f"{fields[1].get('pretouch_stores') if len(fields) > 1 else None}")
if len(fields) == 2:
    print(f"  first-touch helper counter: {fields[0].get('pretouch_stores')} on, "
          f"{fields[1].get('pretouch_stores')} off; individual stores are unobserved")
print(f"FINE_REQUEST_STATA_PASS {checks} checks" if failures == 0 else f"FINE_REQUEST_STATA_FAIL {failures} of {checks} checks")
sys.exit(1 if failures else 0)
EOF
