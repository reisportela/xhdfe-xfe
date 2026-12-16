"""Package D (D4, 14dec2026): the published state after a normal-equation restart replaces the CUDA tier's projection.

On CUDA, a three-effect fit that the reduced-system tier publishes (method 8, status 1) and that then fails a
necessary normal-equation check gets one continuation, which for three effects restarts the absorption from the
original data (the graph-preconditioned correction). The restart replaces the tier's projection, so the fit must
then report the route that produced its transform: status 2, reason fit_postcondition_restart, the method of the
correction and the tier's iterations as discarded, the trace's final line saying the same. A failure is injected by
the offline ELF interposer of n1_fault_injection.cpp (the design of n1_fault_injection_contract.py) on the synthetic
data of tests/reduced_cuda_runtime_contract.py, in one process:

  tier on,  0  the tier publishes: status 1, method 8, one N1 check, forwarded;
  tier on,  1  one injected failure, the restart: status 2, reason fit_postcondition_restart, the tier's iterations
               discarded once, and the trace's final line, whole, "status=declined reason=fit_postcondition_restart
               iterations=<the tier's> backend=cuda";
  tier on,  2  two injected failures: refused, no estimates, lifecycle failed;
  tier off, 0 and 1  the control without the tier (reduced_pcg_cuda=False): its fit, and the same restart.

Round 10: the restart is compared with that control. Against the restart without the tier: the method, the degrees
of freedom, the sample, the residuals and b (1e-9, the limit of the earlier N1 control), and the restart's own
iterations (the total less the discarded, the total less the chain's). Against the tier's fit (0 failures): b at 1e-9
and V at 1e-8. With --stata-package the same fits run in one Stata session (the interposer preloaded for that session
only, armed through Stata's Python; the audit and the trace on through optsettings(), since Stata ignores XHDFE_*
variables), and the optimisation record is checked, the only place it reaches the user: after the restart every row
the tier used is withdrawn (used 0, reason declined, replacement refit, detail fit_postcondition_restart), and the rows
the fit lists as used are exactly those of the same restart without the tier.

Round 12: every fit has exactly one final trace line, and the controls use the GPU and converge. In Stata the four
known rows of the tier (reduced_pcg, reduced_pcg_cuda, reduced_pcg_chat_stop, reduced_pcg_cuda_residual) are required
by name with their attempts, rejections, use and effective value (the plug-in does not export the accepted count), and
each fit's method, state, iterations, GPU use and interposer calls are compared with the Python fit of the same data.
The evaluator is a function of the receipt, and a permanent negative control applies it to tampered copies of the
receipt (the tier's ChatStop and CudaReplace rows removed from the positive control; the restart given 999 iterations on
the CPU; the control without the tier given no restart; a final line duplicated): each must fail it.

A spontaneous restart (without injection) is not demonstrated here.

    python3 -B tests/analytic_precision/n1_reduced_cuda_restart_contract.py --module CUDA.so --hook n1_hook.so \
        --out OUT.json [--stata-package PACKAGE/stata]

The trace is read from standard error through a pipe the script opens on file descriptor 2. XHDFE_TEST_STATA (the
Stata executable) and XHDFE_TEST_STATA_PYTHON (the interpreter Stata's Python runs) are read before the XHDFE_*
variables of this process are cleared.
"""
import argparse
import copy
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

TIER_ROWS = ('reduced_pcg', 'reduced_pcg_cuda', 'reduced_pcg_chat_stop', 'reduced_pcg_cuda_residual')
# armed 0: attempts, rejected, used, effective (the CUDA tier's code 2 in reduced_pcg; D10's 1e-12 in chat_stop).
TIER_ROWS_PUBLISHED = {'reduced_pcg': (1, 0, 1, 2.0), 'reduced_pcg_cuda': (1, 0, 1, 1.0),
                       'reduced_pcg_chat_stop': (1, 0, 1, 1e-12), 'reduced_pcg_cuda_residual': (1, 0, 1, 1.0)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values)).tobytes()).hexdigest()[:16]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--module', type=Path, required=True)
parser.add_argument('--hook', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--stata-package', type=Path)
args = parser.parse_args()
module, hook_path = args.module.resolve(), args.hook.resolve()
before = dict(module=sha(module), hook=sha(hook_path))
# The test's own settings first (round 12): the loop below clears every XHDFE_* variable.
stata_executable = os.environ.get('XHDFE_TEST_STATA', 'stata-mp')
stata_python = os.path.realpath(os.environ.get('XHDFE_TEST_STATA_PYTHON') or sys.executable)
for name in [k for k in os.environ if k.startswith('XHDFE_')]:
    del os.environ[name]
os.environ.update(XHDFE_GPU_BACKEND='cuda', XHDFE_REDUCED_PCG='1', XHDFE_REDUCED_PCG_CUDA='1',
                  XHDFE_REDUCED_PCG_TRACE='1', XHDFE_CERTIFY='1', XHDFE_ORIGINAL_NORMAL_DIAG='1',
                  XHDFE_ABSORPTION_CACHE_MODE='off', XHDFE_MOBILITY_MODE='off', XHDFE_FE_STRUCTURE_MODE='off')
hook = ctypes.CDLL(str(hook_path), mode=ctypes.RTLD_GLOBAL)
hook.n1_test_set_original.argtypes = [ctypes.c_void_p]
hook.n1_test_set_original.restype = ctypes.c_int
hook.n1_test_original_path.restype = ctypes.c_char_p
hook.n1_test_hook_address.restype = ctypes.c_void_p
hook.n1_test_arm.argtypes = [ctypes.c_int]
hook.n1_test_calls.restype = ctypes.c_int
hook.n1_test_forwarded.restype = ctypes.c_int
native_handle = ctypes.CDLL(str(module), mode=ctypes.RTLD_LOCAL)
symbol = '_ZNK4hdfe6detail16N1NormalEvidence7requireEd'
original = ctypes.cast(getattr(native_handle, symbol), ctypes.c_void_p).value
assert original != hook.n1_test_hook_address(), 'dlsym resolved the interposer, not the real function'
assert hook.n1_test_set_original(original) == 1
assert Path(hook.n1_test_original_path().decode()).resolve() == module
spec = importlib.util.spec_from_file_location('py_hdfe_v11', module)
cpp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpp)

# tests/reduced_cuda_runtime_contract.py, data().
rng = np.random.default_rng(2026111502)
n = 49152
fes = [np.repeat(np.arange(n // 24, dtype=np.int32), 24), rng.integers(0, 83, n, dtype=np.int32),
       rng.integers(0, 13, n, dtype=np.int32)]
X = np.asfortranarray(rng.normal(size=(n, 3)))
y = X @ np.array([.5, -.25, .01]) + rng.normal(size=n)
for f in fes:
    y += rng.normal(size=int(f.max()) + 1)[f]

# Standard error of this process into a temporary file, read after each fit.
trace_file = tempfile.TemporaryFile()
saved_stderr = os.dup(2)


def fit(armed, tier=True):
    model = cpp.HdfeRegressor(se_type='cluster', num_threads=4, tolerance_mode='reghdfe-comparable', tol=1e-8,
                              max_iter=10000, reduced_pcg_cuda=tier)
    hook.n1_test_arm(armed)
    trace_file.seek(0)
    trace_file.truncate()
    os.dup2(trace_file.fileno(), 2)
    error = None
    try:
        model.fit(y, X, fes=fes, clusters=[fes[0]])
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
    finally:
        os.dup2(saved_stderr, 2)
    trace_file.seek(0)
    lines = trace_file.read().decode(errors='replace').splitlines()
    row = dict(armed=armed, tier=tier, error=error, check_calls=hook.n1_test_calls(),
               forwarded=hook.n1_test_forwarded(), finals=[l for l in lines if 'reduced_pcg event=final' in l],
               continuation_lines=sum('n1_continuation' in l for l in lines), state=str(model.lifecycle_state_))
    if error is None:
        row.update(method=int(model.absorption_method_used), status=int(model.reduced_pcg_status_),
                   reason=str(model.reduced_pcg_reason_), discarded=int(model.reduced_pcg_discarded_iterations_),
                   iterations=int(model.num_iterations_), gpu_used=bool(model.gpu_used_),
                   converged=bool(model.converged_), certified=bool(model.precision_certified_),
                   df_a=int(model.df_a_), df_resid=int(model.df_resid_), df_m=int(model.df_m_),
                   nobs=int(model.nobs_), sample=digest(model.sample_index_),
                   coef=np.asarray(model.coef_).copy(), cov=np.asarray(model.covariance_).copy(),
                   resid=np.asarray(model.residuals_).copy())
    else:
        row['arrays_empty'] = all(np.asarray(getattr(model, k)).size == 0 for k in ('coef_', 'covariance_', 'residuals_'))
    return row


def b_gap(p, q):
    use = np.isfinite(q['coef'])
    return float(np.max(np.abs(p['coef'][use] - q['coef'][use]) / np.maximum(1, np.abs(q['coef'][use]))))


def v_gap(p, q):
    sd = np.sqrt(np.maximum(0, np.diag(q['cov'])))
    scale = np.outer(sd, sd)
    delta = np.abs(p['cov'] - q['cov'])
    return float(np.max(np.divide(delta, scale, out=np.where(delta == 0, 0.0, np.inf), where=scale > 0)))


def residual_gap(p, q):
    return float(np.max(np.abs(p['resid'] - q['resid'])) / max(1.0, float(np.max(np.abs(q['resid'])))))


INELIGIBLE_GPU = 'xhdfe reduced_pcg event=final status=ineligible reason=gpu'


def accepted_line(iterations):
    return f'xhdfe reduced_pcg event=final status=accepted reason=none iterations={iterations} '


def declined_line(iterations):
    return (f'xhdfe reduced_pcg event=final status=declined reason=fit_postcondition_restart iterations={iterations} '
            'backend=cuda')


def row_is(entry, attempts, rejected, used, effective):
    """A row of the Stata record: its counts exactly, its effective value to 1e-9 (it passes through a display)."""
    if not entry or entry['counts'][:3] != (attempts, rejected, used):
        return False
    value = entry['counts'][3]
    if effective is None or value is None:
        return effective is None and value is None
    return abs(value - effective) <= 1e-9 * abs(effective)


def published(row):
    return row.get('error') is None and row.get('gpu_used') is True and row.get('converged') is True and \
        row.get('certified') is True


def evaluate(rows, stata):
    """The checks of one receipt: rows (the five Python fits) and stata (None, or the parsed Stata session)."""
    zero, one, two, plain, plain_restart = rows
    tier_iterations = zero.get('iterations')
    checks = {}
    checks['armed0_tier_published'] = (published(zero) and zero['status'] == 1 and zero['method'] == 8 and
                                       zero['check_calls'] == 1 and zero['forwarded'] == 1 and
                                       len(zero['finals']) == 1 and
                                       zero['finals'][0].startswith(accepted_line(tier_iterations)))
    controls_ok = (published(plain) and published(plain_restart) and
                   (plain['check_calls'], plain['forwarded']) == (1, 1) and
                   (plain_restart['check_calls'], plain_restart['forwarded']) == (2, 1) and
                   plain['method'] == plain_restart['method'] != 8 and
                   plain['status'] == plain_restart['status'] == 0 and
                   plain['reason'] == plain_restart['reason'] == 'gpu' and
                   plain_restart['iterations'] > plain['iterations'] and
                   plain['finals'] == plain_restart['finals'] == [INELIGIBLE_GPU])
    checks['control_without_tier'] = controls_ok
    checks['armed1_restart_published'] = (published(one) and one['status'] == 2 and
                                          one['reason'] == 'fit_postcondition_restart' and controls_ok and
                                          one['method'] == plain_restart['method'] and
                                          one['check_calls'] == 2 and one['forwarded'] == 1 and
                                          one['continuation_lines'] > 0)
    checks['armed1_discarded_once'] = one.get('error') is None and one.get('discarded') == tier_iterations
    checks['armed1_trace_agrees'] = one['finals'] == [declined_line(tier_iterations)]
    if published(one) and zero.get('error') is None and controls_ok:
        one['b_gap'], one['V_gap'] = b_gap(one, zero), v_gap(one, zero)
        one['control_b_gap'], one['control_V_gap'] = b_gap(one, plain_restart), v_gap(one, plain_restart)
        one['control_residual_gap'] = residual_gap(one, plain_restart)
        checks['armed1_within_limits'] = one['b_gap'] <= 1e-9 and one['V_gap'] <= 1e-8
        checks['armed1_matches_control'] = (
            all(one[k] == plain[k] == plain_restart[k] for k in ('df_a', 'df_resid', 'df_m', 'nobs', 'sample')) and
            one['iterations'] - one['discarded'] == plain_restart['iterations'] - plain['iterations'] and
            one['control_b_gap'] <= 1e-9 and one['control_V_gap'] <= 1e-8 and one['control_residual_gap'] <= 1e-9)
    else:
        checks['armed1_within_limits'] = checks['armed1_matches_control'] = False
    checks['armed2_refused'] = (two['error'] is not None and two.get('arrays_empty') and two['state'] == 'failed' and
                                two['check_calls'] == 2 and two['forwarded'] == 0 and len(two['finals']) == 1 and
                                two['finals'][0].startswith(accepted_line(tier_iterations)))
    if stata is None:
        return checks
    fits, calls, table, used = stata['fits'], stata['calls'], stata['table'], stata['used']

    def fit_is(label, row, status, reason, discarded):
        f = fits.get(label, {})
        return (f.get('rc') == 0 and f.get('method') == row.get('method') and f.get('status') == status and
                f.get('reason') == reason and f.get('discarded') == discarded and
                f.get('iterations') == row.get('iterations') and f.get('gpu_used') == 1 and
                f.get('gpu_backend') == 'cuda' and f.get('gpu_status') == 'used')

    checks['stata_session'] = stata['complete'] and not stata['errors']
    checks['stata_tier_published'] = (fit_is('armed0', zero, 1, 'none', 0) and calls.get('armed0') == (1, 1) and all(
        row_is(table.get('armed0', {}).get(r), *TIER_ROWS_PUBLISHED[r]) and
        table['armed0'][r]['outcome'] == (0, 0, 'none') for r in TIER_ROWS) and
        set(TIER_ROWS) <= used.get('armed0', set()))
    checks['stata_restart_published'] = (fit_is('armed1', one, 2, 'fit_postcondition_restart', tier_iterations) and
                                         calls.get('armed1') == (2, 1))
    checks['stata_control_restarted'] = (fit_is('plain1', plain_restart, 0, 'gpu', 0) and
                                         calls.get('plain1') == (2, 1))
    checks['stata_record_withdrawn'] = all(
        row_is(table.get('armed1', {}).get(r), 1, 1, 0, None) and
        table['armed1'][r]['outcome'] == (5, 10, 'fit_postcondition_restart')
        for r in TIER_ROWS) and not (set(TIER_ROWS) & used.get('armed1', set()))
    checks['stata_used_as_without_tier'] = 'armed1' in used and used['armed1'] == used.get('plain1')
    checks['stata_refused'] = (fits.get('armed2', {}).get('rc', 0) != 0 and fits.get('armed2', {}).get('cmd') == '' and
                               calls.get('armed2') == (2, 0))
    finals = stata['finals']
    checks['stata_trace_agrees'] = (len(finals) == 4 and finals[0].startswith(accepted_line(tier_iterations)) and
                                    finals[1] == declined_line(tier_iterations) and
                                    finals[2].startswith(accepted_line(tier_iterations)) and
                                    finals[3] == INELIGIBLE_GPU)
    return checks


# Stata: the same fits in one session, and the optimisation record.
STATA_DO = r'''args pkg hook
clear all
set more off
set linesize 255
adopath ++ "`pkg'"
python set exec "{python}"
set processors 4
findfile xhdfe.plugin
local plugin "`r(fn)'"
python:
import ctypes
import numpy as np
from sfi import Data, Macro
rng = np.random.default_rng(2026111502)
n = 49152
fes = [np.repeat(np.arange(n // 24, dtype=np.int32), 24), rng.integers(0, 83, n, dtype=np.int32),
       rng.integers(0, 13, n, dtype=np.int32)]
X = np.asfortranarray(rng.normal(size=(n, 3)))
y = X @ np.array([.5, -.25, .01]) + rng.normal(size=n)
for f in fes:
    y += rng.normal(size=int(f.max()) + 1)[f]
Data.setObsTotal(n)
for j, f in enumerate(fes, 1):
    Data.addVarLong(f"f{{j}}")
    Data.store(f"f{{j}}", None, f.tolist())
for j in range(3):
    Data.addVarDouble(f"x{{j + 1}}")
    Data.store(f"x{{j + 1}}", None, X[:, j].tolist())
Data.addVarDouble("y")
Data.store("y", None, y.tolist())
hook = ctypes.CDLL(Macro.getLocal("hook"), mode=ctypes.RTLD_GLOBAL)
hook.n1_test_set_original.argtypes = [ctypes.c_void_p]
hook.n1_test_set_original.restype = ctypes.c_int
hook.n1_test_hook_address.restype = ctypes.c_void_p
hook.n1_test_arm.argtypes = [ctypes.c_int]
hook.n1_test_calls.restype = ctypes.c_int
hook.n1_test_forwarded.restype = ctypes.c_int
plugin = ctypes.CDLL(Macro.getLocal("plugin"), mode=ctypes.RTLD_LOCAL)
original = ctypes.cast(getattr(plugin, "{symbol}"), ctypes.c_void_p).value
assert original != hook.n1_test_hook_address(), "dlsym resolved the interposer, not the plug-in's function"
assert hook.n1_test_set_original(original) == 1
end
capture program drop n1s_report
program define n1s_report
    args label rc
    python: import __main__; print("N1S CALLS {{}} {{}} {{}}".format("`label'", __main__.hook.n1_test_calls(), __main__.hook.n1_test_forwarded()))
    if (`rc') {{
        display "N1S FIT `label' rc=`rc' cmd=[`e(cmd)']"
        exit
    }}
    display "N1S FIT `label' rc=0 method=" e(absorption_method_used) " status=" e(reduced_pcg_status) ///
        " reason=`e(reduced_pcg_reason)' discarded=" e(reduced_pcg_discarded_iterations) " iterations=" e(ic) ///
        " gpu_used=" e(gpu_used) " gpu_backend=`e(gpu_backend)' gpu_status=`e(gpu_status)'"
    tempname m
    matrix `m' = e(opt_diagnostics)
    local details "`e(opt_diagnostic_detail)'"
    local names : rownames `m'
    local r 0
    foreach row of local names {{
        local ++r
        local detail
        foreach token of local details {{
            if (strpos("`token'", "`row'=") == 1) local detail = substr("`token'", strlen("`row'=") + 1, .)
        }}
        display "N1S ROW `label' `row' attempts=" `m'[`r', 4] " rejected=" `m'[`r', 5] " used=" `m'[`r', 6] ///
            " effective=" %21.0g `m'[`r', 7] " reason=" `m'[`r', 8] " fallback=" `m'[`r', 9] " detail=`detail'"
    }}
    display "N1S USED `label' `e(opt_used)'"
end
foreach armed in 0 1 2 {{
    python: hook.n1_test_arm(`armed')
    capture noisily xhdfe y x1 x2 x3, absorb(f1 f2 f3) vce(cluster f1) gpubackend(cuda) reducedpcgcuda(on) ///
        tol(1e-8) maxiter(10000) numthreads(4) optsettings(certify(on) reduced_pcg_trace(1))
    n1s_report armed`armed' `=_rc'
}}
python: hook.n1_test_arm(1)
capture noisily xhdfe y x1 x2 x3, absorb(f1 f2 f3) vce(cluster f1) gpubackend(cuda) reducedpcgcuda(off) ///
    tol(1e-8) maxiter(10000) numthreads(4) optsettings(certify(on) reduced_pcg_trace(1))
n1s_report plain1 `=_rc'
display "N1S_COMPLETE"
'''


def number(text):
    text = text.strip()
    return None if text in ('', '.') else float(text)


def parse_stata(log, stderr):
    fits = {}
    for m in re.finditer(r'^N1S FIT (\S+) (.*)$', log, re.MULTILINE):
        fields = dict(re.findall(r'(\w+)=(\[[^\]]*\]|\S+)', m.group(2)))
        f = dict(rc=int(fields['rc']))
        if 'cmd' in fields:
            f['cmd'] = fields['cmd'].strip('[]')
        for key in ('method', 'status', 'discarded', 'iterations', 'gpu_used'):
            if key in fields:
                f[key] = int(float(fields[key]))
        for key in ('reason', 'gpu_backend', 'gpu_status'):
            if key in fields:
                f[key] = fields[key]
        fits[m.group(1)] = f
    calls = {m.group(1): (int(m.group(2)), int(m.group(3)))
             for m in re.finditer(r'^N1S CALLS (\S+) (\d+) (\d+)$', log, re.MULTILINE)}
    table = {}
    pattern = (r'^N1S ROW (\S+) (\S+) attempts=(\S+) rejected=(\S+) used=(\S+) effective=\s*(\S+) reason=(\S+) '
               r'fallback=(\S+) detail=(\S*)$')
    for m in re.finditer(pattern, log, re.MULTILINE):
        effective = number(m.group(6))
        table.setdefault(m.group(1), {})[m.group(2)] = dict(
            counts=(int(m.group(3)), int(m.group(4)), int(m.group(5)), effective),
            outcome=(int(m.group(7)), int(m.group(8)), m.group(9)))
    used = {m.group(1): set(m.group(2).split()) for m in re.finditer(r'^N1S USED (\S+) ?(.*)$', log, re.MULTILINE)}
    return dict(complete='N1S_COMPLETE' in log.splitlines(), errors=re.findall(r'^r\(\d+\);', log, re.MULTILINE),
                fits=fits, calls=calls, table=table, used=used,
                finals=[l for l in stderr.splitlines() if 'reduced_pcg event=final' in l])


rows = [fit(0), fit(1), fit(2), fit(0, tier=False), fit(1, tier=False)]
stata = None
if args.stata_package:
    executable = shutil.which(stata_executable)
    package = args.stata_package.resolve()
    with tempfile.TemporaryDirectory(prefix='xhdfe_n1_stata_') as tmp:
        work = Path(tmp)
        for d in ('home', 'statatmp', 'run'):
            (work / d).mkdir()
        (work / 'run' / 'n1s.do').write_text(STATA_DO.format(python=stata_python, symbol=symbol))
        (work / 'run' / 'run.do').write_text(f'do "n1s.do" "{package}" "{hook_path}"\n')
        env = {k: v for k, v in os.environ.items() if not k.startswith('XHDFE_') and k != 'LD_LIBRARY_PATH'}
        # The interposer for this one Stata session only.
        env.update(HOME=str(work / 'home'), STATATMP=str(work / 'statatmp'), LD_PRELOAD=str(hook_path))
        done = subprocess.run([executable, '-q', '-b', 'do', 'run.do'], cwd=work / 'run', env=env,
                              capture_output=True, text=True, timeout=1800)
        stata = parse_stata((work / 'run' / 'run.log').read_text(errors='replace'), done.stderr)

checks = evaluate(rows, stata)


# Permanent negative control (round 12): the evaluator must fail each tampered copy of this receipt.
def drop_tier_rows(r, s):
    for row in ('reduced_pcg_chat_stop', 'reduced_pcg_cuda_residual'):
        s['table']['armed0'].pop(row, None)
        s['used']['armed0'].discard(row)


def restart_on_cpu(r, s):
    r[1]['iterations'], r[1]['gpu_used'] = 999, False
    if s:
        s['fits']['armed1'].update(iterations=999, gpu_used=0, gpu_backend='cpu', gpu_status='not_requested')


def control_without_restart(r, s):
    r[4].update(check_calls=1, iterations=r[3]['iterations'])
    if s:
        s['calls']['plain1'] = (1, 1)
        s['fits']['plain1']['iterations'] = r[3]['iterations']


def duplicated_final(r, s):
    r[1]['finals'] = r[1]['finals'] * 2
    if s:
        s['finals'].insert(1, s['finals'][1])


tamperings = {'restart_on_cpu': restart_on_cpu, 'control_without_restart': control_without_restart,
              'duplicated_final': duplicated_final}
if stata is not None:
    tamperings['tier_rows_removed'] = drop_tier_rows
negative = {}
if all(checks.values()):
    for name, tamper in tamperings.items():
        r, s = copy.deepcopy(rows), copy.deepcopy(stata)
        tamper(r, s)
        failed = sorted(k for k, v in evaluate(r, s).items() if not v)
        negative[name] = failed
    checks['negative_controls_fail'] = all(negative.values()) and len(negative) == len(tamperings)
else:
    checks['negative_controls_fail'] = False

after = dict(module=sha(module), hook=sha(hook_path))
passed = before == after and all(checks.values())
for row in rows:
    for key in ('coef', 'cov', 'resid'):
        row.pop(key, None)
if stata is not None:
    stata['used'] = {k: sorted(v) for k, v in stata['used'].items()}
    stata['tier_rows'] = {label: {r: stata['table'].get(label, {}).get(r) for r in TIER_ROWS}
                          for label in ('armed0', 'armed1')}
    stata.pop('table')
report = dict(classification='FAULT_INJECTION_NEGATIVE_CONTROL', passed=passed, module=str(module),
              hashes_before=before, hashes_after=after, checks=checks, negative_controls=negative, rows=rows,
              stata=stata, scope='test-process-only ELF interception (and one Stata session with the interposer '
                                 'preloaded); a spontaneous restart is not demonstrated')
with args.out.open('x') as handle:
    json.dump(report, handle, indent=2, default=str)
    handle.write('\n')
print(json.dumps(dict(passed=passed, checks=checks, negative_controls=negative), default=str), flush=True)
raise SystemExit(not passed)
