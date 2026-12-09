* slopesolver(auto) (G7 stage 3) in Stata, on synthetic panels made here with the benchmark's DGP (ten periods per
* worker, 23 workers per firm; "difficult": firm = row mod F; "simple": firm drawn at random), absorb(w t f##c.z):
*   1. the difficult panel: auto fires and its accepted result is slopesolver(schur)'s bit for bit (e(b), e(V),
*      e(ic), e(N), e(df_a), e(rss)), method code 9, the trigger and the attempt reported;
*   2. the Stata global XHDFE_SLOPE_SOLVER auto: source global, the same bits;
*   3. slopesolver(automatic): r(198), nothing posted;
*   4. the simple panel: the trigger never fires (not_triggered) and the fit is slopesolver(off)'s bit for bit;
*   5. weights (a vector of ones): ineligible (weights), the weighted off fit's bits;
*   6. the difficult panel with z = 1 +- 2^-22 on the rows of firm 1: that slope is eliminated, and since C1
*      (8dec2026) every route receives zeros there, so the network never declines for the rank: auto accepts within
*      the release's contract of slopesolver(off) (b 1e-9, V 1e-8, the same e(df_a)), or it declines for another
*      reason (or does not fire) with slopesolver(off)'s result bit for bit (e(b), e(V), e(ic), e(rss));
*   7. the difficult panel in tolerancemode(xhdfe-fast): auto is vetoed before arming (ineligible, tolerance_mode, no
*      trigger) and the fit is the fast slopesolver(off) fit's bit for bit (e(b), e(V), e(ic), e(rss)).
*   stata-mp -b do slope_auto_contract.do <package folder>
version 17
clear all
set more off
set processors 4
args package
adopath ++ "`package'"
which xhdfe
macro drop XHDFE_SLOPE_SOLVER

program define make_panel
    args kind n seed
    clear
    set seed `seed'
    quietly set obs `n'
    generate long w = ceil(_n / 10)
    generate byte t = mod(_n - 1, 10) + 1
    local workers = ceil(`n' / 10)
    local firms = round(`workers' / 23)
    if ("`kind'" == "difficult") generate long f = mod(_n - 1, `firms') + 1
    else generate long f = runiformint(1, `firms')
    generate double x1 = rnormal()
    generate double z = rnormal()
    tempvar a b c
    bysort f: generate double `a' = rnormal() if _n == 1
    by f: replace `a' = `a'[1]
    bysort w: generate double `b' = rnormal() if _n == 1
    by w: replace `b' = `b'[1]
    bysort t: generate double `c' = rnormal() if _n == 1
    by t: replace `c' = `c'[1]
    generate double y = x1 + `a' + `b' + `c' + rnormal()
    sort w t
end

local core absorb(w t f##c.z) tolerance(1e-8) tolerancemode(reghdfe-comparable) absorptionmethod(auto) ///
    gpubackend(cpu) absorptioncachemode(off) numthreads(4) maxiter(100000)

* 1. The difficult panel.
make_panel difficult 100000 20261206
quietly xhdfe y x1, `core' slopesolver(schur)
matrix Sb = e(b)
matrix SV = e(V)
foreach s in ic N df_a rss {
    scalar S_`s' = e(`s')
}
quietly xhdfe y x1, `core' slopesolver(auto)
assert "`e(slope_solver_request)'" == "auto" & "`e(slope_solver_source)'" == "option"
assert "`e(slope_solver_status)'" == "accepted" & "`e(slope_solver_used)'" == "schur"
assert "`e(slope_solver_tried)'" == "schur" & "`e(slope_solver_reason)'" == "none"
assert e(absorption_method_used) == 9 & e(converged) == 1 & e(precision_certified) == 1
assert e(slope_solver_trigger_phase) >= 1 & e(slope_solver_trigger_phase_iter) >= 25
assert e(slope_solver_discarded_iters) == e(slope_solver_trigger_iter)
assert e(slope_solver_network_iters) == S_ic
foreach s in ic N df_a rss {
    assert e(`s') == S_`s'
}
mata: assert(all(st_matrix("e(b)") :== st_matrix("Sb")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("SV")))
display "SLOPE_AUTO_STATA accepted phase=" e(slope_solver_trigger_phase) " k=" e(slope_solver_trigger_phase_iter) ///
    " P=" e(slope_solver_trigger_iter) " network=" e(slope_solver_network_iters)

* 2. The global.
global XHDFE_SLOPE_SOLVER auto
quietly xhdfe y x1, `core'
assert "`e(slope_solver_request)'" == "auto" & "`e(slope_solver_source)'" == "global"
assert "`e(slope_solver_status)'" == "accepted" & e(ic) == S_ic
mata: assert(all(st_matrix("e(b)") :== st_matrix("Sb")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("SV")))
macro drop XHDFE_SLOPE_SOLVER

* 3. An invalid value.
ereturn clear
capture noisily xhdfe y x1, `core' slopesolver(automatic)
assert _rc == 198
assert "`e(cmd)'" == "" & missing(e(N))

* 4. The simple panel: the trigger never fires.
make_panel simple 100000 20261207
quietly xhdfe y x1, `core' slopesolver(off)
matrix Ob = e(b)
matrix OV = e(V)
scalar O_ic = e(ic)
quietly xhdfe y x1, `core' slopesolver(auto)
assert "`e(slope_solver_status)'" == "not_triggered" & "`e(slope_solver_reason)'" == "not_triggered"
assert "`e(slope_solver_tried)'" == "none" & e(slope_solver_trigger_phase) == 0 & e(ic) == O_ic
mata: assert(all(st_matrix("e(b)") :== st_matrix("Ob")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("OV")))

* 5. Weights (a vector of ones) keep auto out.
generate double one = 1
quietly xhdfe y x1 [aw=one], `core' slopesolver(off)
matrix Wb = e(b)
matrix WV = e(V)
quietly xhdfe y x1 [aw=one], `core' slopesolver(auto)
assert "`e(slope_solver_status)'" == "ineligible" & "`e(slope_solver_reason)'" == "weights"
mata: assert(all(st_matrix("e(b)") :== st_matrix("Wb")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("WV")))

* 6. An eliminated slope (C1): no decline for the rank.
make_panel difficult 100000 20261206
quietly replace z = cond(runiform() < 0.5, 1 + 2^-22, 1 - 2^-22) if f == 1
quietly xhdfe y x1, `core' slopesolver(off)
matrix Rb = e(b)
matrix RV = e(V)
scalar R_ic = e(ic)
scalar R_rss = e(rss)
scalar R_dfa = e(df_a)
quietly xhdfe y x1, `core' slopesolver(auto)
assert "`e(slope_solver_reason)'" != "single_slope_rank_mismatch"
if ("`e(slope_solver_status)'" == "accepted") {
    assert e(absorption_method_used) == 9 & e(df_a) == R_dfa
    mata: b = st_matrix("e(b)"); V = st_matrix("e(V)"); se = sqrt(diagonal(st_matrix("RV")))
    mata: assert(max(abs(st_matrix("Rb") :- b) :/ colmax((J(1, cols(b), 1) \ abs(st_matrix("Rb"))))) <= 1e-9)
    mata: assert(max(abs(st_matrix("RV") :- V) :/ (se * se')) <= 1e-8)
}
else {
    assert inlist("`e(slope_solver_status)'", "declined", "not_triggered")
    assert e(ic) == R_ic & e(rss) == R_rss & e(absorption_method_used) != 9
    mata: assert(all(st_matrix("e(b)") :== st_matrix("Rb")))
    mata: assert(all(st_matrix("e(V)") :== st_matrix("RV")))
}
display "SLOPE_AUTO_STATA eliminated status=`e(slope_solver_status)' reason=`e(slope_solver_reason)' phase=" ///
    e(slope_solver_trigger_phase) " k=" e(slope_solver_trigger_phase_iter) " ic=" e(ic)

* 7. The fast tolerance mode: vetoed before arming.
make_panel difficult 100000 20261206
local fast absorb(w t f##c.z) tolerance(1e-8) tolerancemode(xhdfe-fast) absorptionmethod(auto) ///
    gpubackend(cpu) absorptioncachemode(off) numthreads(4) maxiter(100000)
quietly xhdfe y x1, `fast' slopesolver(off)
matrix Fb = e(b)
matrix FV = e(V)
scalar F_ic = e(ic)
scalar F_rss = e(rss)
quietly xhdfe y x1, `fast' slopesolver(auto)
assert "`e(slope_solver_request)'" == "auto" & "`e(slope_solver_status)'" == "ineligible"
assert "`e(slope_solver_reason)'" == "tolerance_mode" & "`e(slope_solver_tried)'" == "none"
assert e(slope_solver_trigger_phase) == 0 & e(slope_solver_network_iters) == 0
assert e(ic) == F_ic & e(rss) == F_rss & e(absorption_method_used) != 9
mata: assert(all(st_matrix("e(b)") :== st_matrix("Fb")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("FV")))
display "SLOPE_AUTO_STATA fast ineligible reason=" "`e(slope_solver_reason)'" " ic=" e(ic)
display "SLOPE_AUTO_STATA_PASS"
