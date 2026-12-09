* slopesolver() by default in Stata (2.40.0: the factory value auto, chosen in the ado), with no option, no Stata global
* XHDFE_SLOPE_SOLVER and no XHDFE_EXPERIMENT_SLOPE_* switch in the environment (the run must start without them:
* checked here), on the panels of tests/analytic_precision/slope_auto_contract.do (the benchmark's DGP: ten periods per
* worker, 23 workers per firm; "difficult": firm = row mod F), every fit with the factory values except numthreads(4):
*   1. absorb(w t f##c.z), the eligible shape whose trigger fires: e(slope_solver_request) auto with source builtin,
*      and e(b), e(V), e(ic) and the solver's outcome (status, used, tried, reason, the attempt's and the discarded
*      iterations) bit for bit those of the same fit with slopesolver(auto) requested (status accepted);
*   2. absorb(w t f), no slopes: request auto, source builtin, status ineligible with reason no_slopes, and e(b), e(V),
*      e(ic) bit for bit those of the same fit with slopesolver(off);
*   3. absorb(w t f##c.z) in tolerancemode(xhdfe-fast): ineligible with reason tolerance_mode, no attempt, and the bits
*      of the fast slopesolver(off) fit (e(b), e(V), e(ic)).
*   stata-mp -b do slope_auto_default_contract.do <package folder>
version 17
clear all
set more off
set processors 4
args package
if `"`package'"' == "" {
    display as error "Specify the absolute path to the Stata package directory"
    exit 198
}
adopath ++ `"`package'"'
which xhdfe
macro drop XHDFE_SLOPE_SOLVER
foreach switch in DIRECT NETWORK SCHUR {
    local value : environment XHDFE_EXPERIMENT_SLOPE_`switch'
    assert `"`value'"' == ""
}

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

quietly make_panel difficult 100000 20261206

* 1. The eligible shape: the default against slopesolver(auto) requested.
quietly xhdfe y x1, absorb(w t f##c.z) numthreads(4) slopesolver(auto)
assert `"$XHDFE_PLUGIN_PATH_INTERNAL"' == `"`package'/xhdfe.plugin"'
assert "`e(slope_solver_request)'" == "auto" & "`e(slope_solver_source)'" == "option"
assert "`e(slope_solver_status)'" == "accepted" & e(converged) == 1 & e(gpu_used) == 0
matrix Ab = e(b)
matrix AV = e(V)
foreach field in status used tried reason {
    local A_`field' "`e(slope_solver_`field')'"
}
foreach s in ic slope_solver_network_iters slope_solver_discarded_iters {
    scalar A_`s' = e(`s')
}
quietly xhdfe y x1, absorb(w t f##c.z) numthreads(4)
assert "`e(slope_solver_request)'" == "auto" & "`e(slope_solver_source)'" == "builtin"
foreach field in status used tried reason {
    assert "`e(slope_solver_`field')'" == "`A_`field''"
}
foreach s in ic slope_solver_network_iters slope_solver_discarded_iters {
    assert e(`s') == A_`s'
}
mata: assert(all(st_matrix("e(b)") :== st_matrix("Ab")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("AV")))
display "SLOPE_AUTO_DEFAULT eligible status=`e(slope_solver_status)' used=`e(slope_solver_used)' ic=" e(ic)

* 2. No slopes: the default against slopesolver(off).
quietly xhdfe y x1, absorb(w t f) numthreads(4) slopesolver(off)
assert "`e(slope_solver_status)'" == "off"
matrix Ob = e(b)
matrix OV = e(V)
scalar O_ic = e(ic)
quietly xhdfe y x1, absorb(w t f) numthreads(4)
assert "`e(slope_solver_request)'" == "auto" & "`e(slope_solver_source)'" == "builtin"
assert "`e(slope_solver_status)'" == "ineligible" & "`e(slope_solver_reason)'" == "no_slopes"
assert "`e(slope_solver_used)'" == "none" & "`e(slope_solver_tried)'" == "none" & e(ic) == O_ic
mata: assert(all(st_matrix("e(b)") :== st_matrix("Ob")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("OV")))
display "SLOPE_AUTO_DEFAULT no_slopes status=`e(slope_solver_status)' reason=`e(slope_solver_reason)' ic=" e(ic)

* 3. The fast tolerance mode: the default against the fast slopesolver(off).
quietly xhdfe y x1, absorb(w t f##c.z) numthreads(4) tolerancemode(xhdfe-fast) slopesolver(off)
matrix Fb = e(b)
matrix FV = e(V)
scalar F_ic = e(ic)
quietly xhdfe y x1, absorb(w t f##c.z) numthreads(4) tolerancemode(xhdfe-fast)
assert "`e(slope_solver_request)'" == "auto" & "`e(slope_solver_source)'" == "builtin"
assert "`e(slope_solver_status)'" == "ineligible" & "`e(slope_solver_reason)'" == "tolerance_mode"
assert "`e(slope_solver_tried)'" == "none" & e(slope_solver_trigger_phase) == 0 & e(ic) == F_ic
mata: assert(all(st_matrix("e(b)") :== st_matrix("Fb")))
mata: assert(all(st_matrix("e(V)") :== st_matrix("FV")))
display "SLOPE_AUTO_DEFAULT fast status=`e(slope_solver_status)' reason=`e(slope_solver_reason)' ic=" e(ic)
display "SLOPE_AUTO_DEFAULT_PASS"
