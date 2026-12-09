* Rank contract of the single-slope mixed network, absorb(w t f##c.z) with slopesolver().
*
* Counterexample of the G7 design review (round 7, section 2). In a fully crossed panel
* with u, v and e balanced in every worker-year-firm cell, z = 1 + 2^-p u, x = u + v and
* y = u + e. The CPU sweeps give a firm slope rank two only when
* sw*szz - sz^2 > 1e-12*sw*szz, here 2^-2p/(1 + 2^-2p) > 1e-12, that is p <= 19. With
* rank one they keep u in x and y and b = 1/2; absorbing the centred slope removes u and
* b = 0. Both projections meet the certificate's moments, so only the coefficient tells
* them apart. Since C1 (8dec2026) the fit takes one decision per firm, css > 1e-12 szz
* (the same cases), and every route receives the effective slope (zeros where it is
* eliminated): slopesolver(direct) and slopesolver(schur) accept in every case, within
* the release's contract of slopesolver(off).
*
*   stata-mp -b do single_slope_rank_contract.do <package folder>
*
* Every case is checked and reported; the run ends with r(9) if any case failed.
version 17
clear all
set more off
set linesize 255
set processors 4
args package
adopath ++ "`package'"
foreach file in xhdfe.ado xhdfe.plugin {
    quietly findfile `file'
    assert "`r(fn)'" == "`package'/`file'"
}

quietly set obs 288
generate long row = _n - 1
generate long w = floor(row / 72)
generate long t = mod(floor(row / 24), 3)
generate long f = mod(floor(row / 8), 3)
generate byte k = mod(row, 8)
generate double u = cond(mod(k, 2), 1, -1)
generate double v = cond(mod(floor(k / 2), 2), 1, -1)
generate double e = cond(mod(floor(k / 4), 2), 1, -1)
generate double x = u + v
generate double y = u + e
generate double z = .
local opts vce(robust) numthreads(4) absorptionmethod(auto) tolerancemode(reghdfe-comparable) ///
    gpubackend(cpu) absorptioncachemode(off) reducedpcg(on)

local failures 0
* case: p for z = 1 + 2^-p u (0 for z = 1, -1 for z = 0); p0 for firm 0 (. = as the others);
* the sweeps' coefficient; whether the network must decline.
foreach case in "p22 22 . 0.5 0" "p20 20 . 0.5 0" "p19 19 . 0 0" "p10 10 . 0 0" ///
        "const1 0 . 0.5 0" "zero -1 . 0.5 0" "mix_decline 10 22 0.25 0" "mix_accept 10 0 0.25 0" {
    tokenize `case'
    local name `1'
    local p `2'
    local p0 `3'
    local want `4'
    local decline `5'
    foreach q in p p0 {
        local value_`q' "1 + u / 2^``q''"
        if ("``q''" == "0") local value_`q' "1"
        if ("``q''" == "-1") local value_`q' "0"
    }
    quietly replace z = `value_p'
    if ("`p0'" != ".") quietly replace z = `value_p0' if f == 0
    * The represented values: z is 1 + 2^-p u exactly.
    if (`p' > 0) assert (z - 1) * 2^`p' == u if f != 0 | "`p0'" == "."

    quietly xhdfe y x, absorb(w t f##c.z) `opts' slopesolver(off)
    tempname b0 V0
    matrix `b0' = e(b)
    matrix `V0' = e(V)
    local dfa0 = e(df_a)
    local N0 = e(N)
    capture drop s0
    quietly generate byte s0 = e(sample)
    local off_ok = abs(_b[x] - `want') <= 1e-9 & "`e(slope_solver_status)'" == "off"
    display "G7_RANK case=`name' mode=off b=" %21.17g _b[x] " df_a=" e(df_a) " verdict=" ///
        cond(`off_ok', "PASS", "FAIL")
    if (!`off_ok') local ++failures

    foreach mode in direct schur network {
        capture noisily quietly xhdfe y x, absorb(w t f##c.z) `opts' slopesolver(`mode')
        if (_rc) {
            display "G7_RANK case=`name' mode=`mode' rc=" _rc " verdict=FAIL"
            local ++failures
            continue
        }
        local status "`e(slope_solver_status)'"
        local reason "`e(slope_solver_reason)'"
        local bx = _b[x]
        * The decisive check first: the coefficient of the sweeps' projection.
        local ok = abs(`bx' - `want') <= 1e-9
        local ok = `ok' & e(df_a) == `dfa0' & e(N) == `N0'
        quietly count if s0 != e(sample)
        local ok = `ok' & r(N) == 0
        if ("`mode'" == "network") {
            local ok = `ok' & "`status'" == "ineligible" & "`reason'" == "single_slope_network"
        }
        else if (`decline') {
            local ok = `ok' & "`status'" == "declined" & "`reason'" == "single_slope_rank_mismatch"
            local ok = `ok' & e(slope_solver_discarded_iters) == 0
        }
        else {
            local ok = `ok' & "`status'" == "accepted" & e(absorption_method_used) == 9
            local ok = `ok' & "`e(slope_solver_used)'" == "`mode'" & e(precision_certified) == 1
        }
        if ("`mode'" == "network" | `decline') {
            mata: st_local("same", strofreal(all(st_matrix("e(b)") :== st_matrix("`b0'")) & ///
                all(st_matrix("e(V)") :== st_matrix("`V0'"))))
        }
        else {
            mata: b = st_matrix("e(b)"); V = st_matrix("e(V)"); se = sqrt(diagonal(V)); ///
                st_local("same", strofreal(max(abs(st_matrix("`b0'") :- b) :/ ///
                colmax((J(1, cols(b), 1) \ abs(b)))) <= 1e-9 & ///
                max(abs(st_matrix("`V0'") :- V) :/ (se * se')) <= 1e-8))
        }
        local ok = `ok' & `same'
        display "G7_RANK case=`name' mode=`mode' b=" %21.17g `bx' " status=`status' reason=`reason'" ///
            " df_a=" e(df_a) " method=" e(absorption_method_used) " same_as_off=`same' verdict=" ///
            cond(`ok', "PASS", "FAIL")
        if (!`ok') local ++failures
    }
}
display "G7_RANK_FAILURES `failures'"
if (`failures') exit 9
display "G7_RANK_PASS"
