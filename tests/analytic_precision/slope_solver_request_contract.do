version 17
clear all
set more off
set processors 4
args package fixture backend test bad
adopath ++ "`package'"
which xhdfe
quietly import delimited using "`fixture'", clear asdouble

local spec xhdfe y x1 x2 x3 x4
local core absorb(w t f##c.s f#c.h) vce(cluster w f) ssc(K.adj=0 G.adj=1 G.df=conventional) ///
    numthreads(4) absorptionmethod(auto) tolerancemode(reghdfe-comparable) ///
    gpubackend(`backend') absorptioncachemode(off) reducedpcg(on) reducedpcgcuda(on)
local spec "`spec', `core'"
local realgpu = ("`backend'" == "cuda")

// Select the loader environment outside Stata. Run each mode in a new
// process with the same final plugin and this four-effect fixture.
if inlist("`test'", "math_loader_visible", "math_loader_hidden") {
    set linesize 255
    quietly `spec' slopesolver(off)
    assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`package'/xhdfe.plugin"
    assert "`e(slope_solver_status)'" == "off" & e(converged) == 1
    assert e(gpu_used) == `realgpu'
    local method_off = e(absorption_method_used)
    local df_off = e(df_r)
    local tail_off "`e(cuda_tail)'"
    matrix F1loader_b = e(b)
    matrix F1loader_V = e(V)
    quietly generate byte F1loader_sample = e(sample)
    if ("`test'" == "math_loader_hidden") {
        assert `realgpu'
        quietly `spec' slopesolver(auto)
        assert "`e(slope_solver_reason)'" == "auto_shape" & e(gpu_used) == 1
        assert e(converged) == 1 & e(precision_certified) == 1
        assert e(absorption_method_used) == `method_off' & e(df_r) == `df_off'
        assert "`e(cuda_tail)'" == "`tail_off'"
        assert F1loader_sample == e(sample)
        mata:
            b0 = st_matrix("F1loader_b")
            V0 = st_matrix("F1loader_V")
            se0 = sqrt(diagonal(V0))
            assert(max(abs(st_matrix("e(b)") :- b0) :/ colmax((J(1,cols(b0),1) \ abs(b0)))) <= 1e-9)
            assert(max(abs(st_matrix("e(V)") :- V0) :/ (se0 * se0')) <= 1e-8)
        end
        capture noisily `spec' slopesolver(schur)
        local rc = _rc
        assert `rc' == 498 & "`e(cmd)'" == "" & missing(e(N))
        capture matrix F1loader_stale_b = e(b)
        assert _rc != 0
        display "F1_STATA_MATH_LOADER_HIDDEN_PASS rc=`rc'"
    }
    else {
        quietly `spec' slopesolver(schur)
        assert "`e(slope_solver_used)'" == "schur" & e(absorption_method_used) == 9
        assert e(converged) == 1 & e(precision_certified) == 1 & e(gpu_used) == `realgpu'
        if (`realgpu') assert "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used"
        assert F1loader_sample == e(sample)
        assert e(df_r) == `df_off'
        mata:
            loader_b = st_matrix("e(b)")
            loader_V = st_matrix("e(V)")
            for (j=1; j<=cols(loader_b); j++) {
                printf("F1_STATA_MATH_LOADER_B %g %s\n", j, strtrim(strofreal(loader_b[j], "%24.17e")))
                for (k=1; k<=cols(loader_b); k++)
                    printf("F1_STATA_MATH_LOADER_V %g %g %s\n", j, k, strtrim(strofreal(loader_V[j,k], "%24.17e")))
            }
        end
        display "F1_STATA_MATH_LOADER_VISIBLE_PASS `backend' N=" e(N) " df_r=" e(df_r)
    }
    exit
}

if inlist("`test'", "cold", "after") {
    if ("`test'" == "after") {
        quietly `spec' slopesolver(schur)
        assert e(absorption_method_used) == 9 & e(converged) == 1
        assert e(gpu_used) == `realgpu'
        assert "`e(slope_solver_used)'" == "schur"
    }
    local argument "slopesolver(invalid)"
    if ("`bad'" == "empty") local argument `"slopesolver("")"'
    if ("`bad'" == "space") local argument `"slopesolver("  ")"'
    if ("`bad'" == "list") local argument `"slopesolver("off schur")"'
    if ("`bad'" == "numeric") local argument "slopesolver(1)"
    if ("`bad'" == "scores") local argument "slopescores(1)"
    if ("`bad'" == "owner") local argument "slopecsrowner(invalid)"
    capture noisily `spec' `argument' residuals(must_not_exist)
    local rc = _rc
    assert `rc' == 198
    assert "`e(cmd)'" == "" & missing(e(N))
    capture confirm variable must_not_exist
    assert _rc == 111
    display "F1_STATA_PASS `test' `bad' rc=`rc'"
    exit
}

if ("`test'" == "iv") {
    quietly generate double d = 0.75*x2 + 0.25*x1 + sin(_n)
    local ivspec xhdfe y d x1 x3 x4, `core' endogenous(d) instruments(x2) slopesolver(off)
    global XHDFE_SLOPE_SOLVER schur
    quietly `ivspec'
    assert e(converged) == 1 & "`e(slope_solver_status)'" == "off"
    assert strpos("`e(firststage_options)'", "slopesolver") == 0
    matrix F1ivb = e(b)
    matrix F1ivv = e(V)
    quietly estat firststage
    matrix F1first = r(first)
    assert !missing(F1first[2,1])
    assert "`e(slope_solver_request)'" == "off" & "`e(slope_solver_source)'" == "option"
    mata: assert(all(st_matrix("e(b)") :== st_matrix("F1ivb")))
    mata: assert(all(st_matrix("e(V)") :== st_matrix("F1ivv")))

    // The launcher stages a fault-injection copy of xhdfe_estat.ado for this case.
    global XF_F1_TEST_FIRSTSTAGE_FAIL 1
    capture noisily estat firststage
    local rc = _rc
    assert `rc' == 459 & "`e(slope_solver_request)'" == "off"
    mata: assert(all(st_matrix("e(b)") :== st_matrix("F1ivb")))
    mata: assert(all(st_matrix("e(V)") :== st_matrix("F1ivv")))
    capture noisily `ivspec' first
    local rc = _rc
    assert `rc' == 459 & "`e(cmd)'" == "" & missing(e(N))
    display "F1_STATA_PASS iv rc=`rc'"
    exit
}

quietly `spec'
assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`package'/xhdfe.plugin"
assert "`e(slope_solver_source)'" == "environment" & "`e(slope_solver_request)'" == "direct"
if (`realgpu') {
    assert "`e(slope_solver_status)'" == "declined" & "`e(slope_solver_reason)'" == "device_preconditioner"
}
else {
    assert "`e(slope_solver_used)'" == "direct" & e(absorption_method_used) == 9
}

foreach mode in off schur network direct {
    global XHDFE_SLOPE_SOLVER `mode'
    quietly `spec'
    assert "`e(slope_solver_source)'" == "global" & "`e(slope_solver_request)'" == "`mode'"
    local expected "accepted"
    if (`realgpu' & inlist("`mode'", "network", "direct")) local expected "declined"
    if ("`mode'" == "off") local expected "off"
    assert "`e(slope_solver_status)'" == "`expected'"
}
global XHDFE_SLOPE_SOLVER unknown
quietly `spec'
assert "`e(slope_solver_source)'" == "environment" & "`e(slope_solver_request)'" == "direct"

global XHDFE_SLOPE_SOLVER off
foreach mode in schur network direct {
    quietly `spec' slopesolver(`mode')
    assert "`e(slope_solver_source)'" == "option" & "`e(slope_solver_request)'" == "`mode'"
    if (`realgpu' & "`mode'" != "schur") {
        assert "`e(slope_solver_status)'" == "declined" & "`e(slope_solver_reason)'" == "device_preconditioner"
    }
    else {
        assert "`e(slope_solver_used)'" == "`mode'" & e(absorption_method_used) == 9
    }
}
global XHDFE_SLOPE_SOLVER network
quietly `spec' slopesolver(off) slopescores(on) slopecsrowner(on) residuals(u0)
assert "`e(slope_solver_source)'" == "option" & "`e(slope_solver_status)'" == "off"
assert e(slope_solver_scores_used) == 0 & e(slope_solver_csr_owner_used) == 0
matrix F1b0 = e(b)
matrix F1v0 = e(V)
quietly generate byte sample0 = e(sample)
quietly `spec' slopesolver(" SCHUR ") residuals(us)
assert "`e(slope_solver_source)'" == "option" & "`e(slope_solver_used)'" == "schur"
assert e(absorption_method_used) == 9 & e(precision_certified) == 1 & e(converged) == 1
assert e(gpu_used) == `realgpu' & e(threads_used) == 4
if (`realgpu') {
    assert "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used"
}
assert e(slope_solver_scores_used) == 1 & e(slope_solver_csr_owner_used) == 1
assert sample0 == e(sample)
matrix F1bs = e(b)
matrix F1vs = e(V)
display "F1_STATA_SCHUR N=" %9.0f e(N) " iterations=" %7.0f e(iterations) ///
    " gpu_used=" e(gpu_used) " scores=" e(slope_solver_scores_used) " csr=" e(slope_solver_csr_owner_used)
quietly `spec' slopesolver(schur) slopescores(off) slopecsrowner(off)
assert "`e(slope_solver_used)'" == "schur"
assert e(slope_solver_scores_used) == 0 & e(slope_solver_csr_owner_used) == 0
mata:
    V = st_matrix("e(V)")
    se = sqrt(diagonal(V))
    assert(max(abs(st_matrix("F1vs") :- V) :/ (se * se')) <= 1e-8)
end
quietly `spec' slopesolver(off) residuals(u1)
assert "`e(slope_solver_used)'" == "none" & "`e(slope_solver_status)'" == "off"
assert sample0 == e(sample)
if (!`realgpu') {
    mata: assert(all(st_matrix("e(b)") :== st_matrix("F1b0")))
    mata: assert(all(st_matrix("e(V)") :== st_matrix("F1v0")))
    assert u0 == u1
}
mata:
    b = st_matrix("e(b)")
    V = st_matrix("e(V)")
    se = sqrt(diagonal(V))
    assert(max(abs(st_matrix("F1bs") :- b) :/ colmax((J(1,cols(b),1) \ abs(b)))) <= 1e-9)
    st_numscalar("F1_v_difference", max(abs(st_matrix("F1vs") :- V) :/ (se * se')))
    assert(max(abs(st_matrix("F1v0") :- V) :/ (se * se')) <= 1e-8)
end
display "F1_STATA_SCHUR_ORDINARY V_scaled=" %21.14e scalar(F1_v_difference) ///
    " over_1e_8=" (scalar(F1_v_difference) > 1e-8)
if (!`realgpu') assert scalar(F1_v_difference) <= 1e-8

replace h = h_near
capture noisily `spec' slopesolver(schur)
local near_rc = _rc
if (`near_rc' == 0) {
    assert "`e(slope_solver_status)'" == "declined" & "`e(slope_solver_reason)'" == "ill_conditioned_local_slopes"
    assert e(slope_solver_scores_used) == 0
}
else {
    assert `realgpu' & `near_rc' == 498 & "`e(cmd)'" == "" & missing(e(N))
    display "F1_STATA_NEAR_REFUSED rc=`near_rc'"
}
display "F1_STATA_PASS `test' `backend'"
