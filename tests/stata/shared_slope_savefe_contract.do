* Shared-intercept savefe recovery. Synthetic data only.
* do shared_slope_savefe_contract.do <stata directory> cpu|cuda [reghdfe directory]
* do shared_slope_savefe_contract.do <stata directory> cuda diagnostic
* CPU covers all three designs, including unequal analytic and frequency weights.
* CUDA acceptance uses only means 0 and 40, default tolerances and real device use.
* The diagnostic runs the 36 remaining e25, e27 and e26 pairs separately.
version 16
clear all
set more off
set linesize 255
args package backend reference
if ("`package'" == "" | !inlist("`backend'", "cpu", "cuda")) exit 198
local diagnostic = ("`reference'" == "diagnostic")
if (`diagnostic' & "`backend'" != "cuda") exit 198
if ("`reference'" != "" & !`diagnostic') adopath ++ "`reference'"
adopath ++ "`package'"
which xhdfe
if (!`diagnostic') which reghdfe

program define shsf_case, rclass
    args backend n M order mode
    clear
    quietly set obs `n'
    local tag "`backend' n=`n' M=`M' order=`order' weight=`mode'"
    display "SHARED_SAVEFE_START `tag'"

    * Orthogonal contrasts within the first two levels. In the third, z = 2q.
    generate byte g = 1 + floor((_n-1)/4)
    if (`n' == 5) quietly replace g = 1
    generate double t = cond(`n' == 5 & _n == 5, 0, cond(mod(_n,2), 1, -1))
    generate double q = cond(`n' == 5 & _n == 5, 0, cond(mod(_n-1,4) < 2, 1, -1))
    generate double s = t*q
    generate double d = 2*g-3
    generate double x = t+s
    generate double z = cond(g == 3, 2*q, `M'+t)
    generate double w = cond(`n' == 5, _n, cond(g == 3, 1, 1+mod(_n-1,4)))
    generate double y = 5+2*x+d*(1+3*t+s)+q
    if (`n' == 5) quietly replace y = 5+2*x+3*t+q+cond(_n == 5, -4, 1)
    if (`n' == 12) quietly replace y = 5+2*x+3*q+t-s if g == 3

    local weights
    local weighted = ("`mode'" != "unit")
    if (`weighted') local weights "[`mode'=w]"
    local first = cond("`order'" == "qz", "q", "z")
    local second = cond("`order'" == "qz", "z", "q")
    local qslot = cond("`order'" == "qz", 1, 2)
    local zslot = 3-`qslot'
    local term "g##c.(`first' `second')"

    * Exact normal equations, with the intercept normalised by the weighted mean.
    tempname b c rss
    scalar `b' = cond(`n' == 5 & `weighted', 509/317, 2)
    scalar `c' = cond(!`weighted', 5, cond(`n' == 5, 3437/951, cond(`n' == 8, 23/5, 14/3)))
    scalar `rss' = cond(`n' == 5, 20, cond(`n' == 8, 8, 16))
    if ("`mode'" == "aw") scalar `rss' = cond(`n' == 5, 8000/317, cond(`n' == 8, 768/125, 292/25))
    if ("`mode'" == "fw") scalar `rss' = cond(`n' == 5, 24000/317, cond(`n' == 8, 384/25, 584/25))
    generate double u = cond(`weighted', 48*d*s/(25*w), d*s)
    generate double bq = cond(`weighted', 1-7*d/25, 1)
    generate double bz = cond(`weighted', 64*d/25, 3*d)
    generate double alpha = 5+cond(`weighted', 4*d/5, d)-scalar(`c')-`M'*bz
    if (`n' == 5) {
        quietly replace u = cond(`weighted', cond(_n == 5, -960, 1200/w)/317, cond(_n == 5, -4, 1))
        quietly replace bq = cond(`weighted', 42/317, 1)
        quietly replace bz = cond(`weighted', 901/317, 3)
        quietly replace alpha = cond(`weighted', 1277/317, 5)-scalar(`c')-`M'*bz
    }
    if (`n' == 12) {
        quietly replace u = t-s if g == 3
        quietly replace bq = cond(`qslot' == 1, 3, 0) if g == 3
        quietly replace bz = cond(`zslot' == 1, 1.5, 0) if g == 3
        quietly replace alpha = 5-scalar(`c') if g == 3
    }

    tempname cref se_ref cplain plain_b plain_v plain_rss
    quietly reghdfe y x `weights', absorb(`term') tolerance(1e-12)
    assert e(sample)
    scalar `cref' = _b[_cons]
    scalar `se_ref' = _se[x]
    quietly xhdfe y x `weights', absorb(`term') gpubackend(`backend') residuals(plain)
    display "SHARED_SAVEFE_ROUTE `tag' plain gpu_used=" e(gpu_used) " backend=`e(gpu_backend)' status=`e(gpu_status)'"
    if ("`backend'" == "cuda") {
        assert e(gpu_used) == 1
        assert "`e(gpu_backend)'" == "cuda"
        assert "`e(gpu_status)'" == "used"
    }
    else assert e(gpu_used) == 0
    assert e(sample)
    scalar `cplain' = _b[_cons]
    scalar `plain_rss' = e(rss)
    matrix `plain_b' = e(b)
    matrix `plain_v' = e(V)

    quietly xhdfe y x `weights', absorb(`term', savefe) gpubackend(`backend') residuals(saved)
    display "SHARED_SAVEFE_ROUTE `tag' gpu_used=" e(gpu_used) " backend=`e(gpu_backend)' status=`e(gpu_status)'"
    if ("`backend'" == "cuda") {
        assert e(gpu_used) == 1
        assert "`e(gpu_backend)'" == "cuda"
        assert "`e(gpu_status)'" == "used"
    }
    else assert e(gpu_used) == 0
    assert e(fe_recovery_converged) == 1
    assert e(sample)
    assert !missing(saved, plain, __hdfe1__, __hdfe1__Slope1, __hdfe1__Slope2)
    quietly predict double pred_u, residuals
    quietly predict double pred_d, d
    quietly predict double pred_xbd, xbd
    assert !missing(pred_u, pred_d, pred_xbd)

    generate double qhat = __hdfe1__Slope`qslot'
    generate double zhat = __hdfe1__Slope`zslot'
    generate double fe = __hdfe1__+qhat*q+zhat*z
    generate double direct = y-_b[x]*x-_b[_cons]-fe
    generate double err_resid = abs(saved-u)
    generate double err_direct = abs(direct-u)
    generate double err_slope = max(abs(qhat-bq), abs(zhat-bz))
    tempname er ed es ec ep eh
    quietly summarize err_resid, meanonly
    scalar `er' = r(max)
    quietly summarize err_direct, meanonly
    scalar `ed' = r(max)
    quietly summarize err_slope, meanonly
    scalar `es' = r(max)
    scalar `ec' = abs(_b[_cons]-scalar(`c'))
    scalar `ep' = abs(_b[_cons]-scalar(`cplain'))
    scalar `eh' = abs(_b[_cons]-scalar(`cref'))
    display "SHARED_SAVEFE_ERRORS `tag' residual=" %21.14e scalar(`er') " direct=" %21.14e scalar(`ed') ///
        " slopes=" %21.14e scalar(`es') " below_1e10=" (max(scalar(`er'), scalar(`ed'), scalar(`es')) < 1e-10)
    display "SHARED_SAVEFE_CONSTANT `tag' exact=" %21.14e scalar(`ec') " plain=" %21.14e scalar(`ep') ///
        " reghdfe=" %21.14e scalar(`eh')

    assert scalar(`ec') <= 1e-8*max(1,abs(scalar(`c')))
    assert scalar(`ep') <= 1e-8*max(1,abs(scalar(`cplain')))
    assert scalar(`eh') <= 1e-8*max(1,abs(scalar(`cref')))
    assert abs(_b[x]-scalar(`b')) <= 1e-8*max(1,abs(scalar(`b')))
    assert abs(e(rss)-scalar(`rss')) <= 1e-8*scalar(`rss')
    * The deficient level only identifies a combination of the two slopes.
    if (`n' != 12) assert abs(_se[x]-scalar(`se_ref')) <= 1e-7*scalar(`se_ref')
    if ("`backend'" == "cpu") {
        assert max(scalar(`er'), scalar(`ed'), scalar(`es')) < 1e-10
        if (`n' == 5 & `weighted') {
            * Weighted projection of x on [1,t,q] is (-8/65, 187/325, -81/325).
            * With z=M+t, condition the recovery reference on the published b and c.
            generate double alpha_cond = alpha + (8/65+`M'*187/325)*(_b[x]-scalar(`b')) ///
                - (_b[_cons]-scalar(`c'))
            generate double raw_error = abs(__hdfe1__-alpha)
            generate double conditional_error = abs(__hdfe1__-alpha_cond)
            tempname raw
            quietly summarize raw_error, meanonly
            scalar `raw' = r(max)
            quietly summarize conditional_error, meanonly
            display "SHARED_SAVEFE_ALPHA `tag' raw=" %21.14e scalar(`raw') " conditional=" %21.14e r(max)
            assert raw_error <= 1e-8*max(1,abs(alpha))
            assert conditional_error < 1e-10
        }
        else assert abs(__hdfe1__-alpha) < 1e-10
        assert abs(plain-u) < 1e-10
        assert abs(pred_d-fe) < 1e-10
        assert abs(pred_xbd-(_b[x]*x+_b[_cons]+fe)) < 1e-10
        assert abs(direct-saved) < 1e-10
        assert _b[x] == `plain_b'[1,1]
        assert mreldif(e(V),`plain_v') == 0
        assert e(rss) == scalar(`plain_rss')
        assert string(saved, "%21x") == string(plain, "%21x")
    }
    else {
        assert err_resid <= 1e-8*max(1,abs(u))
        assert err_direct <= 1e-8*max(1,abs(u))
        assert abs(qhat-bq) <= 1e-8*max(1,abs(bq))
        assert abs(zhat-bz) <= 1e-8*max(1,abs(bz))
        assert abs(__hdfe1__-alpha) <= 1e-8*max(1,abs(alpha))
        assert abs(plain-u) <= 1e-8*max(1,abs(u))
        assert abs(pred_d-fe) <= 1e-8*max(1,abs(u))
        assert abs(pred_xbd-(_b[x]*x+_b[_cons]+fe)) <= 1e-8*max(1,abs(u))
        assert abs(direct-saved) <= 1e-8*max(1,abs(u))
        assert abs(_b[x]-`plain_b'[1,1]) <= 1e-8*max(1,abs(`plain_b'[1,1]))
        assert mreldif(e(V),`plain_v') <= 1e-8
        assert abs(e(rss)-scalar(`plain_rss')) <= 1e-8*scalar(`plain_rss')
        assert abs(saved-plain) <= 1e-8*max(1,abs(plain))
    }
    assert string(pred_u, "%21x") == string(saved, "%21x")
    if (`n' == 12) assert abs(qhat+2*zhat-3) < 1e-10 if g == 3
    display "SHARED_SAVEFE_OK `tag'"
    return scalar exact = scalar(`ec')
    return scalar plain = scalar(`ep')
    return scalar reghdfe = scalar(`eh')
end

program define shsf_map
    args owner
    clear
    quietly set obs 16
    generate byte h = 1
    generate byte g = 1+(_n > 8)
    generate double d = 2*g-3
    generate double t = 1-2*mod(_n-1,2)
    generate double q = 1-2*mod(floor((_n-1)/2),2)
    generate double x = 1-2*mod(floor((_n-1)/4),2)
    generate double s = t*q
    generate double v = x*q
    generate double z = 2020+t
    generate double u = x*s
    generate double y = 5+2*x+d*(1+3*t)+q+2*s+5*v+u

    * The two lists have the same surviving entries and flags. The repeated
    * leader in the first list must still own z. h shifts the FE indices
    * relative to the slope indices. The autonomous v has no intercept.
    local terms "h g##c.q g##c.s g##c.(q z) g#c.v"
    local zblock 4
    if (`owner' == 2) {
        local terms "h g##c.q g##c.(s z) g#c.v"
        local zblock 3
    }
    local vblock = `zblock'+1
    display "SHARED_SAVEFE_MAP_START owner=`owner' terms=`terms'"
    quietly xhdfe y x, absorb(`terms', savefe) gpubackend(cpu) residuals(saved)
    assert "`e(absvars)'" == "h g##c.q g##c.s g#c.z g#c.v"
    assert e(sample) & e(fe_recovery_converged) == 1
    assert !missing(__hdfe1__, __hdfe2__, __hdfe2__Slope1, __hdfe3__, __hdfe3__Slope1, ///
        __hdfe`zblock'__Slope2, __hdfe`vblock'__Slope1, saved)
    assert abs(__hdfe1__) < 1e-10
    assert abs(__hdfe2__-d*(1-3*2020*(`owner' == 1))) < 1e-10
    assert abs(__hdfe3__+d*3*2020*(`owner' == 2)) < 1e-10
    assert abs(__hdfe2__Slope1-1) < 1e-10
    assert abs(__hdfe3__Slope1-2) < 1e-10
    assert abs(__hdfe`zblock'__Slope2-3*d) < 1e-10
    assert abs(__hdfe`vblock'__Slope1-5) < 1e-10
    generate double fe = __hdfe1__+__hdfe2__+q*__hdfe2__Slope1+__hdfe3__+s*__hdfe3__Slope1 ///
        +z*__hdfe`zblock'__Slope2+v*__hdfe`vblock'__Slope1
    assert abs(y-_b[x]*x-_b[_cons]-fe-u) < 1e-10
    assert abs(saved-u) < 1e-10
    display "SHARED_SAVEFE_MAP_OK owner=`owner'"
end

tempname max_exact max_plain max_ref
scalar `max_exact' = 0
scalar `max_plain' = 0
scalar `max_ref' = 0
local cases 0
local designs 5 8
local modes unit
local e10_means 40
if (`diagnostic') local designs ""
if ("`backend'" == "cpu") {
    local designs 5 8 12
    local modes unit aw fw
    local e10_means 40 2020
}
foreach n of local designs {
    foreach M of local e10_means {
        foreach order in qz zq {
            foreach mode of local modes {
                shsf_case `backend' `n' `M' `order' `mode'
                scalar `max_exact' = max(scalar(`max_exact'),r(exact))
                scalar `max_plain' = max(scalar(`max_plain'),r(plain))
                scalar `max_ref' = max(scalar(`max_ref'),r(reghdfe))
                local ++cases
            }
        }
    }
}
if ("`backend'" == "cpu") {
    shsf_map 1
    shsf_map 2
}
if (!`diagnostic') display "SHARED_SAVEFE_MAX `backend' cases=`cases' exact=" %21.14e scalar(`max_exact') ///
    " plain=" %21.14e scalar(`max_plain') " reghdfe=" %21.14e scalar(`max_ref')

* The saved columns are an independent check on the residual. predict d
* alone would simply give y - xb - residuals, even with bad saved effects.
program define shsf_c2pair
    args backend term effect constant mode reference diagnostic
    preserve
    local prefix quietly
    if ("`diagnostic'" == "1") local prefix noisily
    local opts "gpubackend(`backend') numthreads(2)"
    if ("`mode'" == "tight") local opts "`opts' tolerance(1e-12) fetolerance(1e-12)"
    if ("`mode'" == "d02") local opts "`opts' fetolerance(1e-12)"
    foreach leg in plain saved {
        local save
        if ("`leg'" == "saved") local save ", savefe"
        `prefix' xhdfe y x, absorb(`term'`save') residuals(`leg') `opts'
        display "SHARED_C2_ROUTE `leg' gpu_used=" e(gpu_used) " backend=`e(gpu_backend)' status=`e(gpu_status)'"
        assert e(converged) == 1 & e(sample) & !missing(`leg')
        assert e(gpu_used) == ("`backend'" == "cuda")
        if ("`backend'" == "cuda") {
            assert "`e(gpu_backend)'" == "cuda"
            assert "`e(gpu_status)'" == "used"
        }
    }
    assert e(fe_recovery_converged) == 1
    assert colsof(e(b)) == 1 + `constant'
    generate double xb = _b[x]*x
    if (`constant') quietly replace xb = xb + _b[_cons]
    generate double total = `effect'
    assert !missing(xb, total)
    generate double defect = y - xb - total - saved
    generate double scale2 = (y - xb)^2 + saved^2
    quietly summarize scale2, meanonly
    local scale = sqrt(r(sum))
    quietly summarize defect, meanonly
    local worst = max(abs(r(min)), abs(r(max)))
    quietly replace defect = defect^2
    quietly summarize defect, meanonly
    local relative = sqrt(r(sum))/`scale'
    display "SHARED_C2_ERROR residual=" %21.14e `worst' " relative=" %21.14e `relative'
    * Compare two separate fits. The prediction below reads the very same
    * stored residuals and must match bit for bit on both backends.
    if ("`backend'" == "cpu") assert string(saved, "%21x") == string(plain, "%21x")
    else {
        generate double gap = abs(saved-plain)/max(1,abs(plain))
        quietly summarize gap, meanonly
        tempname max_gap
        scalar `max_gap' = r(max)
        display "SHARED_C2_CUDA savefe_vs_plain_max_relative=" %21.14e scalar(`max_gap')
        assert scalar(`max_gap') <= cond("`mode'" == "tight", 1e-10, 1e-8)
    }
    if (`reference') assert abs(saved - oracle) < 1e-8
    if (inlist("`mode'", "tight", "d02")) assert `worst' < 1e-9
    else if ("`backend'" == "cuda" & !`diagnostic') assert `relative' <= 1e-8
    else assert `relative' <= 1e-6
    foreach what in xb d xbd residuals {
        quietly predict double p_`what', `what'
    }
    assert abs(p_xb - xb) < 1e-10
    assert abs(p_d - (y - xb - saved)) < 1e-10
    assert abs(p_xbd - (y - saved)) < 1e-10
    assert string(p_residuals, "%21x") == string(saved, "%21x")
    restore
end

* D02. Keep the absorption tolerance at its default. Only tighten the
* recovery tolerance. The original columns a and b nearly cancel.
if ("`backend'" == "cpu") {
    clear
    set seed 7001
    quietly set obs 60
    generate int g = 1 + mod(_n-1, 6)
    generate double a = 100000 + rnormal()
    generate double b = 100000 + rnormal()
    generate double x = rnormal()
    generate double y = 1 + x + .3*g + rnormal()
    generate double delta = b - a
    quietly regress y x i.g#c.a i.g#c.delta, noconstant
    assert e(rank) == 13
    quietly predict double oracle, residuals
    display "SHARED_C2_D02 M=100000 seed=7001 fetolerance(1e-12)"
    shsf_c2pair cpu "g#c.(a b)" "a*__hdfe1__Slope1 + b*__hdfe1__Slope2" 0 d02 1 0
    display "SHARED_C2_D02_OK"
}

* e35b. The published residual has the default absorption tolerance
* (1e-8), even when the requested recovery tolerance is 1e-9.
if ("`backend'" == "cpu") {
    clear
    set seed 2612
    quietly set obs 6000
    generate int id = ceil(600*runiform())
    generate int g = 1 + mod(_n, 12)
    generate double a = 40 + rnormal()
    generate double x = rnormal() + 0.01*id
    generate double y = 1 + x + 0.002*id + 0.01*g*(a-40) + rnormal()
    tempname base_b base_v scale error
    display "SHARED_C2_E35B_START"
    quietly xhdfe y x, absorb(id g#c.a) residuals(plain) numthreads(4) gpubackend(cpu)
    assert e(converged) == 1 & e(N_full) == 6000 & e(N) == 5999 & e(num_singletons) == 1
    assert e(gpu_used) == 0 & "`e(gpu_backend)'" == "cpu"
    generate byte in_fit = e(sample)
    quietly count if in_fit
    assert r(N) == 5999
    assert !missing(plain) if in_fit
    assert missing(plain) if !in_fit
    matrix `base_b' = e(b)
    matrix `base_v' = e(V)
    quietly xhdfe y x, absorb(id g#c.a, savefe) residuals(rs) numthreads(4) gpubackend(cpu) fetolerance(1e-9)
    assert e(converged) == 1 & e(fe_recovery_converged) == 1
    assert e(N_full) == 6000 & e(N) == 5999 & e(num_singletons) == 1
    assert e(sample) == in_fit
    assert e(gpu_used) == 0 & "`e(gpu_backend)'" == "cpu"
    assert !missing(rs, __hdfe1__, __hdfe2__Slope1) if in_fit
    assert missing(rs) if !in_fit
    assert _b[x] == `base_b'[1,1]
    assert abs(_b[_cons]-`base_b'[1,2]) <= 1e-8*max(1,abs(`base_b'[1,2]))
    assert mreldif(e(V),`base_v') == 0
    assert string(rs, "%21x") == string(plain, "%21x") if in_fit

    * Check the exported effects directly on the unweighted N1 scale.
    generate double partial = y - _b[x]*x - _b[_cons] if in_fit
    generate double defect2 = (partial - (__hdfe1__ + a*__hdfe2__Slope1) - rs)^2 if in_fit
    generate double scale2 = partial^2 + rs^2 if in_fit
    assert !missing(defect2, scale2) if in_fit
    quietly summarize scale2 if in_fit, meanonly
    scalar `scale' = sqrt(r(sum))
    quietly summarize defect2 if in_fit, meanonly
    scalar `error' = sqrt(r(sum))
    display "SHARED_C2_E35B defect=" %21.14e scalar(`error') " limit=" %21.14e (1e-8*scalar(`scale'))
    assert scalar(`error') <= 1e-8*scalar(`scale')
    display "SHARED_C2_E35B_OK"
}

* e25 and e27b. Centre slopes only when the model includes level
* intercepts. For the pure slopes, (a, b-a) spans (a, b) without a constant.
local failures 0
local pairs 0
local means 0 2020
local forms 1 2 3 4 5 6
local tolerances default tight
if ("`backend'" == "cuda" & !`diagnostic') {
    local means 0
    local forms 1 2 6
    local tolerances default
    display "SHARED_C2_DIAGNOSTIC_ONLY e25/e27 M=2020, e26 cases 3-5, and tight fits (36 pairs)"
    display "SHARED_C2_LIMIT CUDA absorption can fail to converge or miss the requested accuracy on these designs."
}
foreach M of local means {
    forvalues case = 1/9 {
        clear
        local seed = cond(`case' <= 6, 1000*`case' + 1, 7001)
        set seed `seed'
        quietly set obs 60
        generate int g = 1 + mod(_n-1, 6)
        generate double a = `M' + rnormal()
        generate double b = `M' + rnormal()
        if (`case' <= 6) generate double c = `M' + rnormal()
        generate double x = rnormal()
        if (`case' == 1) quietly replace a = `M' if g == 1
        if (`case' == 2) quietly replace b = `M' + 1 if g == 2
        if (`case' == 3) quietly drop if g == 6 & _n > 12
        if (`case' == 4) quietly replace c = `M' - 2 if g == 3
        if (`case' <= 6) generate double y = 1 + x + 0.3*g + 0.01*g*(a-`M') - 0.02*g*(b-`M') + rnormal()
        else generate double y = 1 + x + (0.3 + 0.01*g)*a - (0.2 + 0.02*g)*b + rnormal()
        local constant = !inlist(`case', 7, 8)
        local term "g##c.(a b)"
        local effect "__hdfe1__ + a*__hdfe1__Slope1 + b*__hdfe1__Slope2"
        local slopes "i.g#c.ac i.g#c.bc"
        if (inlist(`case', 4, 6)) {
            local term "g##c.(a b c)"
            local effect "`effect' + c*__hdfe1__Slope3"
            generate double cc = c - `M'
            local slopes "`slopes' i.g#c.cc"
        }
        if (`case' == 7) {
            local term "g#c.(a b)"
            local effect "a*__hdfe1__Slope1 + b*__hdfe1__Slope2"
        }
        if (`case' == 8) {
            local term "g#c.a g#c.b"
            local effect "a*__hdfe1__Slope1 + b*__hdfe2__Slope1"
        }
        if (`case' == 9) {
            local term "g##c.a g#c.b"
            local effect "__hdfe1__ + a*__hdfe1__Slope1 + b*__hdfe2__Slope1"
        }
        if (`constant') {
            generate double ac = a - `M'
            generate double bc = b - `M'
            quietly regress y x i.g `slopes'
        }
        else {
            generate double diff = b - a
            quietly regress y x i.g#c.a i.g#c.diff, noconstant
        }
        quietly predict double oracle, residuals
        foreach mode of local tolerances {
            if (`diagnostic' & `M' == 0 & "`mode'" == "default") continue
            local ++pairs
            display "SHARED_C2_START case=`case' M=`M' `mode' absorb(`term')"
            capture noisily shsf_c2pair `backend' "`term'" "`effect'" `constant' `mode' 1 `diagnostic'
            local rc = _rc
            if (`rc') {
                display as error "SHARED_C2_FAIL case=`case' M=`M' `mode' rc=`rc'"
                local ++failures
            }
        }
    }
}

* e26, reduced to a balanced crossing of four identifiers with four
* levels each. The two plain-FE models control for changes outside slopes.
clear
set seed 2612
quietly set obs 256
generate int id = 1 + mod(_n-1, 4)
generate int f = 1 + mod(floor((_n-1)/4), 4)
generate int g = 1 + mod(floor((_n-1)/16), 4)
generate int h = 1 + floor((_n-1)/64)
generate double a = 40 + 4*rnormal()
generate double b = 40 + 4*rnormal()
generate double x = rnormal() + 0.01*id
generate double y = 1 + x + 0.002*id + 0.05*f + 0.01*g*(a-40) - 0.02*g*(b-40) + 0.1*h + rnormal()
local terms `" "id f" "id f h" "g##c.(a b)" "g##c.(a b) h" "id g#c.a" "h g##c.a" "'
local effect1 "__hdfe1__ + __hdfe2__"
local effect2 "`effect1' + __hdfe3__"
local effect3 "__hdfe1__ + a*__hdfe1__Slope1 + b*__hdfe1__Slope2"
local effect4 "`effect3' + __hdfe2__"
local effect5 "__hdfe1__ + a*__hdfe2__Slope1"
local effect6 "`effect1' + a*__hdfe2__Slope1"
foreach case of local forms {
    local term : word `case' of `terms'
    local effect "`effect`case''"
    foreach mode of local tolerances {
        if (`diagnostic' & inlist(`case', 1, 2, 6) & "`mode'" == "default") continue
        local ++pairs
        display "SHARED_C2_START e26 case=`case' `mode' absorb(`term')"
        capture noisily shsf_c2pair `backend' "`term'" "`effect'" 1 `mode' 0 `diagnostic'
        local rc = _rc
        if (`rc') {
            display as error "SHARED_C2_FAIL e26 case=`case' `mode' rc=`rc'"
            local ++failures
        }
    }
}
assert `pairs' == cond("`backend'" == "cpu", 48, cond(`diagnostic', 36, 12))
if (`diagnostic') display "SHARED_C2_DIAGNOSTIC_END pairs=`pairs' failures=`failures'"
assert `failures' == 0
if (!`diagnostic') display "SHARED_SLOPE_SAVEFE_CONTRACT_PASS `backend'"
