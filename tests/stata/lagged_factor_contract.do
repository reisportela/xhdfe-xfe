* Factor and time-series operators must survive the round trip through e(b).
version 16
clear all
set more off
args backend
if ("`backend'" == "") local backend cpu
local adopath : environment XHDFE_STATA_ADOPATH
if ("`adopath'" != "") adopath ++ "`adopath'"
which xhdfe

set seed 23
set obs 360
generate long n = _n
generate int id = ceil(n/12)
generate byte t = 1 + mod(n-1,12)
generate byte g = 1 + mod(n,3)
generate byte h = 1 + mod(id+t,2)
generate double x = rnormal()
generate double y = 1 + .8*x + .1*id + rnormal()
xtset id t

* The runner executes this file in a separate Stata process.
foreach model in lag lead lag2 custom_bases repeated_x current_and_lagged {
    local offset -1
    local expected_N 330
    local rhs L.i.g##i.h
    local manual i.gp##i.h
    local expected x 1bL.g 2L.g 3L.g 1b.h 2.h 1bL.g#1b.h 1bL.g#2o.h 2oL.g#1b.h 2L.g#2.h 3oL.g#1b.h 3L.g#2.h _cons
    if ("`model'" == "lead") {
        local rhs F.i.g##i.h
        local offset +1
        local expected : subinstr local expected "L.g" "F.g", all
    }
    if ("`model'" == "lag2") {
        local rhs L2.i.g##i.h
        local offset -2
        local expected_N 300
        local expected : subinstr local expected "L.g" "L2.g", all
    }
    if ("`model'" == "custom_bases") {
        local rhs L.ib3.g##ib2.h
        local manual ib3.gp##ib2.h
        local expected x 1L.g 2L.g 3bL.g 1.h 2b.h 1L.g#1.h 1oL.g#2b.h 2L.g#1.h 2oL.g#2b.h 3bL.g#1o.h 3bL.g#2b.h _cons
    }
    if ("`model'" == "repeated_x") {
        local rhs L.i.g##c.x
        local manual i.gp##c.x
        local expected x 1bL.g 2L.g 3L.g o.x 1bL.g#co.x 2L.g#c.x 3L.g#c.x _cons
    }
    if ("`model'" == "current_and_lagged") {
        * Break the deterministic cycling of g so both sets are identified.
        quietly replace g = ceil(3*runiform())
        local rhs i.g L.i.g
        local manual i.g i.gp
        local expected x 1b.g 2.g 3.g 1bL.g 2L.g 3L.g _cons
    }

    display "lagged_factor_contract `rhs'"
    by id (t): generate byte gp = g[_n`offset']
    quietly regress y x `manual' i.id
    generate byte reference = e(sample)
    predict double u0 if reference, residuals
    matrix b0 = e(b)
    matrix V0 = e(V)

    quietly xhdfe y x `rhs', absorb(id) residuals(u1) numthreads(1) gpubackend(`backend')
    assert e(N) == `expected_N'
    assert e(sample) == reference
    assert abs(u1-u0) < 1e-8 if reference
    local names : colnames e(b)
    assert "`names'" == "`expected'"
    matrix b1 = e(b)
    matrix V1 = e(V)
    assert colsof(b1) == colsof(b0) - 30
    * The explicit id indicators change the intercept normalisation only.
    forvalues j = 1/`=colsof(b1)-1' {
        assert abs(b1[1,`j'] - b0[1,`j']) <= 1e-8*max(1,abs(b0[1,`j']))
        if (V0[`j',`j'] == 0) {
            assert V1[`j',`j'] == 0
        }
        else {
            assert abs(sqrt(V1[`j',`j']/V0[`j',`j']) - 1) <= 1e-7
        }
    }
    drop gp reference u0 u1
}

* absorb(g) spans the levels of g, not those of L.g: only the current levels, or a lag that is itself collinear, are
* omitted. The references are regress on the model written out and the absorbed part, which has to be constant within
* its cells whichever column is omitted. The name bono starts with letters that also mark bases and omissions.
clear
set obs 280
generate int t = _n
tsset t
generate byte g = 1 + mod(floor(t/2),2)
generate byte bono = 1 + mod(floor(t/3),3)
generate double x = sin(t)
generate double y = 1 + .8*x + 3*(L.g==2) + g + .5*(F.bono==2) - .7*(F.bono==3) + .15*cos(t/5)
generate byte gl = L.g
generate byte bf = F.bono
foreach model in lag lead_and_lag lagged_slope current_and_lag collinear_lag {
    local fe g
    local rhs L.i.g
    local manual i.gl
    local expected x 1bL.g 2L.g _cons
    local omitted
    local eligible
    if ("`model'" == "lead_and_lag") {
        local fe g bono
        local rhs L.i.g F.i.bono
        local manual i.gl i.bf
        local expected x 1bL.g 2L.g 1bF.bono 2F.bono 3F.bono _cons
    }
    if ("`model'" == "lagged_slope") {
        local rhs L.i.g##c.x
        local manual i.gl##c.x
        local expected x 1bL.g 2L.g o.x 1bL.g#co.x 2L.g#c.x _cons
    }
    if ("`model'" == "current_and_lag") {
        local rhs i.g L.i.g
        local expected x 1b.g 2o.g 1bL.g 2L.g _cons
        local omitted 2 3
    }
    if ("`model'" == "collinear_lag") {
        * The second lag is 3-g.
        local rhs L2.i.g
        local manual
        local eligible if t > 2
        local expected x 1bL2.g 2oL2.g _cons
        local omitted 2 3
    }

    display "lagged_factor_contract absorb(`fe') `rhs'"
    local cells : subinstr local fe " " " i.", all
    quietly regress y x `manual' i.`cells' `eligible'
    generate byte reference = e(sample)
    predict double u0 if reference, residuals
    matrix b0 = e(b)
    matrix V0 = e(V)
    local df_r = e(df_r)
    local fitted = e(df_m) - 1 - 2*("`fe'" == "g bono")

    quietly xhdfe y x `rhs', absorb(`fe') residuals(u1) tolerance(1e-10) numthreads(1) gpubackend(`backend')
    assert e(sample) == reference
    assert abs(u1-u0) < 1e-8 if reference
    assert e(df_r) == `df_r' & e(df_m) == `fitted' & e(rank) == `fitted'
    local names : colnames e(b)
    assert "`names'" == "`expected'"
    matrix b1 = e(b)
    matrix V1 = e(V)
    local k 0
    forvalues j = 1/`=colsof(b1)-1' {
        if (`: list j in omitted') {
            assert b1[1,`j'] == 0 & V1[`j',`j'] == 0
            continue
        }
        local ++k
        assert abs(b1[1,`j'] - b0[1,`k']) <= 1e-8*max(1,abs(b0[1,`k']))
        if (V0[`k',`k'] == 0) {
            assert V1[`j',`j'] == 0
        }
        else {
            assert abs(sqrt(V1[`j',`j']/V0[`k',`k']) - 1) <= 1e-7
        }
    }
    if ("`fe'" == "g") {
        predict double absorbed if e(sample), d
        quietly by g, sort: egen double spread = sd(absorbed)
        assert spread < 1e-8
        sort t
        drop absorbed spread
    }
    drop reference u0 u1
}
display "lagged_factor_contract PASS"
