* xfepout, groupvar(): the connected component of each observation in the graph of the first two effects. The numbers are those of
* xhdfe, groupvar(), from 1; up to xfepout 1.15.0 they went from 2 (28dec2026). No other output of the command depends on it.
*   same      xhdfe gives the same number in every row, there is none outside sample(), and they go from 1 without gaps. They
*             tell apart the components of the synthetic data
*   clear     the same numbers in the data that the command leaves with clear
*   one       with one effect the variable is entirely missing, and without dofadjustments() there are no components
* XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads (default 4).
version 16
clear all
set more off
set linesize 200
local adopath : environment XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xfepout
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global GV_OPTS numthreads(`threads')
global XHDFE_OPTSETTINGS

* gv_check "<effects>" "<if, in and weights>" "<options>"; r(components) and r(singletons)
program define gv_check, rclass
    args effects sample options
    foreach v in p_y p_x in_p p s_y s_x in_s q {
        capture drop `v'
    }
    quietly xfepout y x `sample', absorb(`effects') generate(s_) sample(in_s) $GV_OPTS `options'
    local scalars : e(scalars)
    foreach s of local scalars {
        local before `before' `=string(e(`s'), "%21x")'
    }
    quietly xfepout y x `sample', absorb(`effects') generate(p_) sample(in_p) groupvar(p) $GV_OPTS `options'
    foreach s of local scalars {
        local after `after' `=string(e(`s'), "%21x")'
    }
    assert "`before'" == "`after'"
    assert p_y == s_y & p_x == s_x & in_p == in_s
    return scalar singletons = e(num_singletons)
    quietly xhdfe y x `sample', absorb(`effects') groupvar(q) $GV_OPTS `options'
    assert p == q & missing(p) == !in_p & e(sample) == in_p
    quietly tabulate p
    local components = r(r)
    quietly summarize p, meanonly
    assert r(min) == 1 & r(max) == `components'
    return scalar components = `components'
end

* ---------------------------------------------------------------- same
* Five components, with effects of one component or the other in no order.
set seed 608
quietly set obs 1200
generate int component = 1 + mod(floor((_n-1)/12),5)
generate long f = 40*component + ceil(8*runiform())
generate long t = 40*component + ceil(5*runiform())
generate int k = ceil(4*runiform())
generate double x = rnormal()
generate double y = x + rnormal()
generate double w = 1 + mod(_n, 5)/2
generate byte n = 1 + mod(_n, 3)
foreach effects in "f t" "t f" "f t k" "f k t" {
    foreach dof in "" "dofadjustments(all)" "dofadjustments(firstpair)" "dofadjustments(pairwise)" {
        gv_check "`effects'" "" "`dof'"
        assert r(components) == cond("`effects'" == "f k t", 1, 5)
        if ("`effects'" == "f k t") continue
        // Five numbers, five components and five pairs of them.
        quietly egen byte pair = group(p component)
        quietly summarize pair, meanonly
        assert r(N) == _N & r(max) == 5
        drop pair
    }
}
* Eight components or more and singletons, with wide identifiers in no order, strings, interactions, weights and part of the rows.
quietly replace component = 1 + mod(_n, 8)
quietly replace f = mod((50*component + ceil(40*runiform())) * 7919, 1000003) * 1000
quietly replace t = 2000000000 - mod((60*component + ceil(50*runiform())) * 104729, 1000003) * 900
quietly replace x = . if mod(_n, 17) == 0
generate str12 fs = "f" + string(f, "%12.0f")
generate str12 ts = "t" + string(t, "%12.0f")
foreach effects in "f t" "t f" "f t k" "fs ts" "f#k t" {
    foreach sample in "" "[aw=w]" "[fw=n]" "[pw=w]" "if k > 1" "in 100/1100" {
        gv_check "`effects'" "`sample'"
        local dropped = r(singletons)
        local components = r(components)
        assert `dropped' > 0 & `components' >= 8
        gv_check "`effects'" "`sample'" keepsingletons
        assert r(singletons) == 0 & r(components) >= `components'
        // No number is shared by two of the components drawn. The rows stay in their order, for in 100/1100.
        quietly egen byte lowest = min(component), by(p)
        assert lowest == component if !missing(p)
        drop lowest
    }
}
display "SAME"

* ---------------------------------------------------------------- clear
foreach options in "" keepsingletons {
    preserve
    capture drop q
    quietly xhdfe y x [aw=w], absorb(f t) groupvar(q) $GV_OPTS `options'
    local used = e(N)
    quietly xfepout y x [aw=w], absorb(f t) clear groupvar(all) keepvars(q component) $GV_OPTS `options'
    assert _N == `used' & all == q & !missing(all)
    quietly summarize all, meanonly
    assert r(min) == 1
    quietly egen byte lowest = min(component), by(all)
    assert lowest == component
    restore
}
display "CLEAR"

* ---------------------------------------------------------------- one
capture drop p_y p_x in_p p
quietly xfepout y x, absorb(f) generate(o_) groupvar(o) $GV_OPTS
assert missing(o)
drop o_y o_x o
capture xfepout y x, absorb(f t) generate(o_) groupvar(o) dofadjustments(none) $GV_OPTS
assert _rc == 198
capture confirm variable o
assert _rc == 111
display "XFEPOUT_GROUPVAR_CONTRACT PASS"
