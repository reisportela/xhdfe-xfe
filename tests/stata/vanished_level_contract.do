* Factor levels that exist only in singletons. The results are those of the estimation sample, as in reghdfe and regress:
* the same levels, bases and omissions. With the levels of the original sample, e(b) could carry a base mark on an
* estimated coefficient, which predict then left out, and ereturn post, buildfvinfo stopped the process when the cells of
* an interaction were not adjacent.
version 16
clear all
set more off
set linesize 200
local adopath : environment XHDFE_STATA_ADOPATH
if ("`adopath'" != "") adopath ++ "`adopath'"
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global VL_OPTS numthreads(`threads')
which xhdfe

program define make_data
    * 60 units of five periods and 24 of `periods'. Level `left' of h and level 3 of g exist only in the short units.
    args left periods
    clear
    set seed 2712
    quietly set obs `=300 + 24*`periods''
    generate byte single = _n > 300
    generate int id = cond(single, 1000 + ceil((_n-300)/`periods'), ceil(_n/5))
    quietly bysort id: generate byte t = _n
    generate byte cell = 1 + mod(_n,7)
    generate byte h = 1 + mod(floor(7*runiform()),3)
    quietly replace h = cond(single, `left', h + (h >= `left'))
    generate byte g = cond(single, 3, 1 + (runiform() < .5))
    generate double x = rnormal()
    generate double z = rnormal()
    generate double w = 1 + runiform()
    generate byte n = cond(single, 1, 1 + mod(_n,3))
    generate double y = x + (h==2) + 2*(h==3) - (h==4) + .3*g + .5*(g==2)*(h==4) + .1*mod(id,7) + rnormal()
    quietly xtset id t
end

program define check_fit
    * The command on all rows against the same command on the rows that remain.
    args form weight options
    foreach name in kept u1 u2 xb d {
        capture drop `name'
    }
    quietly xhdfe y `form' `weight', `options' residuals(u1) $VL_OPTS
    local names : colfullnames e(b)
    matrix b1 = e(b)
    matrix V1 = e(V)
    foreach name in N df_m df_r df_a rank rss {
        local `name' = e(`name')
    }
    assert e(num_singletons) == 24 & e(N_full) == e(N) + 24
    generate byte kept = e(sample)
    assert !single if kept
    quietly predict double xb if kept, xb
    quietly predict double d if kept, d
    assert abs(y - xb - d - u1) < 1e-10 if kept
    if (strpos("`options'", "absorb(id)")) {
        * The absorbed part is constant within the unit only when predict used every estimated coefficient.
        tempvar low high
        quietly by id: egen double `low' = min(d)
        quietly by id: egen double `high' = max(d)
        assert `high' - `low' < 1e-8 if kept
    }

    quietly xhdfe y `form' `weight' if kept, `options' residuals(u2) $VL_OPTS
    assert "`: colfullnames e(b)'" == "`names'"
    assert mreldif(b1, e(b)) < 1e-11 & mreldif(V1, e(V)) < 1e-11 & reldif(e(rss), `rss') < 1e-11
    foreach name in N df_m df_r df_a rank {
        assert e(`name') == ``name''
    }
    assert abs(u1 - u2) < 1e-10 if kept
end

foreach left in 1 3 4 {
    make_data `left' 1
    foreach form in "x i.h" "x i.h i.g" "i.h#i.g x" "i.h##i.g x" "i.h#i.g i.h#c.z x" "i.h##c.x" "ibn.h#c.x z" "ib3.h x" "ib(#2).h i.g" {
        check_fit "`form'" "" "absorb(id)"
        check_fit "`form'" "[fw=n]" "absorb(id)"
        check_fit "`form'" "[aw=w]" "absorb(id cell) tolerance(1e-10) vce(cluster id)"
    }

    * regress, which expands the factors on the same rows.
    quietly regress y i.h##i.g x i.id if !single
    matrix b0 = e(b)
    matrix V0 = e(V)
    local expected : colfullnames b0
    local df_r = e(df_r)
    quietly xhdfe y i.h##i.g x, absorb(id) $VL_OPTS
    assert e(df_r) == `df_r' & e(df_m) == 6
    matrix b1 = e(b)
    matrix V1 = e(V)
    local names : colfullnames b1
    forvalues j = 1/`=colsof(b1)-1' {
        assert "`: word `j' of `names''" == "`: word `j' of `expected''"
        assert abs(b1[1,`j'] - b0[1,`j']) <= 1e-8*max(1,abs(b0[1,`j']))
        assert abs(sqrt(V1[`j',`j']) - sqrt(V0[`j',`j'])) <= 1e-7*sqrt(V0[`j',`j'])
    }
    display "VANISHED_LEVEL level `left': `names'"

    * Every level stays with keepsingletons.
    quietly xhdfe y i.h#i.g x, absorb(id) keepsingletons nowarn $VL_OPTS
    assert e(N) == _N & strpos("`: colfullnames e(b)'", "`left'") > 0

    * A unit of two periods is a singleton once the first is lost to the lag.
    make_data `left' 2
    foreach form in "L.i.h x" "L.i.h#i.g x" "F.i.h##c.x" {
        check_fit "`form'" "" "absorb(id)"
        check_fit "`form'" "" "absorb(id h)"
    }
}

* Saved effects, residuals and groupvar() belong to the fit reported.
make_data 1 1
quietly xhdfe y i.h##i.g x, absorb(a1=id a2=cell) residuals(r) groupvar(m) tolerance(1e-10) $VL_OPTS
quietly predict double xb if e(sample), xb
assert abs(y - xb - a1 - a2 - r) < 1e-6 if e(sample)
assert missing(a1) & missing(a2) & missing(r) if !e(sample)

* In group() the singletons are groups of several rows, and e(sample) marks one row per group.
foreach member in "" "individual(member) aggregation(mean)" "individual(member) aggregation(sum)" {
    make_data 1 3
    foreach name in y x h g {
        quietly by id: replace `name' = `name'[1]
    }
    generate int region = cond(single, id, mod(id,6))
    generate int member = 1 + mod(id*7 + t*13, 40)
    quietly xhdfe y i.h#i.g x, absorb(region `=cond("`member'" == "", "", "member")') group(id) `member' $VL_OPTS
    local names : colfullnames e(b)
    matrix b1 = e(b)
    matrix V1 = e(V)
    assert e(num_singletons) == 24
    quietly xhdfe y i.h#i.g x if !single, absorb(region `=cond("`member'" == "", "", "member")') group(id) `member' $VL_OPTS
    assert "`: colfullnames e(b)'" == "`names'" & mreldif(b1, e(b)) < 1e-11 & mreldif(V1, e(V)) < 1e-11
}
display "VANISHED_LEVEL_CONTRACT PASS"
