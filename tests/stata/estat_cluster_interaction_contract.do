* estat summarize after a cluster interaction, vce(cluster a#b), reports the variables of the model as after
* vce(cluster a b), and leaves the estimates as they were, also when it fails.
version 16
clear all
set more off
set linesize 200
local adopath : environment XHDFE_STATA_ADOPATH
if ("`adopath'" != "") adopath ++ "`adopath'"
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
which xhdfe_estat

program define fingerprint, rclass
    * Every macro, scalar and matrix of e(), by name.
    local all
    foreach kind in macros scalars matrices {
        local names : e(`kind')
        local names : list sort names
        foreach name of local names {
            if ("`kind'" == "macros") local value `"`e(`name')'"'
            if ("`kind'" == "scalars") local value : display %21x e(`name')
            if ("`kind'" == "matrices") mata: st_local("value", strofreal(hash1(st_matrix("e(`name')")), "%12.0f"))
            local all `"`all' `name'=`value'"'
        }
    }
    * and the rows of e(sample), one by one.
    tempvar sample
    quietly generate byte `sample' = e(sample)
    mata: st_local("value", strofreal(hash1(st_data(., "`sample'")), "%12.0f"))
    return local all `"`all' sample=`value'"'
end

set seed 1616
set obs 600
generate int id = ceil(_n/6)
generate int a = 1 + mod(_n,7)
generate int b = 1 + mod(floor(_n/7),5)
generate int c = 1 + mod(floor(_n/35),3)
generate str3 s = "s" + string(a)
generate byte h = 1 + mod(_n,3)
generate byte n = 1 + mod(_n,2)
generate double x = rnormal()
generate double w = rnormal()
generate double y = x + .5*w + mod(id,9)/3 + rnormal()

foreach weight in "" "[aw=n]" "[fw=n]" {
    foreach call in "" "y x" ", labels" "(first: x w)" {
        quietly xhdfe y x w i.h `weight', absorb(id) vce(cluster a b) numthreads(`threads')
        quietly estat summarize `call'
        matrix S0 = r(stats)
        local rows : rowfullnames S0
        foreach cluster in "a#b" "a#b#c" "a b#c" "a##b" "s#b" "a#b b#c" {
            quietly xhdfe y x w i.h `weight', absorb(id) vce(cluster `cluster') numthreads(`threads')
            fingerprint
            local before `"`r(all)'"'
            quietly estat summarize `call'
            matrix S = r(stats)
            assert "`: rowfullnames S'" == "`rows'" & mreldif(S, S0) == 0
            fingerprint
            assert `"`r(all)'"' == `"`before'"'
        }
    }
}

* A failure is that of vce(cluster a b), and leaves the estimates as they were too.
quietly xhdfe y x w if _n > 30, absorb(id) vce(cluster a#b) numthreads(`threads')
fingerprint
local before `"`r(all)'"'
capture estat summarize, wrong
assert _rc == 198
fingerprint
assert `"`r(all)'"' == `"`before'"' & "`e(clustvar)'" == "a#b"
rename b other
capture estat summarize
assert _rc == 111
fingerprint
assert `"`r(all)'"' == `"`before'"' & "`e(clustvar)'" == "a#b"
rename other b
quietly estat summarize
quietly estat vce
quietly estat ic
display "ESTAT_CLUSTER_INTERACTION_CONTRACT PASS"
