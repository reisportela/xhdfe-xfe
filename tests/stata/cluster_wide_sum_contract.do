* Run through cluster_wide_sum_contract.py. Only aggregate estimates leave memory.
version 16.0
clear all
set more off
set linesize 255
set processors 16
args package
global N9_PACKAGE "`package'"
adopath ++ "`package'"
foreach file in xhdfe.ado _xhdfe_optsettings.ado xhdfe.plugin {
    quietly findfile `file'
    assert "`r(fn)'" == "`package'/`file'"
}
global XHDFE_OPTSETTINGS ""
set seed 271828
quietly set obs 16384
generate int g = floor((_n-1)/32)
generate int dense = 2*g
generate long sparse = 100*mod(139*g,512)
generate long ordered = 100*g
generate int shuffled = 2*mod(139*g,512)
generate int other = mod(_n-1,31)
generate byte unit = 1
generate byte w = 1+mod(_n,3)
forvalues j = 1/17 {
    generate double x`j' = rnormal()
}
generate double y = x1 - x2 + rnormal()

mata:
void n9_write(string scalar tag, string scalar arm)
{
    string rowvector words, names
    real scalar i, handle
    words = (strofreal(st_matrix("e(b)"), "%21x"), vec(strofreal(st_matrix("e(V)"), "%21x"))')
    names = tokens("N N_full N_clust sumweights rank df_m df_a df_r df_r_unadj rss tss tss_within " +
                   "r2 r2_within r2_a sigma2 rmse iterations converged precision_certified gpu_used")
    for (i=1; i<=cols(names); ++i) {
        words = words, strofreal(st_numscalar("e("+names[i]+")"), "%21x")
    }
    handle = fopen(tag+"_"+arm+".words", "w")
    fput(handle, invtokens(words))
    fclose(handle)
}
end

program define n9_case
    args tag p group arms weight mode
    foreach arm of local arms {
        local profile on
        local settings ""
        local session ""
        local origin 0
        if inlist("`arm'", "on", "off") {
            local settings "cluster_fixed_sum(`arm')"
            local opposite = cond("`arm'"=="on","off","on")
            local session "cluster_fixed_sum(`opposite')"
            local origin 1
        }
        if inlist("`arm'", "globalon", "globaloff") {
            local value = substr("`arm'",7,.)
            local session "cluster_fixed_sum(`value')"
            local origin 2
        }
        if "`arm'" == "compat" local settings "compatibility(environment)"
        if "`arm'" == "silent" local profile off
        global XHDFE_OPTSETTINGS "`session'"
        local vce "cluster `group'"
        if "`tag'" == "multi" local vce "cluster dense other"
        quietly xhdfe y x1-x`p' `weight', noabsorb noconstant vce(`vce') `mode' ///
            numthreads(24) gpubackend(cpu) optsettings(profile_cpu(`profile') `settings')
        assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "${N9_PACKAGE}/xhdfe.plugin"
        assert e(sample)==1 & e(converged)==1 & e(gpu_used)==0
        if "`weight'" == "" assert e(N_full)==_N & e(N)==_N
        assert e(threads_requested)==24 & e(threads_effective)==24
        assert colsof(e(b))==`p' & rowsof(e(V))==`p' & colsof(e(V))==`p'
        if "`tag'" != "multi" assert e(N_clust)==512
        local outcome absent
        if `origin' {
            assert strpos(" `e(opt_setting_origins)' ", " cluster_fixed_sum=`origin' ")
            local outcome missing
            foreach item in `e(opt_setting_outcomes)' {
                if strpos("`item'", "cluster_fixed_sum=")==1 local outcome = substr("`item'",19,.)
            }
            assert inlist("`outcome'", "used", "consulted", "not_read")
        }
        else assert !strpos(" `e(opt_setting_outcomes)' ", " cluster_fixed_sum=")
        mata: n9_write("`tag'", "`arm'")
        display "N9 `tag' `arm' `outcome'"
    }
end

foreach group in dense sparse {
    forvalues p=9/16 {
        n9_case `group'`p' `p' `group' "on off default"
    }
    n9_case session`group' 11 `group' "globalon globaloff compat silent"
}
n9_case ordered 11 ordered "on off"
n9_case shuffled 11 shuffled "on off"
n9_case full 11 g "on off"
n9_case narrow 8 dense "on off"
n9_case wider 17 dense "on off"
n9_case fast 11 dense "on off" "" "tolerancemode(xhdfe-fast)"
n9_case multi 11 dense "on off"
foreach type in aw fw pw iw {
    n9_case `type' 11 dense "on off" "[`type'=w]"
    n9_case `type'unit 11 dense "on off" "[`type'=unit]"
}

* Orthogonal columns with representable Gram entries and tiny cluster meat.
* The first column has the same signs as the small-scale range contract.
forvalues j=1/9 {
    quietly replace x`j' = (2*mod(floor((_n-1)/2^(`j'-1)),2)-1)*2^(-400)
}
quietly replace y = x1*(2*mod(g,2)-1)
n9_case range 9 dense "on off"
display "N9 PASS"
