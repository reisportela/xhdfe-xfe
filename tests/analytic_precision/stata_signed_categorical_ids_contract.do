* P0.2: signed numeric Stata FE, cluster and group labels are categories.
* Usage: do stata_signed_categorical_ids_contract.do <package> <reference> <columns|fused|team|team_serial_wide>
* Run each reader in a fresh process. The team legs require a parallel-reader-enabled build.
version 18
clear all
set more off
set linesize 255
local threads : environment TEST_THREADS
if "`threads'" == "" local threads 8
local processors 8
if `threads' != 8 local processors = min(`threads', c(processors_lic))
set processors `processors'
args package reference reader
if !inlist("`reader'","columns","fused","team","team_serial_wide") | `"`package'"' == "" | `"`reference'"' == "" {
    display as error "Specify the xhdfe runtime, the reghdfe runtime and the reader"
    exit 198
}
global S_ADO `"`package';`reference';BASE"'
foreach file in xhdfe.ado xhdfe.plugin {
    quietly findfile `file'
    assert `"`r(fn)'"' == `"`package'/`file'"'
}
foreach file in reghdfe.ado ftools.ado {
    quietly findfile `file'
    assert `"`r(fn)'"' == `"`reference'/`file'"'
}
which xhdfe
which reghdfe
which ftools
assert c(MP) & c(processors) == `processors'

local settings "fused_read(on) parallel_read(on) parallel_read_min_values(1)"
if "`reader'" == "columns" local settings "fused_read(off) parallel_read(off)"
if "`reader'" == "fused" local settings "fused_read(on) parallel_read(off)"
if "`reader'" == "team" local settings "`settings' wide_id_read(on)"
if "`reader'" == "team_serial_wide" local settings "`settings' wide_id_read(off)"
local opts "numthreads(`threads') gpubackend(cpu) tolerancemode(reghdfe-comparable) tolerance(1e-8) absorptioncachemode(off) optsettings(`settings')"

* Compare every coefficient and full covariance against an identical partition
* with conventional nonnegative labels. Diagonal scaling uses the reference V.
program define signed_compare
    args B V label
    tempname fit_b fit_V b_error V_error
    matrix `fit_b' = e(b)
    matrix `fit_V' = e(V)
    local bc : colnames `B'
    local fc : colnames `fit_b'
    assert "`fc'" == "`bc'" & e(converged) == 1 & e(gpu_used) == 0
    scalar `b_error' = 0
    scalar `V_error' = 0
    forvalues j = 1/`=colsof(`B')' {
        assert !missing(`fit_b'[1,`j'],`B'[1,`j'])
        assert `V'[`j',`j'] > 0 & `V'[`j',`j'] < .
        assert `fit_V'[`j',`j'] > 0 & `fit_V'[`j',`j'] < .
        scalar `b_error' = max(scalar(`b_error'), abs(`fit_b'[1,`j']-`B'[1,`j'])/max(1,abs(`B'[1,`j'])))
        forvalues k = 1/`=colsof(`B')' {
            assert !missing(`fit_V'[`j',`k'],`V'[`j',`k'])
            scalar `V_error' = max(scalar(`V_error'), abs(`fit_V'[`j',`k']-`V'[`j',`k']) / ///
                sqrt(`V'[`j',`j']*`V'[`k',`k']))
        }
    }
    assert scalar(`b_error') <= 1e-9
    assert scalar(`V_error') <= 1e-8
    display "SIGNED_ID `label' N=" e(N) " b_error=" %12.5e scalar(`b_error') " V_error=" %12.5e scalar(`V_error')
end

program define signed_reader
    args reader label
    tempname D
    matrix `D' = e(opt_diagnostics)
    local fused = `D'[rownumb(`D',"fused_read"),6]
    local parallel = `D'[rownumb(`D',"parallel_read"),6]
    local wide = `D'[rownumb(`D',"wide_id_read"),6]
    assert `fused' == ("`reader'" != "columns")
    assert `parallel' == inlist("`reader'","team","team_serial_wide")
    assert `wide' == ("`reader'" == "team")
    display "SIGNED_READER `label' `reader' fused=" `fused' " parallel=" `parallel' " wide=" `wide'
end

program define signed_case
    args package opts reader label fepos fe clpos cl
    tempname B V RB RV CB CV
    tempvar rs ps
    quietly reghdfe y x z if keep in 7/70000, absorb(`fepos') vce(cluster `clpos') tolerance(1e-12)
    matrix `RB' = e(b)
    matrix `RV' = e(V)
    quietly generate byte `rs' = e(sample)
    quietly xhdfe y x z if keep in 7/70000, absorb(`fepos') vce(cluster `clpos') `opts'
    matrix `B' = e(b)
    matrix `V' = e(V)
    quietly generate byte `ps' = e(sample)
    assert `ps' == `rs'
    local n = e(N)
    local clusters = e(N_clust)
    local df = e(df_r)
    local dfa = e(df_a)
    local nclvars = e(N_clustervars)
    forvalues j = 1/`nclvars' {
        local count`j' = e(N_clust`j')
    }
    quietly xhdfe y x z if keep in 7/70000, absorb(`fe') vce(cluster `cl') `opts'
    assert `"$XHDFE_PLUGIN_PATH_INTERNAL"' == `"`package'/xhdfe.plugin"'
    assert e(sample) == `ps' & e(N) == `n' & e(N_clust) == `clusters'
    assert e(df_r) == `df' & e(df_a) == `dfa' & e(N_clustervars) == `nclvars'
    forvalues j = 1/`nclvars' {
        assert e(N_clust`j') == `count`j''
    }
    if "`label'" == "late_cluster" assert e(sample) in l
    if "`label'" == "late_fe" assert !e(sample) in l
    signed_compare `B' `V' "`label'"
    signed_reader "`reader'" "`label'"
    matrix `CB' = e(b)
    matrix `CV' = e(V)
    * Compare identified slopes with the independent tight reghdfe fit.
    forvalues j = 1/2 {
        assert abs(`CB'[1,`j']-`RB'[1,`j']) <= 1e-8*max(1,abs(`RB'[1,`j']))
        assert abs(sqrt(`CV'[`j',`j']/`RV'[`j',`j']) - 1) <= 1e-7
        forvalues k = 1/2 {
            assert abs(`CV'[`j',`k']-`RV'[`j',`k']) <= 1e-8*sqrt(`RV'[`j',`j']*`RV'[`k',`k'])
        }
    }
end

set seed 20261222
quietly set obs 70000
generate int g = 1 + mod(_n-1,101)
generate int h = 1 + mod(floor((_n-1)/101),13)
generate int cl = 1 + mod(_n-1,31)
generate double x = rnormal() + .01*g
generate double z = rnormal() + .05*h
generate double y = .4*x - .25*z + .02*g + .1*h + .05*cl + rnormal()
generate byte keep = mod(_n,19) != 0
quietly replace keep = 1 in l
quietly replace g = . in 207
quietly replace h = .a in 209
quietly replace cl = .z in 211
quietly replace y = . in 213
quietly replace x = .a in 215

generate int g_signed = g - 52
generate int h_signed = h - 7
generate int cl_signed = cl - 16
generate int g_negative = g - 102
generate double g_fraction = g_signed - .25
generate double h_fraction = h_signed - .25
generate double cl_fraction = cl_signed - .25
clonevar g_lastpos = g
quietly replace g_lastpos = 102 in l
clonevar cl_lastpos = cl
quietly replace cl_lastpos = 32 in l
clonevar g_late = g_lastpos
quietly replace g_late = -1 in l
clonevar cl_late = cl_lastpos
quietly replace cl_late = -1 in l
generate double g_edge = cond(g==1,-2^31,cond(g==2,2^31-1,g))
generate double cl_edge = cond(cl==1,-2^31,cond(cl==2,2^31-1,cl))
assert keep & !missing(x,y,z,g,h,g_late,cl_late) in l

signed_case "`package'" "`opts'" "`reader'" mixed "g h" "g_signed h_signed" "cl" "cl_signed"
signed_case "`package'" "`opts'" "`reader'" negative_mapped "g h" "g_negative h" "g" "g_negative"
signed_case "`package'" "`opts'" "`reader'" fractional "g h" "g_fraction h_fraction" "cl" "cl_fraction"
signed_case "`package'" "`opts'" "`reader'" late_fe "g_lastpos h" "g_late h" "g_lastpos" "g_late"
signed_case "`package'" "`opts'" "`reader'" late_cluster "g h" "g h" "cl_lastpos" "cl_late"
signed_case "`package'" "`opts'" "`reader'" int32_edges "g h" "g_edge h" "cl" "cl_edge"
signed_case "`package'" "`opts'" "`reader'" multiway "g h" "g_signed h_signed" "g cl" "g_signed cl_signed"

* FE recovery and residuals under a monotone signed relabeling.
quietly xhdfe y x z if keep in 7/70000, absorb(g h, savefe) `opts' residuals(res_pos)
assert e(fe_recovery_converged) == 1
matrix saved_b = e(b)
matrix saved_V = e(V)
quietly generate byte saved_sample = e(sample)
clonevar saved_g = __hdfe1__
clonevar saved_h = __hdfe2__
quietly xhdfe y x z if keep in 7/70000, absorb(g_signed h_signed, savefe) `opts' residuals(res_neg)
assert e(fe_recovery_converged) == 1 & e(sample) == saved_sample
signed_compare saved_b saved_V savefe
assert abs(res_pos-res_neg) <= 1e-8*max(1,abs(res_pos)) if saved_sample
assert abs(saved_g-__hdfe1__) <= 1e-8*max(1,abs(saved_g)) if saved_sample
assert abs(saved_h-__hdfe2__) <= 1e-8*max(1,abs(saved_h)) if saved_sample
assert missing(res_neg) & missing(__hdfe1__) & missing(__hdfe2__) if !saved_sample

* group() labels are categorical too. This design also has a known explicit
* group-level OLS: each individual column is the membership contribution.
clear
set seed 871245
quietly set obs 12000
generate long pat = _n
generate int g = 1 + mod(pat,7)
generate double gx = rnormal()
generate double gy = .65*gx + .1*g + rnormal()
quietly expand 3
bysort pat: generate int slot = _n
generate int ind = 1 + mod(pat*5+slot*7,41)
generate long negpat = pat - 6001
generate double fracpat = negpat - .25
quietly sort pat slot
local members
forvalues j = 1/41 {
    quietly by pat: egen byte m`j' = total(ind==`j')
    local members "`members' m`j'"
}
quietly regress gy gx i.g if slot == 1
scalar group_ols = _b[gx]
scalar group_se = _se[gx]
quietly regress gy gx i.g `members' if slot == 1
scalar individual_ols = _b[gx]
scalar individual_se = _se[gx]
foreach aggregation in group_only mean sum {
    local absorbed "g ind"
    local extra "individual(ind) aggregation(`aggregation')"
    local oracle = individual_ols
    local oracle_se = individual_se
    if "`aggregation'" == "group_only" {
        local absorbed "g"
        local extra ""
        local oracle = group_ols
        local oracle_se = group_se
    }
    quietly xhdfe gy gx, absorb(`absorbed') group(pat) `extra' `opts'
    matrix group_b = e(b)
    matrix group_V = e(V)
    capture drop group_sample
    quietly generate byte group_sample = e(sample)
    local n = e(N)
    local df = e(df_r)
    foreach group in negpat fracpat {
        quietly xhdfe gy gx, absorb(`absorbed') group(`group') `extra' `opts'
        assert e(sample) == group_sample & e(N) == `n' & e(df_r) == `df'
        assert abs(_b[gx]-`oracle') <= 1e-9*max(1,abs(`oracle'))
        assert abs(_se[gx]/`oracle_se' - 1) <= 1e-7
        signed_compare group_b group_V "`aggregation'_`group'"
    }
}

* The individual-ID validation remains active even in the final row.
generate double bad = ind
foreach value in -1 4.25 9007199254740994 {
    quietly replace bad = ind
    quietly replace bad = `value' in l
    capture noisily xhdfe gy gx, absorb(g bad) group(pat) individual(bad) `opts'
    local rc = _rc
    assert `rc' == 198 & "`e(cmd)'" == ""
    display "SIGNED_ID individual_invalid value=`value' rc=" `rc'
}

* The read-while-checking-sample route with 10 X, 3 FE and cluster mapped to
* the first FE. An interior negative code (near the end of the last block)
* invalidates exact-int32 handling even after positive boundary anchors.
if inlist("`reader'","team","team_serial_wide") {
    clear
    set seed 20261223
    quietly set obs 262145
    generate int a = 1 + mod(_n-1,151)
    generate int b = 1 + mod(floor((_n-1)/151),81)
    generate int c = 1 + mod(floor((_n-1)/(151*81)),11)
    forvalues j = 1/10 {
        generate double x`j' = rnormal()
    }
    generate double y = x1 - .5*x2 + .1*x10 + .02*a + .03*b + .1*c + rnormal()
    quietly replace a = 152 in -2
    clonevar a_signed = a
    quietly replace a_signed = -1 in -2
    local tier_opts "reducedpcg(on) reducedpcgjoint(on) reducedpcgsplit(off) reducedpcgruns(off) checkedread(on)"
    quietly xhdfe y x1-x10, absorb(a b c) vce(cluster a) `opts' `tier_opts'
    assert e(checked_read) == 1
    assert !e(sample) in -2
    matrix checked_b = e(b)
    matrix checked_V = e(V)
    quietly generate byte checked_sample = e(sample)
    quietly xhdfe y x1-x10, absorb(a_signed b c) vce(cluster a_signed) `opts' `tier_opts'
    assert e(checked_read) == 1 & e(sample) == checked_sample
    signed_compare checked_b checked_V checked_read
    signed_reader "`reader'" checked_read
}

display "STATA_SIGNED_CATEGORICAL_IDS_CONTRACT_PASS `reader'"
