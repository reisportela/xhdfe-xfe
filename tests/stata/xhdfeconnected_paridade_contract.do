version 16.0
clear all
set more off
set processors 2
set varabbrev on
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
which xhdfeconnected
display "threads(`nt')"

range x 1 120 120
generate int w = ceil(x/4)
generate byte f = 1 + mod(x-1,4)
generate double near_w = cond(w==2,1+1e-7,w)
generate double near_f = cond(f==2,1+2^(-52),f)
generate int neg_w = w-2
generate int neg_f = f-4
generate double singletons = cond(x>=119,31+(x-119)*1e-7,w)
generate double wide = 2147483647+w

* C4. A name reserved by sortpreserve must not yield success without a flag.
capture noisily xhdfeconnected w f, gen(__000000) replace threads(`nt')
local rc = _rc
capture confirm variable __000000, exact
local found = _rc
display "C4 __000000 rc=`rc' exact=`found'"
assert (`rc'==198 & `found'==111) | (`rc'==0 & `found'==0)
if `rc'==0 assert __000000==1
assert w==ceil(x/4) & f==1+mod(x-1,4) & x==_n

* C1/C2. In the last two rows the two singletons must remain separate.
foreach pair in "singletons f" "near_w f" "w near_f" "neg_w f" "w neg_f" "wide neg_f" {
    gettoken worker firm : pair
    egen long exact_w = group(`worker')
    egen long exact_f = group(`firm')
    quietly xhdfeconnected exact_w exact_f, gen(ref) threads(`nt')
    assert r(n_workers)==30 & r(n_firms)==4
    if "`worker'"=="singletons" assert ref==(x<119)
    else assert ref==1
    foreach name in n_obs n_obs_input n_obs_connected n_workers n_firms n_matches ///
        n_movers n_stayers prune_iterations {
        scalar control_`name' = r(`name')
    }
    quietly xhdfeconnected `worker' `firm', gen(raw) threads(`nt')
    display "C1/C2 `pair' workers=" r(n_workers) " firms=" r(n_firms) " rows=" r(n_obs)
    assert r(gpu_used)==0 & r(threads_requested)==`nt'
    foreach name in n_obs n_obs_input n_obs_connected n_workers n_firms n_matches ///
        n_movers n_stayers prune_iterations {
        assert r(`name')==scalar(control_`name')
    }
    assert raw==ref
    drop raw ref exact_w exact_f
}

* The new or replaced flag must be the last column with the original metadata.
preserve
unab before : _all
foreach mode in new replace {
    local opts
    if "`mode'"=="replace" {
        generate byte after = 1
        local before `before' after
        local opts replace
        format flag %12.0f
        label variable flag "original"
        char flag[origin] "sentinel"
    }
    quietly xhdfeconnected w f, gen(flag) `opts' threads(`nt')
    unab all : _all
    assert "`all'"=="`before' flag"
    local last : word `: word count `before'' of `before'
    unab interval : `last'-flag
    assert "`interval'"=="`last' flag"
    local type : type flag
    local fmt : format flag
    local label : variable label flag
    local origin : char flag[origin]
    assert "`type'"=="byte" & "`fmt'"=="%8.0g"
    assert "`label'"=="leave-one-out connected sample flag" & "`origin'"==""
}
restore

* C5. Check full names and values with abbreviation enabled.
generate byte flag_backup = 9
quietly xhdfeconnected w f, gen(flag) threads(`nt')
confirm variable flag_backup, exact
assert flag_backup==9 & flag==1
capture xhdfeconnected w f, gen(flag) threads(`nt')
assert _rc==110
quietly xhdfeconnected singletons f, gen(flag) replace threads(`nt')
assert flag_backup==9 & flag==(x<119)
generate byte other_backup = 7
quietly xhdfeconnected w f, gen(other) replace threads(`nt')
assert other_backup==7 & other==1

* C3/C4. Inputs, including abbreviations, must survive replace.
generate byte ww = w
generate byte ww2 = cond(w==2,1,w)
generate byte wf = 2
generate byte condition = 1
generate double clockkey = x
generate byte panelkey = 1
tsset panelkey clockkey
* C-N2. Distinguish missing constants, coefficients and actual inputs.
preserve
generate byte a = 7
generate double z = x/20 + sin(x)
generate double coef = z
quietly regress x coef
foreach mode in existing absent {
    if "`mode'"=="absent" drop a z coef
    foreach expr in "x<.a" "x<.z" "_b[coef]>0" "_se[coef]>0" {
        local target coef
        if "`expr'"=="x<.a" local target a
        if "`expr'"=="x<.z" local target z
        quietly xhdfeconnected w f if `expr', gen(`target') replace threads(`nt')
        assert r(n_obs_input)==120 & `target'==1
    }
}
generate byte e = 7
quietly xhdfeconnected w f if x>1e-3, gen(e) replace threads(`nt')
assert e==1
foreach expr in "L.a>0" "a[1]>0" "a>0 & _se[coef]>0" {
    capture xhdfeconnected w f if `expr', gen(a) replace threads(`nt')
    assert _rc==198 & a==1
}
restore

foreach name in ww f panelkey clockkey {
    capture xhdfeconnected ww f, gen(`name') replace threads(`nt')
    assert _rc==198
    assert ww==w & f==1+mod(x-1,4) & clockkey==x & panelkey==1
}
capture xhdfeconnected w f [fw=1+(wf>0)], gen(wf) replace threads(`nt')
assert _rc==198 & wf==2
capture xhdfeconnected w f if condi, gen(condition) replace threads(`nt')
assert _rc==198 & condition==1
capture xhdfeconnected w f [fw=1+(L.condi>0)], gen(condition) replace threads(`nt')
assert _rc==198 & condition==1
generate str9 text = "condition"
quietly xhdfeconnected w f if text=="condition", gen(condition) replace threads(`nt')
assert condition==1

* C6/T3. Caller results, a single evaluation and Stata's weight rules.
quietly count if x==1
quietly xhdfeconnected w f [fw=1+(r(N)==1)], gen(dynamic) threads(`nt')
assert r(n_obs_input)==240
quietly xhdfeconnected w f [fw=2], gen(fixed) threads(`nt')
assert r(n_obs_input)==240 & fixed==dynamic
set seed 42
generate byte freq = 1+(runiform()>.5)
local state = c(rngstate)
quietly xhdfeconnected w f [fw=freq], gen(drawn) threads(`nt')
scalar weighted_n = r(n_obs_input)
set seed 42
quietly xhdfeconnected w f [fw=1+(runiform()>.5)], gen(fresh) threads(`nt')
assert r(n_obs_input)==scalar(weighted_n) & drawn==fresh
assert c(rngstate)=="`state'"
replace freq = cond(x==2,0,cond(x==3,.,2))
quietly xhdfeconnected w f if x<=60 [fw=freq], gen(marked) threads(`nt')
assert r(n_obs_input)==116
assert missing(marked) == (inlist(x,2,3) | x>60)
foreach bad in -1 1.5 {
    capture xhdfeconnected w f [fw=`bad'], gen(marked) replace threads(`nt')
    assert _rc==cond(`bad'<0,402,401)
}

* C7/T5. User scalars and the previous regression survive success and error.
generate byte __xakm_n_obs = 6
scalar __xakm_n_obs = .z
scalar __xakm_n_obs_input = "HELLO"
scalar __xakm_n_obs2 = 9
scalar __xakm_se_var_psi = 17
quietly regress x w if x<=60
generate byte prior = e(sample)
quietly xhdfeconnected w f if e(sample), gen(inreg) threads(`nt')
assert r(n_obs_input)==60 & prior==e(sample)
assert scalar(__xakm_n_obs)==.z & __xakm_n_obs==6
assert scalar(__xakm_n_obs_input)=="HELLO" & scalar(__xakm_n_obs2)==9
assert scalar(__xakm_se_var_psi)==17
capture confirm scalar __xakm_threads_used
assert _rc==111
generate byte old = 7
generate double bigfw = 2^63
label define oldflag 7 "original"
label values old oldflag
label variable old "original"
format old %12.0f
char old[origin] "sentinel"
notes old: original note
unab original_order : _all
capture xhdfeconnected w f [fw=bigfw], gen(old) replace threads(`nt')
assert _rc==198 & missing(r(n_obs_input))
assert old==7 & prior==e(sample) & x==_n
unab after_error : _all
assert "`after_error'"=="`original_order'"
local type : type old
local fmt : format old
local label : variable label old
local values : value label old
local origin : char old[origin]
local note : char old[note1]
assert "`type'"=="byte" & "`fmt'"=="%12.0f"
assert "`label'"=="original" & "`values'"=="oldflag"
assert "`origin'"=="sentinel" & "`note'"=="original note"
assert scalar(__xakm_n_obs)==.z & scalar(__xakm_n_obs_input)=="HELLO"
capture xhdfeconnected w f [fw=bigfw], gen(failed) threads(`nt')
assert _rc==198
capture confirm variable failed, exact
assert _rc==111

* A caller-owned temporary name remains a valid destination.
tempvar flagtemp
quietly xhdfeconnected w f, gen(`flagtemp') threads(`nt')
assert `flagtemp'==1
quietly xhdfeconnected singletons f, gen(`flagtemp') replace threads(`nt')
assert `flagtemp'==(x<119) & x==_n
display "PLUGIN $XHDFE_PLUGIN_PATH_INTERNAL"
display "XHDFECONNECTED_PARIDADE_PASS"
