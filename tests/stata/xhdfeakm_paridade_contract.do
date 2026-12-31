version 16.0
clear all
set more off
set processors 2
set varabbrev on
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
which xhdfeakm
display "threads(`nt')"

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate int w = ceil(x/4)
generate byte f = 1 + mod(x-1,4)
generate double near_w = cond(w==2,1+1e-7,w)
generate double near_f = cond(f==2,1+2^(-52),f)
generate int neg_w = w-2
generate int neg_f = f-4
generate double singletons = cond(x>=119,31+(x-119)*1e-7,w)
generate double wide = 2147483647+w

* A1/A2. Independent grouping and a direct check of the retained sample.
foreach pair in "near_w f" "w near_f" "neg_w f" "w neg_f" "singletons f" "wide neg_f" {
    gettoken worker firm : pair
    egen long exact_w = group(`worker')
    egen long exact_f = group(`firm')
    quietly xhdfeakm y, worker(exact_w) firm(exact_f) generate(ref) threads(`nt')
    assert r(n_workers)==30 & r(n_firms)==4
    if "`worker'"=="singletons" assert ref_keep==(x<119)
    else assert ref_keep==1
    foreach name in n_obs n_obs_input n_obs_connected n_workers n_firms n_matches ///
        n_movers n_stayers plugin_var_alpha plugin_var_psi plugin_cov agsu_var_alpha ///
        agsu_var_psi agsu_cov kss_var_alpha kss_var_psi kss_cov {
        scalar control_`name' = r(`name')
    }
    quietly xhdfeakm y, worker(`worker') firm(`firm') generate(raw) threads(`nt')
    display "A1/A2 `pair' workers=" r(n_workers) " firms=" r(n_firms) " rows=" r(n_obs)
    assert r(gpu_used)==0 & r(threads_requested)==`nt'
    foreach name in n_obs n_obs_input n_obs_connected n_workers n_firms n_matches ///
        n_movers n_stayers plugin_var_alpha plugin_var_psi plugin_cov agsu_var_alpha ///
        agsu_var_psi agsu_cov kss_var_alpha kss_var_psi kss_cov {
        assert r(`name')==scalar(control_`name')
    }
    assert raw_keep==ref_keep & raw_alpha==ref_alpha & raw_psi==ref_psi
    drop raw_alpha raw_psi raw_keep ref_alpha ref_psi ref_keep exact_w exact_f
}

* A4. A longer name is never a replacement target, even with replace.
local A xhdfeakm y, worker(w) firm(f) threads(`nt')
* A-N1. Compare physical order, intervals and metadata with the original
* generate() order, including replacement with a column after the old output.
preserve
unab before : _all
local expected k_alpha k_psi k_keep
foreach mode in new replace {
    local opts
    if "`mode'"=="replace" {
        generate byte after = 1
        local before `before' after
        local opts replace
        format k_keep %12.0f
        label variable k_keep "original"
        char k_keep[origin] "sentinel"
    }
    quietly `A' generate(k) `opts'
    unab actual : k_*
    unab all : _all
    display "A-N1 `mode' `actual'"
    assert "`actual'"=="`expected'" & "`all'"=="`before' `expected'"
    unab interval : k_alpha-k_keep
    assert "`interval'"=="`expected'"
    foreach v of local expected {
        local type : type `v'
        local fmt : format `v'
        local label : variable label `v'
        local origin : char `v'[origin]
        assert "`origin'"==""
        if "`v'"=="k_keep" {
            assert "`type'"=="byte" & "`fmt'"=="%8.0g"
            assert "`label'"=="leave-out connected sample flag"
        }
        else {
            assert "`type'"=="double" & "`fmt'"=="%10.0g"
            if "`v'"=="k_alpha" assert "`label'"=="AKM worker effect (leave-out sample)"
            else assert "`label'"=="AKM firm effect (psi, person-year mean 0)"
        }
    }
}
restore

* A private sort index is not a factor. A caller temporary is a valid control.
preserve
generate byte _user = mod(x,3)
quietly `A' controls(i._*)
matrix factor_b = r(b)
assert colsof(factor_b)==3
local labels : colnames factor_b
assert "`labels'"=="0b._user 1._user 2._user"
tempvar extra_control
generate double `extra_control' = z
quietly `A' controls(_*)
matrix plain_b = r(b)
local labels : colnames plain_b
assert "`labels'"=="_user `extra_control'"
restore

foreach suffix in alpha psi keep {
    generate byte k_`suffix'_old = 7
}
quietly `A' generate(k)
foreach suffix in alpha psi keep {
    confirm variable k_`suffix'_old, exact
    assert k_`suffix'_old==7
}
capture `A' generate(k)
assert _rc==110
quietly `A' generate(k) replace
foreach suffix in alpha psi keep {
    assert k_`suffix'_old==7
}
generate byte p_keep_old = 9
quietly `A' generate(p) replace
assert p_keep_old==9 & p_keep==1

* A6. Reject fractions, including a represented value adjacent to an integer.
foreach seed in 7.9 7.000000000000001 {
    capture noisily `A' leverages(jla) draws(8) seed(`seed')
    assert _rc==198
}
quietly `A' leverages(jla) draws(8) seed(7)
assert r(seed)==7 & r(jla_draws)==8

* A-N3. Validate the represented double before the unsigned conversion.
foreach option in "seed()" "seed( )" "SEED()" "seed ()" {
    capture quietly `A' `option'
    assert _rc==198 & missing(r(seed))
}
preserve
generate str6 note = "seed()"
label variable w "seed()"
quietly count if x==1
quietly xhdfeakm y if note=="seed()" & x<=60 in 1/100 [fw=1+(r(N)==1)], ///
    worker(w) firm(f) threads(`nt')
assert r(seed)==20260705 & r(n_obs_input)==120
restore
foreach seed in -1 18446744073709551616 1.8446744073709551616e19 1e20 "2 3" "1,2" {
    capture noisily `A' leverages(jla) draws(8) seed(`seed')
    assert _rc==198 & missing(r(seed))
}
* Blanks around the number and both exponents of Stata.
foreach seed in "1000 " " 1000 " 1d3 1D3 1E3 {
    quietly `A' leverages(jla) draws(8) seed(`seed')
    assert r(seed)==1000
}
foreach seed in 0 1e3 9223372036854775808 18446744073709549568 {
    quietly `A' leverages(jla) draws(8) seed(`seed')
    assert r(seed)==`seed'
}

* A7. The quadratic part requires two draws, the trace at least one.
foreach option in "se sensim(1)" "ci sensim(1)" "se sensim(0)" "ci eigtracensim(0)" {
    capture noisily `A' `option'
    assert _rc==198
}
quietly `A' ci sensim(2) eigtracensim(1)
assert r(se_var_psi)>0 & r(se_var_psi)<.
assert r(eigshare1_psi)>0 & r(eigshare1_psi)<.
quietly `A' se sensim(2) eigtracensim(0)
assert r(se_var_psi)>0 & r(se_var_psi)<.
quietly `A' sensim(1) eigtracensim(0)
assert r(n_workers)==30
quietly `A' sigmacentering(personyear) se sensim(1) eigtracensim(0)
assert "`r(inference_method)'"=="worker_projection"
assert r(se_var_psi)>0 & r(se_var_psi)<.

* A5. A destination cannot replace the response, an identifier, a raw
* control, a weight, a condition variable, or the time/panel declaration.
generate double dep_alpha = y
generate byte role_keep = w
generate byte role_psi = f
generate byte weight_keep = 2
generate double cov_psi = z
generate byte where_keep = 1
generate double time_keep = x
generate byte panel_keep = 1
tsset panel_keep time_keep
* A-N2. Constants and coefficient names are not model inputs.
preserve
rename z zsource
rename k_alpha prior_alpha
rename k_psi prior_psi
rename k_keep prior_keep
generate byte a_keep = 7
generate byte z_keep = 7
generate double k_alpha = zsource
quietly regress y k_alpha
foreach mode in existing absent {
    if "`mode'"=="absent" drop a_keep z_keep k_alpha
    foreach expr in "x<.a" "x<.z" "_b[k_alpha]>0" "_se[k_alpha]>0" {
        local target k
        if "`expr'"=="x<.a" local target a
        if "`expr'"=="x<.z" local target z
        quietly xhdfeakm y if `expr', worker(w) firm(f) generate(`target') replace threads(`nt')
        assert r(n_obs_input)==120 & `target'_keep==1
    }
}
generate byte e_keep = 7
quietly xhdfeakm y if x>1e-3, worker(w) firm(f) gen(e) replace threads(`nt')
assert e_keep==1
foreach expr in "L.a_k>0" "a_k[1]>0" "a_k>0 & _b[k_alpha]>0" {
    capture xhdfeakm y if `expr', worker(w) firm(f) generate(a) replace threads(`nt')
    assert _rc==198 & a_keep==1
}
restore

capture xhdfeakm dep_a, worker(w) firm(f) generate(dep) replace threads(`nt')
assert _rc==198 & dep_alpha==y
capture xhdfeakm y, worker(role_k) firm(f) generate(role) replace threads(`nt')
assert _rc==198 & role_keep==w & role_psi==f
capture xhdfeakm y, worker(w) firm(role_p) generate(role) replace threads(`nt')
assert _rc==198 & role_keep==w & role_psi==f
foreach term in "cov_p" "L.cov_p" "c.cov_p#c.z" {
    capture `A' controls(`term') generate(cov) replace
    assert _rc==198 & cov_psi==z
}
capture `A' controls(i.role_p) generate(role) replace
assert _rc==198 & role_psi==f
capture xhdfeakm y [fw=1+(weight_k>0)], worker(w) firm(f) generate(weight) replace threads(`nt')
assert _rc==198 & weight_keep==2
capture xhdfeakm y if where_k, worker(w) firm(f) generate(where) replace threads(`nt')
assert _rc==198 & where_keep==1
capture `A' generate(time) replace
assert _rc==198 & time_keep==x
capture `A' generate(panel) replace
assert _rc==198 & panel_keep==1
capture confirm variable role_alpha, exact
assert _rc==111
capture confirm variable cov_alpha, exact
assert _rc==111

* A3/T3. Use the caller's r(N), evaluate a random expression once and
* preserve Stata's weight validation and exclusion of zero and missing.
quietly count if x==1
quietly xhdfeakm y [fw=1+(r(N)==1)], worker(w) firm(f) threads(`nt')
assert r(n_obs_input)==240
scalar weighted_kss = r(kss_var_psi)
quietly xhdfeakm y [fw=2], worker(w) firm(f) threads(`nt')
assert r(kss_var_psi)==scalar(weighted_kss)
set seed 42
generate byte freq = 1+(runiform()>.5)
local state = c(rngstate)
quietly xhdfeakm y [fw=freq], worker(w) firm(f) threads(`nt')
scalar weighted_kss = r(kss_var_psi)
set seed 42
quietly xhdfeakm y [fw=1+(runiform()>.5)], worker(w) firm(f) threads(`nt')
assert r(kss_var_psi)==scalar(weighted_kss)
assert c(rngstate)=="`state'"
replace freq = cond(x==2,0,cond(x==3,.,2))
quietly xhdfeakm y if x<=60 [fw=freq], worker(w) firm(f) generate(marked) threads(`nt')
assert r(n_obs_input)==116
assert missing(marked_keep) == (inlist(x,2,3) | x>60)
foreach bad in -1 1.5 {
    capture xhdfeakm y [fw=`bad'], worker(w) firm(f) threads(`nt')
    assert _rc==cond(`bad'<0,402,401)
}

* A8. Check the names written in the basic, SE, CI and projection paths.
generate byte __xakm_n_obs = 6
scalar __xakm_n_obs = .z
scalar __xakm_n_obs_input = "HELLO"
scalar __xakm_n_obs2 = 9
scalar __xakm_samp_threads_used = .a
scalar __xakm_se_var_psi = 0.1234567890123456
scalar __xakm_eigshare1_psi = "alpha"
scalar __xakm_proj_zero_gradient_psi = 17
foreach option in " " "se sensim(4)" "ci sensim(4) eigtracensim(1)" "sigmacentering(personyear) se" {
    quietly `A' `option'
    assert r(n_obs_input)==120 & r(n_obs)==120
    assert scalar(__xakm_n_obs)==.z & __xakm_n_obs==6
    assert scalar(__xakm_n_obs_input)=="HELLO" & scalar(__xakm_n_obs2)==9
    assert scalar(__xakm_samp_threads_used)==.a
    assert scalar(__xakm_se_var_psi)==0.1234567890123456
    assert scalar(__xakm_eigshare1_psi)=="alpha"
    assert scalar(__xakm_proj_zero_gradient_psi)==17
    capture confirm scalar __xakm_threads_used
    assert _rc==111
}

* A5/A8/T5. A backend failure preserves earlier results, old targets and order.
quietly regress y x if x<=60
generate byte prior = e(sample)
quietly xhdfeakm y if e(sample), worker(w) firm(f) threads(`nt')
assert r(n_obs_input)==60 & prior==e(sample)
generate byte old_keep = 7
generate byte old_alpha = 8
generate double bigfw = 2^63
label define oldflag 7 "original"
label values old_keep oldflag
label variable old_keep "original"
format old_keep %12.0f
char old_keep[origin] "sentinel"
notes old_keep: original note
unab original_order : _all
capture xhdfeakm y [fw=bigfw], worker(w) firm(f) generate(old) replace threads(`nt')
assert _rc==198 & missing(r(n_obs_input))
assert old_keep==7 & old_alpha==8 & prior==e(sample) & x==_n
unab after_error : _all
assert "`after_error'"=="`original_order'"
local type : type old_keep
local fmt : format old_keep
local label : variable label old_keep
local values : value label old_keep
local origin : char old_keep[origin]
local note : char old_keep[note1]
assert "`type'"=="byte" & "`fmt'"=="%12.0f"
assert "`label'"=="original" & "`values'"=="oldflag"
assert "`origin'"=="sentinel" & "`note'"=="original note"
assert scalar(__xakm_n_obs)==.z & scalar(__xakm_n_obs_input)=="HELLO"
capture confirm variable old_psi, exact
assert _rc==111
display "PLUGIN $XHDFE_PLUGIN_PATH_INTERNAL"
display "XHDFEAKM_PARIDADE_PASS"
