* The settings of the routes added in 2.44.0 (24dec2026, docs/LICOES_RAPIDO_244_20261223.md).
*
* Stata reads no XHDFE_ variable unless its name is in the catalogue of optsettings(). The switches of these routes were
* left out of it, so that in Stata nothing could restore the earlier route, not even compatibility(environment). Each
* one must be read by the fit it concerns, and off must change what that fit does. Synthetic data only.
*
*   XHDFE_STATA_ADOPATH=<package dir> stata-mp -q -b do tests/stata/route_settings_contract.do
version 16.0
clear all
set more off
local package : environment XHDFE_STATA_ADOPATH
assert "`package'" != ""
adopath ++ "`package'"
quietly run "`package'/_xhdfe_optsettings.ado"
global R_THREADS : environment TEST_THREADS
if ("$R_THREADS" == "") global R_THREADS 4

* 400 firms on a ring, 12 workers in each, 1% of the rows in the next firm: sweeps converge slowly.
set seed 2301
quietly set obs 28800
generate long worker = ceil(_n/6)
generate long home = ceil(worker/12)
generate long firm = cond(runiform() < .01, mod(home, 400) + 1, home)
generate byte year = mod(_n + 7*worker, 10) + 1
generate double around = sin(2*_pi*firm/400 + 1)
generate double x = rnormal() + around
generate double y = .5*x + around + rnormal()
generate double x_large = rnormal() + 2e4*around
generate double y_large = .5*x_large + 2e4*around + rnormal()
generate double w = exp(.8*rnormal())
forvalues j = 2/10 {
    generate double x`j' = rnormal()
}
* 2400 firms of 2 workers; three rows in ten in a firm up to twelve places away.
generate long near = ceil(worker/2)
replace near = mod(near - 13 + floor(25*runiform()), 2400) + 1 if runiform() < .3
generate double x_near = rnormal() + .3*sin(near)
generate double y_near = .5*x_near + sin(near) + rnormal()

* route <setting> <on|off> <further settings> : <the xhdfe command up to its options>
program define route
    gettoken setting 0 : 0
    gettoken value 0 : 0
    gettoken further 0 : 0
    quietly `0' numthreads($R_THREADS) optsettings(`setting'(`value') `further')
    local outcomes "`e(opt_setting_outcomes)'"
    global R_READ 0
    foreach outcome of local outcomes {
        if inlist("`outcome'", "`setting'=consulted", "`setting'=used") global R_READ 1
    }
    global R_METHOD = e(absorption_method_used)
    global R_ITERATIONS = e(iterations)
    global R_RETRY "`e(auto_retry_status)'"
    matrix R_B = e(b)
    global R_B : display %21x R_B[1,1]
    display as text "`setting'(`value'): read $R_READ, method $R_METHOD, iterations $R_ITERATIONS, retry $R_RETRY, b $R_B"
    capture drop __hdfe*
    capture drop component
end
* both <setting> <further settings> : <command>, with the results of on in O_ and of off in R_
program define both
    gettoken setting 0 : 0
    gettoken further 0 : 0
    route `setting' on "`further'" `0'
    assert $R_READ == 1
    foreach name in METHOD ITERATIONS RETRY B {
        global O_`name' "${R_`name'}"
    }
    route `setting' off "`further'" `0'
    assert $R_READ == 1
end

* Saved effects come from the reduced tier, with the bits of the fit without them; off, a capturing sweep runs before it.
quietly xhdfe y x, absorb(worker firm year) numthreads($R_THREADS)
matrix R_B = e(b)
local plain : display %21x R_B[1,1]
both savefe_projection_first "" xhdfe y x, absorb(worker firm year, savefe)
assert $O_METHOD == 8 & $R_ITERATIONS > $O_ITERATIONS & "$O_B" == "`plain'"

* groupvar() keeps a fit in the tier; off, out of it.
both comparable_full_scope "" xhdfe y x, absorb(worker firm year) groupvar(component)
assert $O_METHOD == 8 & $R_METHOD != 8

* The verdict of the joint factor without the exact null directions; off, it refuses the columns and the tier goes on.
both reduced_pcg_joint_null "" xhdfe y_large x_large, absorb(worker firm year)
assert $O_METHOD == 8 & $R_ITERATIONS > $O_ITERATIONS

* Weights keep a fit in the tier; off, out of it.
both reduced_pcg_weights "" xhdfe y x [aw=w], absorb(worker firm year)
assert $O_METHOD == 8 & $R_METHOD != 8

* A weighted sweep leaves for MLSMR by the rule of 2.44.0; off, by the one before it.
both weighted_sweep_finish "reduced_pcg_weights(off)" xhdfe y x [aw=w], absorb(worker firm year)
assert $O_ITERATIONS != $R_ITERATIONS

* A sweep of more than 200 iterations that stops below the trigger is replaced; off, it is published.
both slow_sweep_retry "auto_early_routing(off) reduced_pcg_weights(off)" xhdfe y x [aw=w], ///
    absorb(worker firm year) tolerance(1e-12)
assert "$O_RETRY" == "used" & "$R_RETRY" == "below_trigger" & $R_ITERATIONS > 200

* The loops for a known number of effects and columns exist only in the clang builds for Apple silicon.
local columns x x2 x3 x4 x5 x6 x7 x8 x9 x10
quietly xhdfegpu, status
if strpos(c(machine_type), "Apple Silicon") & strpos("`r(xhdfe_compiler)'", "Clang") == 1 {
    both reduced_pcg_fixed_loops "" xhdfe y `columns', absorb(worker firm year)
    assert $O_METHOD == 8 & $R_METHOD == 8
}
else {
    route reduced_pcg_fixed_loops off "" xhdfe y `columns', absorb(worker firm year)
    assert $R_READ == 0
}

* The joint factor by blocks; off, by its general passes, with the same factor to rounding.
both reduced_pcg_joint_blocks "" xhdfe y_large x_large, absorb(worker firm year)
assert $O_METHOD == 8 & $R_METHOD == 8 & abs($O_ITERATIONS - $R_ITERATIONS) <= 1 & reldif(real("$O_B"), real("$R_B")) < 1e-11

* One regressor on a graph of near neighbours: the joint factor is built; off, its price has no time to come back.
both reduced_pcg_narrow "" xhdfe y_near x_near, absorb(worker near)
assert $O_METHOD == 8 & $O_ITERATIONS <= 12 & ($R_METHOD != 8 | $R_ITERATIONS > 5 * $O_ITERATIONS) & ///
    reldif(real("$O_B"), real("$R_B")) < 1e-8

* The passes over the rows after the absorption, fused; off, one by one, with the same bits.
both fused_passes "" xhdfe y x x2 x3, absorb(worker firm year) vce(cluster firm)
assert "$O_B" == "$R_B" & $O_ITERATIONS == $R_ITERATIONS

* The second read of each block of the parallel read, with the same results as one read.
both parallel_read_twice "parallel_read(on) parallel_read_min_values(0)" xhdfe y x, absorb(worker firm year)
assert "$O_B" == "$R_B" & $O_ITERATIONS == $R_ITERATIONS

* CPU passes after absorption. Supply fma or nofma from the build record for a
* target-specific check. The compiler name alone cannot establish FMA support.
args fma_check hc_check
assert inlist("`fma_check'", "", "fma", "nofma")
assert inlist("`hc_check'", "", "avx512")
quietly xhdfegpu, status
local linux = c(os) == "Unix" & c(machine_type) == "PC (64-bit x86-64)"
local gcc = `linux' & strpos("`r(xhdfe_compiler)'", "GCC ") == 1 & r(xhdfe_openmp) == 1
local hc_target = `gcc' & "`r(xhdfe_cputarget)'" == "native" & strpos("`r(xhdfe_compiler)'", "GCC 11.5.0") == 1
if ("`fma_check'" == "fma") assert `gcc'

* Check the actual import list without reading any process settings. A legacy
* key is the positive control for both the import and the first-stage replay.
local switches fit_stats_beside gram_reuse_narrow cluster_fixed_sum residuals_move hc_columns cluster_columns
local fit_settings "compatibility(environment)"
local session_settings ""
mata: _xhdfe_runtime_prepare()
mata: assert(any(tokens(st_local("rt_environment_keys")) :== "FUSED_PASSES"))
mata: assert(!any(tokens(st_local("rt_environment_keys")) :== "REDUCED_PCG_RHS_GROUPS"))
local snapshot "snapshot(environment) fused_passes(3|0)"
local session ""
foreach key of local switches {
    mata: assert(!any(tokens(st_local("rt_environment_keys")) :== strupper(st_local("key"))))
    local snapshot "`snapshot' `key'(3|0)"
    local session "`session' `key'(on)"
    capture _xhdfe_optsettings "`key'(maybe)"
    assert _rc == 198
}
local rhs reduced_pcg_rhs_groups
local setup reduced_pcg_ssor_setup
mata: assert(!any(tokens(st_local("rt_environment_keys")) :== "REDUCED_PCG_SSOR_SETUP"))
capture _xhdfe_optsettings "`setup'(maybe)"
assert _rc == 198
local snapshot "`snapshot' `setup'(3|0)"
capture _xhdfe_optsettings "`rhs'(maybe)"
assert _rc == 198
local snapshot "`snapshot' `rhs'(3|0)"
quietly _xhdfe_optsettings "`snapshot'" firststage
assert "`rt_mode'" == "environment" & "`rt_origins'" == "fused_passes=3"
mata: assert(st_local("rt_payload") == "XHDFE_FUSED_PASSES|3|0" + char(10))
quietly _xhdfe_optsettings "snapshot(stata) gram_reuse_narrow(1|1) fit_stats_beside(2|0) cluster_fixed_sum(2|1) residuals_move(1|0)" firststage
assert "`rt_origins'" == "gram_reuse_narrow=1 fit_stats_beside=2 cluster_fixed_sum=2 residuals_move=1"
foreach origin in 1 2 {
    quietly _xhdfe_optsettings "snapshot(stata) `rhs'(`origin'|1)" firststage
    assert "`rt_origins'" == "`rhs'=`origin'"
    mata: assert(st_local("rt_payload") == "XHDFE_REDUCED_PCG_RHS_GROUPS|" + st_local("origin") + "|1" + char(10))
    quietly _xhdfe_optsettings "snapshot(stata) `setup'(`origin'|1)" firststage
    assert "`rt_origins'" == "`setup'=`origin'"
    mata: assert(st_local("rt_payload") == "XHDFE_REDUCED_PCG_SSOR_SETUP|" + st_local("origin") + "|1" + char(10))
}

* Keep the last worker as a singleton. The retained sample is ordered by
* cluster, with enough work for sums and cross-products to overlap.
clear
set seed 24501
quietly set obs 262145
generate long worker = ceil(_n/16)
generate int firm = 1 + floor(512*runiform())
generate double z1 = rnormal()
generate double z2 = rnormal()
generate double x1 = rnormal()
generate double x2 = rnormal()
generate double x3 = rnormal()
generate double x4 = z1 + .5*z2 + rnormal()
generate double y = x1 - .5*x2 + x4 + sin(worker) + cos(firm) + rnormal()
generate double w = .5 + runiform()

mata:
string rowvector f245_words()
{
    string rowvector out, names
    real scalar j
    out = (strofreal(st_matrix("e(b)"), "%21x"), vec(strofreal(st_matrix("e(V)"), "%21x"))')
    names = tokens("N N_full num_singletons N_clust sumweights rank df_m df_a df_r df_r_unadj " +
                   "rss tss tss_within r2 r2_within r2_a sigma2 rmse abs_residual_rel " +
                   "iterations absorption_method_used converged precision_certified " +
                   "threads_requested threads_effective threads_used")
    for (j = 1; j <= cols(names); ++j) out = out, strofreal(st_numscalar("e(" + names[j] + ")"), "%21x")
    return(out)
}
end

* One switch per pair. A conflicting session value must lose to the command.
* "unverified" checks consistency, with no claim about the target's FMA support.
program define f245_pair
    args tag key expected command stored
    tempvar sample
    tempname reference
    foreach value in off on {
        local opposite = cond("`value'" == "on", "off", "on")
        global XHDFE_OPTSETTINGS "`key'(`opposite')"
        quietly `command' numthreads($R_THREADS) gpubackend(cpu) ///
            optsettings(`key'(`value') mobility_mode(off) absorption_cache_mode(off) fe_structure_mode(off))
        assert e(converged) == 1 & e(precision_certified) == 1 & e(gpu_used) == 0 & e(gpu_attempted) == 0
        assert e(threads_requested) == $R_THREADS & e(threads_used) == e(threads_effective)
        assert e(threads_effective) == min($R_THREADS, e(thread_capacity))
        assert strpos(" `e(opt_setting_origins)' ", " `key'=1 ")
        local bit = ("`value'" == "on")
        mata: assert(strpos(st_global("e(opt_settings)"), st_local("key")+"("+char(34)+st_local("bit")+char(34)+")") > 0)
        local state
        foreach item in `e(opt_setting_outcomes)' {
            if strpos("`item'", "`key'=") == 1 local state = substr("`item'", strlen("`key'=")+1, .)
        }
        assert inlist("`state'", "consulted", "used", "not_read")
        if ("`value'" == "off") {
            local off_state "`state'"
            local names : colfullnames e(b)
            mata: `reference' = f245_words()
            quietly generate byte `sample' = e(sample)
        }
        else {
            assert "`names'" == "`: colfullnames e(b)'"
            mata: assert(`reference' == f245_words())
            assert `sample' == e(sample)
        }
        if ("`stored'" != "") {
            foreach v of local stored {
                assert !missing(`v') if e(sample)
            }
            quietly _datasignature `stored', nonames
            if ("`value'" == "off") local signature "`r(datasignature)'"
            else assert "`signature'" == "`r(datasignature)'"
            drop `stored'
        }
    }
    if ("`expected'" == "unverified") {
        assert ("`off_state'" == "consulted" & "`state'" == "used") | ///
               ("`off_state'" == "not_read" & "`state'" == "not_read")
        display as text "F3 target check NOT_RUN (supply fma or nofma)"
    }
    else {
        assert "`off_state'" == cond("`expected'" == "not_read", "not_read", "consulted")
        assert "`state'" == "`expected'"
    }
    display as text "FIT_PASSES `tag' `key' off=`off_state' on=`state' differences=0"
end

local previous : copy global XHDFE_OPTSETTINGS
global XHDFE_OPTSETTINGS "`session'"
local fit "xhdfe y x1 x2 x3 x4, absorb(worker firm) vce(cluster worker)"
quietly `fit' numthreads($R_THREADS) gpubackend(cpu)
assert e(N) == _N-1 & e(num_singletons) == 1 & e(converged) == 1
foreach key of local switches {
    assert strpos(" `e(opt_setting_origins)' ", " `key'=2 ")
}
quietly `fit' numthreads($R_THREADS) gpubackend(cpu) optsettings(session(ignore))
foreach key of local switches {
    assert !strpos(" `e(opt_setting_outcomes)' ", " `key'=")
}
local gram = cond(`gcc', "used", "not_read")
local beside = cond(`gcc' & e(threads_effective) > 1, "used", "not_read")
local sum = cond(!`gcc' | "`fma_check'" == "nofma", "not_read", cond("`fma_check'" == "fma", "used", "unverified"))
local move = cond(`linux', "used", "not_read")
local copy = cond(`linux', "consulted", "not_read")
f245_pair rank fit_stats_beside `beside' "`fit'"
f245_pair moments gram_reuse_narrow `gram' "`fit'"
f245_pair scores cluster_fixed_sum `sum' "`fit'"
f245_pair owned residuals_move `move' "`fit'"
f245_pair residuals residuals_move `copy' "`fit' residuals(u)" "u"
f245_pair effects residuals_move `copy' "xhdfe y x1 x2, absorb(worker firm, savefe) vce(cluster worker)" "__hdfe1__ __hdfe2__"
f245_pair multiway residuals_move `copy' "xhdfe y x1 x2, absorb(worker firm) vce(cluster worker firm) residuals(u)" "u"
f245_pair iv residuals_move `copy' "`fit' endogenous(x4) instruments(z1 z2) residuals(u)" "u"
f245_pair fast residuals_move `copy' "`fit' tolerancemode(xhdfe-fast) residuals(u)" "u"
f245_pair no_constant residuals_move `copy' "xhdfe y x1 x2, noabsorb noconstant vce(cluster worker) residuals(u)" "u"
f245_pair weighted residuals_move `copy' "xhdfe y x1 x2 [aw=w], noabsorb noconstant vce(cluster worker) residuals(u)" "u"
global XHDFE_OPTSETTINGS `"`previous'"'
display as result "FIT_PASSES_SETTINGS_PASS"

* Exclusions on the same panel, with the original fixture and comparison intact.
f245_pair rhs_weights `rhs' not_read "xhdfe y x1 x2 [aw=w], absorb(worker firm) vce(cluster worker)"
f245_pair rhs_savefe `rhs' not_read "xhdfe y x1 x2, absorb(worker firm, savefe) vce(cluster worker)" "__hdfe1__ __hdfe2__"
f245_pair rhs_runs `rhs' not_read "`fit' reducedpcgruns(off)"
f245_pair rhs_fast `rhs' not_read "`fit' tolerancemode(xhdfe-fast)"
* A configured read mode excludes grouping even without a path. No cache file is opened.
quietly `fit' numthreads($R_THREADS) gpubackend(cpu) ///
    optsettings(session(ignore) `rhs'(on) absorption_cache_mode(read) fe_structure_mode(off) mobility_mode(off))
assert e(converged) == 1 & e(precision_certified) == 1 & e(reduced_pcg_cache_hit) == 0
assert strpos(" `e(opt_setting_outcomes)' ", " `rhs'=not_read ")
global XHDFE_OPTSETTINGS `"`previous'"'

* Four cohorts from ssor_direct_contract.do. Keep the six alternative controls
* unspecified so that the automatic SSOR selector must make its own decision.
clear
quietly set obs 262144
generate long worker = floor((_n-1)/8)
generate byte yr = mod(_n-1,8)
generate long firm = mod(floor(worker/2),4096)
generate byte cohort = floor(worker/8192)
quietly replace firm = mod(firm+1+533*(cohort==1)+1361*(cohort==2),4096) if cohort<3 & yr>=2+cohort
generate double x1 = sin(_n*.117)+mod(worker,7)
generate double x2 = cos(_n*.033)+mod(firm,5)
generate double x3 = sin(_n*.051)+yr
generate double x4 = cos(_n*.021)
generate double y = x1*.3-x2*.2+mod(firm,17)*.25+mod(worker,7)+sin(_n*.015)
local fit "xhdfe y x1 x2 x3 x4, absorb(worker firm yr) vce(cluster worker)"
tempname words products
tempvar sample
foreach arm in default session off on {
    global XHDFE_OPTSETTINGS "`rhs'(on)"
    local setting
    if "`arm'" == "default" local setting session(ignore)
    if "`arm'" == "on" global XHDFE_OPTSETTINGS "`rhs'(off)"
    if inlist("`arm'", "on", "off") local setting `rhs'(`arm')
    quietly `fit' numthreads($R_THREADS) gpubackend(cpu) ///
        optsettings(`setting' profile_cpu(on) reduced_pcg_trace(1) mobility_mode(off) absorption_cache_mode(off) fe_structure_mode(off))
    global XHDFE_OPTSETTINGS `"`previous'"'
    assert e(N) == _N & e(converged) == 1 & e(precision_certified) == 1 & e(abs_residual_rel) <= 1e-11
    assert e(gpu_attempted) == 0 & e(gpu_used) == 0 & e(threads_requested) == $R_THREADS
    assert e(threads_used) == e(threads_effective) & e(threads_effective) == min($R_THREADS,e(thread_capacity))
    assert e(absorption_method_used) == 8 & e(reduced_pcg_status) == 1 & "`e(reduced_pcg_reason)'" == "none"
    assert e(reduced_pcg_discarded_iterations) == 0 & e(reduced_pcg_cache_hit) == 0
    assert e(reduced_pcg_ssor_requested) == 0 & "`e(reduced_pcg_ssor_status)'" == "auto_used"
    assert e(reduced_pcg_ssor_used) == 1 & inrange(e(reduced_pcg_ssor_products),1,.)
    if "`arm'" == "default" {
        assert !strpos(" `e(opt_setting_origins)' ", " `rhs'=")
        assert !strpos(" `e(opt_setting_outcomes)' ", " `rhs'=")
        local names : colfullnames e(b)
        mata: `words' = f245_words()
        scalar `products' = e(reduced_pcg_ssor_products)
        quietly generate byte `sample' = e(sample)
        continue
    }
    local origin = cond("`arm'" == "session", 2, 1)
    assert strpos(" `e(opt_setting_origins)' ", " `rhs'=`origin' ")
    local bit = ("`arm'" != "off")
    mata: assert(strpos(st_global("e(opt_settings)"), st_local("rhs")+"("+char(34)+st_local("bit")+char(34)+")") > 0)
    * 32,768 eliminated levels and 4,104 remaining give at most 11 parts.
    * At 22 threads two groups are guaranteed, including on generic GCC.
    local expected = cond(!`gcc', "not_read", cond(`bit', "used", "consulted"))
    if `gcc' & `bit' & e(threads_effective) < 22 {
        assert strpos(" `e(opt_setting_outcomes)' ", " `rhs'=used ") | strpos(" `e(opt_setting_outcomes)' ", " `rhs'=consulted ")
        display as text "RHS grouping target NOT_RUN (single group requires build evidence for AVX-512)"
    }
    else assert strpos(" `e(opt_setting_outcomes)' ", " `rhs'=`expected' ")
    assert "`names'" == "`: colfullnames e(b)'"
    mata: assert(`words' == f245_words())
    assert `sample' == e(sample) & `products' == e(reduced_pcg_ssor_products)
}
display as result "RHS_GROUPS_SETTINGS_PASS"

* Isolate assembly on the same panel. Keep all six selector settings absent.
foreach arm in session off on {
    global XHDFE_OPTSETTINGS "`setup'(on)"
    local setting
    if "`arm'" == "on" global XHDFE_OPTSETTINGS "`setup'(off)"
    if inlist("`arm'", "on", "off") local setting `setup'(`arm')
    quietly `fit' numthreads($R_THREADS) gpubackend(cpu) ///
        optsettings(`setting' profile_cpu(on) reduced_pcg_trace(0) mobility_mode(off) absorption_cache_mode(off) fe_structure_mode(off))
    global XHDFE_OPTSETTINGS `"`previous'"'
    assert e(absorption_method_used) == 8 & e(reduced_pcg_status) == 1 & "`e(reduced_pcg_reason)'" == "none"
    assert e(reduced_pcg_discarded_iterations) == 0 & e(reduced_pcg_cache_hit) == 0
    assert e(reduced_pcg_ssor_requested) == 0 & "`e(reduced_pcg_ssor_status)'" == "auto_used"
    assert e(reduced_pcg_ssor_used) == 1 & inrange(e(reduced_pcg_ssor_products),1,.)
    assert e(gpu_used) == 0 & e(gpu_attempted) == 0
    local origin = cond("`arm'" == "session", 2, 1)
    local bit = ("`arm'" != "off")
    local expected = cond(`bit', "used", "consulted")
    assert strpos(" `e(opt_setting_origins)' ", " `setup'=`origin' ")
    assert strpos(" `e(opt_setting_outcomes)' ", " `setup'=`expected' ")
    mata: assert(strpos(st_global("e(opt_settings)"), st_local("setup")+"("+char(34)+st_local("bit")+char(34)+")") > 0)
    assert "`names'" == "`: colfullnames e(b)'"
    mata: assert(`words' == f245_words())
    assert `sample' == e(sample) & `products' == e(reduced_pcg_ssor_products)
}
display as result "SSOR_SETUP_SETTINGS_PASS"

* HC columns. The optional avx512 argument requires the eligible native build.
* Compare every coefficient and covariance entry, including the off-diagonal terms.
clear
quietly set obs 262144
forvalues j = 1/9 {
    quietly generate double h`j' = rnormal()
}
quietly generate double y = h1 - h2 + rnormal()
local fit "xhdfe y h1-h9, noabsorb noconstant vce(robust) gpubackend(cpu) numthreads($R_THREADS)"
global XHDFE_OPTSETTINGS "hc_columns(on)"
quietly `fit' optsettings(hc_columns(off))
assert strpos(" `e(opt_setting_origins)' ", " hc_columns=1 ")
assert !strpos(" `e(opt_setting_outcomes)' ", " hc_columns=used ")
mata: hc_reference = strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")
quietly `fit' optsettings(session(ignore))
assert !strpos(" `e(opt_setting_origins)' ", " hc_columns=")
assert !strpos(" `e(opt_setting_outcomes)' ", " hc_columns=")
mata: assert(all(hc_reference :== strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")))
quietly `fit'
assert strpos(" `e(opt_setting_origins)' ", " hc_columns=2 ")
local hc_used = strpos(" `e(opt_setting_outcomes)' ", " hc_columns=used ") > 0
if `hc_used' assert `hc_target' & inrange(e(threads_effective), 2, 45)
if "`hc_check'" == "avx512" assert `hc_used'
mata: assert(all(hc_reference :== strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")))
global XHDFE_OPTSETTINGS "hc_columns(off)"
quietly `fit' optsettings(hc_columns(on))
assert strpos(" `e(opt_setting_origins)' ", " hc_columns=1 ")
assert (strpos(" `e(opt_setting_outcomes)' ", " hc_columns=used ") > 0) == `hc_used'
mata: assert(all(hc_reference :== strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")))
quietly xhdfe y h1-h9 in 1/262143, noabsorb noconstant vce(robust) gpubackend(cpu) ///
    numthreads($R_THREADS) optsettings(hc_columns(on))
assert !strpos(" `e(opt_setting_outcomes)' ", " hc_columns=used ")
global XHDFE_OPTSETTINGS `"`previous'"'
display as result "HC_COLUMNS_SETTINGS_PASS used=`hc_used'"

* One dense unordered cluster with a nonzero minimum and no adjacent matches.
* Keep the same rows and check both final summation routines independently.
quietly generate long dispersed = 1000 + mod(129 * (_n - 1), 4096)
quietly generate long ordered = ceil(_n / 64)
local fit "xhdfe y h1-h9, noabsorb noconstant vce(cluster dispersed) gpubackend(cpu) numthreads(4)"
foreach sum in on off {
    global XHDFE_OPTSETTINGS "cluster_columns(on)"
    quietly `fit' optsettings(cluster_columns(off) cluster_fixed_sum(`sum'))
    assert e(N_clust) == 4096 & e(N) == _N
    assert strpos(" `e(opt_setting_origins)' ", " cluster_columns=1 ")
    assert !strpos(" `e(opt_setting_outcomes)' ", " cluster_columns=used ")
    mata: cluster_reference = strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")
    quietly `fit' optsettings(session(ignore) cluster_fixed_sum(`sum'))
    assert !strpos(" `e(opt_setting_origins)' ", " cluster_columns=")
    mata: assert(all(cluster_reference :== strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")))
    quietly `fit' optsettings(cluster_fixed_sum(`sum'))
    assert strpos(" `e(opt_setting_origins)' ", " cluster_columns=2 ")
    local columns_used = strpos(" `e(opt_setting_outcomes)' ", " cluster_columns=used ") > 0
    if `columns_used' assert `hc_target' & e(threads_effective) > 1
    if "`hc_check'" == "avx512" assert `columns_used'
    mata: assert(all(cluster_reference :== strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")))
    global XHDFE_OPTSETTINGS "cluster_columns(off)"
    quietly `fit' optsettings(cluster_columns(on) cluster_fixed_sum(`sum'))
    assert strpos(" `e(opt_setting_origins)' ", " cluster_columns=1 ")
    assert (strpos(" `e(opt_setting_outcomes)' ", " cluster_columns=used ") > 0) == `columns_used'
    assert e(N_clust) == 4096 & e(N) == _N
    mata: assert(all(cluster_reference :== strofreal((st_matrix("e(b)"), vec(st_matrix("e(V)"))'), "%21x")))
}
quietly xhdfe y h1-h9, noabsorb noconstant vce(cluster ordered) gpubackend(cpu) ///
    numthreads(4) optsettings(cluster_columns(on))
assert !strpos(" `e(opt_setting_outcomes)' ", " cluster_columns=used ")
global XHDFE_OPTSETTINGS `"`previous'"'
display as result "CLUSTER_COLUMNS_SETTINGS_PASS used=`columns_used'"

display as result "ROUTE_SETTINGS_PASS"
