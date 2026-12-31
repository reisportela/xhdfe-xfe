* Synthetic savefe design of route_settings_entry.do and retained_projection.do.
* Run through retained_projection_contract.py, one process per hook value.
version 16.0
clear all
set more off
set linesize 255
set processors 16
args package
adopath ++ "`package'"
foreach file in xhdfe.ado _xhdfe_optsettings.ado xhdfe.plugin {
    quietly findfile `file'
    assert "`r(fn)'" == "`package'/`file'"
}
global XHDFE_OPTSETTINGS ""
set seed 51734
quietly set obs 114688
generate byte expected = mod(_n,16)!=0
generate long worker = floor((_n-1)/8)
generate long kept = cond(expected,2*worker,2*worker+1)
generate int firm = cond(_n<=3988,mod(floor((_n-1)/2),997),floor(997*runiform()))
generate byte period = mod(_n,17)
generate byte area = mod(floor((_n-1)/3),23)
generate double w = .5+runiform()
generate double z = rnormal()
forvalues j=1/10 {
    generate double x`j' = rnormal()
}
generate double y = x1-.5*x2+sin(worker)+cos(firm)+rnormal()

foreach arm in off command session default {
    global XHDFE_OPTSETTINGS ""
    local setting
    if "`arm'"=="off" local setting "retained_fe_codes(off)"
    if "`arm'"=="command" local setting "retained_fe_codes(verify)"
    if "`arm'"=="session" global XHDFE_OPTSETTINGS "retained_fe_codes(verify)"
    quietly xhdfe y x1 x2, absorb(kept firm, savefe) vce(cluster firm) residuals(u) ///
        numthreads(24) gpubackend(cpu) optsettings(profile_cpu(on) reduced_pcg_trace(1) ///
        absorption_cache_mode(off) fe_structure_mode(off) mobility_mode(off) `setting')
    assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`package'/xhdfe.plugin"
    assert e(converged)==1 & e(precision_certified)==1 & e(threads_used)==24
    assert e(gpu_used)==0 & e(gpu_attempted)==0 & e(fe_recovery_converged)==1
    assert e(N)==107520 & e(N_full)==114688 & e(num_singletons)==7168
    assert e(sample)==expected
    foreach v in u __hdfe1__ __hdfe2__ {
        assert missing(`v')==!expected
    }
    if "`arm'"=="default" {
        assert !strpos(" `e(opt_setting_origins)' ", " retained_fe_codes=")
        assert !strpos(" `e(opt_setting_outcomes)' ", " retained_fe_codes=")
    }
    else {
        local origin = cond("`arm'"=="session",2,1)
        assert strpos(" `e(opt_setting_origins)' ", " retained_fe_codes=`origin' ")
    }
    display "PROJ `arm' settings `e(opt_setting_outcomes)'"
    matrix D = e(opt_diagnostics)
    foreach row in reduced_pcg savefe_projection {
        local r = rownumb(D,"`row'")
        assert !missing(`r')
        display "PROJ `arm' `row' attempts=" D[`r',4] " rejected=" D[`r',5] " used=" D[`r',6]
    }
    mata: words = (vec(st_matrix("e(b)")) \ vec(st_matrix("e(V)")) \ st_numscalar("e(N)") \ ///
        st_numscalar("e(iterations)") \ st_numscalar("e(abs_residual_rel)") \ ///
        st_numscalar("e(fe_recovery_iterations)") \ st_numscalar("e(fe_recovery_max_delta)"))
    mata: bits = strofreal(words, "%21x")
    mata: values = strofreal(st_data(.,tokens("u __hdfe1__ __hdfe2__")), "%21x")
    if "`arm'"=="off" {
        mata: base = bits
        mata: data0 = values
    }
    else {
        mata: assert(all(base :== bits))
        mata: assert(all(data0 :== values))
    }
    * Only aggregate words and checksums leave the process.
    quietly _datasignature u __hdfe1__ __hdfe2__, nonames
    local signature "`r(datasignature)'"
    assert "`signature'"!=""
    mata: fh = fopen("words_`arm'.txt", "w")
    mata: fput(fh, invtokens(bits'))
    mata: fput(fh, st_local("signature"))
    mata: fput(fh, invtokens(vec(strofreal(st_matrix("e(opt_diagnostics)"), "%21x"))'))
    mata: fput(fh, st_global("e(opt_diagnostic_detail)"))
    mata: fclose(fh)
    drop u __hdfe1__ __hdfe2__
    display "PROJ `arm' PASS"
}
display "PROJ PASS"
