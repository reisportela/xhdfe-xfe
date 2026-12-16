* Package H (15dec2026; Astra's round 25, finding 1): the batch of right-hand sides of MLSMR without the lockstep solve
* runs each column on a worker of an OpenMP team, and the fit's settings are thread-local. A worker must solve under
* the call's optsettings(), not under the process environment: XHDFE_MLSMR_LOCAL_SIZE (the reorthogonalisation
* window) set against mlsmr_local_size() must change nothing. Synthetic data; run by mlsmr_batch_controls_contract.sh,
* one fresh session per leg (clean: no XHDFE_* variable; env8: XHDFE_MLSMR_LOCAL_SIZE=8). Every fit: three absorbed
* effects, four regressors (five right-hand sides), absorptionmethod(mlsmr) with the tier off, numthreads(2) (two
* workers), CPU, the cache off. Fits:
*   w0   optsettings(mlsmr_batch_rhs(on) mlsmr_lockstep(off) mlsmr_local_size(0))
*   w8   the same with mlsmr_local_size(8)
*   plain  no optsettings() (the window of the process: none in the clean leg)
* Each fit writes lines MBC <leg> <fit> <item> <value>: e(b) and the lower triangle of e(V) in %21x, and e(iterations);
* the row mlsmr_rhs of e(opt_diagnostics) must show the batch used without the lockstep solve (used 1, effective 1).
* Legs csr and prof (package H, 16dec2026): two more regions of workers, described where they run.
*   do mlsmr_batch_controls_contract.do <package stata dir> <clean|env8|csr|prof>
args package leg
version 16
clear all
set more off
set linesize 255
set processors 2
adopath ++ "`package'"
quietly findfile xhdfe.ado
assert "`r(fn)'" == "`package'/xhdfe.ado"
set seed 20261215
set obs 24000
generate long worker = 1 + floor((_n-1)/12)
generate long firm = 1 + floor(240*runiform())
replace firm = 1 + mod(worker, 240) if runiform() < .7
generate int year = 2000 + mod(_n, 12)
forvalues j = 1/4 {
    generate double x`j' = rnormal() + mod(firm, 7)/(3 + `j') + (year - 2000)/(5 + `j')
}
generate double y = .5*x1 - .3*x2 + .2*x3 - .1*x4 + worker/2000 + mod(firm, 13)/10 + (year-2000)/7 + rnormal()
local model absorb(worker firm year) absorptionmethod(mlsmr) gpubackend(cpu) reducedpcg(off) numthreads(2) ///
    absorptioncachemode(off) tolerance(1e-10)
capture program drop mbc_post
program define mbc_post
    args leg fit
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    * One value per line: a long line would wrap at the linesize, at a place that depends on the leg's name.
    forvalues i = 1/`=colsof(`b')' {
        display "MBC `leg' `fit' b`i' " %21x (`b'[1,`i'])
        forvalues j = 1/`i' {
            display "MBC `leg' `fit' V`i'_`j' " %21x (`V'[`i',`j'])
        }
    }
    display "MBC `leg' `fit' it " e(iterations)
end
capture program drop mbc_batch
program define mbc_batch
    matrix D = e(opt_diagnostics)
    local r = rownumb(D, "mlsmr_rhs")
    display "MBC_ROUTE used=" D[`r',6] " effective=" D[`r',7] " method=" e(absorption_method_used)
    assert D[`r',6] == 1 & D[`r',7] == 1
end
* Package H, A2 (16dec2026; Astra's round 26, finding 1): MLSMR's reference preconditioner (mlsmr_build(reference),
* and legacy, its other name) builds the domains of the components of the graph on a team, and each worker must read
* the call's mlsmr_csr_domain(on), not XHDFE_MLSMR_CSR_DOMAIN: its invalid value ended the session (an exception out
* of the OpenMP region). Two effects, two disconnected components of 80 workers and about 80 firms each.
if "`leg'" == "csr" {
    clear
    set seed 20261216
    set obs 1600
    generate long comp = floor((_n-1)/800)
    generate long worker = comp*80 + floor(mod(_n-1, 800)/10)
    generate long firm = comp*80 + floor(80*runiform())
    generate double x1 = rnormal()
    generate double x2 = rnormal() + mod(firm, 5)/4
    generate double y = x1 - .5*x2 + worker/100 + firm/50 + rnormal()
    foreach build in reference legacy {
        quietly xhdfe y x1 x2, absorb(worker firm) absorptionmethod(mlsmr) gpubackend(cpu) reducedpcg(off) ///
            numthreads(2) absorptioncachemode(off) optsettings(mlsmr_build(`build') mlsmr_csr_domain(on))
        assert e(converged) == 1
        mbc_post `leg' `build'
    }
    display "MBC_PASS `leg'"
    exit
}
* Package H, A3 (16dec2026; Astra's round 26, finding 2): the pairs of effects of the absorbed degrees of freedom are
* counted on a team, and each worker must read the call's settings, not XHDFE_PROFILE_CPU: it printed a cpu_profile
* line on stderr (the runner counts them). Three crossed effects, 100 000 rows (below the joint pass of the pairs),
* the options omitted but numthreads(2); xhdfe and xfepout.
if "`leg'" == "prof" {
    clear
    set seed 20261216
    set obs 100000
    generate long a = 1 + floor(2000*runiform())
    generate long b = 1 + floor(300*runiform())
    generate long c = 1 + floor(50*runiform())
    generate double x1 = rnormal()
    generate double y = x1 + a/1000 + b/300 + c/50 + rnormal()
    quietly xhdfe y x1, absorb(a b c) numthreads(2)
    mbc_post `leg' xhdfe
    display "MBC `leg' xhdfe df_a " e(df_a)
    quietly xfepout y x1, absorb(a b c) generate(p_) numthreads(2)
    quietly _datasignature p_y p_x1, nonames
    display "MBC `leg' xfepout signature `r(datasignature)'"
    display "MBC `leg' xfepout df_a " e(df_a)
    display "MBC_PASS `leg'"
    exit
}
foreach size in 0 8 {
    quietly xhdfe y x1-x4, `model' optsettings(mlsmr_batch_rhs(on) mlsmr_lockstep(off) mlsmr_local_size(`size'))
    assert e(converged) == 1
    mbc_batch
    mbc_post `leg' w`size'
}
quietly xhdfe y x1-x4, `model'
assert e(converged) == 1
mbc_post `leg' plain
display "MBC_PASS `leg'"
