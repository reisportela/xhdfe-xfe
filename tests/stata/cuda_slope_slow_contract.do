* cuda_slope_slow_contract.do <package> main | restart | memory <code> | fatal <code>: the refinement of a slow first solve of a CUDA
* fit with heterogeneous slopes (optsettings(cuda_slope_slow_refine()), on by default). A first solve that worked past 200 iterations,
* those that e(iterations) leaves out included, can meet every residual target with the slow directions of the effects unfinished,
* whatever ended it.
*
* The panels are small and have such directions: a ring of firms whose few movers go to the next firm. The contract reads what each fit
* did in the traces that the launcher (tests/stata/cuda_slope_slow_contract.sh) sends to stderr.txt in the working directory. The door
* is what ended the first solve, and cuda_handoff does not name it alone, because a cold restart hides the hand-over before it:
*   cap      the sweeps handed over to the conjugate gradient at cg_iter_cap(): OLS, IV (against explicit 2SLS, first stages of estat
*            included) and group() without individual(), the regression on one row per group;
*   own      the accelerated sweeps ended by their own stop;
*   gate     the conjugate gradient took the solve from the start, because one period has half of the rows;
*   restart  the conjugate gradient broke down and the solve started again (in a session of its own, with
*            XHDFE_TEST_CUDA_CG_BREAKDOWN=20).
* An event is a slow first solve that is published with the setting off. With the setting on, in every event:
*   - one refinement stage runs, at a hundredth of tolerance(), and the fit is within 1e-8 (coefficients) and 1e-7 (standard errors) of
*     explicit least squares, factor for the degrees of freedom included; sample, rank and degrees of freedom are those of the CPU;
*   - when maxiter() ends during the refinement, the first solve is published with the work counted, and never refused; the refinement
*     does not start when the work of the first solve leaves no budget.
* Fits on the card do not repeat to the last bit. The cases are events every time, but for those marked chance, where a fit can miss the
* target that the one before it met; such a fit is passed over.
* The gain is judged over the events of the cap door, not pair by pair: the median distance of the standard errors must fall to a tenth.
* With at most 200 iterations of work, whatever cg_iter_cap() did, the setting is read and changes nothing. Outside its scope it is not
* read: tolerance(1e-10), no regressors, weights, saved effects, xhdfe-fast, an explicit convergence() or absorptionmethod(), the CPU.
* memory and fatal, in sessions of their own with XHDFE_TEST_CUDA_THROW_AT_HANDOFF=2:<code>, make the refinement of the first
* fit fail as a CUDA call that returned the code: memory refused gives the first solve, any other failure an error and no
* estimates. Synthetic data only.
version 16
clear all
set more off
set linesize 200
args ado leg code
adopath ++ "`ado'"

mata:
// One column per level of g, from the given one on, holding z.
real matrix cs_columns(string scalar g, real colvector z, real scalar from)
{
    real colvector level, levels
    real matrix C
    real scalar j
    level = st_data(., g)
    levels = uniqrows(level)
    C = J(rows(level), rows(levels) - from + 1, 0)
    for (j = from; j <= rows(levels); j++) C[., j - from + 1] = (level :== levels[j]) :* z
    return(C)
}

// W less its means by person: the panel is balanced, 8 periods, and sorted by i = 1, 2, ...
real matrix cs_within(real matrix W)
{
    real colvector i
    i = st_data(., "i")
    return(W - (panelsum(W, panelsetup(i, 1)) :/ 8)[i, .])
}

// The residuals of W on the columns of D. The later passes remove what the first one leaves to rounding.
real matrix cs_residuals(real matrix D, real matrix W)
{
    real matrix M, R
    real scalar pass
    M = invsym(quadcross(D, D))
    if (diag0cnt(M)) _error(9, "the effects are not independent")
    R = W
    for (pass = 1; pass <= 3; pass++) R = R - D*(M*quadcross(D, R))
    return(R)
}

// Explicit least squares of y on x1 and x2 with the effects i, f and the period given and the slopes of x5 by f, or two-stage least
// squares with x1 endogenous, clustered by i. The ring is connected, so f and the period lose one level each. The effect i is nested in
// the clusters: its levels do not count for the degrees of freedom, and the constant does.
void cs_explicit(string scalar form, string scalar period)
{
    real matrix D, X, Z, H, A, S
    real colvector i, one, y, b
    real scalar n, k, clusters
    i = st_data(., "i")
    n = rows(i)
    one = J(n, 1, 1)
    clusters = rows(uniqrows(i))
    D = cs_within((cs_columns("f", one, 2), cs_columns("f", st_data(., "x5"), 1), cs_columns(period, one, 2)))
    y = cs_residuals(D, cs_within(st_data(., "y")))
    X = cs_residuals(D, cs_within(st_data(., ("x1", "x2"))))
    H = X
    if (form == "iv") {
        Z = cs_residuals(D, cs_within(st_data(., ("x2", "z1", "z2"))))
        H = Z*(invsym(quadcross(Z, Z))*quadcross(Z, X))
    }
    A = invsym(quadcross(H, H))
    b = A*quadcross(H, y)
    S = panelsum(H :* (y - X*b), panelsetup(i, 1))
    k = cols(X) + cols(D) + 1
    st_matrix("cs_b", b')
    st_matrix("cs_se", sqrt(diagonal(A*quadcross(S, S)*A)*(n - 1)/(n - k)*clusters/(clusters - 1))')
}

// The distance to the explicit fit of the one in e(): |b - b0|/max(1, |b0|) and |se/se0 - 1|, the larger of x1 and x2.
void cs_distance()
{
    string colvector names
    real rowvector columns, b0
    names = st_matrixcolstripe("e(b)")[., 2]
    columns = selectindex(names :== "x1"), selectindex(names :== "x2")
    b0 = st_matrix("cs_b")
    st_numscalar("cs_db", max(abs(st_matrix("e(b)")[1, columns] - b0) :/ (abs(b0) :* (abs(b0) :> 1) + (abs(b0) :<= 1))))
    st_numscalar("cs_dse", max(abs(sqrt(diagonal(st_matrix("e(V)"))')[1, columns] :/ st_matrix("cs_se") :- 1)))
}

real scalar cs_median(string scalar list)
{
    real colvector x
    x = sort(strtoreal(tokens(list))', 1)
    return((x[ceil(rows(x)/2)] + x[floor(rows(x)/2) + 1])/2)
}

string scalar cs_field(string scalar line, string scalar name)
{
    real scalar at
    string rowvector rest
    at = strpos(line, " " + name + "=")
    if (!at) return("")
    rest = tokens(substr(line, at + strlen(name) + 2, .))
    return(rest[1])
}

real scalar cs_lines()
{
    return(fileexists("stderr.txt") ? rows(cat("stderr.txt")) : 0)
}

// What the traces say of the fit since the line given, in locals of the caller: the first solve (door; first, its iterations; work, those
// that they leave out included; block, its slope-block residual; decision), the last decision of its refinement, why the first solve
// stood (cause) and the failure injected (thrown).
void cs_trace(real scalar seen)
{
    string colvector lines
    string scalar line, passage, accelerated
    real scalar k, restarted
    lines = cat("stderr.txt")
    passage = accelerated = ""
    restarted = 0
    for (k = seen + 1; k <= rows(lines); k++) {
        line = lines[k]
        if (strpos(line, "cuda_it_to_cg ") == 1) passage = cs_field(line, "reason")
        else if (strpos(line, "cuda_cg_end entry=gate ") == 1) passage = "gate"
        else if (strpos(line, "cuda_accel_trace ") == 1) accelerated = cs_field(line, "accel")
        else if (strpos(line, "cuda_cold_map_restart_trace ") == 1) restarted = 1
        else if (strpos(line, "slope_stage_trace solve=primary ") == 1) {
            st_local("door", restarted ? "restart" : (passage != "" ? passage : (accelerated == "1" ? "own" : "plain")))
            st_local("first", cs_field(line, "stage_iterations"))
            st_local("work", cs_field(line, "work"))
            st_local("block", cs_field(line, "block_residual_rel"))
            st_local("decision", cs_field(line, "decision"))
        }
        else if (strpos(line, "slope_stage_trace solve=stage-cold ") == 1) {
            st_local("refinement", cs_field(line, "decision"))
            st_local("status", cs_field(line, "gpu_status"))
        }
        else if (strpos(line, "slope_stage_trace decision=return-first-solve ") == 1) st_local("cause", cs_field(line, "cause"))
        else if (strpos(line, "cuda_test_throw ") == 1) st_local("thrown", cs_field(line, "code"))
    }
}
end

* cs_ring <firms> <persons> <k>: that many persons per firm in 8 periods; one in k is in the next firm after period 4.
program define cs_ring
    args firms persons k
    clear
    set seed 2026122911
    quietly set obs `=8*`firms'*`persons''
    generate int row = _n
    generate int i = 1 + floor((_n - 1)/8)
    generate byte t = 1 + mod(_n - 1, 8)
    generate byte half = max(t, 4)
    generate byte mover = mod(floor((i - 1)/`firms'), `k') == 0
    generate int f = 1 + mod(i - 1 + (mover & t > 4), `firms')
    generate double a = 2*mod(i*7919, 1000)/1000 - 1
    generate double p = sin(2*_pi*f/`firms')
    foreach v in z1 z2 e1 {
        generate double `v' = rnormal()
    }
    generate double x1 = .6*z1 - .4*z2 + .5*e1 + .3*a + .4*p + rnormal()
    generate double x2 = rnormal() + .4*a + .6*p + .06*t
    generate double x5 = rnormal() + .7*a + .25*p + .15*t
    generate double y = 1 + x1 + .5*x2 + 4*a + 2*p + .3*p*x5 + .1*t + .7*e1 + rnormal()
    generate double w = 1 + mod(_n, 3)
end

* cs_fit <cap> <on|off|none> <command>: a fit on the card, with the setting on, off or not given. It leaves in the caller _rc of the
* fit (rc), what the traces say of it (cs_trace) and the outcome of the setting (outcome, none when it is not given).
program define cs_fit
    gettoken cap 0 : 0
    gettoken refine 0 : 0
    local settings cg_iter_cap(`cap') gi_lsmr_trace(on)
    if ("`refine'" != "none") local settings `settings' cuda_slope_slow_refine(`refine')
    mata: st_local("seen", strofreal(cs_lines()))
    ereturn clear
    capture xhdfe `0' gpubackend(cuda) numthreads(4) optsettings(`settings')
    local rc = _rc
    if (!`rc') {
        assert e(gpu_used) == 1 & "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used"
        assert e(converged) == 1 & e(precision_certified) == 1
    }
    foreach s in door decision refinement status cause thrown outcome {
        local `s' none
    }
    foreach s in first work block {
        local `s' 0
    }
    mata: cs_trace(`seen')
    if ("`door'" == "none") {
        display as error "no trace of the fit in stderr.txt: `0'"
        exit 459
    }
    cs_outcome
    local outcome `r(outcome)'
    foreach s in rc door first work block decision refinement status cause thrown outcome {
        c_local `s' ``s''
    }
end

program define cs_outcome, rclass
    local outcome none
    foreach item in `e(opt_setting_outcomes)' {
        if (strpos("`item'", "cuda_slope_slow_refine=") == 1) local outcome = substr("`item'", 24, .)
    }
    return local outcome `outcome'
end

* The sample, the rank and the degrees of freedom of the fit in e().
program define cs_counts, rclass
    foreach s in N num_singletons rank df_m df_r df_a N_clust {
        local counts `counts' `=e(`s')'
    }
    return local counts `counts'
end

local ols y x1 x2, absorb(i f##c.x5 t) vce(cluster i)
local iv `ols' endogenous(x1) instruments(z1 z2)
local group `ols' group(row)
local own `ols'
local gate y x1 x2, absorb(i f##c.x5 half) vce(cluster i)

if (inlist("`leg'", "memory", "fatal")) {
    cs_ring 140 6 3
    cs_fit 5 on `ols'
    display "`leg': injected `thrown', rc `rc', door `door', work `work', `decision', refinement `refinement', cause `cause', setting `outcome'"
    assert "`thrown'" == "`code'" & "`door'" == "cap" & `work' > 200 & "`decision'" == "continue-slow-primary"
    assert "`refinement'" == "reject-stage" & "`status'" == "4"
    if ("`leg'" == "memory") {
        assert !`rc' & "`cause'" == "memory" & "`outcome'" == "used"
        assert e(slope_accuracy_retry_stages) == 1 & abs(e(slope_internal_tolerance)/1e-8 - 1) < 1e-9
        assert e(iterations) == `first' & e(N) == 6720
    }
    else assert `rc' == 498 & "`cause'" == "none" & "`e(cmd)'" == "" & missing(e(N))
    display "CUDA_SLOPE_SLOW_PASS `leg'"
    exit
}
if ("`leg'" == "restart") {
    cs_ring 52 12 6
    mata: cs_explicit("ols", "t")
    cs_fit 60 on `ols' tolerance(5e-10)
    mata: cs_distance()
    display "restart: door `door', work `work', `decision', `refinement', setting `outcome', distance " %8.1e cs_db " and " %8.1e cs_dse
    assert !`rc' & "`door'" == "restart" & `work' > 200 & "`decision'" == "continue-slow-primary" & "`refinement'" == "accept-stage"
    assert "`outcome'" == "used" & e(slope_accuracy_retry_stages) == 1 & cs_db <= 1e-8 & cs_dse <= 1e-7
    display "CUDA_SLOPE_SLOW_PASS restart"
    exit
}

local offs
local ons
foreach form in ols iv group own gate {
    * The cg_iter_cap() and tolerance() of each case. With a small cap the conjugate gradient does almost the whole solve.
    local expected cap
    local cases `""5 1e-8" "10 1e-8" "180 1e-9" "240 1e-9" "270 1e-8 chance" "300 1e-8 chance""'
    if (inlist("`form'", "own", "gate")) {
        local expected `form'
        local cases `""1000 1e-9" "1000 5e-10""'
    }
    if ("`form'" == "ols") cs_ring 140 6 3
    else if ("`form'" == "gate") cs_ring 120 6 3
    else if ("`form'" == "own") cs_ring 52 12 6
    else if ("`form'" == "group") quietly expand 2
    if ("`form'" == "group") {
        matrix cs_b = cs_b_ols
        matrix cs_se = cs_se_ols
    }
    else mata: cs_explicit("`form'", "`=cond("`form'" == "gate", "half", "t")'")
    if ("`form'" == "ols") {
        matrix cs_b_ols = cs_b
        matrix cs_se_ols = cs_se
    }
    quietly xhdfe ``form'' gpubackend(cpu) numthreads(4)
    cs_counts
    local cpu `r(counts)'
    mata: cs_distance()
    display "`form': CPU, distance to the explicit fit " %8.1e cs_db " and " %8.1e cs_dse "; counts `cpu'"
    assert cs_db <= 1e-8 & cs_dse <= 1e-7
    if ("`form'" == "iv") {
        quietly estat firststage
        matrix cs_first = r(first)
    }

    local events 0
    foreach case in `cases' {
        tokenize `case'
        local cap `1'
        local tolerance `2'
        local chance = "`3'" == "chance"
        local command ``form'' tolerance(`tolerance')
        cs_fit `cap' off `command'
        assert !`rc' & "`outcome'" == "consulted"
        mata: cs_distance()
        display "`form': `case', off, door `door', work `work', `decision', distance " %8.1e cs_db " and " %8.1e cs_dse
        local event = "`door'" == "`expected'" & `work' > 200 & "`decision'" == "return-primary"
        assert `event' | `chance'
        if (!`event') continue
        local off = cs_dse
        cs_counts
        assert "`r(counts)'" == "`cpu'"
        capture drop kept
        generate byte kept = e(sample)

        cs_fit `cap' on `command'
        assert !`rc'
        mata: cs_distance()
        display "`form': `case', on, door `door', work `work', `decision', `refinement', distance " %8.1e cs_db " and " %8.1e cs_dse
        if (`chance' & "`decision'" == "continue") continue
        assert "`outcome'" == "used" & `work' > 200 & "`decision'" == "continue-slow-primary" & "`refinement'" == "accept-stage"
        assert e(slope_accuracy_retry_stages) == 1 & abs(100*e(slope_internal_tolerance)/`tolerance' - 1) < 1e-9
        assert e(iterations) == `first' + e(slope_accuracy_retry_iterations) & e(gpu_absorption_iterations) == e(iterations)
        assert cs_db <= 1e-8 & cs_dse <= 1e-7
        if ("`expected'" == "cap") {
            local offs `offs' `off'
            local ons `ons' `=cs_dse'
        }
        cs_counts
        assert "`r(counts)'" == "`cpu'"
        assert e(sample) == kept
        if (!`events' & "`form'" == "iv") {
            quietly estat firststage
            mata: st_numscalar("cs_first_gpu", min(st_matrix("r(first_gpu_used)")))
            display "`form': first stages on the card `=cs_first_gpu', distance to those of the CPU " %8.1e mreldif(r(first), cs_first)
            assert cs_first_gpu == 1 & mreldif(r(first), cs_first) < 1e-6 & e(N) == 6720
        }
        local ++events
        if (`chance' | "`form'" == "gate") continue

        cs_fit `cap' none `command'
        assert !`rc' & "`outcome'" == "none" & "`decision'" == "continue-slow-primary" & e(slope_accuracy_retry_stages) == 1

        if (`cap' < 40) {
            * The conjugate gradient ends the budget.
            local edge `work'
            foreach budget in `edge' `=`edge' + 1' {
                cs_fit `cap' on `command' maxiter(`budget')
                display "`form': `case', on, maxiter(`budget'), work `work', `decision', cause `cause', `=e(iterations)' iterations"
                assert !`rc' & `work' > 200
                if (`work' < `budget') assert "`decision'" == "continue-slow-primary" & "`cause'" == "no_convergence" & e(iterations) == `budget'
                else assert "`decision'" == "return-primary" & "`outcome'" == "consulted" & e(iterations) == `first'
            }
            continue
        }
        * Below 200,000 rows the accelerated sweeps have 40 per cent of maxiter(): enough for the first solve, not for its refinement.
        local budget = ceil(2.5*cond("`form'" == "own", `first', `cap'))
        cs_fit `cap' off `command' maxiter(`budget')
        assert !`rc' & "`door'" == "`expected'" & inrange(`work', 201, `budget' - 1) & "`decision'" == "return-primary"
        matrix cs_b_first = e(b)
        matrix cs_V_first = e(V)
        quietly replace kept = e(sample)
        cs_fit `cap' on `command' maxiter(`budget')
        display "`form': `case', on, maxiter(`budget'), `decision', cause `cause', `=e(iterations)' iterations, `first' in the first solve"
        assert !`rc' & "`outcome'" == "used" & "`decision'" == "continue-slow-primary" & "`cause'" == "no_convergence"
        assert abs(e(slope_internal_tolerance)/`tolerance' - 1) < 1e-9 & e(slope_accuracy_retry_stages) == 1
        assert e(iterations) == `budget' & e(gpu_absorption_iterations) == `budget'
        assert e(slope_accuracy_retry_iterations) == `budget' - `first'
        assert mreldif(e(b), cs_b_first) < 1e-9 & mreldif(e(V), cs_V_first) < 1e-9 & e(sample) == kept
        cs_counts
        assert "`r(counts)'" == "`cpu'"
    }
    display "`form': `events' events"
}
mata: st_numscalar("cs_gain", cs_median("`ons'")/cs_median("`offs'"))
display "gain: `=wordcount("`ons'")' events of the cap door, median distance of the standard errors on/off " %8.1e cs_gain
assert cs_gain <= .1

* With at most 200 iterations of work, in the smaller ring.
cs_ring 52 12 6
local at_once 0
foreach cap in 20 30 40 50 60 80 {
    cs_fit `cap' on `ols'
    display "short: cap `cap', on, door `door', work `work', `decision', setting `outcome'"
    assert !`rc' & "`door'" == "cap" & `work' <= 200 & "`outcome'" == "consulted" & "`decision'" != "continue-slow-primary"
    local at_once = `at_once' + ("`decision'" == "return-primary")
}
assert `at_once'

* Outside the scope, in the same ring.
foreach case in "y x1 x2, absorb(i f##c.x5 t) vce(cluster i) tolerance(1e-10)" "y, absorb(i f##c.x5 t) vce(cluster i)" ///
    "y x1 x2 [aw=w], absorb(i f##c.x5 t) vce(cluster i)" "y x1 x2, absorb(i f##c.x5 t, savefe) vce(cluster i)" ///
    "`ols' tolerancemode(xhdfe-fast)" "`ols' convergence(reghdfe)" "`ols' absorptionmethod(symmetric-gauss-seidel)" {
    cs_fit 60 on `case'
    display "outside: `case': rc `rc', door `door', work `work', `decision', setting `outcome'"
    assert !`rc' & "`outcome'" == "not_read" & "`decision'" != "continue-slow-primary"
    capture drop __hdfe*
}
quietly xhdfe `ols' gpubackend(cpu) numthreads(4) optsettings(cg_iter_cap(60) cuda_slope_slow_refine(on))
cs_outcome
assert "`r(outcome)'" == "not_read" & e(gpu_used) == 0
display "CUDA_SLOPE_SLOW_PASS main"
