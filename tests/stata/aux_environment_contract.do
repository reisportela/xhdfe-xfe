* The process environment and the auxiliary commands (package I, 2.43.0, 16dec2026): xhdfeakm, xhdfeconnected,
* xhdfegelbach and xhdfegelbachbootstrap take compatibility(stata|environment). With stata, the default, the plugin
* installs RuntimeControls without choices before the task (as xfepout in package H): the ten XHDFE_AKM_* and
* XHDFE_GELBACH_* switches and the engine's settings keep their built-in values. With environment the task reads the
* process, as up to 2.42.0. Synthetic data, the design of tests/stata/part1/companions.do (600 rows, 120 workers, 35
* firms); run by aux_environment_contract.sh, one fresh session per leg, which compares the signatures the legs write.
* Cases (a signature file sig_<prefix><case>.txt each: every r() scalar, macro and matrix in %21x, names sorted, and
* the generated variables row by row; r(compatibility), r(version) and the *workers_active* scheduling observations
* are left out, the first two because the reference package has other values, the last because they are not results):
*   akm      xhdfeakm with controls(x1) (the FWL fit), JLA leverages, component SEs, generate(), threads(0)
*   conn     xhdfeconnected, generate(), threads(0)
*   gel      xhdfegelbach with fes(worker firm), vce(cluster), threads(0)
*   near     xhdfegelbach with the near-FE-collinear focal x1_near_fe (companions.do): the warning in r(notes)
*   gelmt    xhdfegelbach with fes(worker firm fe3), vce(cluster), threads(4): fe3 = mod(_n-1,23)+1 is crossed with
*            worker (fe is a function of worker, and the engine drops it), so the fits count three pairs of effects
*            in the parallel region of the degrees of freedom, whose workers borrow the fit's settings (package H)
*   boot     xhdfegelbachbootstrap, method(pairs), reps(5), minvalid(2), fes(fe)
* Legs (the first argument is the package; the reference package does not know compatibility()):
*   ref        the cases, no option (the runner sets the environment: clean or contaminated)
*   refboot    boot only, no option
*   new        the cases by default; r(compatibility) is stata
*   newclean   new in a clean environment, then the cases with compatibility(environment) (prefix env_), then
*              compat(stata) spelled short and compatibility(other) refused with r(198) by the four commands
*   newcompat  the cases but boot with compatibility(environment); r(compatibility) is environment
*   newboot    boot with compatibility(environment)
*   alt        in one session: near, akm, conn and gel by default (prefix alt1_), with compatibility(environment)
*              (alt2_), by default again (alt3_)
*   gelmtdefault, gelmtcompat  gelmt alone, by default or with compatibility(environment): the runner reads the
*              profile lines of the parallel region on stderr (none by default; present in compatibility)
*   stale      a package folder with this package's ados and the reference's xhdfe.plugin: each command refused
*              with r(498), nothing in r(), no new variable, and with replace an existing target left as it was
* Markers: XAE_CASE <prefix><case> after each case, XAE_PASS <leg> at the end.
*   do aux_environment_contract.do <package stata dir> <leg>
args package leg
version 16
clear all
set more off
set linesize 255
adopath ++ "`package'"
foreach f in xhdfe xhdfeakm xhdfeconnected xhdfegelbach xhdfegelbachbootstrap {
    quietly findfile `f'.ado
    assert "`r(fn)'" == "`package'/`f'.ado"
}

* The design of companions.do; x1_near_fe as at its line 487.
set seed 20260710
set obs 600
generate long worker = mod(_n - 1, 120) + 1
generate long firm = mod(floor((_n - 1) / 3) + worker, 35) + 1
generate long fe = mod(_n - 1, 24) + 1
generate long cluster = mod(_n - 1, 18) + 1
generate long fe3 = mod(_n - 1, 23) + 1
generate double x1 = rnormal()
generate double x2 = 0.35 * x1 + rnormal()
generate double y = 1.2 * x1 - 0.7 * x2 + 0.03 * fe + rnormal()
generate double x1_near_fe = fe + 1e-3 * rnormal()

capture program drop aec_dump
program define aec_dump
    args file vars
    tempname fh M
    file open `fh' using "`file'", write replace
    local names : r(scalars)
    local names : list sort names
    foreach s of local names {
        if (strpos("`s'", "workers_active")) continue
        file write `fh' "scalar `s' " %21x (r(`s')) _n
    }
    local names : r(macros)
    local names : list sort names
    foreach m of local names {
        if (inlist("`m'", "compatibility", "version")) continue
        file write `fh' `"macro `m' `r(`m')'"' _n
    }
    local names : r(matrices)
    local names : list sort names
    foreach m of local names {
        matrix `M' = r(`m')
        local rn : rownames `M'
        local cn : colnames `M'
        file write `fh' `"matrix `m' `=rowsof(`M')'x`=colsof(`M')' rows(`rn') cols(`cn')"' _n
        forvalues i = 1/`=rowsof(`M')' {
            forvalues j = 1/`=colsof(`M')' {
                file write `fh' "matrix `m' `i' `j' " %21x (`M'[`i', `j']) _n
            }
        }
    }
    foreach v of local vars {
        forvalues i = 1/`=_N' {
            file write `fh' "var `v' `i' " %21x (`v'[`i']) _n
        }
    }
    file close `fh'
end

* aec_case <case> [<prefix> [<option>]]: runs one case, writes sig_<prefix><case>.txt, drops what it generated
* (a prefix - means none).
capture program drop aec_case
program define aec_case
    args case prefix option
    if ("`prefix'" == "-") local prefix
    if ("`case'" == "akm") {
        xhdfeakm y, worker(worker) firm(firm) controls(x1) leverages(jla) draws(8) seed(42) se sensim(50) ///
            generate(gak) `option'
        local vars gak_alpha gak_psi gak_keep
    }
    else if ("`case'" == "conn") {
        xhdfeconnected worker firm, generate(gconn) `option'
        local vars gconn
    }
    else if ("`case'" == "gel") {
        xhdfegelbach y, x1(x1) x2groups("observables = x2") fes(worker firm) vce(cluster) cluster(cluster) ///
            generate(ggel) `option'
        local vars ggel
    }
    else if ("`case'" == "near") {
        xhdfegelbach y, x1(x1_near_fe) x2groups("observables = x2") fes(fe) `option'
        local vars
    }
    else if ("`case'" == "gelmt") {
        xhdfegelbach y, x1(x1) x2groups("observables = x2") fes(worker firm fe3) vce(cluster) cluster(cluster) ///
            threads(4) `option'
        local vars
    }
    else if ("`case'" == "boot") {
        xhdfegelbachbootstrap y, x1(x1) x2groups("observables = x2") fes(fe) method(pairs) reps(5) seed(7) ///
            minvalid(2) `option'
        local vars
    }
    else error 198
    c_local compat "`r(compatibility)'"
    aec_dump "sig_`prefix'`case'.txt" "`vars'"
    if ("`vars'" != "") drop `vars'
    display "XAE_CASE `prefix'`case'"
end

local cases akm conn gel near gelmt boot
if ("`leg'" == "ref") {
    foreach c in akm conn gel near gelmt {
        aec_case `c'
    }
}
else if ("`leg'" == "refboot") {
    aec_case boot
}
else if inlist("`leg'", "new", "newclean") {
    foreach c of local cases {
        aec_case `c'
        assert "`compat'" == "stata"
    }
    if ("`leg'" == "newclean") {
        foreach c of local cases {
            aec_case `c' env_ "compatibility(environment)"
            assert "`compat'" == "environment"
        }
        aec_case near short_ "compat(stata)"
        assert "`compat'" == "stata"
        capture noisily xhdfeakm y, worker(worker) firm(firm) compatibility(other)
        assert _rc == 198
        capture noisily xhdfeconnected worker firm, generate(gbad) compatibility(other)
        assert _rc == 198
        capture confirm variable gbad
        assert _rc == 111
        capture noisily xhdfegelbach y, x1(x1) x2groups("observables = x2") fes(fe) compatibility(other)
        assert _rc == 198
        capture noisily xhdfegelbachbootstrap y, x1(x1) x2groups("observables = x2") fes(fe) method(pairs) ///
            reps(2) compatibility(other)
        assert _rc == 198
    }
}
else if ("`leg'" == "newcompat") {
    foreach c in akm conn gel near gelmt {
        aec_case `c' - "compatibility(environment)"
        assert "`compat'" == "environment"
    }
}
else if ("`leg'" == "newboot") {
    aec_case boot - "compatibility(environment)"
    assert "`compat'" == "environment"
}
else if ("`leg'" == "alt") {
    foreach c in near akm conn gel {
        aec_case `c' alt1_
        assert "`compat'" == "stata"
        aec_case `c' alt2_ "compatibility(environment)"
        assert "`compat'" == "environment"
        aec_case `c' alt3_
        assert "`compat'" == "stata"
    }
}
else if ("`leg'" == "gelmtdefault") {
    aec_case gelmt
    assert "`compat'" == "stata"
}
else if ("`leg'" == "gelmtcompat") {
    aec_case gelmt - "compatibility(environment)"
    assert "`compat'" == "environment"
}
else if ("`leg'" == "stale") {
    * The ado refuses the plugin before the task runs: r(498), nothing in r(), no new variable; with replace, an
    * existing target keeps its values (xhdfeconnected drops it only after the probe).
    quietly count
    capture noisily xhdfeakm y, worker(worker) firm(firm) generate(sak)
    assert _rc == 498 & "`r(cmd)'" == ""
    capture confirm variable sak_keep
    assert _rc == 111
    quietly count
    capture noisily xhdfeconnected worker firm, generate(sconn)
    assert _rc == 498 & "`r(cmd)'" == ""
    capture confirm variable sconn
    assert _rc == 111
    generate double sak_alpha = 7
    generate double sak_psi = 7
    generate double sak_keep = 7
    generate double sconn = 7
    capture noisily xhdfeakm y, worker(worker) firm(firm) generate(sak) replace
    assert _rc == 498
    capture noisily xhdfeconnected worker firm, generate(sconn) replace
    assert _rc == 498
    foreach v in sak_alpha sak_psi sak_keep sconn {
        assert `v' == 7
    }
    display "XAE_STALE_SENTINELS_KEPT"
    drop sak_alpha sak_psi sak_keep sconn
    quietly count
    capture noisily xhdfegelbach y, x1(x1) x2groups("observables = x2") fes(fe) generate(sgel)
    assert _rc == 498 & "`r(cmd)'" == "" & "`r(estimand)'" == ""
    capture confirm variable sgel
    assert _rc == 111
    quietly count
    capture noisily xhdfegelbachbootstrap y, x1(x1) x2groups("observables = x2") fes(fe) method(pairs) reps(2)
    assert _rc == 498 & "`r(method)'" == ""
}
else error 198
display "XAE_PASS `leg'"
