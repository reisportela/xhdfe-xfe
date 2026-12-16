* With its output suppressed (quietly, capture), xhdfe computes by default the
* results that ereturn display would leave in r(), e() and s() instead of
* running Stata's table machinery, which then displays nothing;
* quietdisplay(off) runs ereturn display (D1, 6 December 2026; by default since
* the second order of that day, which also took the choice out of the
* environment and made s() equal).
* tests/stata/quiet_display_contract.sh runs each leg in a fresh stata-mp
* process with the package on XHDFE_STATA_ADOPATH and compares the delimited
* outputs byte for byte.
* Synthetic data and Stata's example data only; every fit on one thread.
*
*   fit <case> [opt]     the case with its output suppressed (s() holding a
*                        sentinel before the fit and before a replay), then
*                        return list, all, sreturn list, ereturn list, all,
*                        every r() and e() scalar and matrix in %21x (with names
*                        and stripes) and the size of e(sample); after the
*                        segment, whether Stata's table program (_coef_table)
*                        was loaded in the process
*   prefix <case> [opt]  xhdfe under bootstrap, jackknife, collect: bootstrap
*                        (seeded) or simulate, with the same dump (and the
*                        collected table, or the simulated data in %21x)
*   collect <case>       quietly collect: the case (where xhdfe keeps ereturn
*                        display), then collect layouts and etable
*   posthoc <case>       the case with its output suppressed, then collect get
*                        e() and r(), collect layouts and etable
*   table <case>         table with two command() options (two xhdfe fits;
*                        regress, or a command that displays nothing and
*                        clears s(), then xhdfe), where xhdfe keeps ereturn
*                        display
*   warn [opt]           display as error under quietly: a fit, and replays with
*                        the precision and singleton warnings set in e()
*   visible [opt]        every case with its output shown, each delimited
*
* opt, when given, is appended to every xhdfe fit and replay of the leg (the
* legs of quietdisplay(off), and of an explicit quietdisplay(on)).
version 18
clear all
set more off
set linesize 255
args mode case opt
if (inlist("`mode'", "warn", "visible")) local opt : copy local case
local package : env XHDFE_STATA_ADOPATH
adopath ++ "`package'"
quietly findfile xhdfe.ado
assert "`r(fn)'" == "`package'/xhdfe.ado"
display "QD_STATA `c(stata_version)' `c(born_date)' `c(edition_real)' `c(os)'"
global QD_OPT `"`opt'"'
global QD_REPLAY = cond(`"`opt'"' != "", `"xhdfe, `opt'"', "xhdfe")
display `"QD_LEG env=[`: environment XHDFE_QUIET_DISPLAY'] opt=[$QD_OPT]"'

program define qd_data
    clear
    set seed 20261206
    set obs 2400
    generate long id1 = 1 + floor((_n - 1) / 6)
    generate long year = 1 + mod(_n - 1, 6)
    generate long id2 = 1 + mod(_n * 7, 97)
    generate long id3 = 1 + mod(_n * 13, 23)
    generate long cl1 = 1 + floor((_n - 1) / 24)
    generate long cl2 = 1 + mod(_n * 11, 41)
    generate double x1 = rnormal()
    generate double x2 = rnormal() + .3 * x1
    generate double x3 = 2 * x1
    generate double s = runiform()
    generate double z1 = rnormal()
    generate double z2 = rnormal()
    generate double d1 = .5 * z1 - .4 * z2 + .3 * x1 + rnormal()
    generate double w = 1 + runiformint(0, 4)
    generate long fw = 1 + runiformint(0, 3)
    generate byte cat = 1 + mod(_n, 4)
    generate double y = 1 + .5 * x1 - .25 * x2 + .2 * d1 + mod(id1, 7) / 5 + mod(id2, 5) / 7 ///
        + s * mod(id3, 3) + .1 * cat + rnormal()
end

* Loads the data of the case and returns its command (with $QD_OPT) and prefix.
program define qd_case
    args case
    local prefix "quietly"
    local o "numthreads(1)"
    local base "xhdfe y x1 x2"
    local two "absorb(id1 id2)"
    if ("`case'" == "saturated") {
        sysuse auto, clear
        generate long one_per_row = _n
        local cmd "xhdfe price weight length, absorb(one_per_row) keepsingletons `o'"
    }
    else if ("`case'" == "saturated_group") {
        * The group/individual fixture of saturated_statistics_contract.do (df_r = -1).
        clear
        set obs 4
        generate double y = cond(_n <= 2, -1, 1)
        generate double x = y
        generate byte group = cond(_n <= 2, 1, 2)
        generate byte individual = cond(_n == 1, 1, cond(_n <= 3, 2, 3))
        generate byte constant_fe = 1
        local cmd "xhdfe y x, absorb(constant_fe individual) group(group) individual(individual) aggregation(sum) keepsingletons absorptionmethod(gauss-seidel) statstyle(reghdfe) `o'"
    }
    else {
        qd_data
        if ("`case'" == "fe1") local cmd "`base', absorb(id1) `o'"
        else if ("`case'" == "fe2") local cmd "`base', `two' `o'"
        else if ("`case'" == "fe3") local cmd "`base', absorb(id1 id2 id3) `o'"
        else if ("`case'" == "nofe") local cmd "`base', noabsorb `o'"
        else if ("`case'" == "robust") local cmd "`base', `two' vce(robust) `o'"
        else if ("`case'" == "cl1") local cmd "`base', `two' vce(cluster cl1) `o'"
        else if ("`case'" == "cl2") local cmd "`base', `two' vce(cluster cl1 cl2) `o'"
        else if ("`case'" == "aw") local cmd "`base' [aw=w], `two' `o'"
        else if ("`case'" == "fw") local cmd "`base' [fw=fw], `two' `o'"
        else if ("`case'" == "pw") local cmd "`base' [pw=w], `two' vce(cluster cl1) `o'"
        else if ("`case'" == "level90") local cmd "`base', `two' level(90) `o'"
        else if ("`case'" == "level975") local cmd "`base', `two' level(97.5) `o'"
        else if ("`case'" == "setlevel975") {
            set level 97.5
            local cmd "`base', `two' level(97.5) `o'"
        }
        else if ("`case'" == "setlevel999") {
            * A level that is not exact in binary (up to 2.39.0, level(99.9) stopped the fit).
            set level 99.9
            local cmd "`base', `two' level(99.9) `o'"
        }
        else if ("`case'" == "slopes") local cmd "`base', absorb(id1 id3##c.s) `o'"
        else if ("`case'" == "iv") local cmd "xhdfe y x1 x2 d1, `two' endogenous(d1) instruments(z1 z2) `o'"
        else if ("`case'" == "dkraay") {
            xtset id1 year
            local cmd "`base', absorb(id1) vce(dkraay 2) `o'"
        }
        else if ("`case'" == "capture_only") {
            local prefix "capture"
            local cmd "`base', `two' `o'"
        }
        else if ("`case'" == "replay") local cmd "`base', `two' vce(cluster cl1) `o'"
        else if ("`case'" == "notable") local cmd "`base', `two' notable `o'"
        else if ("`case'" == "coeftaboff") {
            * Run with set coeftabresults off (see fit below), under which a
            * suppressed ereturn display leaves r() empty: xhdfe keeps it.
            local cmd "`base', `two' `o'"
        }
        else if ("`case'" == "fallback_fv") local cmd "xhdfe y x1 i.cat, `two' `o'"
        else if ("`case'" == "fallback_omitted") local cmd "xhdfe y x1 x2 x3, `two' `o'"
        else if ("`case'" == "fallback_first") {
            local cmd "xhdfe y x1 x2 d1, `two' endogenous(d1) instruments(z1 z2) first `o'"
        }
        else {
            display as error "unknown case `case'"
            exit 198
        }
    }
    if (`"$QD_OPT"' != "") local cmd `"`cmd' $QD_OPT"'
    c_local qd_cmd `"`cmd'"'
    c_local qd_prefix "`prefix'"
end

mata:
void qd_matrix(string scalar name, real scalar exclude_row)
{
    real matrix M
    string matrix rs, cs
    real scalar i, j

    M = st_matrix(name)
    rs = st_matrixrowstripe(name)
    cs = st_matrixcolstripe(name)
    printf("QD_MATRIX %s %f %f\n", name, rows(M), cols(M))
    for (i = 1; i <= rows(rs); i++) printf("QD_ROWNAME %s %s:%s\n", name, rs[i, 1], rs[i, 2])
    for (j = 1; j <= rows(cs); j++) printf("QD_COLNAME %s %s:%s\n", name, cs[j, 1], cs[j, 2])
    for (i = 1; i <= rows(M); i++) {
        if (i == exclude_row) continue
        for (j = 1; j <= cols(M); j++) printf("QD_CELL %s %f %f %21x\n", name, i, j, M[i, j])
    }
}

void qd_optimisation(string scalar tag)
{
    real matrix M
    real colvector found
    string matrix stripes
    string scalar detail
    string rowvector tokens_, fields, names, expected
    real scalar row, i

    M = st_matrix("e(opt_diagnostics)")
    stripes = st_matrixrowstripe("e(opt_diagnostics)")
    names = stripes[.,2]'
    if (st_global("e(opt_outcomes)") != "") {
        assert(st_global("e(opt_used)") == invtokens(select(names, M[.,6]' :== 1)))
        expected = names :+ "=" :+ strofreal(M[.,3]') :+ "/" :+ strofreal(M[.,6]') :+
            "/" :+ strofreal(M[.,8]') :+ "/" :+ strofreal(M[.,9]')
        assert(st_global("e(opt_outcomes)") == invtokens(expected))
    }
    found = selectindex(stripes[.,2] :== "quiet_display")
    assert(length(found) == 1)
    row = found[1]
    tokens_ = tokens(st_global("e(opt_diagnostic_detail)"))
    fields = select(tokens_, substr(tokens_,1,14) :== "quiet_display=")
    assert(length(fields) == 1)
    detail = fields[1]
    printf("QD_QUIET %s %g %g %g %g %g %g %g %g %g %s\n",
           tag, M[row,1], M[row,2], M[row,3], M[row,4], M[row,5],
           M[row,6], M[row,7], M[row,8], M[row,9], detail)
    printf("QD_OPT_BEGIN %s\n", tag)
    printf("QD_OPT_VERSION %g\n", st_numscalar("e(opt_diag_version)"))
    qd_matrix("e(opt_diagnostics)", row)
    qd_matrix("e(opt_tuning)", 0)
    for (i = 1; i <= length(tokens_); i++) {
        if (tokens_[i] != detail) printf("QD_OPT_DETAIL %s\n", tokens_[i])
    }
    tokens_ = tokens(st_global("e(opt_tuning_keys)"))
    for (i = 1; i <= length(tokens_); i++) printf("QD_OPT_KEY %s\n", tokens_[i])
    printf("QD_OPT_SCOPE %s\n", st_global("e(opt_diagnostic_scope)"))
    printf("QD_OPT_COMPAT %s\n", st_global("e(opt_compat_ignored)"))
    printf("QD_OPT_PAIRS %s\n", st_global("e(opt_mlsmr_skipped_pairs)"))
    printf("QD_OPT_SETTINGS_MODE %s\n", st_global("e(opt_settings_mode)"))
    printf("QD_OPT_SETTINGS %s\n", st_global("e(opt_settings)"))
    printf("QD_OPT_SETTING_ORIGINS %s\n", st_global("e(opt_setting_origins)"))
    printf("QD_OPT_SETTING_OUTCOMES %s\n", st_global("e(opt_setting_outcomes)"))
    printf("QD_OPT_END %s\n", tag)
}
end

* The results left by the last command, delimited; r() and s() are read before
* anything that could replace them.
program define qd_dump
    args tag
    display "QD_BEGIN `tag'"
    return list, all
    sreturn list
    local rs : r(scalars)
    local rm : r(matrices)
    foreach s in `rs' level k_eform {
        display "QD_RSCALAR `s' " %21x r(`s')
    }
    foreach m of local rm {
        mata: qd_matrix("r(`m')", 0)
    }
    ereturn list, all
    local es : e(scalars)
    local em : e(matrices)
    foreach s of local es {
        if ("`s'" == "opt_diag_version") continue
        display "QD_ESCALAR `s' " %21x e(`s')
    }
    foreach m of local em {
        if (inlist("`m'", "opt_diagnostics", "opt_tuning")) continue
        mata: qd_matrix("e(`m')", 0)
    }
    capture quietly count if e(sample)
    display "QD_ESAMPLE " _rc " " r(N)
    display "QD_END `tag'"
    if (inlist(e(opt_diag_version), 1, 2, 3)) mata: qd_optimisation("`tag'")
end

program define qd_control
    args tag
    capture program list _coef_table
    display "QD_CONTROL `tag' coef_table_loaded=" (_rc == 0)
end

* A fit's output, delimited (a program's own commands are not echoed).
program define qd_visible
    args tag
    display "QD_BEGIN `tag'"
    noisily $QD_CMD
    display "QD_END `tag'"
end

* The two warnings of the display, as a fit can leave them in e().
program define qd_force_warnings, eclass
    ereturn scalar precision_certified = 0
    ereturn scalar drop_singletons = 0
    ereturn scalar num_singletons = 3
end

* An estimation command that posts results, displays nothing and clears s()
* (tsunab, as a fit's syntax does): run by table before xhdfe, it hides from
* xhdfe the s(command) that table set.
program define qd_silent, eclass
    version 16.0
    syntax [anything] [if] [in] [, *]
    tempname b V
    matrix `b' = (.5, 1)
    matrix `V' = (.01, 0 \ 0, .04)
    matrix colnames `b' = x1 _cons
    matrix colnames `V' = x1 _cons
    matrix rownames `V' = x1 _cons
    ereturn post `b' `V', obs(2400) dof(2300) depname(y)
    ereturn local cmd "qd_silent"
    tsunab v : x1
end

* An s() that a display may keep or replace.
program define qd_sentinel, sclass
    sreturn clear
    sreturn local qd_sentinel_a "a"
    sreturn local qd_sentinel_b "b"
end

* A replication of simulate: a small fit with its output suppressed, and the
* cells of its r(table) and its s(result).
program define qd_sim, rclass
    clear
    set obs 600
    generate long g = 1 + mod(_n, 40)
    generate double x1 = rnormal()
    generate double y = .5 * x1 + mod(g, 7) / 5 + rnormal()
    local fit "xhdfe y x1, absorb(g) numthreads(1)"
    if (`"$QD_OPT"' != "") local fit `"`fit' $QD_OPT"'
    quietly `fit'
    tempname t
    matrix `t' = r(table)
    return scalar sresult = real("`s(result)'")
    foreach i of numlist 1/9 {
        return scalar t`i' = `t'[`i', 1]
    }
end

if ("`mode'" == "fit") {
    qd_case `case'
    * Stata restores coeftabresults when the program that set it exits.
    if ("`case'" == "coeftaboff") set coeftabresults off
    qd_sentinel
    `qd_prefix' `qd_cmd'
    display "QD_FIT_RC " _rc
    if ("`case'" == "replay") {
        qd_sentinel
        quietly $QD_REPLAY
    }
    qd_dump fit_`case'
    qd_control fit_`case'
}
else if ("`mode'" == "prefix") {
    * xhdfe under other prefixes (c(prefix) bootstrap, jackknife, simulate: the
    * quiet display applies inside; collect: bootstrap keeps ereturn display).
    local fit "xhdfe y x1 x2, absorb(id1 id2) numthreads(1)"
    if (`"$QD_OPT"' != "") local fit `"`fit' $QD_OPT"'
    if ("`case'" != "simulate") qd_data
    qd_sentinel
    if ("`case'" == "bootstrap") quietly bootstrap, reps(5) seed(20261206) nodots: `fit'
    else if ("`case'" == "jackknife") {
        quietly keep in 1/480
        quietly jackknife, cluster(cl1) nodots: `fit'
    }
    else if ("`case'" == "collect_bootstrap") {
        quietly collect: bootstrap, reps(5) seed(20261206) nodots: `fit'
    }
    else if ("`case'" == "simulate") {
        quietly simulate sresult=r(sresult) t1=r(t1) t2=r(t2) t3=r(t3) t4=r(t4) t5=r(t5) t6=r(t6) t7=r(t7) ///
            t8=r(t8) t9=r(t9), reps(3) seed(20261206) double nodots: qd_sim
    }
    else {
        display as error "unknown case `case'"
        exit 198
    }
    qd_dump prefix_`case'
    display "QD_BEGIN prefix_`case'_extra"
    if ("`case'" == "collect_bootstrap") collect layout (colname) (result[_r_b _r_se _r_ci])
    if ("`case'" == "simulate") {
        format t* %21x
        list, noobs
    }
    display "QD_END prefix_`case'_extra"
}
else if ("`mode'" == "collect") {
    * Under the collect prefix xhdfe keeps ereturn display (c(prefix)).
    qd_case `case'
    quietly collect: `qd_cmd'
    qd_control collect_`case'
    display "QD_BEGIN collect_`case'"
    collect levelsof result
    collect layout (colname) (result[_r_b _r_se _r_z _r_p _r_ci _r_df])
    collect layout (result)
    etable
    display "QD_END collect_`case'"
}
else if ("`mode'" == "table") {
    * table runs its commands with c(prefix) = CollectTable, and sets
    * s(command) once for all of them, which a command's syntax may clear.
    qd_data
    local c1 "_r_b _r_se _r_ci: xhdfe y x1 x2, absorb(id1 id2) numthreads(1)"
    local c2 "_r_b _r_se _r_ci: xhdfe y x1, absorb(id1) numthreads(1)"
    if ("`case'" == "two_xhdfe") local commands "command(`c1') command(`c2')"
    else if ("`case'" == "regress_xhdfe") local commands "command(_r_b _r_se _r_ci: regress y x1 x2) command(`c1')"
    else if ("`case'" == "two_xhdfe_level90") {
        local commands "command(`c1' level(90)) command(`c2' level(90))"
    }
    else if ("`case'" == "silent_xhdfe") local commands "command(_r_b _r_se _r_ci: qd_silent) command(`c1')"
    else {
        display as error "unknown case `case'"
        exit 198
    }
    display "QD_BEGIN table_`case'"
    table (colname) (result), `commands' nototals
    display "QD_END table_`case'"
    qd_control table_`case'
}
else if ("`mode'" == "posthoc") {
    * A quiet fit outside the prefix (the shortcut), then its results gathered.
    qd_case `case'
    `qd_prefix' `qd_cmd'
    qd_control posthoc_`case'
    display "QD_BEGIN posthoc_`case'"
    collect get e()
    collect get r()
    collect levelsof result
    collect layout (colname) (result[_r_b _r_se _r_z _r_p _r_ci _r_df])
    collect layout (result)
    etable
    display "QD_END posthoc_`case'"
}
else if ("`mode'" == "warn") {
    * A fit runs its display inside capture: no warning shows under quietly.
    qd_data
    replace id1 = 10000 + _n in 1/3
    local warnfit "xhdfe y x1 x2, absorb(id1 id2) keepsingletons numthreads(1)"
    if (`"$QD_OPT"' != "") local warnfit `"`warnfit' $QD_OPT"'
    display "QD_BEGIN warn_fit"
    quietly `warnfit'
    display "QD_END warn_fit"
    * A replay displays without capture: display as error shows under quietly.
    qd_force_warnings
    display "QD_BEGIN warn_replay"
    quietly $QD_REPLAY
    display "QD_END warn_replay"
    qd_control warn_replay
    display "QD_BEGIN warn_replay_capture"
    capture quietly $QD_REPLAY
    display "QD_END warn_replay_capture"
    qd_dump warn_after_replay
}
else if ("`mode'" == "visible") {
    foreach c in fe2 cl2 iv slopes saturated saturated_group level975 nofe dkraay notable ///
        fallback_fv fallback_omitted fallback_first {
        qd_case `c'
        global QD_CMD `"`qd_cmd'"'
        qd_visible visible_`c'
        if ("`c'" == "cl2") {
            global QD_CMD `"$QD_REPLAY"'
            qd_visible visible_replay
        }
    }
}
else {
    display as error "unknown mode `mode'"
    exit 198
}
display "QD_DONE"
