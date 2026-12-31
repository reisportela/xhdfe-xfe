* The syntax that xhdfe shares with reghdfe 6.14.1 (corrections of 27dec2026). Synthetic data; no other package is needed.
*   results   if e(sample), if y > e(rmse), if y > _b[x]*x: the earlier results are there while the sample is marked, also
*             when the resident route gives way; a call that fails, or that Break stops, leaves e() empty
*   read      the same condition with checkedread(on), the retry of a missing value, checkedread(off) and a marker made before
*   outputs   a refused call leaves the outputs of an earlier fit, their types and their values as they were
*   short     every abbreviation gives the fit, the mobility groups and the r(table) of the full form, in each display mode
*   refused   duplicates, contradictions and prefixes of no option are r(198)
*   values    technique(), transform(), acceleration(), preconditioner() and aggregation() take the values of reghdfe
*   ssc       key=value, key(value) and key alone are one grammar, and anything else is an error
*   tdf       a number asked for in ssc(t.df=#) is used with clusters as well; the standard errors do not move; the header and
*             the first-stage table show it, whole or not, and name the test
*   quotes    a value in quotes is the value, in the estimation, in replay and in the resident route, or it is an error
*   names     with savefe, an effect named in absorb() is saved under its name; all the names are checked before any change
*   groups    groupvar() without a mobility method: no variable, a note, no error
*   display   Absorbing 1 HDFE group, and e(F) published as missing when it cannot be computed
* XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads (default 4).
version 16
clear all
set more off
set linesize 200
local adopath : env XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xhdfe
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global SP_OPTS numthreads(`threads')
global SP_SCALARS N df_r df_m df_a rss tss r2 rmse F p N_full N_clust num_singletons N_hdfe
global XHDFE_OPTSETTINGS

* ---------------------------------------------------------------- tools
* e() is empty: no scalar, macro, matrix nor sample.
program define sp_empty
    local left `: e(scalars)' `: e(macros)' `: e(matrices)' `: e(functions)'
    if ("`left'" != "") {
        display as error "e() is not empty: `left'"
        exit 9
    }
end

* sp_refused <rc> <command>: with earlier results in e(), the command stops with that code and leaves e() empty.
program define sp_refused
    gettoken expected command : 0
    quietly regress y x1 if g == 1
    capture noisily `command'
    local rc = _rc
    if (`rc' != `expected') {
        display as error `"rc=`rc' where `expected' is expected: `command'"'
        exit 9
    }
    sp_empty
    display `"REFUSED rc=`rc' `command'"'
end

* The state of the last fit. r(table) goes first, for the other commands may replace r(). mg is the variable of groupvar().
program define sp_store
    args fit
    foreach m in table b V dof_table {
        capture matrix drop `fit'_`m'
        capture matrix `fit'_`m' = `=cond("`m'" == "table", "r", "e")'(`m')
    }
    foreach s of global SP_SCALARS {
        scalar `fit'_`s' = e(`s')
    }
    global `fit'_names
    capture confirm matrix e(b)
    if (!_rc) global `fit'_names : colfullnames e(b)
    global `fit'_method `e(dofmethod)'
    capture drop `fit'_sample
    quietly generate byte `fit'_sample = e(sample)
    capture drop `fit'_mg
    capture confirm variable mg, exact
    if (!_rc) quietly generate double `fit'_mg = mg
end

* sp_same <what> [<tolerance>]: the fits stored as A and B are one fit, bit for bit when no tolerance is given.
program define sp_same
    args what tolerance
    if ("`tolerance'" == "") local tolerance 0
    foreach m in table b V dof_table {
        capture confirm matrix A_`m'
        local missing_a = _rc != 0
        capture confirm matrix B_`m'
        if (`missing_a' != (_rc != 0)) {
            display as error "`what': one of the two fits has no `m'"
            exit 9
        }
        if (`missing_a') continue
        mata: st_local("same", strofreal(st_matrix("A_`m'") == st_matrix("B_`m'")))
        if (!`same' & `tolerance' > 0) local same = mreldif(A_`m', B_`m') <= `tolerance'
        if (!`same') {
            display as error "`what': `m' differs"
            matrix list A_`m'
            matrix list B_`m'
            exit 9
        }
    }
    foreach s of global SP_SCALARS {
        if (A_`s' != B_`s' & reldif(A_`s', B_`s') > `tolerance') {
            display as error "`what': `s' differs, " A_`s' " and " B_`s'
            exit 9
        }
    }
    if ("$A_names" != "$B_names" | "$A_method" != "$B_method") {
        display as error "`what': names [$A_names] and [$B_names], dofmethod [$A_method] and [$B_method]"
        exit 9
    }
    quietly count if A_sample != B_sample
    if (r(N) > 0) {
        display as error "`what': e(sample) differs in " r(N) " observations"
        exit 9
    }
    capture confirm variable A_mg, exact
    local missing_a = _rc != 0
    capture confirm variable B_mg, exact
    if (`missing_a' != (_rc != 0)) {
        display as error "`what': one of the two fits has no groupvar() variable"
        exit 9
    }
    if (`missing_a') exit
    quietly count if A_mg != B_mg
    if (r(N) > 0) {
        display as error "`what': the mobility groups differ in " r(N) " observations"
        exit 9
    }
end

* sp_text <1|0> <command> <command>: the two commands display the same text, or not.
program define sp_text
    args expected one two
    foreach side in one two {
        tempfile output
        quietly log using `"`output'"', text replace name(sp_output)
        capture noisily ``side''
        local rc_`side' = _rc
        quietly log close sp_output
        * The lines of the log command name the file and the time.
        mata: sp_`side' = cat(st_local("output"))
        mata: sp_`side' = select(sp_`side', !regexm(sp_`side', "^ *(name|log|log type|opened on|closed on): "))
    }
    mata: st_local("same", strofreal(sp_one == sp_two))
    if (`rc_one' | `rc_two' | `same' != `expected') {
        display as error `"rc=`rc_one' and `rc_two', same text=`same' where `expected' is expected: `one' / `two'"'
        exit 9
    }
end

* sp_writes <1|0> <text> <command>: the output of the command has, or has not, that text in one of its lines.
program define sp_writes
    gettoken expected 0 : 0
    gettoken text command : 0
    tempfile output
    quietly log using `"`output'"', text replace name(sp_output)
    capture noisily `command'
    local rc = _rc
    quietly log close sp_output
    mata: st_local("found", strofreal(any(strpos(cat(st_local("output")), st_local("text")))))
    if (`rc' | `found' != `expected') {
        display as error `"rc=`rc', "`text'" found=`found' where `expected' is expected: `command'"'
        exit 9
    }
end

* 60 workers, 8 firms and 12 periods in two blocks without a link, so that each pair of effects has two mobility groups. Each
* g has a third of the rows; k#h has empty cells; z is a slope variable, iv1 and iv2 instruments, w a weight and sid a string
* identifier.
program define sp_panel
    clear
    set seed 20261227
    quietly set obs 900
    generate int id = 1 + floor(60 * runiform())
    generate int f = 1 + floor(4 * runiform()) + 4 * (id > 30)
    generate int t = 1 + floor(6 * runiform()) + 6 * (id > 30)
    generate long row = _n
    generate str4 sid = "w" + string(id)
    generate byte g = 1 + mod(_n, 3)
    generate byte k = 1 + mod(_n, 4)
    generate byte h = cond(k == 4, 1, 1 + mod(floor(_n / 4), 2))
    generate double iv1 = rnormal()
    generate double iv2 = rnormal()
    generate double u = rnormal()
    generate double z = rnormal()
    generate double x1 = rnormal() + sin(id)
    generate double x2 = rnormal() + .3 * cos(f)
    generate double xe = .7 * iv1 - .4 * iv2 + .5 * u + rnormal()
    generate double w = exp(.5 * rnormal())
    generate double y = .5 * x1 - .3 * x2 + .4 * xe + sin(id) + cos(f) + .1 * t + .1 * k + .2 * z * cos(id) + u
end

* Teams (pat) of three inventors (inv), an effect gt that is constant within the team, outcome and regressor by team.
program define sp_teams
    clear
    set seed 20261228
    quietly set obs 900
    generate int pat = ceil(_n / 3)
    generate int inv = 1 + mod(pat * 7 + _n * 13, 53)
    generate byte gt = 1 + mod(pat, 5)
    generate byte g = 1 + mod(pat, 3)
    generate double x1 = sin(pat)
    generate double y = .4 * x1 + cos(3 * pat) + .1 * gt
end

* ---------------------------------------------------------------- results
* The fit under the condition is the fit under a marker of the same rows made before the command.
program define sp_condition
    args condition model options weight earlier tolerance
    if (`"`earlier'"' == "") local earlier "regress y x1 if g == 1"
    capture drop marker
    quietly `earlier'
    quietly generate byte marker = `condition'
    quietly count if marker
    local rows = r(N)
    if (`rows' == 0 | `rows' == _N) {
        display as error `"the condition `condition' selects `rows' of `=_N' rows: nothing to compare"'
        exit 9
    }
    quietly xhdfe `model' if `condition' `weight', `options' $SP_OPTS
    sp_store A
    quietly xhdfe `model' if marker `weight', `options' $SP_OPTS
    sp_store B
    sp_same `"if `condition' `weight', `options'"' `tolerance'
    display `"RESULTS N="' A_N `" of `rows' rows: `model' if `condition' `weight', `options'"'
end

sp_panel
local iv endogenous(xe) instruments(iv1 iv2) ffirst
foreach options in "absorb(id f)" "absorb(sid f t) vce(cluster f)" "absorb(id##c.z f)" "noabsorb vce(robust)" {
    sp_condition "e(sample)" "y x1 x2" "`options'"
    sp_condition "!e( sample )" "y x1 x2" "`options'"
    sp_condition "e(sample) | x1 > 1" "y x1 x2" "`options'"
    sp_condition "y > e(rmse)" "y x1 x2" "`options'"
    sp_condition "y > _b[x1]*x1" "y x1 x2" "`options'"
    sp_condition "abs(x2) > 5*_se[x1]" "y x1 x2" "`options'"
    sp_condition "y > [#1]x1*x2" "y x1 x2" "`options'"
    sp_condition "y > el(e(b), 1, 1)" "y x1 x2" "`options'"
    sp_condition "has_eprop(V) & g > 1" "y x1 x2" "`options'"
    sp_condition "x1[_n-1] < e(rmse)" "y x1 x2" "`options'"
    sp_condition "e(sample) & x2 < 1" "y x1 i.k" "`options'" "[aw=w]"
    sp_condition "e(sample)" "y x1 x2" "`options'" "in 100/800 [fw=t]"
}
sp_condition "e(sample)" "y x1 xe" "absorb(id f) `iv'"
* A string in the condition, whatever its text, and a plain weight on either side of the condition.
foreach weight in "" "[aw=w]" "[aw = w]" "[aw=(w)]" {
    foreach condition in "y > _b[x1]*x1" `"sid != "[w=1" & y > _b[x1]*x1"' `"sid != "[aw=w]" & y > _b[x1]*x1"' `"sid != "w]" & e(sample)"' {
        sp_condition `"`condition'"' "y x1 x2" "absorb(id f)" "`weight'"
        sp_condition `"`condition'"' "y x1 x2 `weight'" "absorb(id f)"
    }
}
* After a fit of this command, with a string identifier, and with the data sorted by a saved effect: the runner that keeps
* the order of the data.
sp_condition "e(sample) & x1 > 0" "y x1 x2" "absorb(id f)" "" "xhdfe y x1 x2 if g < 3, absorb(sid f, savefe) residuals"
sort __hdfe1__
sp_condition "e(sample) & x1 > 0" "y x1 x2" "absorb(id f, savefe)" "" "xhdfe y x1 x2 if g < 3, absorb(id f)" 1e-10
assert "`: sortedby'" == "__hdfe1__"
sp_teams
sp_condition "e(sample)" "y x1" "absorb(gt) group(pat)"
sp_condition "!e(sample)" "y x1" "absorb(inv) group(pat) individual(inv)"

* A call that fails leaves e() empty, whether or not its condition reads the earlier results.
sp_panel
foreach condition in "" "if g > 1" "if e(sample)" "if y > _b[x1]*x1" {
    sp_refused 198 xhdfe y x1 x2 `condition', absorb(id f) no_such_option
    sp_refused 198 xhdfe y x1 x2 `condition', absorb(id f) optsettings(no_such_setting(1))
    sp_refused 198 xhdfe y x1 x2 `condition', absorb(id f) optsettings(1) optsettings(2)
    sp_refused 111 xhdfe y x1 no_such_variable `condition', absorb(id f)
    sp_refused 111 xhdfe y x1 x2 `condition', absorb(no_such_variable)
    sp_refused 198 xhdfe y x1 x2 `condition', absorb(id f) vce(no_such_vce)
    sp_refused 198 xhdfe y x1 x2 `condition', absorb(id f) rgpu gpubackend(cpu)
    sp_refused 498 xhdfe y x1 x2 `condition', absorb(id f) maxiter(1) absorptionmethod(gauss-seidel)
    global XHDFE_OPTSETTINGS no_such_setting(1)
    sp_refused 198 xhdfe y x1 x2 `condition', absorb(id f)
    global XHDFE_OPTSETTINGS
}
* A command of 255,000 characters: a line of Stata has no room for three copies of it.
mata: st_local("many", invtokens(J(1, 15000, "no_such_variable")))
foreach condition in "" "if e(sample)" {
    quietly regress y x1 if g == 1
    capture xhdfe y `many' `condition', absorb(id f)
    assert _rc == 111
    sp_empty
}
sp_refused 111 xhdfe y x1 x2 if e(sample) & no_such_variable, absorb(id f)
sp_refused 2000 xhdfe y x1 x2 if e(sample) & g == 2, absorb(id f)
* Break while the earlier results are dropped. It cannot be pressed in batch mode: in a copy of the command's own program, the line
* that drops them stops with the return code of Break instead. The copy must still leave e() empty and stop with that code.
mata:
void sp_break_copy(string scalar from, string scalar to)
{
    string colvector lines
    real colvector at
    real scalar i, fh

    lines = cat(from)
    lines = lines[|selectindex(lines :== "program define xhdfe, eclass")[1] \ selectindex(lines :== "end")[1]|]
    at = selectindex(strtrim(lines) :== "if (!" + char(96) + "reads_results') ereturn clear")
    if (rows(at) != 1) _error(3498, "the line that drops the earlier results is not there once")
    lines[1] = "program define sp_xhdfe, eclass"
    lines[at] = "error 1"
    fh = fopen(to, "w")
    for (i = 1; i <= rows(lines); i++) fput(fh, lines[i])
    fclose(fh)
}
end
quietly findfile xhdfe.ado
tempfile copy
mata: sp_break_copy(st_global("r(fn)"), st_local("copy"))
run `"`copy'"'
sp_refused 1 sp_xhdfe y x1 x2, absorb(id f)
program drop sp_xhdfe
* The resident route, here a routine in its place: it still finds the earlier results, and gives way, fails or is stopped by
* Break (return code 1).
capture program drop xhdfe_rgpu
program define xhdfe_rgpu, eclass
    quietly count if e(sample)
    global SP_SEEN = r(N)
    if ("$SP_ROUTE" != "") exit $SP_ROUTE
    c_local rgpu_fallback "qualifier-syntax"
    c_local rgpu_fallback_detail "a routine of the test"
end
global XHDFE_UPLOAD_ACTIVE 1
global SP_ROUTE
sp_condition "e(sample) | x1 > 1" "y x1 x2" "absorb(id f)"
assert $SP_SEEN == 0 & "`e(upload_route)'" == "conventional"
quietly regress y x1 if g == 1
quietly xhdfe y x1 x2 if e(sample), absorb(id f) $SP_OPTS
assert $SP_SEEN == 300 & e(N_full) == 300 & "`e(upload_route)'" == "conventional"
foreach rc in 1 498 {
    global SP_ROUTE `rc'
    sp_refused `rc' xhdfe y x1 x2 if e(sample), absorb(id f)
    sp_refused `rc' xhdfe y x1 x2, absorb(id f)
}
global XHDFE_UPLOAD_ACTIVE
program drop xhdfe_rgpu
* Replay is no estimation: a refused option leaves the estimates.
quietly xhdfe y x1 x2, absorb(id f) $SP_OPTS
capture xhdfe, no_such_option
assert _rc == 198 & "`e(cmd)'" == "xhdfe"

* ---------------------------------------------------------------- read
* The checked read of a restricted sample takes 250,000 rows and two million values: here 250,000 selected rows and eight
* inputs. A missing value among them, or fewer selected rows (a frame of 250,000), sends it back to the marking of Stata.
clear
set seed 20261229
quietly set obs 300000
generate long id = 1 + mod(_n * 7919, 40000)
generate int f = 1 + mod(floor(id / 3) + 41 * (runiform() < .3), 900)
generate int cl = 1 + mod(f, 150)
forvalues j = 1/4 {
    generate double x`j' = rnormal() + f / 900
}
generate double y = .4 * x1 - .2 * x2 + .1 * x3 + id / 40000 + f / 700 + rnormal()
generate long row = _n
quietly generate byte marker = row > 50000
local options absorb(id f) vce(cluster cl) $SP_OPTS
foreach step in whole missing few {
    if ("`step'" == "missing") quietly replace x2 = . in 200000
    if ("`step'" == "few") quietly keep if row <= 250000
    local expected = cond("`step'" == "whole", 250000, cond("`step'" == "missing", 249999, 199999))
    foreach leg in "if !e(sample), checkedread(on)" "if !e(sample), checkedread(off)" "if marker, checkedread(on)" "if marker, checkedread(off)" {
        quietly regress y x1 if row <= 50000
        quietly xhdfe y x1 x2 x3 x4 `leg' `options'
        assert e(N_full) == `expected'
        if ("`leg'" == "if !e(sample), checkedread(on)") {
            sp_store A
            * A host that does not qualify for the parallel read never serves, and one thread never asks; the four legs must
            * agree all the same.
            if ("`step'" == "whole") {
                local serves = e(checked_read) == 2
                local asked = `serves' | e(read_sample_retry) == 1
            }
            else if (`asked') {
                assert e(checked_read) == 0 & e(read_sample_retry) == 1 & "`e(checked_read_scope_reason)'" == "markout_retry"
            }
            display "READ `step' checked=" e(checked_read) " scope=`e(checked_read_scope_reason)' retry=" e(read_sample_retry) ///
                " reason=`e(read_sample_retry_reason)' N=" e(N)
        }
        else {
            sp_store B
            sp_same "`step': `leg'"
        }
    }
}
if (!`serves') display "READ the checked read did not serve here: only the agreement of the four legs was tested"

* ---------------------------------------------------------------- outputs
sp_panel
quietly xhdfe y x1 x2, absorb(id f, savefe) residuals $SP_OPTS
local outputs _reghdfe_resid __hdfe1__ __hdfe2__
foreach v of local outputs {
    quietly generate double kept_`v' = `v'
}
quietly datasignature
local before `r(datasignature)'
quietly describe, varlist
local names `r(varlist)'
local types
foreach v of local names {
    local types `types' `: type `v''
}
foreach call in "198 ssc(K.fixed=none)" "198 ssc(K.adj=0 K.adj=1)" "198 ssc(K.adj=0())" "198 ssc(t.df=few)" "198 ssc(t.df=.)" ///
    "198 ssc(t.df=.a)" "198 no_such_option" ///
    "110 residuals(x1)" "198 technique(gt)" "198 aggregation(median)" "198 omitted noomitted" "198 dofadjustments(none) statstyle(x)" {
    gettoken rc option : call
    foreach condition in "" "if e(sample)" {
        local residuals = cond(strpos("`option'", "residuals("), "", "residuals")
        sp_refused `rc' xhdfe y x1 x2 `condition', absorb(id f, savefe) `residuals' `option' $SP_OPTS
        quietly datasignature
        assert "`r(datasignature)'" == "`before'"
        quietly describe, varlist
        assert "`r(varlist)'" == "`names'"
        local now
        foreach v of local names {
            local now `now' `: type `v''
        }
        assert "`now'" == "`types'" & "`: char __hdfe1__[xhdfe_auto_fe]'" == "1"
        foreach v of local outputs {
            assert `v' == kept_`v'
        }
    }
}
display "OUTPUTS kept"

* ---------------------------------------------------------------- short
* sp_short <model and options> <full form> <short form>...: each short form gives the fit of the full form, with the
* output suppressed by either display and under collect (Stata 17 and later). The word none stands for no option at all.
program define sp_short
    gettoken model 0 : 0
    gettoken full shorts : 0
    foreach display in on off `=cond(c(stata_version) >= 17, "collect", "")' {
        foreach form in `"`full'"' `shorts' {
            local option = cond(`"`form'"' == "none", "", `"`form'"')
            capture drop mg
            if ("`display'" == "collect") {
                collect clear
                quietly collect: xhdfe `model' `option' $SP_OPTS
            }
            else quietly xhdfe `model' `option' $SP_OPTS quietdisplay(`display')
            if (`"`form'"' == `"`full'"') sp_store A
            else {
                sp_store B
                sp_same `"`form' for `full', `display'"'
            }
        }
    }
    display `"SHORT `full' = `shorts'"'
end

sp_panel
local model "y x1 x2, absorb(id f t) vce(cluster f)"
sp_short "`model'" "groupvar(mg)" "groupv(mg)" "groupva(mg)"
sp_short "`model'" "technique(lsmr)" "tec(lsmr)" "tech(lsmr)" "none"
sp_short "`model'" "transform(cimmino)" "tra(cimmino)" "tran(cimmino)" "trans(cimmino)" "none"
sp_short "`model'" "verbose(0)" "v(0)" "ve(0)" "ver(0)" "verb(0)" "none"
sp_short "`model'" "level(90)" "l(90)" "le(90)" "lev(90)" "leve(90)"
sp_short "`model'" "level(99.9)" "le(99.9)"
sp_short "`model'" "constant" "con" "cons" "none"
sp_short "`model'" "noconstant" "nocon" "noc"
sp_short "`model'" "none" "noa" "noab" "noabs" "noabso" "noabsor" "noabsorb" "noabsorb2"
sp_short "y x1 x2, vce(cluster f)" "noabsorb" "noa" "noab" "noabs" "noabso" "noabsor" "noabsorb2" "none"
sp_short "`model'" "header" "he" "hea" "head" "heade" "none"
sp_short "`model'" "noheader" "noh" "nohe" "nohead"
sp_short "`model'" "table" "tab" "tabl" "none"
sp_short "`model'" "notable" "notab"
sp_short "`model'" "footnote" "foot" "footn" "footno" "footnot" "none"
sp_short "`model'" "nofootnote" "nofoot"
foreach model in "`model'" "y x1 i.k##i.h, absorb(id f t)" {
    sp_short "`model'" "omitted" "omit" "omitt" "omitte"
    sp_short "`model'" "noomitted" "noomit" "noomitt" "noomitte" "noomitted noomitted"
    sp_short "`model'" "emptycells" "empty" "emptyc" "emptyce" "emptycel" "emptycell"
    sp_short "`model'" "noemptycells" "noempty" "noemptyc" "noemp"
    sp_short "`model'" "fvlabel" "fvlab" "fvlabe"
    sp_short "`model'" "nofvlabel" "nofvlab" "nofvlabe"
    sp_short "`model'" "nopvalues" "nopv" "nopva" "nopval" "nopvalu" "nopvalue"
    sp_short "`model'" "lstretch" "none"
}
local model "y x1 x2, absorb(id f t) vce(cluster f) groupvar(mg)"
sp_short "`model'" "dofadjustments(firstpair)" "dof(first)" "dof(firstp)" "dof(firstpa)" "dof(firstpai)"
sp_short "`model'" "dofadjustments(pairwise)" "dof(pair)" "dof(pairw)" "dof(pairwi)" "dof(pairwis)"
sp_short "`model'" "dofadjustments(clusters)" "dof(cl)" "dof(clu)" "dof(clus)" "dof(clust)" "dof(cluste)" "dof(cluster)"
sp_short "`model'" "dofadjustments(pairwise clusters continuous)" "dof(pair cl cont)" "dof(PAIR, CLUS, CONTI)" "dof(all)" "none"
sp_short "`model'" "dofadjustments(firstpair clusters)" "dof(first clus)" "dof(cl firstp)"
sp_short "y x1 x2, absorb(id##c.z f)" "dofadjustments(continuous)" "dof(cont)" "dof(conti)" "dof(contin)" "dof(continu)" ///
    "dof(continuo)" "dof(continuou)"
* The words of dofadjustments() do change the fit in these designs, so that the comparisons above can fail.
foreach word in none firstpair pairwise clusters {
    quietly xhdfe y x1 x2, absorb(id f t) vce(cluster f) dofadjustments(`word') $SP_OPTS
    local df_a_`word' = e(df_a)
}
assert `df_a_none' > `df_a_firstpair' & `df_a_firstpair' > `df_a_pairwise' & `df_a_clusters' < `df_a_none'
sp_teams
sp_short "y x1, absorb(gt)" "group(pat)" "g(pat)" "gr(pat)" "group_(pat)" "group_i(pat)" "group_id(pat)"
sp_short "y x1, absorb(inv) group(pat)" "individual(inv)" "i(inv)" "in(inv)" "ind(inv)" "individual_(inv)" "individual_i(inv)" ///
    "individual_id(inv)"
* Replay takes the same forms.
sp_panel
quietly xhdfe y x1 i.k##i.h, absorb(id f) $SP_OPTS
foreach pair in "level(90)=le(90)" "omitted=omit" "noomitted=noomit" "emptycells=empty" "fvlabel=fvlab" "nofvlabel=nofvlab" ///
    "nopvalues=nopv" "header=he" "table=tab" "footnote=foot" "noheader notable nofootnote=nohead notab nofoot" {
    gettoken full short : pair, parse("=")
    foreach form in full short {
        local option = subinstr("``form''", "=", "", 1)
        quietly xhdfe, `option'
        sp_store `=cond("`form'" == "full", "A", "B")'
    }
    sp_same "replay, `pair'"
}
* The positive form prevails over a setting of the session, as in Stata's own display.
quietly generate double twice = 2 * x1
quietly xhdfe y x1 twice i.k##i.h, absorb(id f) $SP_OPTS
foreach pair in "showomitted (omitted) omit" "showemptycells (empty) emptyc" {
    tokenize "`pair'"
    sp_writes 1 "`2'" xhdfe, nohead nofoot
    sp_writes 0 "`2'" xhdfe, nohead nofoot no`3'
    set `1' off
    sp_writes 0 "`2'" xhdfe, nohead nofoot
    sp_writes 1 "`2'" xhdfe, nohead nofoot `3'
    set `1' on
}

* ---------------------------------------------------------------- refused
sp_panel
foreach option in noheader header notable table nofootnote footnote noabsorb omitted emptycells fvlabel lstretch nopvalues ///
    "level(90)" "groupvar(mg)" "technique(map)" "transform(cimmino)" "verbose(0)" "dofadjustments(all)" {
    sp_refused 198 xhdfe y x1 x2, absorb(id f) `option' `option'
}
foreach option in "noh he" "he noh" "noh header" "header noh" "noh noheader" "noheader noh" "noh noh" "noheader2" ///
    "noheader header" "header noheader" "notable table" "footnote nofootnote" "omitted noomitted" "noomit omit" ///
    "emptycells noempty" "noemptycells empty" "fvlabel nofvlabel" "lstretch nolstretch" "noconstant constant" "con nocon" ///
    "noabsorb noabsorb2" "res(r_) res" "le(90) level(95)" "groupv(m1) groupvar(m2)" "ver(0) v(0)" {
    sp_refused 198 xhdfe y x1 x2, absorb(id f) `option'
}
foreach option in h hh hey t ta tabel fo foo footnotes o om omi omitting e em emp empt emptycellss fv fvl fvla fvlabels ls lstretc ///
    c co conn consts noo noom noomi nofvl nofvla nop nopvals ci pv pvalues no not nofo nolst noaa noabsorb3 warnings ///
    "g_(id)" "gro_id(id)" "group_ids(id)" "te(map)" "tr(cimmino)" "techn1(map)" "vex(0)" "lvl(90)" "leveled(90)" "groupvars(m)" {
    sp_refused 198 xhdfe y x1 x2, absorb(id f) `option'
}
foreach word in firs firstpairs pai pairs c clusterss con continuouss al alls non exa nothing {
    sp_refused 198 xhdfe y x1 x2, absorb(id f) dofadjustments(`word')
}
sp_refused 198 xhdfe y x1 x2, absorb(id f) vce(olsx)
sp_refused 198 xhdfe y x1 x2, absorb(id f) vce(robustness)
sp_teams
foreach option in "group(pat) group(pat)" "group(pat) group_(pat)" "g(pat) group_id(pat)" "group(pat) individual(inv) individual(inv)" ///
    "group(pat) individual(inv) individual_(inv)" "group(pat) i(inv) i(inv)" "group(pat) i(inv) individual_i(inv)" {
    sp_refused 198 xhdfe y x1, absorb(inv) `option'
}
quietly xhdfe y x1, absorb(gt) group(pat) $SP_OPTS
foreach option in "omitted noomitted" "noheader header" "noh he" "he noh" "noh header" "noh noheader" "noheader noheader" noheader2 h omi pvalues {
    capture xhdfe, `option'
    assert _rc == 198 & "`e(cmd)'" == "xhdfe"
}

* ---------------------------------------------------------------- values
sp_panel
quietly xhdfe y x1 x2, absorb(id f) $SP_OPTS
sp_store A
foreach option in "technique(map)" "technique(lsmr)" "technique(LSQR)" `"technique("map")"' ///
    "transform(c)" "transform(k)" "transform(sym)" "transform(symmetric_kaczmarz)" "transform(RAND)" ///
    "acceleration(cg)" "acceleration(sd)" "acceleration(off)" "acceleration(conj)" "acceleration(s)" "acceleration(aitken)" ///
    "acceleration(NONE)" "preconditioner(off)" "preconditioner(n)" "preconditioner(diag)" "preconditioner(block_diagonal)" {
    quietly xhdfe y x1 x2, absorb(id f) `option' $SP_OPTS
    sp_store B
    sp_same `"`option'"'
    if (!strpos(`"`option'"', `"""')) assert strpos("`e(opt_compat_ignored)'", "`option'") > 0
}
foreach option in "aggregation(mean)" "aggregation(Average)" "aggregation(avg)" "aggregation(SUM)" "technique()" "aggregation()" {
    quietly xhdfe y x1 x2, absorb(id f) `option' $SP_OPTS
    sp_store B
    sp_same "`option'"
}
foreach option in "technique(gt)" "technique(cg)" "technique(ma)" "technique(map lsmr)" "technique(no_such)" `"technique("" xyz)"' "transform(xyz)" ///
    "transform(cimminos)" "transform(s y)" "acceleration(xyz)" "acceleration(o)" "acceleration(cgx)" "preconditioner(xyz)" ///
    "preconditioner(of)" "preconditioner(block diagonal)" "aggregation(median)" "aggregation(me)" "aggregation(mean sum)" {
    sp_refused 198 xhdfe y x1 x2, absorb(id f) `option'
}
sp_writes 1 "(note: ignored reghdfe-compat options: technique(map))" xhdfe y x1 x2, absorb(id f) tec(map) $SP_OPTS
sp_writes 1 "(note: ignored reghdfe-compat options: noabsorb)" xhdfe y x1 x2, absorb(id f) noa $SP_OPTS
sp_writes 0 "ignored reghdfe-compat options" xhdfe y x1 x2, noabsorb $SP_OPTS
sp_teams
sp_refused 198 xhdfe y x1, absorb(inv) group(pat) individual(inv) aggregation(median)
quietly xhdfe y x1, absorb(inv) group(pat) individual(inv) aggregation(Avg) $SP_OPTS
assert "`e(aggregation)'" == "Avg"

* ---------------------------------------------------------------- ssc
* sp_ssc <options> <full form> <form>...: every form of a request is one fit.
program define sp_ssc
    gettoken options 0 : 0
    gettoken full forms : 0
    quietly xhdfe y x1 x2, absorb(id f) `options' ssc(`full') $SP_OPTS
    sp_store A
    foreach form of local forms {
        quietly xhdfe y x1 x2, absorb(id f) `options' ssc(`form') $SP_OPTS
        sp_store B
        sp_same `"ssc(`form') for ssc(`full')"'
    }
    display `"SSC `full' = `forms'"'
end
sp_panel
foreach key in K.adj G.adj K.exact {
    local bare : subinstr local key "." ""
    local lower = lower("`key'")
    sp_ssc "vce(cluster t)" "`key'=0" "`key'(0)" "`key'=false" "`key'=no" "`key'(no)" "`key' = 0" "`key' ( 0 )" "`lower'=NO" ///
        "`bare'=f" "(`key'=0)" `""`key'=0""'
    sp_ssc "vce(cluster t)" "`key'=1" "`key'" "`key'(1)" "`key'=true" "`key'(yes)" "`bare'" "`key',"
}
* K.fixef changes the fit under statstyle(legacy) only.
sp_ssc "vce(cluster t) statstyle(legacy)" "K.fixef=full" "K.fixef(full)" "K.fixef=yes" "K.fixef=true" "K.fixef(YES)" "kfixef=full"
sp_ssc "vce(cluster t) statstyle(legacy)" "K.fixef=none" "K.fixef(none)" "K.fixef=no" "K.fixef=false" "K.fixef(False)" "k.fixef=NONE"
sp_ssc "vce(cluster id) statstyle(legacy)" "K.fixef=nonnested" "K.fixef(nonnested)" "K.fixef=non-nested" "K.fixef=non_nested" " "
sp_ssc "vce(cluster id t)" "G.df=min" "G.df(min)" "gdf=MIN" " "
sp_ssc "vce(cluster id t)" "G.df=conventional" "G.df(conv)" "G.df=conv"
sp_ssc "vce(cluster id t)" "K.adj=0 G.adj=0 G.df=conventional" "K.adj(0),G.adj(0),G.df(conv)" "(K.adj=no, G.adj=no) gdf=conv" "G.df=conv kadj=f gadj=f"
* A parenthesis after a key holds its value, or opens a group of further entries when it begins with a key.
sp_ssc "vce(cluster t)" "K.adj=1 G.adj=0" "K.adj (G.adj=0)" "K.adj(G.adj=0)" "K.adj ((G.adj=0))" "K.adj (G.adj(0))" "(K.adj) (G.adj=0)" "K.adj, (G.adj=0)"
sp_ssc "vce(cluster t)" "K.adj=0 G.adj=0" "K.adj(0)G.adj(0)" "K.adj=0 (G.adj=0)" "((K.adj=0) G.adj=0)" "K.adj = 0 G.adj = 0"
sp_ssc "vce(cluster t)" "K.adj=1 G.adj=1" "K.adj (G.adj)"
sp_ssc "" "t.df=5" "t.df(5)" "tdf = 5" "T.DF( 5 )"
assert A_df_r == 5
sp_ssc "vce(cluster t)" "t.df=min" "t.df(min)" "t.df=MIN"
sp_ssc "vce(cluster t)" "t.df=conventional" "t.df(conventional)"
assert A_df_r > 100
* The keys do change the fit in these designs, so that the comparisons above can fail.
foreach pair in "vce(cluster t)|K.adj=0" "vce(cluster t)|G.adj=0" "vce(cluster t) statstyle(legacy)|K.fixef=none" ///
    "vce(cluster id t)|G.df=conventional" {
    gettoken options key : pair, parse("|")
    local key = substr("`key'", 2, .)
    quietly xhdfe y x1 x2, absorb(id f) `options' $SP_OPTS
    local plain = _se[x1]
    quietly xhdfe y x1 x2, absorb(id f) `options' ssc(`key') $SP_OPTS
    if (reldif(_se[x1], `plain') < 1e-4) {
        display as error "ssc(`key') leaves the standard error of the default with `options'"
        exit 9
    }
}
foreach text in "K.fixed=none" "xyz" "0" "=0" "K.adj=" "K.adj()" "K.adj==0" "K.adj=0=1" "K.adj(0 1)" "K.adj(0,1)" "K.adj=0 1" "K.adj=2" "K.adj=maybe" ///
    "K.adj=0 K.adj=1" "K.adj=0 kadj=0" "K.adj K.adj" "K.fixef" "K.fixef=1" "K.fixef=t" "K.fixef=many" "K.adj=0 K.fixed=none" "G.df" "G.df=yes" "G.df=mim" ///
    "t.df" "t.df=yes" "t.df=abc" "t.df=1/2" "t.df=." "t.df=.a" "K.adj=0;K.exact=1" "ka.dj=0" "K.adj.=0" ///
    "K.adj=0()" "K.adj=0 ()" "()" "( )" "(())" "(,)" "() K.adj=0" "(K.adj=0)()" "K.adj(0)()" "K.adj ( )" "K.adj((0))" "K.adj=(0)" "(K.adj)=0" ///
    "K.adj=0 (K.adj=0)" "K.adj (K.adj=0)" "K.fixef (G.adj=0)" `""(K.adj=0""' `""K.adj=0)""' `""K.adj(0""' {
    sp_refused 198 xhdfe y x1 x2, absorb(id f) vce(cluster t) ssc(`text')
}
* The first-stage regressions read the same text.
quietly xhdfe y x1 xe, absorb(id f) endogenous(xe) instruments(iv1 iv2) vce(cluster t) ffirst ssc(K.adj=0 G.adj=0) $SP_OPTS
matrix first_equal = e(first)
quietly xhdfe y x1 xe, absorb(id f) endogenous(xe) instruments(iv1 iv2) vce(cluster t) ffirst ssc(K.adj(0) G.adj(no)) $SP_OPTS
assert mreldif(first_equal, e(first)) == 0

* ---------------------------------------------------------------- tdf
* sp_tdf <options> <request> <expected df_r, . for the normal>: b, V and the statistics that use no degrees of freedom of t are
* those of the fit without the request, bit for bit; the critical value and e(p) follow it.
program define sp_tdf
    args options request expected
    quietly xhdfe y x1 x2, `options' $SP_OPTS
    matrix b0 = e(b)
    matrix V0 = e(V)
    foreach s in N rss rmse r2 r2_a df_m df_a N_clust F {
        scalar plain_`s' = e(`s')
    }
    quietly xhdfe y x1 x2, `options' ssc(`request') $SP_OPTS
    matrix T = r(table)
    mata: st_local("same", strofreal(st_matrix("b0") == st_matrix("e(b)") & st_matrix("V0") == st_matrix("e(V)")))
    local critical = cond(missing(`expected'), invnormal(.975), invttail(`expected', .025))
    foreach s in N rss rmse r2 r2_a df_m df_a N_clust {
        if (scalar(plain_`s') != e(`s')) local same 0
    }
    if (missing(`expected')) local same = `same' & missing(e(F)) & missing(e(p))
    else local same = `same' & e(F) == scalar(plain_F) & reldif(e(p), Ftail(e(df_m), `expected', e(F))) < 1e-12
    if (!`same' | e(df_r) != `expected' | reldif(T[8,1], `critical') > 1e-12) {
        display as error "`options' ssc(`request'): df_r=" e(df_r) ", critical value " T[8,1] ", the rest `same'; expected `expected' and `critical'"
        exit 9
    }
    display "TDF `options' ssc(`request') df_r=" e(df_r)
end
sp_panel
foreach options in "absorb(id f) vce(cluster id)" "absorb(id f) vce(cluster id t)" "noabsorb vce(cluster f)" "absorb(id f) vce(cluster id) statstyle(legacy)" ///
    "absorb(id f)" "absorb(id f) vce(robust)" {
    quietly xhdfe y x1 x2, `options' $SP_OPTS
    local default = e(df_r)
    sp_tdf "`options'" "t.df=12" 12
    sp_tdf "`options'" "t.df(2.5)" 2.5
    sp_tdf "`options'" "t.df=1000" 1000
    sp_tdf "`options'" "t.df=inf" .
    * Zero and negative numbers ask for nothing.
    sp_tdf "`options'" "t.df=0" `default'
    sp_tdf "`options'" "t.df=-3" `default'
}
quietly xhdfe y x1 x2, absorb(id f) vce(cluster id) $SP_OPTS
sp_tdf "absorb(id f) vce(cluster id)" "t.df=min" `=e(N_clust) - 1'
sp_tdf "absorb(id f) vce(cluster id)" "t.df=conventional" `=e(df_r_unadj)'
* The first-stage tests read the request too.
quietly xhdfe y x1 xe, absorb(id f) endogenous(xe) instruments(iv1 iv2) vce(cluster id) ffirst ssc(t.df=12) $SP_OPTS
matrix first = e(first)
assert first[4,1] == 12 & reldif(first[5,1], Ftail(first[3,1], 12, first[2,1])) < 1e-12
* The header shows the degrees of freedom of the inference, whole or not; whole ones look the same asked for or not.
foreach options in "absorb(id f) vce(cluster id)" "noabsorb vce(cluster id)" {
    local fit xhdfe y x1 x2, `options' $SP_OPTS
    sp_writes 1 "F(   2,     2.5)" `fit' ssc(t.df=2.5)
    sp_writes 1 "F(   2,      12)" `fit' ssc(t.df=12)
    quietly `fit'
    sp_text 1 "`fit'" "`fit' ssc(t.df=`e(df_r)')"
}
* sp_first <request> <statistic> <df2 as shown> <endogenous>: each column of e(first) has the test that follows that first stage
* itself, and the table names it.
program define sp_first
    args request statistic shown endogenous
    local model absorb(id f) vce(cluster id) ssc(`request') $SP_OPTS
    capture matrix drop direct
    foreach variable of local endogenous {
        quietly xhdfe `variable' x1 iv1 iv2, `model'
        quietly testparm iv1 iv2
        matrix column = (r(F) \ r(df) \ r(df_r) \ r(p))
        if ("`statistic'" == "chi2") matrix column = column \ r(chi2)
        matrix direct = (nullmat(direct), column)
    }
    quietly xhdfe y x1 `endogenous', endogenous(`endogenous') instruments(iv1 iv2) `model' ffirst
    matrix first = e(first)
    local rows : rownames first
    local columns : colnames first
    local expected = "pr2 F df df_r pvalue" + cond("`statistic'" == "chi2", " chi2", "")
    local same = "`rows'" == "`expected'" & "`columns'" == "`endogenous'"
    forvalues j = 1/`=colsof(direct)' {
        if (missing(first["pvalue", `j'], first["`statistic'", `j'])) local same 0
        forvalues i = 1/`=rowsof(direct)' {
            if (reldif(first[`i' + 1, `j'], direct[`i', `j']) > 1e-10) local same 0
        }
    }
    if (!`same') {
        display as error "ssc(`request'): e(first) differs from the test after the first stage"
        matrix list first
        matrix list direct
        exit 9
    }
    foreach replay in "estat firststage" "xhdfe, ffirst noheader notable nofootnote" {
        sp_writes 1 "Prob > `statistic'" `replay'
        sp_writes 0 "Prob > `=cond("`statistic'" == "F", "chi2", "F")'" `replay'
        sp_writes 1 "`shown'" `replay'
    }
    display "TDF first stage ssc(`request'), `endogenous': `statistic'"
end
sp_first "t.df=2.5" F "      2.5    " "xe"
sp_first "t.df=12" F "       12    " "xe"
sp_first "t.df=inf" chi2 "Prob > chi2" "xe"
sp_first "t.df=12" F "Each F-test assesses" "xe x2"
sp_first "t.df=inf" chi2 "Each chi-squared test assesses" "xe x2"
* The help names the one case that leaves the number out, while there is one: importance weights with the conventional variance.
generate byte one = 1
quietly xhdfe y x1 [iw=one], absorb(id f) vce(robust) ssc(t.df=12) $SP_OPTS
assert e(df_r) == 12
quietly xhdfe y x1 [iw=one], absorb(id f) ssc(t.df=12) $SP_OPTS
local used = e(df_r) == 12
quietly findfile xhdfe.sthlp
mata: st_local("told", strofreal(any(strpos(cat(st_global("r(fn)")), "exception: with {cmd:iweight}s and {cmd:vce(unadjusted)} the number"))))
assert `used' | `told'
* A saturated model keeps its own degrees of freedom.
clear
set seed 20261227
quietly set obs 12
generate byte id = ceil(_n / 2)
generate byte cl = 1 + mod(_n, 5)
forvalues j = 1/7 {
    generate double x`j' = rnormal()
}
generate double y = rnormal()
quietly xhdfe y x*, absorb(id) vce(cluster cl) ssc(t.df=12) $SP_OPTS
assert e(saturated) == 1 & e(df_r) == 0

* ---------------------------------------------------------------- quotes
* sp_quotes <model> <options> <options with quotes>...: one fit, bit for bit.
program define sp_quotes
    gettoken model 0 : 0
    gettoken plain quoted : 0
    foreach form in `"`plain'"' `quoted' {
        foreach name in mg own* __hdfe* {
            capture drop `name'
        }
        quietly xhdfe `model', `form' $SP_OPTS
        * What is typed is what e(cmdline) keeps.
        mata: st_local("kept", strofreal(strpos(st_global("e(cmdline)"), st_local("form")) > 0))
        local saved
        foreach name of varlist _all {
            if (!inlist(substr("`name'", 1, 3), "own", "__h")) continue
            quietly summarize `name'
            local saved `"`saved' `name' `: display %21x r(sum)' `: display %21x r(max)'"'
        }
        local told `"`e(absvars)' | `e(vce)' | `e(clustvar)' | `e(opt_compat_ignored)' | `e(opt_settings)' |`saved'"'
        if (`"`form'"' == `"`plain'"') {
            sp_store A
            local told_plain `"`told'"'
            continue
        }
        sp_store B
        sp_same `"`form' for `plain'"'
        if (!`kept' | `"`told'"' != `"`told_plain'"') {
            display as error `"`form': kept=`kept' [`told'] where `plain' gives [`told_plain']"'
            exit 9
        }
    }
    display `"QUOTES `plain' = `quoted'"'
end
sp_panel
local model "y x1 x2"
sp_quotes "`model'" "absorb(id)" `"absorb("id")"' `"a("id")"' `"ab("id")"' `"absorb(`"id"')"' `"absorb(`"`"id"'"')"'
sp_quotes "`model'" "noabsorb absorb(id)" `"noabsorb absorb("id")"'
sp_quotes "`model'" "absorb(id f)" `"absorb("id f")"' `"absorb(`"id f"')"' `"absorb("id" "f")"' `"absorb("id" f)"' `"absorb(id "f")"' `"absorb(" id  f ")"' `"abs("i.id i.f")"'
sp_quotes "`model'" "absorb(id f, savefe)" `"absorb("id f, savefe")"' `"absorb("id f", savefe)"' `"absorb("id" "f", "savefe")"'
sp_quotes "`model'" "absorb(own1=id own2=f)" `"absorb("own1=id own2=f")"' `"absorb("own1"=id own2 = "f")"'
sp_quotes "y x1" "absorb(id##c.(x2 z) f)" `"absorb("id##c.(x2 z) f")"' `"absorb("id##c.(x2 z)" "f")"'
sp_quotes "`model'" "absorb(k#h)" `"absorb("k#h")"'
sp_quotes "`model'" "absorb(id f) vce(robust)" `"absorb(id f) vce("robust")"' `"absorb(id f) vce(`"r"')"'
sp_quotes "`model'" "absorb(id f) vce(cluster f)" `"absorb(id f) vce("cluster f")"' `"absorb(id f) vce(cluster "f")"' `"absorb(id f) vce("cluster" f)"' ///
    `"absorb(id f) vce(`"cluster f"')"' `"absorb(id f) cluster("f")"' `"absorb(id f) cl("f")"'
sp_quotes "`model'" "absorb(id f) vce(cluster t f)" `"absorb(id f) vce("cluster t f")"' `"absorb(id f) vce(cluster "t" "f")"' `"absorb(id f) vce(cluster "t f")"' `"absorb(id f) cluster("t f")"'
sp_quotes "`model'" "absorb(id f) vce(cluster t#f)" `"absorb(id f) vce(cluster "t#f")"' `"absorb(id f) vce("cluster t#f")"'
foreach words in none firstpair "pairwise clusters" "pair cl" {
    sp_quotes "`model'" "absorb(id f t) vce(cluster f) dofadjustments(`words')" `"absorb(id f t) vce(cluster f) dofadjustments("`words'")"' `"absorb(id f t) vce(cluster f) dof(`"`words'"')"'
}
sp_quotes "`model'" "absorb(id f t) dofadjustments(pairwise clusters)" `"absorb(id f t) dofadjustments("pairwise" "clusters")"'
foreach option in technique(lsmr) transform(sym) acceleration(cg) preconditioner(none) "parallel(2, cores(2))" "optsettings(cluster_view(off) sparse_rank(off))" "ssc(K.adj=0 G.adj=0)" ///
    statstyle(legacy) residuals(own1) groupvar(mg) savefes(own) {
    gettoken name value : option, parse("(")
    local value = substr("`value'", 2, strlen("`value'") - 2)
    sp_quotes "`model'" "absorb(id f) vce(cluster t) `option'" `"absorb(id f) vce(cluster t) `name'("`value'")"' `"absorb(id f) vce(cluster t) `name'(`"`value'"')"'
}
* parallel() leaves a note and a record of what was typed, also when quotes remain inside.
quietly xhdfe y x1 x2, absorb(id f) $SP_OPTS
sp_store A
foreach text in "2, cores(2)" `""2", cores(2)"' `"2, tmp_path("/tmp/a path")"' {
    quietly xhdfe y x1 x2, absorb(id f) parallel(`text') $SP_OPTS
    sp_store B
    sp_same `"parallel(`text')"'
    mata: st_local("same", strofreal(st_global("e(opt_compat_ignored)") == "parallel(" + st_local("text") + ")"))
    assert `same'
    sp_writes 1 `"(note: ignored reghdfe-compat options: parallel(`text'))"' xhdfe y x1 x2, absorb(id f) parallel(`text') $SP_OPTS
}
* Quotes that belong to a setting stay: here a path with a space.
capture erase "sp cache file.bin"
quietly xhdfe y x1 x2, absorb(id f) optsettings(fe_structure_cache("sp cache file.bin")) $SP_OPTS
confirm file "sp cache file.bin"
erase "sp cache file.bin"
* The formats show in the table, of the estimation and of replay.
quietly xhdfe y x1 x2, absorb(id f) $SP_OPTS
foreach command in "xhdfe y x1 x2, absorb(id f) $SP_OPTS" "xhdfe," {
    foreach option in "cformat(%9.2f)" "pformat(%5.2f)" "sformat(%8.3f)" {
        gettoken name value : option, parse("(")
        local value = substr("`value'", 2, strlen("`value'") - 2)
        sp_text 0 "`command'" "`command' `option'"
        sp_text 1 "`command' `option'" `"`command' `name'("`value'")"'
        sp_text 1 "`command' `option'" `"`command' `name'(`"`value'"')"'
    }
    sp_text 1 "`command' fvwrapon(word)" `"`command' fvwrapon("word")"'
}
sp_quotes "`model'" "absorb(id) tolerance(1e-9)" `"absorb(id) tolerance("1e-9")"'
* A mark inside a word, an unknown value and quotes around level() or maxiter() are errors, and e() stays empty.
foreach option in `"absorb("id"#"f")"' `"absorb(id#"f")"' `"absorb(own1="id" f)"' `"absorb(i."id")"' `"absorb(id##c."z")"' `"absorb(id) vce(cluster "id"#"f")"' `"absorb(id) vce(clu"ster" f)"' ///
    `"absorb(id) cluster("id"#"f")"' `"absorb(id f) dofadjustments(pair"wise")"' `"absorb(id) technique(ls"mr")"' `"absorb(id) cformat(%9."2f")"' ///
    `"absorb(id) vce("no_such")"' `"absorb(id) vce("cluster")"' `"absorb(id) vce("robust") cluster("f")"' `"absorb(id f) dofadjustments("no_such")"' `"absorb(id) technique("no_such")"' ///
    `"absorb(id) transform("no_such")"' `"absorb(id) acceleration("no_such")"' `"absorb(id) preconditioner("no_such")"' `"absorb(id) optsettings("no_such(1)")"' `"absorb(id) ssc("no_such")"' ///
    `"absorb("id, no_such")"' `"absorb(id) level("90")"' `"absorb(id) maxiter("50")"' {
    sp_refused 198 xhdfe y x1 x2, `option'
}
foreach option in `"absorb("no_such")"' `"absorb("id no_such")"' `"absorb(id) vce(cluster "no_such")"' `"absorb(id) cluster("no_such")"' {
    sp_refused 111 xhdfe y x1 x2, `option'
}
sp_refused 7 xhdfe y x1 x2, absorb(id) cformat("%no_such")
quietly xhdfe y x1 x2, absorb(id) $SP_OPTS
foreach option in `"cformat(%9."2f")"' `"level("90")"' {
    capture xhdfe, `option'
    assert _rc == 198 & "`e(cmd)'" == "xhdfe"
}
* The resident route reads a value in quotes as the same value without them: here in cases that it hands to the conventional
* estimator for a reason of their own, before it needs a device.
program define sp_route
    gettoken reason 0 : 0
    local rgpu_fallback
    capture noisily xhdfe_rgpu :xhdfeupload: y x1 x2, `0'
    if (_rc | "`rgpu_fallback'" != "`reason'") {
        display as error `"rc=`=_rc', [`rgpu_fallback'] where `reason' is expected: `0'"'
        exit 9
    }
end
foreach form in "a(id, savefe)" `"a("id, savefe")"' `"ab("id, savefe")"' `"absorb("id, savefe")"' `"absorb("id", savefe)"' {
    sp_route absorb-specification `form'
}
foreach form in "absorb(id) vce(dkraay)" `"absorb("id") vce("dkraay")"' `"a("id") vce("dkraay") cformat("%9.2f")"' `"absorb(id) vce(dkraay) optsettings("cluster_view(off)")"' {
    sp_route variance-estimator `form'
}
foreach form in "absorb(id) vce(cluster id f)" `"absorb(id) vce("cluster id f")"' `"absorb(id) vce(cluster "id" "f")"' `"absorb("id") cluster("id f")"' {
    sp_route cluster-specification `form'
}

* ---------------------------------------------------------------- names
* sp_names <terms> <the same terms with names> <columns>: with savefe, the call with names saves the columns of the call without
* them, bit for bit and in the same order, each under the name given or under the automatic one, whose number counts every effect.
program define sp_names
    args plain named columns
    foreach old in "p_*" "efe*" "__hdfe*" "A_*" "B_*" {
        capture drop `old'
    }
    foreach side in plain named {
        unab before : _all
        quietly xhdfe y x1, absorb(``side'', savefe) $SP_OPTS
        unab after : _all
        local new : list after - before
        if ("`side'" == "named") continue
        local j 0
        foreach column of local new {
            local ++j
            rename `column' p_`j'
        }
        sp_store A
    }
    sp_store B
    sp_same "absorb(`named', savefe)"
    if ("`new'" != "`columns'") {
        display as error "absorb(`named', savefe) saves `new' where `columns' are expected"
        exit 9
    }
    local j 0
    foreach column of local new {
        local ++j
        quietly count if `column' != p_`j'
        local automatic = cond(substr("`column'", 1, 3) == "efe", "", "1")
        if (r(N) | "`: type `column''" != "double" | "`: variable label `column''" != "`: variable label p_`j''" | ///
            ("`named'" != "__hdfe1__=id f" & "`: char `column'[xhdfe_auto_fe]'" != "`automatic'")) {
            display as error "absorb(`named', savefe): `column' is not column `j' of absorb(`plain', savefe)"
            exit 9
        }
    }
    display "NAMES absorb(`named', savefe) = `columns'"
end
sp_panel
sp_names "id f" "efe1=id f" "efe1 __hdfe2__"
sp_names "id f" "id efe2=f" "__hdfe1__ efe2"
sp_names "id f" "efe1=id efe2=f" "efe1 efe2"
sp_names "id f" "__hdfe1__=id f" "__hdfe1__ __hdfe2__"
sp_names "id##c.(x2 z)" "efe1=id##c.(x2 z)" "efe1 efe1Slope1 efe1Slope2"
sp_names "f id##c.z t" "f efe1=id##c.z t" "__hdfe1__ efe1 efe1Slope1 __hdfe3__"
sp_names "id#c.z f" "efe1=id#c.z f" "efe1Slope1 __hdfe2__"
sp_names "id##c.x2 f#c.z" "efe1=id##c.x2 f#c.z" "efe1 efe1Slope1 __hdfe2__Slope1"
sp_names "k#h sid" "efe1=k#h sid" "efe1 __hdfe2__"
local long = substr("efe" + 4 * "123456789_", 1, 32)
sp_names "id f" "`long'=id f" "`long' __hdfe2__"
local long = substr("`long'", 1, 26)
sp_names "id##c.z f" "`long'=id##c.z f" "`long' `long'Slope1 __hdfe2__"
* The limit is 32 characters, not bytes, for the whole name of the column: here 28, 31 and, with Slope1, 32 characters in more bytes.
foreach name in efeito_da_região_çãõáéíóú_ab efeito_da_região_çãõáéíóú_abcde {
    assert ustrlen("`name'") <= 32 & strlen("`name'") > 32
    sp_names "id f" "`name'=id f" "`name' __hdfe2__"
    capture drop efe*
    quietly xhdfe y x1, absorb(`name'=id f) $SP_OPTS
    assert `name' == p_1
}
local accents efeito_região_çãõ_abcdefgh
assert ustrlen("`accents'Slope1") == 32 & strlen("`accents'Slope1") > 32
sp_names "id##c.z f" "`accents'=id##c.z f" "`accents' `accents'Slope1 __hdfe2__"
* The names given follow the rules of the calls without savefe: new, unless replace is there.
drop efe* p_* __hdfe*
quietly xhdfe y x1, absorb(efe1=id f, savefe) $SP_OPTS
rename (efe1 __hdfe2__) (p_1 p_2)
generate byte efe1 = 7
sp_refused 110 xhdfe y x1, absorb(efe1=id f, savefe)
assert efe1 == 7
forvalues i = 1/2 {
    quietly xhdfe y x1, absorb(efe1=id f, savefe replace) $SP_OPTS
    assert efe1 == p_1 & __hdfe2__ == p_2
}
* All the names are checked before any variable is created, emptied or dropped: a refused call leaves the data as they were, with
* the outputs of the earlier fit.
drop efe* p_* __hdfe*
foreach outputs in none earlier {
    if ("`outputs'" == "earlier") quietly xhdfe y x1 if g > 1, absorb(id f, savefe) residuals(kept) $SP_OPTS
    quietly datasignature
    local signature `r(datasignature)'
    foreach terms in "__hdfe2__=id f, savefe" "id __hdfe1__=f, savefe" "__hdfe2__=id f, savefe replace" "__hdfe1__Slope1=f id##c.z __hdfe2__Slope1=t, savefe replace" {
        sp_refused 110 xhdfe y x1, absorb(`terms')
        quietly datasignature
        assert "`r(datasignature)'" == "`signature'"
    }
}
foreach case in "110 absorb(efe=id efe=f, savefe)" "110 absorb(efe=id efe=f)" "110 absorb(efe=id efe=f, replace)" ///
    "110 absorb(efe=id##c.z efeSlope1=f, savefe)" "110 absorb(efeSlope1=f efe=id##c.z, savefe replace)" "110 absorb(efe=id f, savefe) residuals(efe)" "110 absorb(efe=id f, savefe replace) residuals(efe)" ///
    "110 absorb(efe=id f, replace) groupvar(efe)" "110 absorb(kept=id f, savefe)" "198 absorb(x1=id f, savefe replace)" "198 absorb(`long'1=id##c.z f, savefe)" "198 absorb(`long'1=id#c.z f, savefe)" ///
    "198 absorb(`accents'i=id##c.z f, savefe)" "198 absorb(`accents'i=id#c.z f)" "198 absorb(`accents'ijklmno=id f, savefe)" ///
    "198 absorb(1efe=id f, savefe)" "198 absorb(efe=id f, savefe) savefes(own)" {
    gettoken expected options : case
    sp_refused `expected' xhdfe y x1, `options'
    quietly datasignature
    assert "`r(datasignature)'" == "`signature'"
}
* A call that fails later leaves none of its columns, whatever their names.
sp_refused 498 xhdfe y x1, absorb(efe=id f, savefe) maxiter(1) absorptionmethod(gauss-seidel)
capture unab left : efe* __hdfe2__
assert _rc == 111

* ---------------------------------------------------------------- groups
sp_panel
foreach dof in none clusters continuous "clusters continuous" "cl" "cont" {
    foreach design in "absorb(id f)" "absorb(id f t) vce(cluster f)" "absorb(id)" {
        quietly xhdfe y x1 x2, `design' dofadjustments(`dof') $SP_OPTS
        sp_store A
        capture drop mg
        sp_writes 1 "(note: groupvar(mg) not created: dofadjustments(" xhdfe y x1 x2, `design' dofadjustments(`dof') groupvar(mg) $SP_OPTS
        capture confirm variable mg, exact
        assert _rc == 111
        quietly xhdfe y x1 x2, `design' dofadjustments(`dof') groupvar(mg) $SP_OPTS
        sp_store B
        sp_same "`design' dofadjustments(`dof') groupvar(mg)"
        sp_writes 0 "missing values generated" xhdfe y x1 x2, `design' dofadjustments(`dof') groupvar(mg) $SP_OPTS
    }
}
* An existing variable of that name is neither touched nor in the way, as in reghdfe; with a mobility method it is an error.
quietly generate double mg = row
quietly xhdfe y x1 x2, absorb(id f) dofadjustments(none) groupvar(mg) $SP_OPTS
assert mg == row & "`: type mg'" == "double"
sp_refused 110 xhdfe y x1 x2, absorb(id f) dofadjustments(firstpair) groupvar(mg)
drop mg
foreach dof in "" "dofadjustments(firstp)" "dofadjustments(pair cl)" "dofadjustments(all)" {
    capture drop mg
    quietly xhdfe y x1 x2, absorb(id f) `dof' groupvar(mg) $SP_OPTS
    quietly count if missing(mg) & e(sample)
    assert r(N) == 0
}

* ---------------------------------------------------------------- display
sp_panel
quietly xhdfe y x1 x2, absorb(id) $SP_OPTS
sp_writes 1 "Absorbing 1 HDFE group " xhdfe
sp_writes 0 "group(s)" xhdfe
sp_writes 0 "HDFE groups" xhdfe
assert "`e(title2)'" == "Absorbing 1 HDFE group"
quietly xhdfe y x1 x2, absorb(id f t) $SP_OPTS
sp_writes 1 "Absorbing 3 HDFE groups " xhdfe
sp_writes 0 "group(s)" xhdfe
* The resident route posts no e(title2).
program define sp_drop_title, eclass
    ereturn local title2
end
sp_drop_title
sp_writes 1 "Absorbing 3 HDFE groups " xhdfe
sp_writes 1 "Absorbing 1 HDFE group" xhdfe y, absorb(id) $SP_OPTS

* e(F): always in e(scalars), missing without regressors, with all of them collinear with the effects or with two clusters for
* two regressors, and as before when it can be computed.
generate double xid = sin(id)
foreach fit in "y, absorb(id)" "y xid, absorb(id)" "y, noabsorb" "y x1 x2 if f < 3, absorb(id) vce(cluster f)" "y x1 x2, absorb(id)" {
    quietly xhdfe `fit' $SP_OPTS
    local scalars : e(scalars)
    local computed = "`fit'" == "y x1 x2, absorb(id)"
    assert `: list posof "F" in scalars' > 0 & missing(e(F)) == !`computed'
    assert (`: list posof "p" in scalars' > 0) == `computed'
    display "E_F `fit': F=" e(F)
}

display "REGHDFE_SYNTAX_PARITY_CONTRACT PASS"
