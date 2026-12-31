* The syntax of xfepout (corrections of 27dec2026). Synthetic data; no other package is needed.
*   results   if e(sample), if y > e(rmse), if y > _b[x1]*x1: the earlier results are there while the sample is marked, with
*             generate() and with clear, and nothing of them is left in the new e(); a call that fails leaves e() empty, no
*             output of its own and the variables of earlier calls as they were
*   quotes    a value in quotes is the value, or it is an error
* XHDFE_STATA_ADOPATH names the folder of the package and TEST_THREADS the threads (default 4).
version 16
clear all
set more off
set linesize 200
local adopath : env XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xfepout
local threads : environment TEST_THREADS
if ("`threads'" == "") local threads 4
global XP_OPTS numthreads(`threads')

* ---------------------------------------------------------------- tools
program define xp_empty
    local left `: e(scalars)' `: e(macros)' `: e(matrices)' `: e(functions)'
    if ("`left'" != "") {
        display as error "e() is not empty: `left'"
        exit 9
    }
end

* All of e() as text, the numbers in full, without the command typed and the counts of workers observed. An e() that still
* holds something of an earlier estimation has other names.
program define xp_results
    args side
    local all
    foreach name in `: e(scalars)' {
        if (!inlist("`name'", "threads_used", "parallel_workers_active")) local all "`all' `name'=`: display %21x e(`name')'"
    }
    foreach name in `: e(macros)' {
        if ("`name'" != "cmdline") local all `"`all' `name'=[`e(`name')']"'
    }
    global XP_`side' `"`all' | `: e(matrices)' | `: e(functions)'"'
end

program define xp_same
    args what
    if (`"$XP_A"' == `"$XP_B"') exit
    display as error `"`what': e() differs"'
    display as error `"$XP_A"'
    display as error `"$XP_B"'
    exit 9
end

* sid is a string identifier; fc has missing values and is nested in id, so that a cluster variable that is not read shows in
* the rows and in the degrees of freedom.
program define xp_panel
    clear
    set seed 20261227
    quietly set obs 900
    generate int id = 1 + mod(_n, 45)
    generate int f = 1 + floor(8 * runiform())
    generate int t = 1 + mod(floor(_n / 45), 20)
    generate str4 sid = "w" + string(id)
    generate byte g = 1 + mod(_n, 3)
    generate int fc = cond(mod(_n, 9) == 0, ., 1 + mod(id, 9))
    generate double x1 = rnormal() + sin(id)
    generate double x2 = rnormal() + .3 * cos(f)
    generate double w = exp(.5 * rnormal())
    generate double y = .5 * x1 - .3 * x2 + sin(id) + cos(f) + .1 * t + rnormal()
end

* ---------------------------------------------------------------- results
* The call under the condition is the call under a marker of the same rows made before the command.
program define xp_condition
    args condition weight options
    if (`"`options'"' == "") local options "absorb(id f)"
    xp_panel
    quietly regress y x1 x2 if g == 1
    quietly generate byte marker = `condition'
    quietly count if marker
    if (r(N) == 0 | r(N) == _N) {
        display as error `"the condition `condition' selects `r(N)' rows: nothing to compare"'
        exit 9
    }
    local rows = r(N)
    quietly xfepout y x1 x2 if `condition' `weight', `options' generate(a_) sample(sa) $XP_OPTS
    xp_results A
    local n = e(N)
    quietly regress y x1 x2 if g == 1
    quietly xfepout y x1 x2 `weight' if marker, `options' generate(b_) sample(sb) $XP_OPTS
    xp_results B
    xp_same `"if `condition' `weight', `options' generate()"'
    foreach v in y x1 x2 {
        assert a_`v' == b_`v'
    }
    assert sa == sb
    * With clear the data become the result.
    local marker marker
    foreach side in condition marker {
        xp_panel
        quietly regress y x1 x2 if g == 1
        quietly generate byte marker = `condition'
        quietly xfepout y x1 x2 `weight' if ``side'', `options' clear keepvars(g t) $XP_OPTS
        xp_results `=cond("`side'" == "condition", "A", "B")'
        assert _N == `n' & e(N) == `n'
        if ("`side'" == "condition") {
            tempfile result
            quietly save `"`result'"'
        }
        else cf _all using `"`result'"'
    }
    xp_same `"if `condition' `weight', `options' clear"'
    display `"RESULTS N=`n' of `rows' rows: if `condition' `weight', `options'"'
end
foreach condition in "e(sample)" "!e( sample )" "e(sample) | x1 > 1" "y > e(rmse)" "y > _b[x1]*x1" "abs(x2) > 5*_se[x1]" "y > [#1]x1*x2" ///
    "has_eprop(V) & g > 1" "x1[_n-1] < e(rmse)" `"sid != "[w=1" & y > _b[x1]*x1"' `"sid != "w1" & e(sample)"' {
    xp_condition `"`condition'"'
}
foreach weight in "[aw=w]" "[pw = w]" "[aw=(w)]" {
    xp_condition "y > _b[x1]*x1" "`weight'"
}
xp_condition "e(sample)" "" "absorb(sid f#t) clustervars(fc)"
xp_condition "e(sample)" "" "absorb(id) dofadjustments(none) clustervars(id)"

* A call that fails: e() is empty, the call leaves no output, and those of an earlier call keep their values.
xp_panel
quietly xfepout y x1, absorb(id f) generate(old_) sample(old_s) $XP_OPTS
quietly datasignature
local before `r(datasignature)'
foreach condition in "" "if g > 1" "if e(sample)" "if y > _b[x1]*x1" {
    foreach case in "198 absorb(id f) generate(n_) no_such_option" "111 absorb(id no_such) generate(n_)" "198 absorb(id##c.x2) generate(n_)" "198 absorb(id f)" ///
        "110 absorb(id f) generate(old_)" "110 absorb(id f) generate(n_) sample(old_s)" "198 absorb(id f) generate(n_) clustervars(c.x2)" ///
        "198 absorb(id f) generate(n_) absorptionmethod(no_such)" "198 absorb(id f) generate(n_) dofadjustments(no_such)" {
        gettoken expected options : case
        quietly regress y x1 if g == 1
        capture noisily xfepout y x1 `condition', `options' $XP_OPTS
        local rc = _rc
        xp_empty
        quietly datasignature
        if (`rc' != `expected' | "`r(datasignature)'" != "`before'") {
            display as error "rc=`rc' where `expected' is expected, or the data changed: `condition', `options'"
            exit 9
        }
        display "REFUSED rc=`rc' `condition', `options'"
    }
}
quietly regress y x1 if g == 1
capture noisily xfepout y x1 if e(sample) & g == 2, absorb(id f) generate(n_) $XP_OPTS
assert _rc == 2000
xp_empty
* Break while the earlier results are dropped. It cannot be pressed in batch mode: in a copy of the command's own program, the line
* that drops them stops with the return code of Break instead. The copy must still leave e() empty and stop with that code.
mata:
void xp_break_copy(string scalar from, string scalar to)
{
    string colvector lines
    real colvector at
    real scalar i, fh

    lines = cat(from)
    lines = lines[|selectindex(lines :== "program define xfepout, eclass sortpreserve")[1] \ selectindex(lines :== "end")[1]|]
    at = selectindex(strtrim(lines) :== "if (!" + char(96) + "reads_results') ereturn clear")
    if (rows(at) != 1) _error(3498, "the line that drops the earlier results is not there once")
    lines[1] = "program define xp_xfepout, eclass sortpreserve"
    lines[at] = "error 1"
    fh = fopen(to, "w")
    for (i = 1; i <= rows(lines); i++) fput(fh, lines[i])
    fclose(fh)
}
end
quietly findfile xfepout.ado
tempfile copy
mata: xp_break_copy(st_global("r(fn)"), st_local("copy"))
run `"`copy'"'
quietly regress y x1 if g == 1
capture noisily xp_xfepout y x1, absorb(id f) generate(n_)
assert _rc == 1
xp_empty
* A command of 255,000 characters: a line of Stata has no room for three copies of it.
mata: st_local("many", invtokens(J(1, 15000, "no_such_variable")))
quietly regress y x1 if g == 1
capture xfepout y `many' if e(sample), absorb(id f) generate(n_)
assert _rc == 111
xp_empty
* A call without a condition starts from an empty e() as well, and replay is no new call.
quietly regress y x1
quietly xfepout y x1, absorb(id) generate(n_) $XP_OPTS
assert "`: e(matrices)'" == "" & "`: e(functions)'" == "" & missing(e(rmse)) & "`e(cmd)'" == "xfepout"
quietly regress y x1
capture xfepout
assert _rc == 301 & "`e(cmd)'" == "regress"

* ---------------------------------------------------------------- quotes
* xp_quotes <options> <options with quotes>...: one result, bit for bit. A trailing space in a path would show as another file.
program define xp_quotes
    gettoken plain quoted : 0
    foreach form in `"`plain'"' `quoted' {
        xp_panel
        capture erase "xp cache file.bin"
        quietly xfepout y x1 x2, `form' $XP_OPTS
        mata: st_local("kept", strofreal(strpos(st_global("e(cmdline)"), st_local("form")) > 0))
        capture confirm file "xp cache file.bin"
        local wrote = !_rc
        local side = cond(`"`form'"' == `"`plain'"', "A", "B")
        xp_results `side'
        global XP_`side' `"${XP_`side'} file=`wrote'"'
        if ("`side'" == "A") {
            tempfile result
            quietly save `"`result'"'
            continue
        }
        cf _all using `"`result'"'
        xp_same `"`form' for `plain'"'
        assert `kept'
    }
    capture erase "xp cache file.bin"
    display `"QUOTES `plain' = `quoted'"'
end
xp_quotes "generate(r_) absorb(id)" `"generate(r_) absorb("id")"' `"generate(r_) absorb(`"id"')"' `"generate(r_) a("id")"' `"generate(r_) absorb(`"`"id"'"')"'
xp_quotes "generate(r_) absorb(id f)" `"generate(r_) absorb("id f")"' `"generate(r_) absorb("id" "f")"' `"generate(r_) absorb(id "f")"' `"generate(r_) abs("i.id  i.f")"'
xp_quotes "generate(r_) absorb(id f#t)" `"generate(r_) absorb("id f#t")"' `"generate(r_) absorb("id" "f#t")"'
xp_quotes "generate(r_) absorb(id f) clustervars(fc)" `"generate(r_) absorb("id f") clustervars("fc")"' `"generate(r_) absorb(id f) cl("fc")"' ///
    `"generate(r_) absorb(id f) cluster(`"fc"')"'
xp_quotes "generate(r_) absorb(id f) clustervars(id fc)" `"generate(r_) absorb(id f) clustervars("id fc")"' `"generate(r_) absorb(id f) clustervars("id" "fc")"'
foreach word in none clusters firstpair {
    xp_quotes "generate(r_) absorb(id f) clustervars(id) dofadjustments(`word')" `"generate(r_) absorb(id f) clustervars(id) dofadjustments("`word'")"' ///
        `"generate(r_) absorb(id f) clustervars(id) dof(`"`word'"')"'
}
foreach option in transform(sym) absorptionmethod(jacobi) gpubackend(cpu) compatibility(stata) groupvar(gv) sample(kept) "fescache(xp cache file.bin)" {
    gettoken name value : option, parse("(")
    local value = substr("`value'", 2, strlen("`value'") - 2)
    xp_quotes "generate(r_) absorb(id f) `option'" `"generate(r_) absorb(id f) `name'("`value'")"' `"generate(r_) absorb(id f) `name'(`"`value'"')"'
}
xp_quotes "absorb(id f) clear keepvars(g t)" `"absorb("id f") clear keepvars("g t")"'
xp_quotes "absorb(id f) generate(r_)" `"absorb(id f) generate("r_")"'
* The words that dofadjustments() and clustervars() take do change the result here, so that the comparisons above can fail.
xp_panel
quietly xfepout y, absorb(id f) generate(r_) $XP_OPTS
local plain = e(df_a)
quietly xfepout y, absorb(id f) clustervars(id) generate(s_) $XP_OPTS
assert e(df_a) < `plain'
quietly xfepout y, absorb(id f) clustervars(id) dofadjustments(none) generate(t_) $XP_OPTS
assert e(df_a) == `plain'
quietly xfepout y, absorb(id f) clustervars(fc) generate(u_) $XP_OPTS
assert e(N) == 800
* A mark inside a word, an unknown value and a number in quotes are errors, as is absorb() with nothing in it.
foreach case in `"198 absorb("id"#"f")"' `"198 absorb(id#"f")"' `"198 absorb(i."id")"' `"198 absorb("")"' `"198 absorb("id, savefe")"' `"198 absorb("id##c.x2")"' `"111 absorb("no_such")"' ///
    `"198 absorb(id f) clustervars("fc"#"id")"' `"111 absorb(id f) clustervars("no_such")"' `"198 absorb(id f) dofadjustments("no_such")"' `"198 absorb(id f) dofadjustments(pair"wise")"' ///
    `"198 absorb(id f) transform("no_such")"' `"198 absorb(id f) absorptionmethod("no_such")"' `"198 absorb(id f) tolerance("1e-9")"' `"198 absorb(id f) maxiter("50")"' {
    gettoken expected options : case
    quietly regress y x1
    capture noisily xfepout y x1, `options' generate(n_) $XP_OPTS
    if (_rc != `expected') {
        display as error `"rc=`=_rc' where `expected' is expected: `options'"'
        exit 9
    }
    xp_empty
    capture confirm variable n_y
    assert _rc == 111
    display `"REFUSED rc=`expected' `options'"'
}

display "XFEPOUT_SYNTAX_CONTRACT PASS"
