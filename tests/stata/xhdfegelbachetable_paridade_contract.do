version 14.0
clear all
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
findfile xhdfegelbachetable.ado
assert `"`r(fn)'"' == `"`ado'/xhdfegelbachetable.ado"'
which xhdfegelbachetable

range x 1 120 120
generate double z = x/20 + sin(x)
generate double q = cos(x) + x/40
generate double y = x + 2*z + cos(2*x)
local fit xhdfegelbach y, x1(x) x2groups(A=z) threads(`nt')
local bootstrap xhdfegelbachbootstrap y, x1(x) x2groups(A=z) ///
    method(pairs) reps(6) minvalid(2) seed(42) threads(`nt')
local failures 0
tempfile csv note

* TBL1–3. An undefined denominator suppresses the entire share panel.
foreach case in point filtered bootstrap {
    local options
    if "`case'" == "bootstrap" quietly `bootstrap'
    else quietly `fit'
    if "`case'" == "filtered" local options "keep(X) exact"
    xhdfegelbachetable, panels(all) `options' sharetol(1e6) ///
        format(csv) saving("`csv'") replace
    preserve
    quietly import delimited using "`csv'", clear varnames(1) asdouble
    assert _N == 10 & c(k) == 8
    quietly count if panel == "levels"
    assert r(N) == 4
    assert !missing(estimate) if panel == "levels"
    capture assert missing(estimate) & missing(std_error) & missing(conf_low) & ///
        missing(conf_high) & confidence_method == "not_available" if panel != "levels"
    local failures = `failures' + (_rc != 0)
    restore
}

* TBL3. Compare a table override with a bootstrap at the same threshold.
foreach method in percentile basic {
    quietly `bootstrap' bootci(`method') sharetol(1.095)
    matrix control = r(bootstrap_share_base_ci)
    assert control[4,1] >= 2 & control[4,1] < 6
    quietly `bootstrap' bootci(`method')
    xhdfegelbachetable, panels(share_base) sharetol(1.095) digits(10) ///
        format(csv) saving("`csv'") replace
    preserve
    quietly import delimited using "`csv'", clear varnames(1) asdouble
    assert component[2] == "A"
    quietly count if component == "A"
    assert r(N) == 1
    display "TBL3 `method' control=" control[3,1] " table=" std_error[2]
    capture assert abs(std_error[2]-control[3,1]) < 1e-10 & ///
        abs(conf_low[2]-control[1,1]) < 1e-10 & abs(conf_high[2]-control[2,1]) < 1e-10
    local failures = `failures' + (_rc != 0)
    restore
}

* B4. Two successful fits, only one usable share draw.
local pair method(pairs) reps(2) minvalid(2) seed(42) threads(`nt')
quietly xhdfegelbachbootstrap y, x1(x) x2groups(A=z) `pair'
matrix draws = r(bootstrap_base_draws)
matrix point = r(b_base)
generate double yy = y - draws[1,1]*x
local threshold = min(abs(point[1,1]-draws[1,1]),abs(draws[2,1]-draws[1,1]))/2
quietly xhdfegelbachbootstrap yy, x1(x) x2groups(A=z) `pair' sharetol(`threshold')
assert r(reps_valid) == 2 & r(bootstrap_share_base_ci)[4,1] == 1
xhdfegelbachetable, panels(share_base) format(csv) saving("`csv'") replace
preserve
quietly import delimited using "`csv'", clear varnames(1) asdouble
assert _N == 4 & !missing(estimate)
quietly count if component != "base_model"
assert r(N) == 3
capture assert missing(std_error) & missing(conf_low) & missing(conf_high) & ///
    confidence_method == "not_available" if component != "base_model"
local failures = `failures' + (_rc != 0)
restore

* T-N3. A pooled share needs two usable draws under the table's threshold.
quietly xhdfegelbachbootstrap y, x1(x) x2groups(A=z) `pair'
matrix moves = r(bootstrap_total_draws)
matrix total = r(total)
local lower = min(abs(moves[1,1]),abs(moves[2,1]))
local upper = min(abs(total[1,1]),max(abs(moves[1,1]),abs(moves[2,1])))
assert `lower' < `upper'
local movement_cut = (`lower'+`upper')/2
foreach method in percentile basic {
    foreach mode in base movement {
        local outcome yy
        local cut = `threshold'
        if "`mode'" == "movement" {
            local outcome y
            local cut = `movement_cut'
        }
        foreach case in inherited override normal sufficient {
            local source "sharetol(`cut')"
            local opts "interval(bootstrap)"
            if "`case'" == "override" {
                local source
                local opts "sharetol(`cut')"
            }
            if "`case'" == "normal" local opts "interval(normal)"
            if "`case'" == "sufficient" {
                local source
                local outcome y
            }
            quietly xhdfegelbachbootstrap `outcome', x1(x) x2groups(A=z) `pair' ///
                bootci(`method') `source'
            if "`case'" != "override" ///
                assert r(bootstrap_share_`mode'_ci)[4,1] == cond("`case'"=="sufficient",2,1)
            scalar ratio = r(delta)[1,1]/r(b_base)[1,1]
            if "`mode'" == "movement" scalar ratio = r(delta)[1,1]/r(total)[1,1]
            xhdfegelbachetable, panels(share_`mode') drop(A) exact `opts' ///
                format(csv) saving("`csv'") replace digits(8)
            preserve
            quietly import delimited using "`csv'", clear varnames(1) asdouble
            quietly count if component == "Other (filtered)"
            assert r(N) == 1
            assert abs(estimate - scalar(ratio)) < 1e-8 if component == "Other (filtered)"
            if inlist("`case'","inherited","override") {
                capture assert missing(std_error) & missing(conf_low) & missing(conf_high) & ///
                    confidence_method == "not_available" if component == "Other (filtered)"
                local failures = `failures' + (_rc != 0)
            }
            else assert !missing(std_error,conf_low,conf_high) if component == "Other (filtered)"
            restore
        }
    }
}

* TBL4. Reconciliation may change the printed estimate, never the CI centre.
quietly `fit'
matrix total = r(total)
generate double y2 = .499999*y/total[1,1]
quietly xhdfegelbach y2, x1(x) x2groups(A=z) threads(`nt')
assert r(total)[1,1] + invnormal(.975)*sqrt(r(total_cov)[1,1]) > .5
xhdfegelbachetable, panels(levels) drop(A) exact digits(0) ///
    format(csv) saving("`csv'") replace
preserve
quietly import delimited using "`csv'", clear varnames(1) asdouble
assert component[2] == "Other (filtered)" & component[3] == "total_movement"
display "TBL4 upper limits=" conf_high[2] " " conf_high[3]
capture assert estimate[2] == 0 & conf_high[2] == 1 & conf_high[2] == conf_high[3]
local failures = `failures' + (_rc != 0)
restore

* TBL5. Signed ratios and their SEs are invariant to negating the outcome.
generate double ny = -y
foreach mode in base movement {
    quietly xhdfegelbach y, x1(x) x2groups(A=z:B=q) shares(`mode') threads(`nt')
    matrix control = r(share_se)
    foreach subset in selected pooled {
        local options
        local group A
        if "`subset'" == "pooled" {
            local options "keep(B) exact"
            local group "Other (filtered)"
        }
        quietly xhdfegelbach ny, x1(x) x2groups(A=z:B=q) threads(`nt')
        xhdfegelbachetable, panels(share_`mode') `options' digits(10) ///
            format(csv) saving("`csv'") replace
        preserve
        quietly import delimited using "`csv'", clear varnames(1) asdouble
        quietly count if component == "`group'"
        assert r(N) == 1
        quietly count if component == "B"
        assert r(N) == 1
        capture assert abs(std_error - control[1,1]) < 1e-10 if component == "`group'"
        local failures = `failures' + (_rc != 0)
        capture assert abs(std_error - control[1,2]) < 1e-10 if component == "B"
        local failures = `failures' + (_rc != 0)
        restore
    }
}

* TBL5. A single negative movement is its own denominator, even with two X1s.
generate double q7 = cos(x/7)
generate double y7 = x + 2*z + cos(2*x) + 0.5*q7
quietly xhdfegelbach y7, x1(x z) x2groups(B=q7) focal(x) threads(`nt')
assert r(delta)[1,1] < 0 & r(total)[1,1] < 0
xhdfegelbachetable, panels(share_movement) digits(8) format(csv) saving("`csv'") replace
preserve
quietly import delimited using "`csv'", clear varnames(1) asdouble
assert _N == 2 & coefficient[1] == "x" & component[1] == "B"
display "TBL5 single negative component: SE=" std_error[1] ///
    " CI=" conf_low[1] " " conf_high[1]
capture assert estimate[1] == 1 & std_error[1] == 0 & conf_low[1] == 1 & conf_high[1] == 1
local failures = `failures' + (_rc != 0)
restore

* TBL6. Arithmetic overflow leaves a numerical share with no inference.
generate double big = 1e80*y
generate double xl = 1e-78*x
generate double yl = 1e78*y
foreach mode in base movement {
    if "`mode'" == "base" quietly xhdfegelbach big, x1(x) x2groups(A=z:B=q) threads(`nt')
    else quietly xhdfegelbach yl, x1(xl) x2groups(A=z:B=q) threads(`nt')
    xhdfegelbachetable, panels(share_`mode') keep(B) exact digits(8) ///
        format(csv) saving("`csv'") replace
    preserve
    quietly import delimited using "`csv'", clear varnames(1) asdouble
    assert !missing(estimate)
    foreach group in "B" "Other (filtered)" {
        quietly count if component == "`group'"
        assert r(N) == 1
    }
    capture assert missing(std_error) & missing(conf_low) & missing(conf_high) & ///
        confidence_method == "not_available" if inlist(component,"B","Other (filtered)")
    local failures = `failures' + (_rc != 0)
    restore
}

* TBL7. The fit returned matrices but failed its decomposition identity check.
quietly regress y x
generate double orthogonal = (y - _b[x]*x)*1e12
quietly xhdfegelbach orthogonal, x1(x) x2groups(A=z) threads(`nt')
assert r(converged) == 0
capture noisily xhdfegelbachetable, panels(levels)
local failures = `failures' + (_rc != 430)

* TBL8–11. Long group names, duplicate labels, quoting and notes.
local longname abcdefghijklmnopqrstuvwxyzabcdef
quietly xhdfegelbach y, x1(x) x2groups(`longname'=z) threads(`nt')
capture noisily xhdfegelbachetable, panels(levels) labels("`longname'=Long group") ///
    format(csv) saving("`csv'") replace
local failures = `failures' + (_rc != 0)
quietly `fit'
capture noisily xhdfegelbachetable, labels("A=one:A=two") format(csv) saving("`csv'") replace
local failures = `failures' + (_rc != 198)
quietly `fit'
xhdfegelbachetable, panels(levels) labels(`"A=valor "A""') ///
    format(csv) saving("`csv'") replace
preserve
quietly import delimited using "`csv'", clear varnames(1) asdouble
capture assert component[2] == `"valor "A""'
local failures = `failures' + (_rc != 0)
restore
quietly `fit'
xhdfegelbachetable, panels(levels) drop(A) exact noother notes(`"valor "A""') ///
    format(display) saving("`note'")
tempname fh
file open `fh' using "`note'", read text
local found 0
file read `fh' line
while r(eof) == 0 {
    if strpos(`"`line'"', `"valor "A""') & strpos(`"`line'"', "do not preserve") local found 1
    file read `fh' line
}
file close `fh'
local failures = `failures' + !`found'
* TBL13. Omission inherits the thresholds. Negative values are explicit errors.
foreach option in sharetol sharetmin {
    foreach value in -1 -2 0 1e-8 {
        quietly `fit'
        capture quietly xhdfegelbachetable, panels(levels) `option'(`value')
        local rc = _rc
        display "TBL13 `option'(`value') rc=" `rc'
        local failures = `failures' + (`rc' != cond(`value'<0,198,0))
    }
}
foreach option in "sharetol()" "sharetmin( )" `"sharetol("1e-8")"' {
    quietly `fit'
    capture quietly xhdfegelbachetable, panels(levels) `option'
    assert _rc == 198
}

* T-N2 and TBL12. Inspect the window itself, including escaped labels and notes.
local oldwidth = c(linesize)
set linesize 200
foreach fmt in markdown html latex {
    tempfile transcript
    local raw "A & B"
    local escaped "A \& B"
    if "`fmt'" == "markdown" {
        local raw "A | B"
        local escaped "A \| B"
    }
    if "`fmt'" == "html" local escaped "A &amp; B"
    log using "`transcript'", text name(window)
    quietly `fit'
    xhdfegelbachetable, panels(levels) format(`fmt') labels("A=`raw'") notes("`raw'")
    log close window
    local escaped_rows 0
    file open `fh' using "`transcript'", read text
    file read `fh' line
    while r(eof) == 0 {
        if strpos(`"`line'"', "`escaped'") local ++escaped_rows
        file read `fh' line
    }
    file close `fh'
    display "TBL12 `fmt' escaped rows=" `escaped_rows'
    local failures = `failures' + (`escaped_rows' != 2)
}
foreach fmt in display markdown html latex csv {
    tempfile transcript
    local raw "A & B"
    local escaped "A & B"
    if "`fmt'" == "markdown" {
        local raw "A | B"
        local escaped "A \| B"
    }
    if "`fmt'" == "latex" local escaped "A \& B"
    if "`fmt'" == "html" local escaped "A &amp; B"
    local expected `"`escaped' "x""'
    if "`fmt'" == "csv" local expected `"`escaped' ""x"""'
    log using "`transcript'", text name(window)
    quietly `fit'
    capture noisily xhdfegelbachetable, panels(levels) format(`fmt') ///
        labels(`"A=`raw' "x""') notes("`raw'")
    local rc = _rc
    log close window
    local label_found 0
    local note_found 0
    file open `fh' using "`transcript'", read text
    file read `fh' line
    while r(eof) == 0 {
        if strpos(`"`line'"', `"`expected'"') & strpos(`"`line'"', "0.099") local ++label_found
        if strpos(`"`line'"', "Notes:") & strpos(`"`line'"', "`escaped'") local ++note_found
        file read `fh' line
    }
    file close `fh'
    display "T-N2 TBL12 `fmt' rc=" `rc' " label=" `label_found' " note=" `note_found'
    local failures = `failures' + !(`rc' == 0 & `label_found' == 1 & `note_found' == 1)
}

* TBL14. The base row must have four distinct, full-precision numerical fields.
foreach digits in 9 10 11 12 {
    tempfile transcript
    log using "`transcript'", text name(window)
    quietly `fit'
    xhdfegelbachetable, panels(levels) digits(`digits')
    log close window
    local found 0
    file open `fh' using "`transcript'", read text
    file read `fh' line
    while r(eof) == 0 {
        if strpos(`"`line'"', "levels") == 1 & strpos(`"`line'"', "base_model") {
            local fields : word count `line'
            local found = (`fields' == 8)
            forvalues j = 4/7 {
                local number : word `j' of `line'
                if missing(real("`number'")) | strlen("`number'") != `digits' + 2 local found 0
            }
        }
        file read `fh' line
    }
    file close `fh'
    display "TBL14 digits=" `digits' " separated=" `found'
    local failures = `failures' + !`found'
}
set linesize `oldwidth'

* P5. A single Unicode letter is one character for both filters.
foreach option in keep drop {
    quietly xhdfegelbach y, x1(x) x2groups(á=z) threads(`nt')
    xhdfegelbachetable, panels(levels) `option'("^.$") labels("á=Selected letter") ///
        format(csv) saving("`csv'") replace
    preserve
    quietly import delimited using "`csv'", clear varnames(1) asdouble
    assert _N == 4
    display "P5 `option' component=" component[2]
    if "`option'" == "keep" local failures = `failures' + (component[2] != "Selected letter")
    else local failures = `failures' + (component[2] != "Other (filtered)")
    restore
}
* P-N2. Match mixed names against the native engines used by the command.
foreach pattern in "[0-9]{1}" "^..$" "^[[:alpha:]]1$" {
    local ascii = regexm("A1", "`pattern'")
    local unicode = ustrregexm("á1", "`pattern'")
    quietly xhdfegelbach y, x1(x) x2groups(A1=z:á1=q) threads(`nt')
    xhdfegelbachetable, panels(levels) keep("`pattern'") labels("A1=First:á1=Second") ///
        format(csv) saving("`csv'") replace
    preserve
    quietly import delimited using "`csv'", clear varnames(1) asdouble
    quietly count if component == "First"
    assert r(N) == `ascii'
    quietly count if component == "Second"
    assert r(N) == `unicode'
    restore
}
display "$XHDFE_PLUGIN_PATH_INTERNAL"
display "TABLE failures=" `failures'
assert `failures' == 0
display "XHDFEGELBACHETABLE_PARIDADE_PASS"
