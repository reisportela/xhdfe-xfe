version 14.0
clear all
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"
findfile xhdfegelbachcoefplot.ado
assert `"`r(fn)'"' == `"`ado'/xhdfegelbachcoefplot.ado"'
which xhdfegelbachcoefplot

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate double q = cos(x)+x/40
local failures 0
local fit xhdfegelbach y, x1(x) threads(`nt')

* P1. A failed decomposition must not reach graph construction.
quietly regress y x
generate double orthogonal = (y-_b[x]*x)*1e12
quietly xhdfegelbach orthogonal, x1(x) x2groups(A=z) threads(`nt')
assert r(converged) == 0
capture noisily xhdfegelbachcoefplot, name(failed) nodraw
local rc = _rc
display "P1 rc=" `rc'
local failures = `failures' + (`rc' != 430)

* A bootstrap point has no r(converged), but the producer requires convergence.
quietly xhdfegelbachbootstrap y, x1(x) x2groups(A=z) ///
    method(pairs) reps(3) seed(42) threads(`nt')
assert r(reps_valid) == 3
xhdfegelbachcoefplot, name(boot) nodraw
quietly graph describe boot
assert strpos(`"`r(command)'"', `"2 "A" 3 "Full model""') > 0

* P2. Label a group with the maximum name length.
local longname abcdefghijklmnopqrstuvwxyzabcdef
quietly `fit' x2groups(`longname'=z)
capture noisily xhdfegelbachcoefplot, name(longgroup) nodraw labels("`longname'=Long example")
local rc = _rc
display "P2 rc=" `rc'
local failures = `failures' + (`rc' != 0)
if !`rc' {
    quietly graph describe longgroup
    assert strpos(`"`r(command)'"', `"2 "Long example" 3 "Full model""') > 0
}

* P3. A repeated label is invalid, two distinct group labels are valid.
quietly `fit' x2groups(A=z)
capture noisily xhdfegelbachcoefplot, name(repeated) nodraw labels("A=first:A=second")
local rc = _rc
display "P3 rc=" `rc'
local failures = `failures' + (`rc' != 198)
quietly `fit' x2groups(A=z:B=q)
xhdfegelbachcoefplot, name(labels) nodraw labels("A=First group:B=Second group")
quietly graph describe labels
assert strpos(`"`r(command)'"', `"2 "First group" 3 "Second group""') > 0

* P4. Preserve the literal quotation marks in both graph text fields.
quietly `fit' x2groups(A=z)
xhdfegelbachcoefplot, name(quoted) nodraw title(`"Modelo "A""') notes(`"Nota "A""')
quietly graph describe quoted
local actual `"`r(command)'"'
local quoted = strpos(`"`actual'"', `"Modelo "A""') > 0 & ///
    strpos(`"`actual'"', `"Nota "A""') > 0
display "P4 quoted title and note=" `quoted'
local failures = `failures' + !`quoted'

* P6. Only a genuine omission changes the default note. Respect a user note.
foreach case in omitted unfiltered custom {
    local options "drop(A) exact noother"
    if "`case'" == "unfiltered" local options "noother"
    if "`case'" == "custom" local options `"drop(A) exact noother notes("Custom note")"'
    quietly `fit' x2groups(A=z)
    xhdfegelbachcoefplot, name(filtered) nodraw `options'
    quietly graph describe filtered
    local actual `"`r(command)'"'
    local omitted = strpos(`"`actual'"', "Filtered components are omitted") > 0
    local pooled = strpos(`"`actual'"', "Filtered components are aggregated") > 0
    display "P6 `case' omitted=" `omitted' " pooled=" `pooled'
    if "`case'" == "omitted" local failures = `failures' + !(`omitted' & !`pooled')
    if "`case'" == "unfiltered" assert `pooled' & !`omitted'
    if "`case'" == "custom" assert strpos(`"`actual'"', "Custom note") & !`pooled' & !`omitted'
}

* P5. Inspect the axis labels of the stored graph, independently of the legend.
foreach option in keep drop {
    quietly `fit' x2groups(á=z)
    xhdfegelbachcoefplot, name(unicode) nodraw `option'("^.$") labels("á=Selected letter")
    quietly graph describe unicode
    local actual `"`r(command)'"'
    local selected = strpos(`"`actual'"', `"2 "Selected letter" 3 "Full model""') > 0
    local pooled = strpos(`"`actual'"', `"2 "Other (filtered)" 3 "Full model""') > 0
    display "P5 `option' selected=" `selected' " pooled=" `pooled'
    if "`option'" == "keep" local failures = `failures' + !(`selected' & !`pooled')
    else local failures = `failures' + !(`pooled' & !`selected')
}

* Original group names drive selection. ASCII regular expressions and exact names retain their meaning.
quietly `fit' x2groups(A=z:B=q)
xhdfegelbachcoefplot, name(ascii) nodraw keep("^A$") labels("A=First group")
quietly graph describe ascii
assert strpos(`"`r(command)'"', `"2 "First group" 3 "Other (filtered)" 4 "Full model""') > 0
quietly `fit' x2groups(á=z:B=q)
xhdfegelbachcoefplot, name(literal) nodraw keep(á) exact labels("á=Selected letter")
quietly graph describe literal
assert strpos(`"`r(command)'"', `"2 "Selected letter" 3 "Other (filtered)" 4 "Full model""') > 0

* P-N2. Each original name uses its own documented regular expression engine.
foreach pattern in "[0-9]{1}" "^..$" "^[[:alpha:]]1$" {
    local ascii = regexm("A1", "`pattern'")
    local unicode = ustrregexm("á1", "`pattern'")
    quietly `fit' x2groups(A1=z:á1=q)
    xhdfegelbachcoefplot, name(mixed) nodraw keep("`pattern'")
    quietly graph describe mixed
    local actual `"`r(command)'"'
    assert (strpos(`"`actual'"', "A1") > 0) == `ascii'
    assert (strpos(`"`actual'"', "á1") > 0) == `unicode'
}
assert _N == 120 & x == _n & z == x/20 + sin(x)

display "$XHDFE_PLUGIN_PATH_INTERNAL"
display "COEFPLOT failures=" `failures'
assert `failures' == 0
display "XHDFEGELBACHCOEFPLOT_PARIDADE_PASS"
