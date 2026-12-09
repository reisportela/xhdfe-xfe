version 16.0
set more off
args package zoa
if `"`package'"' == "" local package `"`c(pwd)'/stata"'
adopath ++ `"`package'"'
if `"`zoa'"' != "" {
    adopath ++ `"`zoa'"'
    python: import sys; from sfi import Macro; sys.path.insert(0, Macro.getLocal("zoa"))
}

clear
set obs 2000
generate double x = mod(_n,19)/8
generate double y = 3 + .25*x + mod(_n,7)/8
generate double gate = 1
replace gate = . in 1/500
replace gate = .a in 501/1000
replace gate = .z in 1001/1500
generate double other = cond(_n <= 1000, .a, 1)
generate byte regular = gate == .
quietly count if gate == .
assert r(N) == 500
quietly count if missing(gate)
assert r(N) == 1500

* Capture with quram when it is on the ado-path, and with xhdfeupload otherwise.
capture which quram
local provider = cond(_rc, "xhdfeupload", "quram")
display "provider: `provider'"
if "`provider'" == "quram" quram y x gate other regular, quantum(gpu)
else xhdfeupload y x gate other regular
foreach condition in "gate == ." "gate != ." "gate > ." "gate <= ." ///
    "gate == other" "gate > other" "inlist(gate, ., 1)" "floor(gate) == ." "ceil(gate) != ." {
    capture noisily xhdfe y x if `condition', noabsorb rgpu
    assert _rc == 198
    assert "`e(cmd)'" == ""
}
capture noisily xhdfe y x if gate == ., noabsorb rgpu nosample
assert _rc == 198
assert "`e(cmd)'" == ""

foreach condition in "missing(gate)" "gate >= ." "gate + 0 == ." "gate^0 == ." "1^gate == ." ///
    "inlist(gate + 0, ., 2)" "missing(gate) | gate == ." "floor(gate) >= ." ///
    "!missing(gate) & (gate == . | gate == 1)" "inrange(gate, .a, .z)" ///
    "gate < ." "gate > 0" "gate <= .z" "gate == gate" "regular == 1" {
    quietly count if `condition'
    local expected = r(N)
    quietly xhdfe y x if `condition', noabsorb rgpu
    assert e(N) == `expected'
    assert e(sample) == (`condition')
}

quietly xhdfe y x if gate != . in 1501/l, noabsorb rgpu
assert e(N) == 500
assert e(sample) == (_n > 1500)
`provider', clear
display "STATA_RGPU_MISSING_QUALIFIERS_PASS"
