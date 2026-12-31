* The five commands that call a plugin refuse one of another revision (24dec2026, docs/LICOES_AUDITORIA_244_20261224.md).
* The plugins kept in stata/ are older than the sources until somebody rebuilds them, and a session keeps the plugin it
* loaded first. The ado of 2.44.0 answered with such a plugin: with one weight of 2^34 per worker the coefficient was
* 2.016 instead of 2, certified, under e(version) 2.44.0.
* This test runs a copy of the package whose ados ask for another revision, next to the same plugins: every command must
* stop with r(498), leave no estimates and touch no variable, those of an earlier call that it was to replace included
* (28dec2026: absorb(name=id, replace), residuals and keepids dropped them first). The other tests cover the matching pair.
version 16
clear all
set more off
set linesize 160
local package : environment XHDFE_STATA_ADOPATH
if ("`package'" == "") {
    display as error "set XHDFE_STATA_ADOPATH to the stata folder of the package under test"
    exit 198
}
adopath ++ "`package'"
findfile xhdfe.ado
assert `"`r(fn)'"' == `"`package'/xhdfe.ado"'

* The revision the ados ask for, read from the ado itself.
mata:
void plugin_revision(string scalar file)
{
    string colvector lines
    lines = cat(file)
    lines = select(lines, strpos(lines, "xhdfe_buildinfo_revision'" + char(34) + " != " + char(34)))
    if (rows(lines) == 1) if (regexm(lines[1], "!= .([0-9]+). *[)]")) st_local("revision", regexs(1))
}
end
local commands xhdfe xfepout xhdfeakm xhdfeconnected xhdfegelbach
foreach command of local commands {
    local revision
    mata: plugin_revision(st_local("package") + "/`command'.ado")
    display "`command' asks for revision `revision'"
    assert "`revision'" != ""
    if ("`first'" == "") local first `revision'
    assert "`revision'" == "`first'"
}

* The copy: the plugins with their runtime libraries, and the ados asking for another revision.
tempfile copy
mkdir "`copy'"
local files : dir "`package'" files "*", respectcase
foreach file of local files {
    if (regexm("`file'", "[.](plugin|dylib|dll|so)") & !regexm("`file'", "rgpu")) copy "`package'/`file'" "`copy'/`file'"
}
foreach command of local commands {
    quietly filefilter "`package'/`command'.ado" "`copy'/`command'.ado", from("`first'") to("19000101")
    assert r(occurrences) == 3
}
adopath ++ "`copy'"

set seed 24
set obs 240
generate long worker = ceil(_n / 8)
generate long firm = ceil(8 * runiform())
generate double x = rnormal()
generate double z = rnormal()
generate double y = x + z + worker / 10 + rnormal()
generate double kept = 7
generate double _reghdfe_resid = 5
* As an earlier xfepout, keepids leaves them.
generate long __xfe_ID1__ = 9
generate long __xfe_ID2__ = 11
char __xfe_ID1__[xfepout_keepid] "1"
char __xfe_ID2__[xfepout_keepid] "1"
quietly datasignature
local signature `r(datasignature)'
foreach call in "xhdfe y x, absorb(worker firm)" "xfepout y x, absorb(worker firm) generate(r_)" ///
    "xhdfe y x, absorb(kept=worker firm, replace)" "xhdfe y x, absorb(worker firm) residuals" ///
    "xfepout y x, absorb(worker firm) clear keepids" ///
    "xhdfeakm y, worker(worker) firm(firm) generate(a)" "xhdfeconnected worker firm, generate(c)" ///
    "xhdfeconnected worker firm, generate(kept) replace" "xhdfegelbach y, x1(x) x2groups(A = z)" {
    ereturn clear
    quietly describe
    local before = r(k)
    display _newline ". `call'"
    capture noisily `call'
    assert _rc == 498
    assert "`e(cmd)'" == ""
    quietly describe
    assert r(k) == `before'
    assert kept == 7 & _reghdfe_resid == 5 & __xfe_ID1__ == 9 & __xfe_ID2__ == 11
    quietly datasignature
    assert "`r(datasignature)'" == "`signature'"
}
local files : dir "`copy'" files "*", respectcase
foreach file of local files {
    capture erase "`copy'/`file'"
}
capture rmdir "`copy'"
display "PLUGIN_REVISION_CONTRACT_PASS"
