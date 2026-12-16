* Package G (G4, 15dec2026): an optional file that was asked for and cannot be written (the FE-structure cache, the
* absorption cache, the mobility profile), run by tests/stata/optional_write_failure_contract.sh. xhdfe and xfepout
* show one note for each such file, with its path when an option gave it, and the call is otherwise as it would be:
* r(0) and, bit for bit, the results of its reference: the call without the file, or, for a profile (which changes the
* route), the same call with a profile that can be written. A write that succeeds, a read and the mode off give no
* note.
*   do optional_write_failure_contract.do <leg> [negative]
* Legs (the runner sets the environment of commit, partial and environment):
*   plain        a folder that does not exist (missing/), each kind alone, with a path (mode auto) and mode write; the
*                three at once; then writes that succeed (there/), reads and the mode off
*   commit       the last step of the structure cache's write fails (XHDFE_TEST_FE_CACHE_WRITE_FAILURE=commit)
*   partial      the profile's write fails after its signature (XHDFE_TEST_MOBILITY_PROFILE_WRITE_FAILURE=1)
*   after        the next call: the file partial left is refused, and the call writes a whole one, without a note
*   environment  the path comes from the environment, so that the note has none (xhdfe only)
* negative: the package is one before package G: the same calls, results and r(0), but no note.
* One line OWF <command> <case> ok|FAIL ... per case, then OWF_DONE.
* env: XHDFE_STATA_ADOPATH, the package's stata folder.
args leg negative
version 16
clear all
set more off
set linesize 255
set processors 4
local pkg : environment XHDFE_STATA_ADOPATH
adopath ++ "`pkg'"
global OWF_NEG = ("`negative'" == "negative")

mata:
void owf_notes(string scalar file)
{
    string colvector lines
    real scalar i
    st_local("seen", "0")
    lines = cat(file)
    if (rows(lines) == 0 | cols(lines) == 0) return
    lines = select(lines, substr(lines, 1, 10) :== "Note: the ")
    st_local("seen", strofreal(rows(lines)))
    for (i = 1; i <= rows(lines); i++) st_local("note" + strofreal(i), strrtrim(lines[i]))
}
end

* owf_call <command> <prefix of xfepout's variables> <options>
capture program drop owf_call
program define owf_call
    gettoken command 0 : 0
    gettoken prefix 0 : 0
    if "`command'" == "xhdfe" xhdfe y x1 x2, absorb(worker firm year) numthreads(4) gpubackend(cpu) `0'
    else xfepout y x1 x2, absorb(worker firm year) generate(`prefix') numthreads(4) gpubackend(cpu) `0'
end

* owf: one call (opts()), its notes (notes(): the kinds and paths expected, in order) and its results against its
* reference (reference(): options; by default without any file). For xhdfe, row(): the row of e(opt_diagnostics) with
* at least one rejection when a note is expected, and with use() the use it must have.
capture program drop owf
program define owf
    syntax, command(string) case(string) [notes(string) row(string) use(integer -1) ///
        reference(string asis) opts(string asis)]
    if `"`reference'"' == "" local reference abscachemode(off)
    local tail = cond("`command'" == "xhdfe", "estimates", "results")
    local expected 0
    foreach item of local notes {
        local ++expected
        gettoken kind path : item, parse(":")
        local path : subinstr local path ":" ""
        local label = cond("`kind'" == "structure", "FE-structure cache", ///
            cond("`kind'" == "absorption", "absorption cache", "mobility profile"))
        local want`expected' = "Note: the `label' could not be written" + cond("`path'" == "", "", " to `path'") + ///
            "; the `tail' are not affected."
    }
    * before package G the first site of the profile's write did not look at its outcome
    local rejection = `expected' > 0 & !($OWF_NEG & "`row'" == "mobility_profile")
    if $OWF_NEG local expected 0
    quietly owf_call `command' r_ `reference'
    if "`command'" == "xhdfe" {
        matrix b0 = e(b)
        matrix V0 = e(V)
    }
    quietly log using "log_`command'_`case'.txt", text name(owf)
    capture noisily owf_call `command' p_ `opts'
    local rc = _rc
    quietly log close owf
    mata: owf_notes("log_`command'_`case'.txt")
    local ok = `rc' == 0 & `seen' == `expected'
    forvalues i = 1/`expected' {
        if `"`note`i''"' != `"`want`i''"' local ok 0
    }
    local same 0
    local detail
    if `rc' == 0 & "`command'" == "xhdfe" {
        local same = mreldif(e(b), b0) == 0 & mreldif(e(V), V0) == 0
        if "`row'" != "" {
            matrix D = e(opt_diagnostics)
            local r = rownumb(D, "`row'")
            local detail "`row' rejected=`=D[`r',5]' used=`=D[`r',6]'"
            if `rejection' & D[`r',5] < 1 local ok 0
            if `use' >= 0 & D[`r',6] != `use' local ok 0
        }
    }
    else if `rc' == 0 {
        quietly count if p_y != r_y | p_x1 != r_x1 | p_x2 != r_x2
        local same = r(N) == 0
    }
    if !`same' local ok 0
    capture drop p_*
    capture drop r_*
    display "OWF `command' `case' " cond(`ok', "ok", "FAIL") " rc=`rc' notes=`seen' expected=`expected' same=`same' `detail'"
    if !`ok' {
        forvalues i = 1/`seen' {
            display `"    got:  `note`i''"'
        }
        forvalues i = 1/`expected' {
            display `"    want: `want`i''"'
        }
    }
end

set seed 20261215
set obs 6000
generate long worker = 1 + floor((_n-1)/5)
generate int year = 1 + mod(_n-1,5)
generate long firm = 1 + floor(60*runiform())
quietly replace worker = 100000 + _n in 5991/6000
generate double x1 = rnormal()
generate double x2 = rnormal() + mod(firm,7)/10
generate double y = .5*x1 - .25*x2 + sin(worker) + cos(firm) + year/5 + rnormal()

local off abscachemode(off)
local S fe_structure_cache
local A absorption_cache
local P mobility_profile
if "`leg'" == "plain" {
    foreach c in xhdfe xfepout {
        owf, command(`c') case(none) opts(`off')
        owf, command(`c') case(structure_auto) notes(structure:missing/s.bin) row(`S') ///
            opts(`off' fescache("missing/s.bin"))
        owf, command(`c') case(structure_write) notes(structure:missing/s.bin) row(`S') ///
            opts(`off' fescache("missing/s.bin") fecachemode(write))
        owf, command(`c') case(absorption_auto) notes(absorption:missing/a.bin) row(`A') ///
            opts(absorptioncache("missing/a.bin"))
        owf, command(`c') case(absorption_write) notes(absorption:missing/a.bin) row(`A') ///
            opts(absorptioncache("missing/a.bin") abscachemode(write))
        owf, command(`c') case(profile_auto) notes(profile:missing/p.txt) row(`P') ///
            reference(`off' mobfile("there/r1_`c'.txt")) opts(`off' mobfile("missing/p.txt"))
        owf, command(`c') case(profile_write) notes(profile:missing/p.txt) row(`P') ///
            reference(`off' mobilityprofile mobfile("there/r2_`c'.txt")) ///
            opts(`off' mobilityprofile mobfile("missing/p.txt"))
        owf, command(`c') case(all_three) notes(structure:missing/s.bin absorption:missing/a.bin profile:missing/p.txt) ///
            reference(`off' mobfile("there/r3_`c'.txt")) ///
            opts(fescache("missing/s.bin") absorptioncache("missing/a.bin") mobfile("missing/p.txt"))
        owf, command(`c') case(success) reference(`off' mobilityprofile mobfile("there/r4_`c'.txt")) ///
            opts(fescache("there/s_`c'.bin") absorptioncache("there/a_`c'.bin") mobilityprofile mobfile("there/p_`c'.txt"))
        foreach f in s_`c'.bin a_`c'.bin p_`c'.txt {
            capture confirm file "there/`f'"
            display "OWF `c' file_`f' " cond(_rc == 0, "ok", "FAIL")
        }
        owf, command(`c') case(read) opts(fescache("missing/s.bin") fecachemode(read) ///
            absorptioncache("missing/a.bin") abscachemode(read))
        owf, command(`c') case(off) opts(fescache("missing/s.bin") fecachemode(off) ///
            absorptioncache("missing/a.bin") abscachemode(off))
    }
}
else if "`leg'" == "commit" {
    foreach c in xhdfe xfepout {
        owf, command(`c') case(commit) notes(structure:there/s_`c'.bin) row(`S') ///
            opts(`off' fescache("there/s_`c'.bin") fecachemode(write))
    }
}
else if "`leg'" == "partial" {
    foreach c in xhdfe xfepout {
        owf, command(`c') case(partial) notes(profile:there/p_`c'.txt) row(`P') ///
            reference(`off' mobilityprofile mobfile("missing/p.txt")) ///
            opts(`off' mobilityprofile mobfile("there/p_`c'.txt"))
    }
}
else if "`leg'" == "after" {
    foreach c in xhdfe xfepout {
        owf, command(`c') case(after) row(`P') use(0) reference(`off' mobfile("there/r5_`c'.txt")) ///
            opts(`off' mobfile("there/p_`c'.txt"))
    }
}
else if "`leg'" == "environment" {
    owf, command(xhdfe) case(environment) notes(absorption:) row(`A') opts(optsettings(compatibility(environment)))
}
display "OWF_DONE"
