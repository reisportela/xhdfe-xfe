* Phase 3 of the Stata-path plan: a wide identifier column (a value outside
* exact int32) is read once more on the team after a successful parallel
* fused pass, straight into (value, row) pairs, and ranked on the team, with
* today's codes. Old package against new on synthetic data only.
* tests/stata/wide_id_read_contract.sh runs each mode in a fresh Stata process,
* in its own folder, with the package on XHDFE_STATA_ADOPATH and the leg's
* settings in WR_SETTINGS (profile_cpu(on), whose lines on stderr the positive
* controls read, among them):
*
*   fit               every case below; e() (each scalar, macro and matrix, with
*                     names), e(sample) (count and a signature), the signature,
*                     names, types and sort order of the data after each case
*                     go to wr.dta, full copies of the data at a few points to
*                     wr_<case>.dta, and each case's output is delimited in the
*                     log (the refusals of individual() are compared by text)
*   compare <a> <b>   folder a against folder b, bit for bit
*
* Data: 500 000 rows (the parallel read at 16 threads), a worker id stored as
* a double beyond int32, the same as float, negative and fractional, one that
* turns wide in its last rows, a wide cluster variable, an int32 firm; a group
* panel of about 660 000 rows with a wide individual identifier and its three
* refusals; and 20 000 rows (fewer than the parallel read asks for).
version 16
clear all
set more off
set linesize 255
args mode leg other scope
local adopath : env XHDFE_STATA_ADOPATH
while (strlen(`"`adopath'"') > 1 & substr(`"`adopath'"', -1, 1) == "/") {
    local adopath = substr(`"`adopath'"', 1, strlen(`"`adopath'"') - 1)
}
global XHDFE_STRING_GROUP_STRICT 1
macro drop XHDFE_REDUCED_PCG

capture program drop wr_data
program define wr_data
    args rows
    clear
    set seed 3301
    set obs `rows'
    generate long worker = ceil(runiform() * 60000)
    generate long firm = ceil(runiform() * 2000)
    generate double wid = 5e10 + 7919 * worker
    * float holds 3e9 + 256 k exactly (spacing 256 in [2^31, 2^32)).
    generate float wfl = 3e9 + 256 * worker
    generate double wneg = -(4e10 + 13 * worker)
    generate double wfrac = worker + .5
    generate double wlate = worker
    replace wlate = 9e9 + worker in -200/l
    generate double cwide = 7e9 + 101 * ceil(firm / 10)
    generate double z = rnormal()
    generate double x1 = rnormal()
    generate double x2 = rnormal() + mod(firm, 7) / 10
    generate double y = .5 * x1 - .25 * x2 + worker / 60000 + firm / 2000 + rnormal()
    replace y = . if mod(_n, 499) == 0
    generate byte keep = runiform() > .1
    generate long rowid = _n
end

capture program drop wr_group_data
program define wr_group_data
    args problem
    clear
    set seed 3302
    * About 660 000 rows: four columns of them reach the parallel read's
    * threshold, so that the individual() column is read on the team too.
    set obs 220000
    generate long gid = _n
    generate int size = 2 + floor(3 * runiform())
    generate double gy = rnormal()
    generate double gx = rnormal()
    generate long gfe = 1 + mod(gid, 500)
    expand size
    bysort gid: generate int k = _n
    generate double iidw = 3e9 + mod(gid * 7 + k * 104729, 40000)
    drop size k
    generate long rowid = _n
    if ("`problem'" == "negative") replace iidw = -5 in 200
    if ("`problem'" == "fraction") replace iidw = 3e9 + .5 in 200
    if ("`problem'" == "huge") replace iidw = 9007199254740994 in 200
    if ("`problem'" == "several") {
        replace iidw = 3e9 + .5 in 300
        replace iidw = -5 in 200
        replace iidw = 9007199254740994 in 100000
    }
end

* A text of any length posted in pieces of at most 2000 characters, i = 1, 2, ... (j = the number of pieces), so
* that the str2045 column keeps every character (package T, 16dec2026: e() macros of today's xhdfe, among them the
* settings and diagnostics it records, can exceed 2045 characters, which the earlier assert refused).
capture program drop wr_post_text
program define wr_post_text
    args tag kind name text
    local length = strlen(`"`macval(text)'"')
    local pieces = max(1, ceil(`length' / 2000))
    forvalues p = 1/`pieces' {
        local piece = substr(`"`macval(text)'"', 2000 * (`p' - 1) + 1, 2000)
        post WRPOST ("`tag'") ("`kind'") ("`name'") (`p') (`pieces') (`length') (`"`macval(piece)'"')
    }
end

* The threads of a team that got work depend on the load of the machine: 24 in one run and 23 in the next, with the same package
* on both sides (27dec2026). In the records in memory that count, once it is a whole number from 1 to the team, gives way to one
* mark: the third number of e(read_sample_retry_stats), planned/team/workers, and of read_anomaly() in e(performance_alerts), which
* must be the same, and, where the test injected the anomaly, the value of the row wide_reader_workers_observed of
* e(opt_tuning). Everything else in those records is compared as it is.
capture program drop wr_occupancy
program define wr_occupancy
    local pattern "read_anomaly\(planned/team/workers=([0-9]+)/([0-9]+)/([0-9]+)\)"
    quietly {
        generate byte alerts = kind == "macro" & name == "performance_alerts"
        generate byte stats = kind == "macro" & name == "read_sample_retry_stats"
        generate str40 team = regexs(1) + "/" + regexs(2) + "/" if alerts & regexm(text, "`pattern'")
        generate str40 counts = team + regexs(3) if alerts & regexm(text, "`pattern'")
        generate long size = real(regexs(2)) if alerts & regexm(text, "`pattern'")
        generate long workers = real(regexs(3)) if alerts & regexm(text, "`pattern'")
        assert inrange(workers, 1, size) if counts != ""
        * The two macros of a case say the same.
        foreach variable in counts team {
            gsort tag -`variable'
            by tag: replace `variable' = `variable'[1]
        }
        by tag: egen byte both = total(stats)
        assert both == 1 & text == counts if stats & counts != ""
        assert both == 1 if alerts & counts != "" & regexm(text, "`pattern'")
        generate byte marked = counts != "" & (stats | (alerts & regexm(text, "`pattern'")))
        assert value == strlen(text) if marked
        replace text = subinstr(text, counts, team + "*", 1) if marked
        replace value = strlen(text) if marked
        levelsof tag if alerts & strpos(text, "wide_id_read=test_anomaly"), local(cases) clean
    }
    foreach case of local cases {
        quietly levelsof text if tag == "`case'" & kind == "rownames" & name == "opt_tuning", local(rows) clean
        quietly levelsof text if tag == "`case'" & kind == "colnames" & name == "opt_tuning", local(columns) clean
        local row : list posof "wide_reader_workers_observed" in rows
        local team_row : list posof "wide_reader_team_observed" in rows
        local column : list posof "value" in columns
        if (!`row') continue        // a reference from before that row
        quietly summarize value if tag == "`case'" & kind == "matrix" & name == "opt_tuning" & i == `team_row' & j == `column', meanonly
        local team = r(max)
        quietly generate byte cell = tag == "`case'" & kind == "matrix" & name == "opt_tuning" & i == `row' & j == `column'
        quietly count if cell
        assert r(N) == 1 & `team' >= 1 & !missing(`team')
        assert inrange(value, 1, `team') & value == int(value) if cell
        quietly replace value = . if cell
        drop cell
    }
    quietly count if marked
    display as text "thread counts that depend on the load, checked and not compared: " r(N) " texts, `: word count `cases'' cells"
    drop alerts stats team counts size workers both marked
end

* rc, every e() scalar, macro and matrix (with names), e(sample) and the data.
capture program drop wr_record
program define wr_record
    args tag rc sortbefore
    post WRPOST ("`tag'") ("rc") ("rc") (0) (0) (`rc') ("")
    local sc : e(scalars)
    foreach s of local sc {
        post WRPOST ("`tag'") ("scalar") ("`s'") (0) (0) (e(`s')) ("")
    }
    local mc : e(macros)
    foreach m of local mc {
        wr_post_text "`tag'" macro "`m'" `"`e(`m')'"'
    }
    local mt : e(matrices)
    foreach m of local mt {
        tempname M
        matrix `M' = e(`m')
        local rn : rownames `M'
        local cn : colnames `M'
        wr_post_text "`tag'" rownames "`m'" `"`rn'"'
        wr_post_text "`tag'" colnames "`m'" `"`cn'"'
        forvalues i = 1/`=rowsof(`M')' {
            forvalues j = 1/`=colsof(`M')' {
                post WRPOST ("`tag'") ("matrix") ("`m'") (`i') (`j') (`M'[`i', `j']) ("")
            }
        }
    }
    quietly describe, varlist
    local vl "`r(varlist)'"
    local types
    foreach v of local vl {
        local types "`types' `: type `v''"
    }
    post WRPOST ("`tag'") ("data") ("k") (0) (0) (c(k)) ("")
    wr_post_text "`tag'" data varlist `"`vl'"'
    wr_post_text "`tag'" data types `"`types'"'
    local sb : sortedby
    post WRPOST ("`tag'") ("data") ("sortedby") (0) (0) (.) (`"`sb'"')
    assert `"`sb'"' == `"`sortbefore'"'
    tempvar sig
    quietly generate byte wr_esample = e(sample)
    quietly count if wr_esample
    post WRPOST ("`tag'") ("esample") ("count") (0) (0) (r(N)) ("")
    quietly generate double `sig' = _n * wr_esample
    quietly summarize `sig', meanonly
    post WRPOST ("`tag'") ("esample") ("sum_of_rows") (0) (0) (r(sum)) ("")
    drop `sig'
    quietly datasignature
    post WRPOST ("`tag'") ("data") ("datasignature") (0) (0) (.) (`"`r(datasignature)'"')
    if ("$WR_SNAP" == "1") quietly save "wr_`tag'.dta", replace
    drop wr_esample
end

capture program drop wr_case
program define wr_case
    gettoken tag 0 : 0
    gettoken snap 0 : 0
    global WR_SNAP = ("`snap'" == "snap")
    local sb : sortedby
    display as text "WR_CASE_BEGIN `tag'"
    capture noisily `0'
    local rc = _rc
    display as text "WR_CASE_END `tag' rc=`rc'"
    wr_record `tag' `rc' `"`sb'"'
end

if ("`adopath'" != "" & "`mode'" != "compare") {
    adopath ++ `"`adopath'"'
    quietly findfile xhdfe.ado
    assert `"`r(fn)'"' == `"`adopath'/xhdfe.ado"'
    display as text `"xhdfe.ado: `r(fn)'"'
}
* Package T (16dec2026): xhdfe reads no XHDFE_ variable of the process outside compatibility(environment). The runner
* gives each leg its settings in WR_SETTINGS (profile_cpu(on) in every leg; wide_id_read(off), fused_read(off),
* parallel_read(off) or parallel_read_pretouch(off) in the legs that turn one off), which reach every fit through
* this session list. XHDFE_TEST_WIDE_ID_READ_ANOMALY, a test hook, is still read from the process (anomaly leg).
local leg_settings : environment WR_SETTINGS
* The settings that turn off the changes after 2.43.0, in a package that has them (24dec2026: later_switches.sh).
local later_settings : environment XH_LATER_SETTINGS
global XHDFE_OPTSETTINGS `"`leg_settings' `later_settings'"'
display as text `"wide_id_read_contract settings: $XHDFE_OPTSETTINGS"'

if ("`mode'" == "fit") {
    * postfile takes no strL; str2045 holds every text recorded here.
    postfile WRPOST str32 tag str12 kind str48 name int i int j double value str2045 text ///
        using "wr.dta", replace
    wr_data 500000
    * The wide worker id as a fixed effect and as the cluster (the same variable).
    wr_case fe_wide nosnap xhdfe y x1 x2, absorb(wid firm) vce(cluster wid) numthreads(16)
    wr_case cl_wide nosnap xhdfe y x1 x2, absorb(worker firm) vce(cluster cwide) numthreads(16)
    wr_case fe_cl_wide nosnap xhdfe y x1 x2, absorb(wid firm) vce(cluster cwide) numthreads(16)
    * A repeated fixed effect (fe_dup_map): the wide id with its own slope.
    wr_case dup nosnap xhdfe y x1 x2, absorb(wid##c.z firm) numthreads(16)
    wr_case float nosnap xhdfe y x1 x2, absorb(wfl firm) numthreads(16)
    wr_case negative nosnap xhdfe y x1 x2, absorb(wneg firm) numthreads(16)
    wr_case fraction nosnap xhdfe y x1 x2, absorb(wfrac firm) numthreads(16)
    wr_case late nosnap xhdfe y x1 x2, absorb(wlate firm) numthreads(16)
    wr_case ifin nosnap xhdfe y x1 x2 if keep in 1001/490000, absorb(wid firm) numthreads(16)
    wr_case outputs snap xhdfe y x1 x2, absorb(wid firm, savefe) residuals(r1) ///
        vce(cluster cwide) numthreads(16)
    wr_case t1 nosnap xhdfe y x1 x2, absorb(wid firm) vce(cluster wid) numthreads(1)
    wr_case tauto nosnap xhdfe y x1 x2, absorb(wid firm) vce(cluster wid)
    wr_case t24 nosnap xhdfe y x1 x2, absorb(wid firm) vce(cluster wid) numthreads(24)
    wr_data 20000
    wr_case small snap xhdfe y x1 x2, absorb(wid firm) vce(cluster cwide) numthreads(16)
    wr_group_data
    wr_case ind snap xhdfe gy gx, absorb(gfe) group(gid) individual(iidw) aggregation(mean) ///
        vce(robust) numthreads(16)
    foreach problem in negative fraction huge several {
        wr_group_data `problem'
        wr_case ind_`problem' nosnap xhdfe gy gx, absorb(gfe) group(gid) individual(iidw) ///
            aggregation(mean) vce(robust) numthreads(16)
    }
    postclose WRPOST
    use "wr.dta", clear
    quietly keep if kind == "rc"
    assert _N == 19
    assert value == 0 if substr(tag, 1, 4) != "ind_"
    assert value == 198 if substr(tag, 1, 4) == "ind_"
}
else if ("`mode'" == "compare") {
    * scope "results" (package T, 16dec2026), for the legs that switch the read path off or make it fail, against a
    * reference from before phase 3 (a reference with it runs the same legs; then everything is compared): left out of
    * both sides are the e(opt_*) macros and matrices, which record the leg's own settings and the routes they produce,
    * and the read path's own diagnostics, which describe the path the leg changes: the e(read_*) results (package D,
    * after phase 3) and e(threads_used) and e(parallel_workers_active), which count the read's team (the automatic fit:
    * 48 with the team read, 16 without). Every estimate, the sample, the saved outputs and the data are compared.
    * Without it, everything is.
    if (!inlist("`scope'", "", "all", "results")) {
        display as error "unknown compare scope `scope'"
        exit 198
    }
    local out_of_scope (substr(name, 1, 4) == "opt_" & kind != "scalar") | ///
        (inlist(kind, "scalar", "macro") & (substr(name, 1, 5) == "read_" | ///
        inlist(name, "threads_used", "parallel_workers_active")))
    use "../`other'/wr.dta", clear
    wr_occupancy
    if ("`scope'" == "results") quietly drop if `out_of_scope'
    rename (value text) (value_b text_b)
    tempfile b
    quietly save `b'
    use "../`leg'/wr.dta", clear
    wr_occupancy
    if ("`scope'" == "results") {
        quietly count if `out_of_scope'
        display as text "read-path diagnostics and e(opt_*) left out (scope results): " r(N) " records"
        quietly drop if `out_of_scope'
    }
    merge 1:1 tag kind name i j using `b'
    run ../later_additions.do
    list tag kind name i j if _merge != 3, noobs abbreviate(24)
    assert _merge == 3
    generate byte same = (value == value_b | (missing(value) & missing(value_b))) & text == text_b
    * A wall-clock duration differs between any two runs: present, not compared.
    generate byte timing = kind == "scalar" & strpos(name, "elapsed") > 0
    quietly count if timing & !same
    display as text "timing values not compared: " r(N)
    replace same = 1 if timing
    * The package's version and date, e(version), are its identity, not a result: present in both, not
    * compared (package I, 2.43.0: the reference can be an earlier release). Every other record is.
    generate byte identity = kind == "macro" & name == "version"
    quietly count if identity & !same
    display as text "version identity not compared: " r(N)
    replace same = 1 if identity
    list tag kind name i j value value_b if !same, noobs abbreviate(24)
    list tag kind name text text_b if !same & text != text_b, noobs abbreviate(24)
    assert same
    quietly levelsof tag, local(tags) clean
    local ntags : word count `tags'
    display as text "compared cases (`ntags'): `tags'"
    assert `ntags' == 19
    local nfiles 0
    foreach t in outputs small ind {
        quietly describe using "../`other'/wr_`t'.dta", varlist
        local vb "`r(varlist)'"
        use "../`leg'/wr_`t'.dta", clear
        quietly describe, varlist
        assert "`r(varlist)'" == "`vb'"
        cf _all using "../`other'/wr_`t'.dta"
        local ++nfiles
    }
    display as text "full copies compared: `nfiles'"
}
else {
    display as error "unknown mode `mode'"
    exit 198
}
display as text "WR_PASS `mode'"
