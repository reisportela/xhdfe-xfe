version 14.0
clear all
set more off
set processors 2
local ado : env XHDFE_STATA_ADOPATH
local nt : env F_THREADS
if "`nt'" == "" local nt 4
adopath ++ "`ado'"

* Inject failures into private copies. Each insertion point must occur exactly
* once. The normal calls still use the package's original ado and plugin.
mata:
void xhdfe_output_copy(string scalar source, string scalar destination,
                       string scalar command, string scalar anchor,
                       string scalar injection, real scalar after)
{
    string colvector lines
    real colvector at
    real scalar handle, i

    lines = cat(source)
    at = selectindex(strpos(strtrim(lines), anchor) :== 1)
    if (rows(at) != 1) _error(3498, "expected exactly one injection point: " + anchor)
    if (command != "") {
        at = selectindex(strpos(lines, "program define " + command) :== 1)
        if (rows(at) != 1) _error(3498, "expected exactly one program: " + command)
        lines[at] = subinstr(lines[at], "program define " + command,
                            "program define trial_" + command, 1)
        at = selectindex(strpos(strtrim(lines), anchor) :== 1)
    }
    handle = fopen(destination, "w")
    for (i = 1; i <= rows(lines); i++) {
        if (i == at & !after) fput(handle, injection)
        fput(handle, lines[i])
        if (i == at & after) fput(handle, injection)
    }
    fclose(handle)
}
end

foreach command in xhdfeakm xhdfeconnected xhdfegelbach xhdfegelbachetable xhdfegelbachbootstrap {
    quietly findfile `command'.ado
    assert `"`r(fn)'"' == `"`ado'/`command'.ado"'
    local file `"`r(fn)'"'
    tempfile copy
    if "`command'" == "xhdfeakm" {
        mata: xhdfe_output_copy(st_local("file"), st_local("copy"), st_local("command"), ///
            "di as txt " + char(34) + "AKM + leave-out", "error 1", 0)
    }
    else if "`command'" == "xhdfeconnected" {
        mata: xhdfe_output_copy(st_local("file"), st_local("copy"), st_local("command"), ///
            "di as txt " + char(34) + "Leave-one-out connected set", "error 1", 0)
    }
    else if "`command'" == "xhdfegelbach" {
        mata: xhdfe_output_copy(st_local("file"), st_local("copy"), st_local("command"), ///
            "return matrix total_cov = ", "if " + char(34) + char(96) + ///
            "generate'" + char(34) + " == " + char(34) + "g" + char(34) + " error 1", 0)
    }
    else if "`command'" == "xhdfegelbachetable" {
        mata: xhdfe_output_copy(st_local("file"), st_local("copy"), st_local("command"), ///
            "args format handle panel coefficient component", "if " + char(34) + ///
            char(96) + "component'" + char(34) + " == " + char(34) + "A" + char(34) + " exit 459", 1)
    }
    else {
        * Seeds distinguish the interrupted draw, the interrupted return
        * and a successful run with a space in the temporary file name.
        tempfile interrupted late stage
        local folder "`stage' test space"
        mkdir "`folder'"
        * The detour through an empty directory points to the original
        * registered tempfile, so Stata also removes the synthetic dataset.
        mata: st_local("pathhook", "if (" + char(96) + "seed' == 44) mata: st_local(" + ///
            char(34) + "__xgel_boot_base" + char(34) + ", " + char(34) + ///
            st_local("folder") + "/../" + char(34) + " + pathbasename(st_local(" + ///
            char(34) + "__xgel_boot_base" + char(34) + ")))")
        mata: xhdfe_output_copy(st_local("file"), st_local("interrupted"), st_local("command"), ///
            "quietly use ", "if (" + char(96) + "seed' == 42 & " + char(96) + "b' == 2) error 1", 1)
        mata: xhdfe_output_copy(st_local("interrupted"), st_local("late"), "", ///
            "return matrix bootstrap_delta_ci = ", "if (" + char(96) + "seed' == 43) error 1", 0)
        mata: xhdfe_output_copy(st_local("late"), st_local("copy"), "", ///
            "tempfile __xgel_boot_base", st_local("pathhook"), 1)
    }
    run `"`copy'"'
}

range x 1 120 120
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate int w = ceil(x/4)
generate byte f = 1 + mod(x-1,4)
quietly regress y x if x<=60
generate byte original_sample = e(sample)
foreach v in k_keep k_alpha k_psi l {
    generate double `v' = 7
}
local failures 0
local akm trial_xhdfeakm y, worker(w) firm(f) threads(`nt')
local connected trial_xhdfeconnected w f, threads(`nt')
local gelbach trial_xhdfegelbach y, x1(x) x2groups(A=z) threads(`nt')
foreach case in akm connected gelbach {
    local options generate(g) shares(base)
    if "`case'" == "akm" local options generate(k) replace
    if "`case'" == "connected" local options generate(l) replace
    capture quietly ``case'' `options'
    local rc = _rc
    local n = r(n_obs_input)
    local empty = missing(r(n_obs_input)) & ///
        missing(r(n_obs)) & "`r(cmd)'" == ""
    display "T5 `case' rc=" `rc' " n_obs_input=" `n' " empty=" `empty'
    assert `rc' == 1
    local failures = `failures' + !`empty'
    if "`case'" == "akm" {
        capture assert k_keep == 7 & k_alpha == 7 & k_psi == 7
    }
    else if "`case'" == "connected" {
        capture assert l == 7
    }
    else {
        capture confirm variable g, exact
        local absent = (_rc == 111)
        capture confirm matrix r(delta)
        local absent = `absent' & (_rc == 111)
        capture assert `absent'
    }
    local preserved = (_rc == 0)
    display "OUTPUT `case' preserved=" `preserved'
    local failures = `failures' + !`preserved'
    assert e(sample) == original_sample & "`e(cmd)'" == "regress"
}

* TBL10. The first row is written, then the component A fails.
tempfile existing fresh
tempname handle
file open `handle' using "`existing'", write text
file write `handle' "complete table sentinel" _n
file close `handle'
foreach target in existing fresh {
    quietly xhdfegelbach y, x1(x) x2groups(A=z) threads(`nt')
    capture quietly trial_xhdfegelbachetable, panels(levels) format(csv) saving("``target''") replace
    local rc = _rc
    assert `rc' == 459
    if "`target'" == "existing" {
        file open `handle' using "`existing'", read text
        file read `handle' line
        local preserved = ("`line'" == "complete table sentinel")
        file read `handle' line
        local preserved = `preserved' & (r(eof) == 1)
        file close `handle'
    }
    else {
        capture confirm file "`fresh'"
        local preserved = (_rc == 601)
    }
    display "TBL10 `target' rc=" `rc' " preserved=" `preserved'
    local failures = `failures' + !`preserved'
}

* B1 and B2. Compare the entire caller dataset and RNG state after each call.
quietly datasignature
local source "`r(datasignature)'"
foreach seed in 42 43 44 {
    set seed 89071
    local before = c(rngstate)
    capture quietly trial_xhdfegelbachbootstrap y, x1(x) x2groups(A=z) ///
        method(pairs) reps(3) minvalid(2) seed(`seed') threads(`nt')
    local rc = _rc
    local valid = r(reps_valid)
    local restored = ("`before'" == c(rngstate))
    display "BOOT seed=" `seed' " rc=" `rc' " valid=" `valid' " rng=" `restored'
    if `seed' == 44 {
        local failures = `failures' + !(`rc' == 0 & `valid' == 3)
    }
    else {
        assert `rc' == 1
        local failures = `failures' + !missing(`valid')
        capture confirm matrix r(bootstrap_total_share_base_ci)
        local failures = `failures' + (_rc != 111)
        capture confirm matrix r(bootstrap_ledger)
        local failures = `failures' + (_rc != 111)
    }
    local failures = `failures' + !`restored'
    quietly datasignature
    assert "`source'" == "`r(datasignature)'"
    assert e(sample) == original_sample & "`e(cmd)'" == "regress"
}
display "$XHDFE_PLUGIN_PATH_INTERNAL"
display "OUTPUT failures=" `failures'
assert `failures' == 0
display "XHDFE_SAIDAS_PARIDADE_PASS"
