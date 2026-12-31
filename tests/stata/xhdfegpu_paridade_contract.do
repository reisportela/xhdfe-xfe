version 16.0
clear all
set more off
set linesize 200
set processors 2
local ado : env XHDFE_STATA_ADOPATH
assert "`ado'" != ""
adopath ++ "`ado'"
tempfile root
local mock "`root' test's receipt"
mkdir "`mock'"
copy "`ado'/xhdfegpu.ado" "`mock'/xhdfegpu.ado"
tempname helper
* This synthetic helper reads the request and writes only the receipt.
* It never loads a plugin, runs a smoke test, builds or installs anything.
file open `helper' using "`mock'/recovery.txt", write text
file write `helper' "synthetic journal" _n
file close `helper'
file open `helper' using "`mock'/xhdfegpu-smoke.do", write text
file write `helper' "error 999" _n
file close `helper'
file open `helper' using "`mock'/xhdfegpu-install.sh", write text
file write `helper' "#!/bin/bash" _n "set -eu" _n
file write `helper' `"mapfile -t spec < "\$1""' _n
file write `helper' `"[[ \${#spec[@]} == 14 ]] || exit 58"' _n
file write `helper' `"case "\${spec[2]}" in"' _n
file write `helper' `"  none) exit 7 ;;"' _n
file write `helper' `"  incomplete) printf '0\n' > "\$2" ;;"' _n
file write `helper' `"  partial) printf '%s\n' 0 portable 90 "\${spec[6]}" > "\$2" ;;"' _n
file write `helper' `"  refusal) printf '603\n' > "\$2"; exit 7 ;;"' _n
file write `helper' `"  missing) printf '601\n' > "\$2"; exit 7 ;;"' _n
file write `helper' `"  fail) printf '198\n' > "\$2"; exit 7 ;;"' _n
file write `helper' `"  *) target=portable; arch=90; plugin="\${spec[6]}"; companion="\${spec[8]}"; backup=; work="' _n
file write `helper' `"     case "\${spec[2]}" in"' _n
file write `helper' `"        wrong) target=other ;;"' _n
file write `helper' `"        mismatch) target=native ;;"' _n
file write `helper' `"        badarch) arch=abc ;;"' _n
file write `helper' `"        oldarch) arch=74 ;;"' _n
file write `helper' `"        otherarch) arch=80 ;;"' _n
file write `helper' `"        empty) plugin= ;;"' _n
file write `helper' `"        foreign) plugin=/no/such/xhdfe.plugin ;;"' _n
file write `helper' `"        absent) companion= ;;"' _n
file write `helper' `"        swapped) plugin="\${spec[8]}" ;;"' _n
file write `helper' `"        badbackup) backup=wrong ;;"' _n
file write `helper' `"        badwork) work=wrong ;;"' _n
file write `helper' `"        kept) work="\${spec[11]}"; backup="\${spec[9]%/*}/recovery.txt" ;;"' _n
file write `helper' `"        automatic) target=native; arch=120 ;;"' _n
file write `helper' `"        "path arch() inside"|ok|late|extra|cut|noend|unkept) ;;"' _n
file write `helper' `"        *) exit 58 ;;"' _n
file write `helper' `"     esac"' _n
file write `helper' `"     printf '%s\n' 0 "\$target" "\$arch" "\$plugin" "\$companion" "\$backup" > "\$2""' _n
file write `helper' `"     if [[ \${spec[2]} == cut ]]; then exit 0; fi"' _n
file write `helper' `"     if [[ \${spec[2]} == noend ]]; then printf '%s' "\$work" >> "\$2"; exit 0; fi"' _n
file write `helper' `"     printf '%s\n' "\$work" >> "\$2""' _n
file write `helper' `"     if [[ \${spec[2]} == extra ]]; then printf 'extra\n' >> "\$2"; fi"' _n
file write `helper' `"     if [[ \${spec[2]} == late ]]; then exit 7; fi ;;"' _n
file write `helper' "esac" _n
file close `helper'
adopath ++ "`mock'"
foreach file in xhdfegpu.ado xhdfegpu-install.sh xhdfegpu-smoke.do {
    findfile `file'
    assert `"`r(fn)'"' == `"`mock'/`file'"'
}
which xhdfegpu
findfile xhdfe.ado
assert "`r(fn)'"=="`ado'/xhdfe.ado"
findfile xfepout.ado
assert "`r(fn)'"=="`ado'/xfepout.ado"
capture program list xhdfegpu
assert _rc!=0
set obs 5
generate x = _n
generate y = x + sin(x)
quietly regress y x
scalar original_b = _b[x]

* First exercise successful returns, including both optional paths.
quietly xhdfegpu, source("path arch() inside")
assert r(gpu_ready)==1 & "`r(arch)'"=="sm_90"
capture quietly xhdfegpu, source(ok) arch()
assert _rc==198 & missing(r(gpu_ready))
foreach arch in 0 0.0 90.0 9e1 090 {
    local case = cond(`arch'==0, "automatic", "ok")
    quietly xhdfegpu, source(`case') arch(`arch')
    assert r(gpu_ready)==1 & "`r(arch)'"==cond(`arch'==0,"sm_120","sm_90")
}
foreach arch in -1 74 90.5 . "1 2" {
    capture quietly xhdfegpu, source(ok) arch(`arch')
    assert _rc==198 & missing(r(gpu_ready))
}
foreach tag in ok kept automatic {
    local opts cputarget(portable) arch(90)
    if "`tag'" == "kept" local opts `opts' keep
    if "`tag'" == "automatic" local opts
    quietly xhdfegpu, source(`tag') `opts'
    assert r(gpu_ready) == 1
    assert "`r(plugin)'" == "`ado'/xhdfe.plugin"
    assert "`r(xfepout_plugin)'" == "`ado'/xfepout.plugin"
    if "`tag'" == "automatic" {
        assert "`r(cputarget)'" == "native" & "`r(arch)'" == "sm_120"
    }
    else assert "`r(cputarget)'" == "portable" & "`r(arch)'" == "sm_90"
    if "`tag'" == "kept" {
        assert "`r(backup)'" == "`mock'/recovery.txt"
        assert "`r(workdir)'" == "`c(tmpdir)'"
    }
    else assert "`r(backup)'" == "" & "`r(workdir)'" == ""
    assert "`e(cmd)'" == "regress" & _b[x] == scalar(original_b)
}

* GPU2. Empty optional lines count as fields. Missing lines do not.
* GPU3. A complete receipt followed by exit 7 is also a failure.
foreach tag in incomplete none partial wrong mismatch badarch oldarch otherarch empty ///
    foreign absent swapped badbackup badwork extra cut noend unkept late fail refusal missing {
    local opts cputarget(portable) arch(90)
    if "`tag'" == "unkept" local opts `opts' keep
    local expected 198
    if "`tag'" == "refusal" local expected 603
    if "`tag'" == "missing" local expected 601
    capture noisily xhdfegpu, source(`tag') `opts'
    local rc = _rc
    display "GPU `tag' rc=`rc' ready=" r(gpu_ready)
    assert `rc' == `expected' & missing(r(gpu_ready))
    assert "`r(plugin)'" == "" & "`r(arch)'" == ""
    assert "`e(cmd)'" == "regress" & _b[x] == scalar(original_b)
}

* The status path is independent of the helper. Use missing-plugin
* placeholders so that no compiled module is loaded by the test.
foreach name in xhdfe xfepout {
    file open `helper' using "`mock'/`name'.ado", write text
    file write `helper' "* synthetic placeholder" _n
    file close `helper'
    findfile `name'.ado
    assert "`r(fn)'" == "`mock'/`name'.ado"
    capture confirm file "`mock'/`name'.plugin"
    assert _rc == 601
}
quietly xhdfegpu, status
assert "`r(xhdfe_build_source)'" == "missing" & "`r(xfepout_build_source)'" == "missing"
assert missing(r(xhdfe_cuda)) & missing(r(xfepout_cuda))
foreach option in "arch()" "arch( )" "ARCH()" "arch ()" "arch(0)" "arch(0.0)" "arch(90)" "keep" "force" ///
    "cputarget(portable)" "source(ok)" "zip(dummy)" "url(dummy)" {
    capture quietly xhdfegpu, status `option'
    local rc = _rc
    display "GPU1 status `option' rc=`rc'"
    assert `rc'==198 & "`r(xhdfe_build_source)'"==""
}
assert "`e(cmd)'" == "regress" & _b[x] == scalar(original_b)
display "XHDFEGPU_PARIDADE_PASS"
