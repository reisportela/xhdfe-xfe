* An incomplete expression in tolerance(), such as tolerance(1+), is refused with r(198) and a message that names the
* option, both in xhdfe and in the reader of the resident route. The message had been lost and only the code was left.
* The resident reader is called directly, so no device is needed.
version 16
clear all
set more off
set linesize 200
local adopath : environment XHDFE_STATA_ADOPATH
if ("`adopath'" != "") adopath ++ "`adopath'"
which xhdfe
which xhdfe_rgpu

set obs 40
generate byte id = 1 + mod(_n, 4)
generate double x = mod(7*_n, 11)
generate double y = x + mod(_n, 3)

* The reader is a subprogram of xhdfe_rgpu.ado: running the file defines it.
quietly findfile xhdfe_rgpu.ado
run "`r(fn)'"

* Whether a transcript, which can be empty, holds the message.
mata:
string scalar said(string scalar file, string scalar message)
{
    string colvector lines
    lines = cat(file)
    return(rows(lines) ? strofreal(any(strpos(lines, message))) : "0")
}
end

local message "tolerance() requires a number or a numerical expression"
foreach reader in xhdfe resident {
    foreach form in 1+ 1- 1* 1/ 2^ 2^^3 1e 1e- 1d+ () 1/100 1e-6 {
        local valid = inlist("`form'", "1/100", "1e-6")
        * An earlier fit, which a refused one must clear.
        quietly xhdfe y x, absorb(id) gpubackend(cpu) numthreads(2)
        local tolerance
        tempfile transcript
        tempname record
        quietly log using "`transcript'", text name(`record')
        if ("`reader'" == "xhdfe") {
            capture noisily xhdfe y x, absorb(id) tolerance(`form') gpubackend(cpu) numthreads(2)
        }
        else capture noisily _xhdfe_rgpu_tolerance initial tolerance(`form')
        local rc = _rc
        quietly log close `record'
        mata: st_local("told", said(st_local("transcript"), st_local("message")))
        display "TOLERANCE_MESSAGE `reader' [`form'] rc=`rc' message=`told'"
        assert `rc' == cond(`valid', 0, 198) & `told' == !`valid'
        if ("`reader'" == "xhdfe") assert "`e(cmd)'" == cond(`valid', "xhdfe", "")
        else if (`valid') assert real("`tolerance'") == (`form')
    }
}
display "TOLERANCE_MESSAGE_CONTRACT PASS"
