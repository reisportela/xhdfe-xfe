* Package A, item A3: stress of the lock-free union (links all along the pass, no early exit) and of the
* coarsened recursion, run by tests/stata/dof_team_contract.sh (moved here on 23nov2026, correction M4;
* Verifications/plano_perf_pos_2342_20261122/pacote_a/a3/test/a3_stress.do).
* Synthetic panels of 1 200 000 rows generated here (fixed seed):
*   20 000 blocks: f (5 levels per block, 100 000), g (3 per block, 60 000), h (the block, 20 000), m (50
*   levels across blocks): pairs f-g, f-h, g-h with 20 000 components each, pairs with m connected;
*   100 000 blocks: f2, g2 (2 levels per block, 200 000 each) and h2 (the block): about 10^5 components;
*   r = h / 4 (5 000 levels, a function of h): coarsened away, so the recursion counts the pairs of the
*   other four effects (two or more pairs: the team pass).
* Each fit dumps every e() scalar, macro and matrix in hex and the groupvar() variable's aggregates and
* signature (a3_dof_test.do). After the fits it prints "A3_BOUND <path>", the plugin xhdfe.ado
* bound ($XHDFE_PLUGIN_PATH_INTERNAL), then A3_DONE. env: A3_ADO, A3_OUT, A3_THREADS (a number or auto),
* A3_SETTINGS (the leg's settings, package T)
version 18.0
clear all
set more off
local ADO : environment A3_ADO
local OUT : environment A3_OUT
local N   : environment A3_THREADS
global A3_ONLY ""
global A3_THR ""
if "`N'" != "auto" {
    set processors `=min(`N', 16)'
    global A3_THR "numthreads(`N')"
}
adopath ++ "`ADO'"
* Package T (16dec2026): the leg's settings come from the runner in A3_SETTINGS and reach every fit through this
* session list (xhdfe reads no XHDFE_ variable of the process outside compatibility(environment)).
local settings : environment A3_SETTINGS
* The settings that turn off the changes after 2.43.0, in a package that has them (24dec2026: later_switches.sh).
local later_settings : environment XH_LATER_SETTINGS
global XHDFE_OPTSETTINGS `"`settings' `later_settings'"'
display as text `"A3_SETTINGS $XHDFE_OPTSETTINGS"'

capture program drop a3_dump
program define a3_dump
    args handle tag rc
    file write `handle' "`tag' rc " (`rc') _n
    if (`rc') exit
    local sc : e(scalars)
    foreach s of local sc {
        file write `handle' "`tag' s:`s' " %21x (e(`s')) _n
    }
    local mc : e(macros)
    foreach m of local mc {
        local v `"`e(`m')'"'
        file write `handle' `"`tag' m:`m' "' `"`macval(v)'"' _n
    }
    local mt : e(matrices)
    foreach m of local mt {
        tempname M
        matrix `M' = e(`m')
        local r = rowsof(`M')
        local c = colsof(`M')
        file write `handle' "`tag' M:`m' `r'x`c'" _n
        forvalues i = 1/`r' {
            forvalues j = 1/`c' {
                file write `handle' "`tag' M:`m'[`i',`j'] " %21x (`M'[`i',`j']) _n
            }
        }
    }
end

capture program drop a3_fit
program define a3_fit
    gettoken handle 0 : 0
    gettoken tag 0 : 0
    gettoken gv 0 : 0, parse(" :")
    gettoken colon 0 : 0, parse(":")
    capture drop gv_
    local gvopt ""
    if (`gv') local gvopt "groupvar(gv_)"
    display as text "A3_FIT_BEGIN `tag'"
    capture noisily `0' tolerance(1e-8) abscachemode(off) $A3_THR `gvopt'
    local rc = _rc
    a3_dump `handle' `tag' `rc'
    if (`gv' & !`rc') {
        quietly summarize gv_
        file write `handle' "`tag' gv n " %21x (r(N)) " sum " %21x (r(sum)) " min " %21x (r(min)) " max " %21x (r(max)) _n
        _datasignature gv_
        file write `handle' `"`tag' gv sig `r(datasignature)'"' _n
    }
    display as text "A3_FIT_END `tag' rc=`rc'"
end

tempname fh
file open `fh' using "`OUT'", write text replace
set seed 20261124
set obs 1200000
gen long k = floor(20000 * runiform())
gen long f = k * 5 + floor(5 * runiform())
gen long g = k * 3 + floor(3 * runiform())
gen long h = k
gen long m = floor(50 * runiform())
gen long r = floor(k / 4)
gen long k2 = floor(100000 * runiform())
gen long f2 = k2 * 2 + floor(2 * runiform())
gen long g2 = k2 * 2 + floor(2 * runiform())
gen long h2 = k2
foreach v in f g h f2 g2 h2 {
    gen long `v'_d = `v' + 1
}
gen long f_rows = 13 + f * 997
gen long h2_rows = 13 + h2 * 211
gen double x1 = rnormal()
gen double x2 = rnormal() + mod(k, 7) / 10
gen double y = 0.5 * x1 - 0.25 * x2 + mod(k, 13) / 13 + mod(k2, 11) / 11 + rnormal()
_datasignature
file write `fh' `"data sig `r(datasignature)'"' _n
local rob "vce(robust)"
a3_fit `fh' s_fgh 0 : xhdfe y x1 x2, absorb(f_d g_d h_d) `rob'
a3_fit `fh' s_fghm_gv 1 : xhdfe y x1 x2, absorb(f_d g_d h_d m) `rob'
a3_fit `fh' s_rows 0 : xhdfe y x1 x2, absorb(f_rows g_d h_d m) `rob'
a3_fit `fh' s_1e5 0 : xhdfe y x1 x2, absorb(f2_d g2_d h2_d) `rob'
a3_fit `fh' s_1e5_rows 0 : xhdfe y x1 x2, absorb(f2_d g2_d h2_rows m) `rob'
a3_fit `fh' s_coarse 0 : xhdfe y x1 x2, absorb(r f_d g_d h_d m) `rob'
a3_fit `fh' s_coarse_pw 0 : xhdfe y x1 x2, absorb(f_d r g_d h_d m) `rob' dofadjustments(pairwise)
file close `fh'
* the plugin the fits ran: xhdfe.ado binds the xhdfe.plugin beside the xhdfe.ado Stata finds
display "A3_BOUND $XHDFE_PLUGIN_PATH_INTERNAL"
display "A3_DONE"
