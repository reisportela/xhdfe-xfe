* Package A, item A3: own test of the degrees-of-freedom components (control against candidate),
* run by tests/stata/dof_team_contract.sh (moved here from the package's evidence on 23nov2026,
* correction M4; Verifications/plano_perf_pos_2342_20261122/pacote_a/a3/test/a3_dof_test.do).
* Synthetic panel of 1 200 000 rows (above the 2^20 rows of the team paths), generated here from a
* fixed seed: four effects whose pairs have one or several components, below and above the 2^28 cells
* of the marking path, each written in four encodings that give the four lookups of the core (dense:
* every level of a compact range; densemap: a compact range with holes; rows: a range above 2n that
* the bitmap index takes on a team; sparse: a range too wide for the index). Every fit dumps every
* e() scalar, macro and matrix in hex, and the sum, extremes and signature of the groupvar() variable.
* Two arms are equal when their dumps are equal line by line. Aggregates only. After the fits it
* prints "A3_BOUND <path>", the plugin xhdfe.ado bound ($XHDFE_PLUGIN_PATH_INTERNAL), then A3_DONE.
* env: A3_ADO (ado folder), A3_OUT (dump file), A3_THREADS (a number, or auto: no numthreads()),
*      A3_ONLY (optional list of fit tags), A3_SETTINGS (the leg's settings, package T)
version 18.0
clear all
set more off
local ADO : environment A3_ADO
local OUT : environment A3_OUT
local N   : environment A3_THREADS
global A3_ONLY : environment A3_ONLY
global A3_THR ""
if "`N'" != "auto" {
    set processors `=min(`N', 16)'
    global A3_THR "numthreads(`N')"
}
adopath ++ "`ADO'"
* Package T (16dec2026): xhdfe reads no XHDFE_ variable of the process outside compatibility(environment). The leg's
* settings (reduced_pcg_apply_fine(1) in every leg; profile_cpu(on) as well in the control and verify legs) come from
* the runner in A3_SETTINGS and reach every fit through this session list.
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

* a3_fit <handle> <tag> <groupvar 0/1> : <command>   (numthreads and tolerance appended)
capture program drop a3_fit
program define a3_fit
    gettoken handle 0 : 0
    gettoken tag 0 : 0
    gettoken gv 0 : 0, parse(" :")
    gettoken colon 0 : 0, parse(":")
    if (`"$A3_ONLY"' != "" & !strpos(" $A3_ONLY ", " `tag' ")) exit
    capture drop gv_
    local gvopt ""
    if (`gv') local gvopt "groupvar(gv_)"
    display as text "A3_FIT_BEGIN `tag'"
    capture noisily `0' tolerance(1e-8) abscachemode(off) $A3_THR `gvopt'
    local rc = _rc
    a3_dump `handle' `tag' `rc'
    if (`gv' & !`rc') {
        capture confirm variable gv_
        if (_rc) {
            file write `handle' "`tag' groupvar missing" _n
        }
        else {
            quietly summarize gv_
            file write `handle' "`tag' gv n " %21x (r(N)) " sum " %21x (r(sum)) " min " %21x (r(min)) " max " %21x (r(max)) _n
            _datasignature gv_
            file write `handle' `"`tag' gv sig `r(datasignature)'"' _n
        }
    }
    display as text "A3_FIT_END `tag' rc=`rc'"
end

tempname fh
file open `fh' using "`OUT'", write text replace

set seed 20261122
set obs 1200000
gen byte k = floor(4 * runiform())
* a: 20 000 levels in 4 blocks, b: 15 000 levels in the same 4 blocks (pair a-b: 4 components,
* 3e8 cells, above 2^28), c: 500 levels, d: 30 levels split by c (pair c-d: 2 components)
gen long ua = k * 5000 + floor(5000 * runiform())
gen long ub = k * 3750 + floor(3750 * runiform())
gen long uc = floor(500 * runiform())
gen long ud = cond(uc < 250, floor(15 * runiform()), 15 + floor(15 * runiform()))
foreach v in a b c d {
    gen long `v'_dense = u`v' + 1
    gen long `v'_densemap = 2 * u`v' + 1
}
gen long a_rows = 13 + ua * 997
gen long b_rows = 13 + ub * 997
gen long c_rows = 13 + uc * 9973
gen long d_rows = 13 + ud * 997000
gen long a_sparse = 7 + ua * 100000
gen long b_sparse = 7 + ub * 140000
gen long c_sparse = 7 + uc * 4000000
gen long d_sparse = 7 + ud * 70000000
gen double x1 = rnormal()
gen double x2 = rnormal() + uc / 1000
gen double w = 0.25 + 1.5 * runiform()
gen double y = 0.5 * x1 - 0.25 * x2 + ua / 20000 + ub / 15000 + uc / 500 + ud / 30 + rnormal()
_datasignature
file write `fh' `"data sig `r(datasignature)'"' _n

local rob "vce(robust)"
* two effects (one pair: the paths of today, unchanged)
a3_fit `fh' d2_above_rows 0 : xhdfe y x1 x2, absorb(a_rows b_dense) `rob'
a3_fit `fh' d2_above_gv 1 : xhdfe y x1 x2, absorb(a_dense b_densemap) `rob'
a3_fit `fh' d2_below_gv 1 : xhdfe y x1 x2, absorb(a_densemap c_rows) `rob'
* three effects
a3_fit `fh' d3_dense 0 : xhdfe y x1 x2, absorb(a_dense b_dense c_dense) `rob'
a3_fit `fh' d3_dense_gv 1 : xhdfe y x1 x2, absorb(a_dense b_dense c_dense) `rob'
a3_fit `fh' d3_mixed 0 : xhdfe y x1 x2, absorb(a_rows b_densemap c_dense) `rob'
a3_fit `fh' d3_mixed_gv_aw 1 : xhdfe y x1 x2 [aw=w], absorb(a_rows b_densemap c_dense) `rob'
a3_fit `fh' d3_rows 0 : xhdfe y x1 x2, absorb(c_rows d_rows a_rows) `rob'
a3_fit `fh' d3_sparse 0 : xhdfe y x1 x2, absorb(a_sparse b_rows c_densemap) `rob'
a3_fit `fh' d3_pairwise 0 : xhdfe y x1 x2, absorb(b_dense c_densemap d_rows) `rob' dofadjustments(pairwise)
a3_fit `fh' d3_firstpair 0 : xhdfe y x1 x2, absorb(b_dense c_densemap d_rows) `rob' dofadjustments(firstpair)
a3_fit `fh' d4_cluster 0 : xhdfe y x1 x2, absorb(a_dense b_rows c_dense d_densemap) vce(cluster a_dense)
* four effects
a3_fit `fh' d4_dense 0 : xhdfe y x1 x2, absorb(a_dense b_dense c_dense d_dense) `rob'
a3_fit `fh' d4_mixed_gv 1 : xhdfe y x1 x2, absorb(a_densemap b_rows c_dense d_rows) `rob'
a3_fit `fh' d4_mixed_aw 0 : xhdfe y x1 x2 [aw=w], absorb(a_densemap b_rows c_dense d_rows) `rob'
a3_fit `fh' d4_sparse 0 : xhdfe y x1 x2, absorb(a_dense b_dense c_sparse d_dense) `rob'
a3_fit `fh' d4_unadj 0 : xhdfe y x1 x2, absorb(d_densemap c_rows b_dense a_rows)

file close `fh'
* the plugin the fits ran: xhdfe.ado binds the xhdfe.plugin beside the xhdfe.ado Stata finds
display "A3_BOUND $XHDFE_PLUGIN_PATH_INTERNAL"
display "A3_DONE"
