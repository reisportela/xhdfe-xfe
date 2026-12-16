* Package H (15dec2026; Astra's round 25, A4): the trace line `xhdfe reduced_pcg event=runs` and the row
* reduced_pcg_runs of e(opt_diagnostics) say the same where reducedpcgruns(on) asks for the runs: eligible in both
* where they act, not eligible in both where the geometry refuses them. Before the correction the trace said
* eligible=1 for a refusal by the geometry. Synthetic data: the periodic grid of the runs mode of
* optimisation_diagnostics.do (128 x 24 firms, 256 months, two workers per initial firm), whose joint factor's probe
* closes with "budget"; run by runs_trace_geometry_contract.sh, one fresh session per order, the trace on stderr.
*   sorted     rows by worker and month: the runs act
*   unsorted   rows by month and worker: the rows are not sorted by the eliminated effect, a refusal by the geometry
* One line RTG order=<order> eligible=<column 3> used=<column 6> reason=<e(opt_diagnostic_detail)'s>, then RTG_PASS.
*   do runs_trace_geometry_contract.do <package stata dir> <sorted|unsorted>
args package order
version 16
clear all
set more off
set linesize 255
set processors 4
adopath ++ "`package'"
quietly findfile xhdfe.ado
assert "`r(fn)'" == "`package'/xhdfe.ado"
set seed 20261215
set obs 6144
generate long worker = _n - 1
generate byte j = mod(worker,2)
generate int f0 = floor(worker/2)
generate int f1 = cond(j == 1, floor(f0/24), mod(floor(f0/24)+1,128))*24 + ///
    cond(j == 0, mod(f0,24), mod(mod(f0,24)+1,24))
expand 256
bysort worker: generate int month = _n - 1
generate int firm = cond(month < 128, f0, f1)
generate double x1 = cond(mod(mod(firm,24)+month,2) == 0, 1, -1) + ///
    cond(j == 0, cond(firm < 1536, 1, -1)*cond(month < 128, 1, -1), 0)
forvalues k = 2/5 {
    generate double x`k' = rnormal()
}
generate double y = .5*x1 - .3*x2 + .2*x3 + rnormal()
if ("`order'" == "sorted") sort worker month
else if ("`order'" == "unsorted") sort month worker
else exit 198
quietly xhdfe y x1-x5, absorb(worker firm month) vce(cluster worker) numthreads(4) gpubackend(cpu) ///
    absorptioncachemode(off) reducedpcgruns(on) optsettings(reduced_pcg_trace(1))
matrix D = e(opt_diagnostics)
local r = rownumb(D, "reduced_pcg_runs")
local reason
local detail " `e(opt_diagnostic_detail)' "
local at = strpos("`detail'", " reduced_pcg_runs=")
if (`at') {
    local reason = substr("`detail'", `at' + 18, .)
    gettoken reason : reason
}
display "RTG order=`order' eligible=" D[`r',3] " used=" D[`r',6] " reason=`reason'"
display "RTG_PASS `order'"
