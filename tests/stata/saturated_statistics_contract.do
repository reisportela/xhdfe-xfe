version 16
clear all
set more off
set linesize 255
args backend
if ("`backend'" == "") local backend cpu
local package : env XHDFE_STATA_ADOPATH
adopath ++ "`package'"
discard

program define saturation_legacy_result, eclass
    args old_flag importance
    ereturn local saturation_basis ""
    ereturn scalar saturated = `old_flag'
    if ("`importance'" == "importance") {
        ereturn local wtype iweight
        ereturn local wexp "= 1"
        ereturn scalar df_r_unadj = 0
    }
end

if ("`backend'" == "cpu") {
    set obs 960
    generate long row = _n-1
    generate byte fe_a = mod(floor(row/4),4)
    generate byte fe_b = mod(floor(row/16),4)
    generate double x = 2*mod(row,2)-1
    generate double noise = 2*mod(floor(row/2),2)-1
    generate double y = .75*x + 2*fe_a + fe_b + 2^(-30)*noise
    // Both signs balance within each cell. RSS is 960 * 2^-60 and x'x is 960.
    display "SATURATION_LOW_NOISE_BEGIN"
    xhdfe y x, absorb(fe_a fe_b) noconstant gpubackend(cpu) ///
        absorptionmethod(mlsmr) tolerancemode(reghdfe-comparable) numthreads(1)
    assert e(df_r) == 952 & e(saturated) == 0
    assert "`e(saturation_basis)'" == "design_df"
    assert abs(_b[x]-.75) <= 1e-9
    matrix low_noise_V = e(V)
    assert abs(low_noise_V[1,1]/(2^(-60)/952)-1) <= 1e-8
    display "SATURATION_LOW_NOISE_END"

    // Replay the old RSS-based classification on these same estimates.
    matrix low_noise_b = e(b)
    quietly saturation_legacy_result 1
    display "SATURATION_LEGACY_LOW_NOISE_BEGIN"
    xhdfe
    assert e(saturated) == 1 & e(df_r_unadj) == 952 & "`e(saturation_basis)'" == ""
    assert mreldif(low_noise_b, e(b)) == 0 & mreldif(low_noise_V, e(V)) == 0
    display "SATURATION_LEGACY_LOW_NOISE_END"

    quietly saturation_legacy_result 1 importance
    display "SATURATION_LEGACY_IMPORTANCE_BEGIN"
    xhdfe
    assert e(saturated) == 1 & e(df_r_unadj) == 0 & "`e(wtype)'" == "iweight"
    assert mreldif(low_noise_b, e(b)) == 0 & mreldif(low_noise_V, e(V)) == 0
    display "SATURATION_LEGACY_IMPORTANCE_END"

    // One cluster limits inferential degrees of freedom to zero.
    generate byte one_cluster = 1
    quietly xhdfe y x, absorb(fe_a fe_b) noconstant gpubackend(cpu) ///
        vce(cluster one_cluster) absorptionmethod(mlsmr) numthreads(1)
    assert e(N_clust) == 1 & e(df_r) == 0 & e(df_r_unadj) > 0 & e(saturated) == 0
}

sysuse auto, clear
generate long one_per_row = _n
quietly areg price weight length, absorb(one_per_row)
assert e(df_r) == 0 & e(r2_a) == . & e(F) == .
display "SATURATION_ZERO_DF_BEGIN"
xhdfe price weight length, absorb(one_per_row) keepsingletons gpubackend(`backend')
assert e(df_r) == 0 & e(r2_a) == . & e(r2_a_within) == . & e(F) == .
assert e(rss) == 0 & e(tss_within) == 0 & e(saturated) == 1
assert "`e(saturation_basis)'" == "design_df"
display "SATURATION_ZERO_DF_END"
matrix default_b = e(b)
matrix default_V = e(V)
if ("`backend'" == "cuda") assert e(gpu_used) == 1

quietly saturation_legacy_result 0
display "SATURATION_LEGACY_ZERO_DF_BEGIN"
xhdfe
assert e(saturated) == 0 & e(df_r_unadj) == 0 & "`e(saturation_basis)'" == ""
assert mreldif(default_b, e(b)) == 0 & mreldif(default_V, e(V)) == 0
display "SATURATION_LEGACY_ZERO_DF_END"

quietly xhdfe price weight length, absorb(one_per_row) keepsingletons ///
    statstyle(legacy) gpubackend(`backend')
assert e(df_r) == 0 & e(r2_a) == 1
assert mreldif(default_b, e(b)) == 0 & mreldif(default_V, e(V)) == 0

quietly areg price weight length, absorb(turn)
scalar reference_adjusted = e(r2_a)
quietly xhdfe price weight length, absorb(turn) keepsingletons ///
    statstyle(reghdfe) gpubackend(`backend')
assert reldif(e(r2_a), reference_adjusted) < 1e-10
if ("`backend'" == "cuda") assert e(gpu_used) == 1

* Preserve the existing group/individual display with conservative negative DoF.
clear
input double(y x) byte(group individual)
-1 -1 1 1
-1 -1 1 2
 1  1 2 2
 1  1 2 3
end
generate byte constant_fe = 1
quietly xhdfe y x, absorb(constant_fe individual) group(group) individual(individual) ///
    aggregation(sum) keepsingletons absorptionmethod(gauss-seidel) ///
    statstyle(reghdfe) gpubackend(`backend')
display "SATURATED_GROUP backend=`backend' df_r=" e(df_r) " r2_a=" %24.17e e(r2_a) " r2_a_within=" %24.17e e(r2_a_within) " rss=" %24.17e e(rss)
assert e(df_r) == -1 & e(r2_a) == 1
assert e(saturated) == 1
if (e(tss_within) > 0 & !missing(e(tss_within))) assert e(r2_a_within) == 1
else assert e(r2_a_within) == .
if ("`backend'" == "cuda") assert e(gpu_used) == 1
display "SATURATED_STATISTICS_CONTRACT_PASS `backend'"
