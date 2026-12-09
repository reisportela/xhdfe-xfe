* Native OLS reference for the clustered correction with slope-only effects.
* Pass the absolute path of the Stata package directory.
version 18
clear all
set more off
args package
if `"`package'"' == "" {
    display as error "Specify the absolute path to the Stata package directory"
    exit 198
}
adopath ++ `"`package'"'

set seed 128791
quietly set obs 504
quietly generate int row = _n - 1
quietly generate byte g = mod(row,7) + 1
quietly generate byte h = mod(floor(row/7),6) + 1
quietly generate double z = -.75 + .5*mod(floor(row/42),4) + .125*mod(g-1,3)
quietly generate double x1 = rnormal()
quietly generate double x2 = rnormal()
quietly generate double y = 2.75 + .56*x1 - .27*x2 + .2*(h-1) + .06*(g-1)*z + .03*rnormal()

* The ordinary fit establishes the full design rank and N minus rank.
quietly regress y x1 x2 i.h ibn.g#c.z
assert e(N) == 504 & e(rank) == 15 & e(df_r) == 489
quietly regress y x1 x2 i.h ibn.g#c.z, vce(cluster g)
assert e(N) == 504 & e(N_clust) == 7 & e(df_r) == 6
quietly generate byte native_sample = e(sample)
matrix native_b = e(b)
matrix native_V = e(V)
assert native_V[1,1] > 0 & native_V[2,2] > 0

quietly xhdfe y x1 x2, absorb(g#c.z h, savefe) vce(cluster g) ///
    tolerancemode(reghdfe-comparable) tolerance(1e-10) fetolerance(1e-9) ///
    numthreads(4) gpubackend(cpu)
assert `"$XHDFE_PLUGIN_PATH_INTERNAL"' == `"`package'/xhdfe.plugin"'
assert e(N) == 504 & e(N_clust) == 7 & e(df_r) == 6
assert e(converged) == 1 & e(gpu_used) == 0
assert e(sample) == native_sample

matrix absorbed_b = e(b)
matrix absorbed_V = e(V)
scalar b_error = 0
scalar V_error = 0
forvalues j = 1/2 {
    scalar b_error = max(b_error, abs(absorbed_b[1,`j'] - native_b[1,`j']) / ///
        max(1,abs(native_b[1,`j'])))
    forvalues k = 1/2 {
        scalar V_error = max(V_error, abs(absorbed_V[`j',`k'] - native_V[`j',`k']) / ///
            sqrt(native_V[`j',`j']*native_V[`k',`k']))
    }
}
display "SLOPE_ONLY_CLUSTER_DF rank=15 denominator_native=489 denominator_xhdfe=" ///
    %16.10f (489*native_V[1,1]/absorbed_V[1,1]) " df_a=" e(df_a) ///
    " b_scaled_error=" %12.5e b_error " V_scaled_error=" %12.5e V_error
assert b_error <= 1e-9
assert V_error <= 1e-8
assert e(df_a) == 13 & e(df_a_nested) == 0 & e(df_r_unadj) == 489
display "STATA_SLOPE_ONLY_CLUSTER_DF_CONTRACT_PASS"
