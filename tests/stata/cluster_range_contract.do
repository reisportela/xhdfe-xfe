* The cluster_positive_small_sorted design of ols_inference_range_contract.py,
* with consecutive and spaced labels. Run through cluster_range_contract.py.
version 16.0
clear all
set more off
set linesize 255
set processors 16
args package
adopath ++ "`package'"
foreach file in xhdfe.ado _xhdfe_optsettings.ado xhdfe.plugin {
    quietly findfile `file'
    assert "`r(fn)'" == "`package'/`file'"
}
global XHDFE_OPTSETTINGS ""
quietly set obs 128
generate int g = floor((_n-1)/32)
generate long h = 512*g
foreach scale in small unit {
    local exponent = cond("`scale'"=="small",-400,0)
    generate double x = (2*mod(_n-1,2)-1)*2^(`exponent')
    generate double y = x*(2*mod(g,2)-1)
    foreach arm in fused nosum off {
        local fusion = cond("`arm'"=="off","off","on")
        local sum = cond("`arm'"=="nosum","off","on")
        foreach id in g h {
            local tag "`scale'_`arm'_`id'"
            quietly xhdfe y x, noabsorb noconstant vce(cluster `id') numthreads(24) gpubackend(cpu) ///
                optsettings(ols_fused_cluster(`fusion') cluster_fixed_sum(`sum') profile_cpu(on))
            assert "$XHDFE_PLUGIN_PATH_INTERNAL" == "`package'/xhdfe.plugin"
            assert e(N)==128 & e(N_clust)==4 & e(sample)==1
            assert e(converged)==1 & e(precision_certified)==1 & e(gpu_used)==0
            matrix D = e(opt_diagnostics)
            local r = rownumb(D,"cluster_fusion")
            assert !missing(`r')
            local detail "inference_range_wide_refit"
            local recorded = strpos(" `e(opt_diagnostic_detail)' ", " cluster_fusion=`detail' ")>0
            local declined = strpos(" `e(opt_setting_outcomes)' ", " ols_fused_cluster=declined/`detail' ")>0
            display "CLUSTER `tag' " D[`r',4] " " D[`r',5] " " D[`r',6] " " D[`r',8] " " D[`r',9] ///
                " `recorded' `declined'"
            mata: w = (vec(st_matrix("e(b)")) \ vec(st_matrix("e(V)")) \ st_numscalar("e(N)") \ ///
                st_numscalar("e(N_clust)") \ st_numscalar("e(df_r)") \ st_numscalar("e(rss)"))
            mata: bits = strofreal(w, "%21x")
            if "`id'"=="g" {
                mata: base = bits
            }
            else {
                mata: assert(all(base :== bits))
            }
            mata: st_local("words", invtokens(bits'))
            display "WORDS `tag' `words'"
        }
    }
    drop x y
}
display "CLUSTER PASS"
