* Cross bucket ordering and degree-update deduplication in one Stata session.
* Each component has a hub adjacent to every retained level. Exact small-star
* assembly gives a clique; the first elimination creates duplicate fill edges.
version 18
clear all
set more off
local package : environment XHDFE_STATA_ADOPATH
adopath ++ "`package'"
set seed 20261211
set obs 12000
generate byte component = _n > _N/2
generate int slot = 1 + mod(_n-1, _N/2)
generate int a = 131*component + runiformint(1,131)
generate int b = 137*component + runiformint(1,137)
quietly replace a = 131*component + ceil(slot/2) if slot <= 262
quietly replace b = 137*component + 1 if slot <= 262
quietly replace a = 131*component + 1 if inrange(slot,263,536)
quietly replace b = 137*component + ceil((slot-262)/2) if inrange(slot,263,536)
generate int c = runiformint(1,103)
generate int d = runiformint(1,107)
generate double x = rnormal()
generate double z = rnormal()
generate double slope = rnormal()
generate double y = .4*x - .25*z + sin(a) + cos(b) + rnormal()
generate double aw = 1 + mod(_n,5)

local model absorb(a b) absorptionmethod(mlsmr) gpubackend(cpu) ///
    reducedpcg(off) vce(cluster c d) numthreads(2) absorptioncachemode(off)
local common mlsmr_build(assembled) mlsmr_edge_order(sorted) mlsmr_block_elim(on) ///
    mlsmr_batch_rhs(off) mlsmr_disjoint_direct_apply(on) mlsmr_max_local_dofs(512) ///
    mlsmr_skip_pair_dims(none) mlsmr_skip_tiny_keep_threshold(0) ///
    mlsmr_dense_schur_threshold(24) mlsmr_exact_star_threshold(200) ///
    mlsmr_ac_split_merge(1) mlsmr_ac_seed(1) multiway_input_copy(off) multiway_scores_copy(off)
foreach combination in 11 01 10 00 {
    local buckets = real(substr("`combination'",1,1))
    local dedup = real(substr("`combination'",2,1))
    quietly xhdfe y x z, `model' optsettings(`common' mlsmr_reduced_factor(ac) ///
        mlsmr_parallel_apply(on) mlsmr_ac_bucket_ordering(`buckets') mlsmr_ac_dedup_degree_updates(`dedup'))
    assert e(converged) == 1
    matrix D = e(opt_diagnostics)
    matrix T = e(opt_tuning)
    assert D[rownumb(D,"mlsmr_domains"),6] == 1
    assert T[rownumb(T,"mlsmr_reduced_approx"),1] == 2
    local bucket_row = rownumb(D,"mlsmr_ac_buckets")
    local dedup_row = rownumb(D,"mlsmr_ac_dedup")
    assert D[`bucket_row',1] == `buckets' & D[`bucket_row',2] == 1 & D[`bucket_row',6] == `buckets'
    assert D[`dedup_row',1] == `dedup' & D[`dedup_row',2] == 1
    assert D[`dedup_row',3] == `buckets'
    assert D[`dedup_row',6] == (`buckets' & `dedup')
    if (`dedup' & !`buckets') {
        assert D[`dedup_row',3] == 0 & D[`dedup_row',4] == 0 & D[`dedup_row',8] == 3
        assert strpos("`e(opt_diagnostic_detail)'","mlsmr_ac_dedup=bucket_ordering_off") > 0
    }
    if (!`dedup') assert D[`dedup_row',8] == 2
    if (`buckets' & `dedup') {
        assert D[`dedup_row',3] == 1 & D[`dedup_row',7] == 2 & D[`dedup_row',8] == 0
        assert e(threads_used) >= 2
        assert D[rownumb(D,"mlsmr_parallel_apply"),6] == 1
        assert D[rownumb(D,"mlsmr_disjoint_apply"),6] == 1
        assert D[rownumb(D,"multiway_input_copies"),6] == 1
        matrix b_approx = e(b)
        matrix V_approx = e(V)
    }
    else {
        assert mreldif(b_approx,e(b)) < 1e-9 & mreldif(V_approx,e(V)) < 1e-8
    }
}

quietly xhdfe y x z, `model' optsettings(`common' mlsmr_reduced_factor(diag) mlsmr_parallel_apply(off))
matrix D = e(opt_diagnostics)
matrix T = e(opt_tuning)
assert T[rownumb(T,"mlsmr_reduced_approx"),1] == 0
assert T[rownumb(T,"mlsmr_reduced_diagonal"),1] == 2
assert D[rownumb(D,"mlsmr_parallel_apply"),1] == 0 & D[rownumb(D,"mlsmr_parallel_apply"),6] == 0
assert D[rownumb(D,"mlsmr_disjoint_apply"),6] == 0
assert mreldif(b_approx,e(b)) < 1e-9 & mreldif(V_approx,e(V)) < 1e-8
quietly regress y x z i.a i.b
assert abs(b_approx[1,"x"]-_b[x]) < 1e-9 & abs(b_approx[1,"z"]-_b[z]) < 1e-9

quietly xhdfe y x z [aw=aw], absorb(a b) absorptionmethod(lsmr) gpubackend(cpu) ///
    reducedpcg(off) vce(cluster c d) numthreads(2) optsettings(multiway_input_copy(off) multiway_scores_copy(off))
matrix D = e(opt_diagnostics)
assert e(converged) == 1 & D[rownumb(D,"multiway_input_copies"),7] >= 2
assert strpos("`e(opt_diagnostic_detail)'","multiway_input_copies=weights_require_scaling") > 0
assert D[rownumb(D,"mlsmr_parallel_apply"),6] == 0

quietly xhdfe y x z, absorb(a b##c.slope) gpubackend(cpu) slopesolver(off) ///
    numthreads(2) optsettings(slope_team_indexers(on))
matrix D = e(opt_diagnostics)
assert e(converged) == 1 & D[rownumb(D,"slope_team_indexers"),6] == 1
assert D[rownumb(D,"slope_team_indexers"),7] == 2
display "OPTIMISATION_DIAGNOSTICS_PASS mlsmr"
