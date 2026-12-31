* Synthetic grouped slopes. Compare with the same plugin on hand-picked rows.
* do group_slopes_contract.do <stata directory> cpu|cuda [weights|40|2020]
* CPU runs all cases. CUDA runs the basic cases by default, with separate
* processes for the weights and each shifted two-year design.
version 16
clear all
set more off
set varabbrev off
set linesize 255
args package backend leg
if ("`package'" == "" | !inlist("`backend'", "cpu", "cuda")) exit 198
if !inlist("`leg'", "", "weights", "40", "2020") exit 198
adopath ++ "`package'"
which xhdfe

program define gs_state
    args backend save
    display "GROUP_SLOPES_ROUTE gpu_used=" e(gpu_used) " backend=`e(gpu_backend)' status=`e(gpu_status)'"
    assert e(converged) == 1
    if `save' assert e(fe_recovery_converged) == 1
    if "`backend'" == "cuda" {
        assert e(gpu_used) == 1
        assert "`e(gpu_backend)'" == "cuda"
        assert "`e(gpu_status)'" == "used"
    }
    else assert e(gpu_used) == 0
    tempname totals
    matrix `totals' = (e(N),e(N_full),e(num_singletons),e(df_a),e(df_r), ///
        e(df_r_unadj),e(rss),e(sumweights),e(N_clust))
    mata: gs_bits = strofreal((st_matrix("e(b)"),vec(st_matrix("e(V)"))',st_matrix("`totals'")), "%21x")
end

program define gs_pair
    args backend term save wt vce qual
    display "GROUP_SLOPES_CASE `backend' `term' save=`save' `wt' `vce' `qual'"
    local extra
    local outputs rr
    if `save' == 1 {
        local term "`term', savefe"
        local outputs rr __hdfe*
    }
    if `save' == 2 {
        local term "level=`term'"
        local outputs rr level levelSlope1
    }
    if `save' == 3 {
        local extra savefes(gsfe)
        local outputs rr gsfe_*
    }
    local opts "absorb(`term') residuals(rr) `extra' `vce' gpubackend(`backend') numthreads(2) tolerancemode(reghdfe-comparable)"

    quietly xhdfe yg xg if pick `wt', `opts'
    gs_state `backend' `save'
    mata: gs_ref = gs_bits
    tempvar kept
    quietly generate byte `kept' = e(sample)
    unab outs : `outputs'
    mata: gs_values = strofreal(st_data(.,tokens(st_local("outs"))), "%21x")
    drop `outs'

    quietly xhdfe yg xg `qual' `wt', group(pat) `opts'
    gs_state `backend' `save'
    mata: assert(all(gs_bits :== gs_ref))
    assert e(sample) == `kept'
    unab actual : `outputs'
    assert "`actual'" == "`outs'"
    mata: assert(all(strofreal(st_data(.,tokens(st_local("actual"))), "%21x") :== gs_values))
    foreach v of local actual {
        assert missing(`v') == (!`kept')
    }
end

program define gs_refuse
    args backend term extra wt
    if !strpos("`extra'", "individual(") local term "`term', savefe"
    quietly regress yg xg
    unab before : _all
    capture quietly xhdfe yg xg `wt', group(pat) absorb(`term') ///
        `extra' residuals(rr) gpubackend(`backend')
    local rc = _rc
    local left `: e(scalars)' `: e(macros)' `: e(matrices)' `: e(functions)'
    unab after : _all
    display "GROUP_SLOPES_REFUSAL `backend' `term' `extra' `wt' rc=`rc'"
    assert `rc' == 198 & "`left'" == "" & "`before'" == "`after'"
end

* The first patent becomes a singleton in 2019. It must be included
* in the manual reduction and removed by the estimator in both fits.
program define gs_years
    args backend m first
    local second = cond("`first'" == "zg", "wg", "zg")
    display "GROUP_SLOPES_YEARS `backend' M=`m' order=`first',`second'"
    clear
    set obs 10
    gen byte pat = cond(_n==1,9,cond(_n==10,1,_n-1))
    gen byte pick = _n!=10
    gen int ano = cond(pat==9,2019,2020+(pat>4))
    gen double d = cond(pat>4,1,-1)
    gen double t = cond(mod(pat,2),1,-1)
    gen double wg = cond(mod(ceil(pat/2),2),1,-1)
    gen double s = t*wg
    gen double zg = `m'+t
    gen double xg = t+s
    gen double yg = 5+2*xg+d*(1+3*t+s)+wg

    gs_pair `backend' "ano##c.(`first' `second')" 1
    assert e(sample)==(pick & _n>1)
    assert e(N_full)==9 & e(N)==8 & e(num_singletons)==1
    assert e(df_a)==6 & e(df_r)==1
    assert abs(_se[xg]-1) <= 1e-7
    local tol = cond("`backend'"=="cpu", 1e-10, 1e-8)
    assert abs(_b[xg]-2) <= `tol'*2
    assert abs(_b[_cons]-5) <= `tol'*5
    assert abs(e(rss)-8) <= `tol'*8
    gen double alpha = d*(1-3*`m')
    gen double slope1 = cond("`first'"=="zg",3*d,1)
    gen double slope2 = cond("`second'"=="zg",3*d,1)
    gen double direct = yg-_b[xg]*xg-_b[_cons]-__hdfe1__ ///
        -__hdfe1__Slope1*`first'-__hdfe1__Slope2*`second'
    assert abs(rr-d*s) <= `tol' if e(sample)
    assert abs(direct-d*s) <= `tol' if e(sample)
    assert abs(__hdfe1__-alpha) <= `tol'*max(1,abs(alpha)) if e(sample)
    assert abs(__hdfe1__Slope1-slope1) <= `tol'*abs(slope1) if e(sample)
    assert abs(__hdfe1__Slope2-slope2) <= `tol'*abs(slope2) if e(sample)
    display "GROUP_SLOPES_YEARS_OK `backend' M=`m' order=`first',`second'"
end

* Five representatives and one repeated patent.
set obs 6
gen byte seq = _n
gen byte pat = cond(seq==6,1,seq)
gen int ano = 2020
gen byte pick = seq!=6
gen double zg = cond(pat==5,0,cond(mod(pat,2),1,-1))
gen double wg = cond(pat==5,0,cond(pat<=2,1,-1))
gen double u = cond(pat==5,-4,1)
gen double xg = zg + zg*wg
gen double yg = 5 + 2*xg + 3*zg + wg + u
gen double two = 2
local both "ano##c.(zg wg)"

if "`leg'" == "" {
    foreach id in g005 g006 g029 rev {
        local fe "ano##c.zg"
        if "`id'"=="g006" local fe "ano#c.zg"
        if "`id'"=="g029" local fe "`both'"
        if "`id'"=="rev" local fe "ano##c.(wg zg)"

        local a = "`id'"!="g006"
        local b = inlist("`id'","g029","rev")
        local swap = "`id'"=="rev"

        foreach save in 0 1 {
            gs_pair `backend' "`fe'" `save'
            assert e(sample)==pick & e(N)==5 & e(N_full)==5
            assert e(df_a)==1+`a'+`b' & e(df_r)==3-`a'-`b'
            local rss = cond(`b',20,cond(`a',24,149))
            assert abs(e(rss)-`rss') < 1e-10
            * The within regressor is zg*wg, with sum of squares 4.
            local se = sqrt(`rss'/(4*(3-`a'-`b')))
            assert abs(_se[xg]-`se') <= 1e-7*`se'
            assert abs(_b[xg]-2)<1e-10 & colsof(e(b))==1+`a'
            if `a' assert abs(_b[_cons]-5)<1e-10
            assert abs(rr-(u+(1-`b')*wg+5*(1-`a')))<1e-10 if pick

            if `save' {
                unab cols : __hdfe*
                assert `: word count `cols''==1+`a'+`b'
                if `a' assert abs(__hdfe1__)<1e-10 if pick
                assert abs(__hdfe1__Slope1-(3-2*`swap'))<1e-10 if pick
                if `b' assert abs(__hdfe1__Slope2-(1+2*`swap'))<1e-10 if pick
                drop __hdfe*
            }
            drop rr
        }
    }

    * The names given in absorb() and the savefes() prefix follow the same order.
    gs_pair `backend' "ano##c.zg" 2
    assert abs(level)<1e-10 & abs(levelSlope1-3)<1e-10 if pick
    drop rr level levelSlope1
    gs_pair `backend' "ano##c.zg" 3
    unab cols : gsfe_*
    assert `: word count `cols'' == 2
    local base : word 1 of `cols'
    local slope : word 2 of `cols'
    assert abs(`base')<1e-10 & abs(`slope'-3)<1e-10 if pick
    drop rr gsfe_*

    * Existing weight and cluster validation.
    preserve
    replace two = 3 in 6
    gs_refuse `backend' "`both'" "" "[fw=two]"
    restore

    gen byte cl = pat
    replace cl = 6 in 6
    gs_refuse `backend' "`both'" "vce(cluster cl)"

    * Both slope variables, including missing values on either copy.
    foreach v in zg wg {
        preserve
        replace `v' = `v'+1 in 6
        gs_refuse `backend' "`both'"
        gs_refuse `backend' "ano##c.(wg zg)"
        if "`v'" == "zg" {
            gs_refuse `backend' "ano##c.zg"
            gs_refuse `backend' "ano#c.zg"
        }
        restore

        foreach j in 1 6 {
            preserve
            replace `v' = . if seq==`j'
            replace pick = seq!=`j'
            gs_pair `backend' "`both'" 1
            assert e(sample)==pick & e(N)==5
            restore
        }
    }

    * All copies unavailable.
    preserve
    replace zg = . if pat==1
    replace pick = pat!=1
    gs_pair `backend' "ano##c.zg" 1
    assert e(sample)==pick & e(N)==4
    restore

    * A one-ULP difference at a large mean.
    preserve
    replace zg = 2^16+zg
    replace zg = zg+2^(-36) in 6
    assert zg[6]>zg[1] & zg[6]-zg[1]==2^(-36)
    gs_refuse `backend' "ano##c.zg"
    gs_refuse `backend' "ano##c.(wg zg)"
    restore

    * The individual operator remains unsupported.
    gs_refuse `backend' "ano##c.zg seq" "individual(seq)"

    * Exclude the earlier, inconsistent observation.
    preserve
    replace pick = seq!=1
    replace zg = .5 if seq==1
    gs_pair `backend' "`both'" 1 "" "" "if seq!=1"
    assert e(sample)==pick
    restore

    * Permutation puts the sixth observation before the first.
    preserve
    gen byte ord = mod(5*seq,7)
    sort ord
    replace pick = seq!=1
    gs_pair `backend' "`both'" 1
    assert e(sample)==pick
    restore

    * Identity reduction.
    preserve
    keep if pick
    gs_pair `backend' "`both'" 1
    assert e(sample)==1
    restore

    * Two copies of a patent that becomes a singleton after collapse.
    * Put it first so that the retained sample indices have a gap.
    preserve
    expand 3 if seq==3, generate(extra)
    replace pat = 7 if extra
    replace ano = 2021 if extra
    gen int ord = cond(extra,-_n,seq)
    sort ord
    replace pick = (_n==1) if extra
    gs_pair `backend' "`both'" 1
    assert e(N_full)==6 & e(N)==5 & e(num_singletons)==1
    assert e(sample)==(pick & !extra)
    restore
}

if "`leg'" == "weights" | ("`leg'" == "" & "`backend'" == "cpu") {
    * One weight per representative.
    foreach w in iw fw aw pw {
        gs_pair `backend' "ano##c.zg" 1 "[`w'=two]"
        assert e(N_full)==cond(inlist("`w'","aw","pw"),5,10) & e(sumweights)==10
        assert e(N)==e(N_full) & e(sample)==pick
        drop rr __hdfe*
    }

    gen double frac = 2.25
    gs_pair `backend' "ano##c.zg" 1 "[iw=frac]"
    assert e(N)==11 & e(N_full)==11 & e(sumweights)==11.25
    drop rr __hdfe*

    gs_pair `backend' "`both'" 1 "[iw=two]" "vce(cluster pat)"
    assert e(N_full)==5 & e(N_clust)==5
    drop rr __hdfe*
}

if "`backend'" == "cpu" & "`leg'" == "" {
    * Patent 1 has two inventors. Patent 7 is either excluded by if
    * or eligible and then dropped as the only patent in 2021.
    preserve
    expand 2 if seq==3, generate(extra)
    replace pat = 7 if extra
    replace ano = 2021 if extra
    replace pick = 0 if extra
    gen byte inv = cond(inlist(seq,2,6),2,1)
    gen double w = 1
    local checks 0
    foreach sing in 0 1 {
        foreach spec in "absorb(ano)" "absorb(ano##c.zg)" ///
            "absorb(ano inv) individual(inv) aggregation(mean)" ///
            "absorb(ano inv) individual(inv) aggregation(sum)" {
            quietly xhdfe yg xg if pat!=7 | `sing', group(pat) ///
                `spec' vce(unadjusted) gpubackend(cpu) numthreads(2)
            local unweighted = e(N_full)
            assert `unweighted' == 5+`sing'
            assert e(sample) == pick

            foreach wt in 1 2 2.25 {
                quietly replace w = `wt'
                display "GROUP_IWEIGHT `spec' weight=`wt' singleton=`sing'"
                quietly xhdfe yg xg if pat!=7 | `sing' [iw=w], group(pat) ///
                    `spec' vce(unadjusted) gpubackend(cpu) numthreads(2)
                assert e(N_full) == floor((5+`sing')*`wt')
                if inlist(`wt',1,2) {
                    assert e(N_full) == `wt'*`unweighted'
                    local ++checks
                }
                assert e(N) == floor(5*`wt') & e(sumweights) == 5*`wt'
                assert e(num_singletons) == `sing'
                assert e(sample) == pick
            }
        }
    }
    assert `checks' == 16
    display "GROUP_IWEIGHT_INVARIANTS `checks'"
    restore
}

if "`leg'" != "weights" {
    local shifts 0
    if "`backend'" == "cpu" local shifts 0 40 2020
    if "`leg'" != "" local shifts `leg'
    local failed 0
    foreach m of local shifts {
        foreach first in zg wg {
            capture noisily gs_years `backend' `m' `first'
            local rc = _rc
            if `rc' local failed = `rc'
        }
    }
    if `failed' exit `failed'
}

display strtrim("GROUP_SLOPES_PASS `backend' `leg'")
