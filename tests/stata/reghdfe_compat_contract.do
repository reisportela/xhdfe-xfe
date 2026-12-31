* The optional reghdfe conventions, on synthetic data. Supply the ado directory,
* the CPU thread count and, optionally, the step to run.
version 16
clear all
set more off
set linesize 200
args ado threads step
adopath ++ "`ado'"
which xhdfe
which xhdfe_rgpu
local step = upper("`step'")
if !inlist("`step'", "", "E1", "E1A", "E2", "E3") & ///
    !inlist("`step'", "E4", "E5", "E6", "E7", "E45B") exit 198
local cpu gpubackend(cpu) numthreads(`threads') tolerance(1e-12)
set seed 194912
set obs 1152
generate int person = 1 + floor((_n-1)/24)
generate int period = 1 + mod(_n-1,24)
generate int id1 = 1 + mod(person,12)
generate int id2 = 1 + floor(15*runiform())
generate int id3 = 1 + mod(_n-1,6)
generate byte g2 = 1 + floor(2*runiform())
generate double z = rnormal()
generate double z2 = rnormal()
generate double x1 = rnormal()
generate double x2 = z + .2*z2 + rnormal()
generate double y = .4*x1 - .08*x2 + sin(id1) + cos(id2) + rnormal()
xtset person period
tempfile inputs
quietly save "`inputs'"

if inlist("`step'", "", "E1") {
    * The omitted option is the ordinary estimator. Compare its matrices, stripe,
    * sample, counts and degrees of freedom with each reporting-only change.
    local spec_a001 "x1 x2, noabsorb"
    local spec_a003 "x1 x2, absorb(id1) noconstant"
    local spec_b114 "x1 x2, absorb(id1##c.(z z2))"
    local spec_b117 "x1 x2, absorb(id1#c.(z z2))"
    local spec_b122 "x1 x2, absorb(id1##c.(z z2) id2)"
    local spec_c001 "x1 i.id3, absorb(id2)"
    local spec_c003 "x1 ibn.id3, absorb(id2)"
    local spec_b265 "x1 i.g2#c.z, absorb(id1##c.z)"
    local spec_p025 "x1 x2, absorb(id1 id2) vce(dkraay)"
    local spec_constant ", absorb(id1)"
    local vars_a001 "x1 x2 _cons"
    local vars_a003 "x1 x2"
    local vars_b114 "x1 x2 _cons"
    local vars_b117 "x1 x2"
    local vars_b122 "x1 x2 _cons"
    local vars_c001 "x1 2bn.id3 3bn.id3 4bn.id3 5bn.id3 6bn.id3 _cons"
    local vars_c003 "x1 1bn.id3 2bn.id3 3bn.id3 4bn.id3 5bn.id3 6bn.id3 _cons"
    local vars_b265 "x1 1bn.g2#c.z 2bn.g2#c.z _cons"
    local vars_p025 "x1 x2 _cons"
    local vars_constant "_cons"
    local abs_a001 "_cons"
    local abs_a003 "id1"
    local abs_b114 "id1##c.(z z2)"
    local abs_b117 "id1#c.(z z2)"
    local abs_b122 "id1##c.(z z2) id2"
    local abs_c001 "id2"
    local abs_c003 "id2"
    local abs_b265 "id1##c.z"
    local abs_p025 "id1 id2"
    local abs_constant "id1"
    foreach case in a001 a003 b114 b117 b122 c001 c003 b265 p025 constant {
        local spec "`spec_`case''"
        quietly xhdfe y `spec' `cpu'
        assert missing(e(reghdfecompat)) & "`e(reghdfe_reference)'" == "" & "`e(reghdfe_changes)'" == ""
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix table0 = r(table)
        local stripe : colfullnames e(b)
        local extended "`e(extended_absvars)'"
        local dimensions = e(N_hdfe_extended)
        local N = e(N)
        local df_a = e(df_a)
        local df_m = e(df_m)
        local df_r = e(df_r)
        tempvar sample
        quietly generate byte `sample' = e(sample)
        local command "xhdfe y `spec' `cpu' reghdfecompat"
        quietly `command'
        matrix fitted = r(table)
        assert e(reghdfecompat) == 1 & "`e(reghdfe_reference)'" == "6.14.1" & "`e(reghdfe_changes)'" == ""
        assert "`e(cmd)'" == "xhdfe" & "`e(cmdline)'" == "`command'"
        assert "`e(indepvars)'" == "`vars_`case''"
        assert "`e(absvars)'" == "`abs_`case''"
        if "`case'" == "a001" local extended "_cons"
        assert "`e(extended_absvars)'" == "`extended'" & e(N_hdfe_extended) == `dimensions'
        local blocks = 1 + inlist("`case'", "b122", "p025")
        local title "Absorbing `blocks' HDFE group"
        if `blocks' == 2 local title "`title's"
        assert e(N_hdfe) == `blocks' & "`e(title2)'" == "`title'"
        if "`case'" == "p025" assert "`e(vce)'" == "dkraay" & "`e(vcetype)'" == "Robust"
        local names : colfullnames e(b)
        assert "`names'" == "`stripe'"
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(table0, fitted) == 0
        assert e(N) == `N' & e(df_a) == `df_a' & e(df_m) == `df_m' & e(df_r) == `df_r'
        assert e(sample) == `sample'
        quietly drop `sample'
        display "E1 `case' blocks=" e(N_hdfe) " extended=" e(N_hdfe_extended) " `e(indepvars)'"
    }

    * The printed count must follow the stored title on fitting and on replay,
    * even after another fit in the ordinary mode.
    xhdfe y x1 x2, absorb(id1##c.(z z2)) `cpu' reghdfecompat
    matrix table0 = r(table)
    estimates store active
    quietly xhdfe y x1 x2, absorb(id1##c.(z z2)) `cpu'
    assert e(N_hdfe) == 2 & missing(e(reghdfecompat))
    estimates restore active
    xhdfe
    matrix replayed = r(table)
    assert e(reghdfecompat) == 1 & "`e(title2)'" == "Absorbing 1 HDFE group"
    assert mreldif(table0, replayed) == 0

    * The first stage inherits the option in both immediate and deferred fits.
    local iv y x1 x2, absorb(id1 id2) endogenous(x2) instruments(z z2) `cpu'
    quietly xhdfe `iv' first
    matrix first0 = e(first)
    matrix b0 = e(b)
    matrix V0 = e(V)
    quietly xhdfe `iv' first reghdfecompat
    assert "`e(indepvars)'" == "x1 x2 _cons" & "`e(exogenous)'" == "x1"
    assert strpos(" `e(firststage_options)' ", " reghdfecompat ") > 0
    assert mreldif(first0, e(first)) == 0 & mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
    quietly xhdfe `iv' reghdfecompat
    quietly estat firststage
    matrix deferred = r(first)
    assert mreldif(first0, deferred) == 0 & e(reghdfecompat) == 1
    quietly xhdfe, first
    assert e(reghdfecompat) == 1 & "`e(reghdfe_reference)'" == "6.14.1"

    * Check predictions, including the saved residual, against the ordinary fit.
    foreach arm in native compat {
        local option
        if "`arm'" == "compat" local option reghdfecompat
        quietly xhdfe y x1 x2, absorb(id1 id2) `cpu' residuals(`arm'_resid) `option'
        foreach how in xb d xbd residuals {
            quietly predict double `arm'_`how', `how'
        }
    }
    foreach how in xb d xbd residuals {
        assert native_`how' == compat_`how'
    }
    assert compat_xbd == y - compat_residuals

    * A name inside another option is not a request. The ignored options have
    * their own record, separate from actual changes in model or inference.
    quietly xhdfe y x1 x2, absorb(id1) parallel(2, note("reghdfecompat")) `cpu'
    assert missing(e(reghdfecompat))
    quietly xhdfe y x1 x2, absorb(id1) technique(lsmr) `cpu' reghdfecompat
    assert strpos("`e(opt_compat_ignored)'", "technique(lsmr)") & "`e(reghdfe_changes)'" == ""
    foreach bad in reghdfe reghdfecomp noreghdfecompat reghdfecompat(1) ///
        "reghdfecompat reghdfecompat" "reghdfecompat version(3)" "reghdfecompat version(5)" {
        capture noisily xhdfe y x1 x2, absorb(id1) `cpu' `bad'
        assert _rc == 198 & "`e(cmd)'" == ""
    }

    * Explicit resident syntax is refused before device selection. Simulate an
    * active upload for the automatic route and require a conventional CPU fit.
    capture noisily xhdfe y x1 x2, rgpu absorb(id1) reghdfecompat
    assert _rc == 198 & "`e(cmd)'" == ""
    global XHDFE_UPLOAD_ACTIVE 1
    quietly xhdfe y x1 x2, absorb(id1) reghdfecompat gpubackend(cpu)
    global XHDFE_UPLOAD_ACTIVE
    assert "`e(upload_route)'" == "conventional" & "`e(upload_reason)'" == "option-reghdfecompat"
    assert e(reghdfecompat) == 1 & e(gpu_used) == 0
    cf person period id1 id2 id3 g2 z z2 x1 x2 y using "`inputs'"
    display "E1_PASS `threads'"
}
if inlist("`step'", "", "E1A") {
    preserve
    clear
    set obs 48
    generate int id = ceil(_n/8)
    generate byte t = 1 + mod(_n-1,8)
    generate byte g = 1 + mod(t,3)
    generate byte f = 1 + mod(id*3+t,4)
    generate double x = sin(_n)
    generate double z = cos(_n)
    generate double y = 1 + x + f/2 + sin(_n/7)
    generate byte w = 1 + mod(_n,4)
    xtset id t
    tempfile inputs_a
    quietly save "`inputs_a'"

    foreach op in nonoreghdfecompat "nonoreghdfecompat reghdfecompat" {
        capture noisily xhdfe y x [w=w], a(f) `op' `cpu'
        assert _rc == 198 & "`e(cmd)'" == ""
    }
    quietly xhdfe y x, a(f) parallel(2, note("nonoreghdfecompat")) `cpu' reghdfecompat
    assert e(reghdfecompat) == 1

    * The base of a time-shifted main effect stays in the coefficient
    * stripe. An explicit ibn and a single interaction retain every level.
    local spec_lag "L.i.g"
    local spec_second "L2.ib2.g"
    local spec_lead "F.i.g"
    local spec_basenone "L.ibn.g"
    local spec_single "L.i.g#c.z"
    local spec_full "L.i.g##c.z"
    local spec_weighted "L.i.g [w=w]"
    local vars_lag "x 2bnL.g 3bnL.g _cons"
    local vars_second "x 1bnL2.g 3bnL2.g _cons"
    local vars_lead "x 2bnF.g 3bnF.g _cons"
    local vars_basenone "x 1bnL.g 2bnL.g 3bnL.g _cons"
    local vars_single "x 1bnL.g#c.z 2bnL.g#c.z 3bnL.g#c.z _cons"
    local vars_full "x 2bnL.g 3bnL.g z 2bnL.g#c.z 3bnL.g#c.z _cons"
    local vars_weighted "`vars_lag'"
    foreach case in lag second lead basenone single full weighted {
        local terms "`spec_`case''"
        local native "`terms'"
        if "`case'" == "weighted" local native "L.i.g [fw=w]"
        quietly xhdfe y x `native', absorb(id) `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        local stripe : colfullnames e(b)
        local N = e(N)
        tempvar sample
        quietly generate byte `sample' = e(sample)
        quietly xhdfe y x `terms', absorb(id) `cpu' reghdfecompat
        assert "`e(indepvars)'" == "`vars_`case''"
        local names : colfullnames e(b)
        assert "`names'" == "`stripe'" & e(sample) == `sample' & e(N) == `N'
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
        if "`case'" == "weighted" assert "`e(reghdfe_changes)'" == "weight_frequency"
        else assert "`e(reghdfe_changes)'" == ""
        quietly drop `sample'
        display "E1A `case' [`e(indepvars)'] [`names']"
    }
    foreach fe in i.f i.f#i.g i.f##c.z {
        quietly xhdfe y x, absorb(`fe') `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        local extended "`e(extended_absvars)'"
        local native : subinstr local fe "i." "", all
        assert "`e(absvars)'" == "`native'"
        quietly xhdfe y x, absorb(`fe') `cpu' reghdfecompat
        assert "`e(absvars)'" == "`fe'" & "`e(extended_absvars)'" == "`extended'"
        assert e(N_hdfe) == 1 & "`e(reghdfe_changes)'" == ""
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
        display "E1A [`e(absvars)'] [`e(extended_absvars)']"
    }
    quietly xhdfe y x, absorb(i.f) noconstant `cpu' reghdfecompat
    assert "`e(indepvars)'" == "x" & "`e(absvars)'" == "i.f" & "`e(extended_absvars)'" == "f"
    cf id t g f x z y w using "`inputs_a'"

    * A group with three distinct members. The solver still uses the
    * individual last. Match each reported row to its namesake in the
    * native fit, including the redundancy and inexactness columns.
    clear
    set obs 900
    generate long pat = ceil(_n/3)
    generate byte member = mod(_n-1,3)
    generate int inv = 1 + mod(pat + 7*member, 53)
    generate byte ano = 1 + mod(pat,7)
    generate byte g3 = 1 + mod(3*pat+floor(pat/7),9)
    generate double xg = sin(pat)
    generate double yg = 1 + 2*xg + cos(pat/3)
    tempfile inputs_g
    quietly save "`inputs_g'"
    foreach fe in "inv ano" "ano inv" "inv ano g3" "ano inv g3" {
        foreach ag in mean sum {
            local model_g "yg xg, group(pat) absorb(`fe') individual(inv) aggregation(`ag') `cpu'"
            quietly xhdfe `model_g'
            matrix b0 = e(b)
            matrix V0 = e(V)
            matrix D0 = e(dof_table)
            local df_a = e(df_a)
            local df_r = e(df_r)
            local N = e(N)
            local ordinary "`e(absvars)'"
            assert word("`ordinary'", wordcount("`ordinary'")) == "inv"
            tempvar sample
            quietly generate byte `sample' = e(sample)
            quietly xhdfe `model_g' reghdfecompat
            matrix D = e(dof_table)
            local rows : rownames D
            local labels "`e(dof_labels)'"
            local expected
            local idx 0
            foreach name of local fe {
                local ++idx
                local expected "`expected' 1.`name'"
                local old = rownumb(D0, "1.`name'")
                assert !missing(`old')
                forvalues j = 1/5 {
                    assert D[`idx',`j'] == D0[`old',`j']
                }
            }
            assert "`rows'" == strtrim("`expected'") & strtrim("`labels'") == "`fe'"
            assert "`e(absvars)'" == "`fe'" & "`e(extended_absvars)'" == "`fe'"
            assert "`e(absorb)'" == "`fe'" & "`e(absorb_labels)'" == "`fe'"
            assert e(N_hdfe) == `idx' & e(N_hdfe_extended) == `idx' & e(N) == `N'
            assert e(df_a) == `df_a' & e(df_r) == `df_r' & e(sample) == `sample'
            assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
            assert "`e(reghdfe_changes)'" == ""
            quietly drop `sample'
            display "E1A `fe' `ag' [`rows']"
            if "`fe'" == "inv ano g3" & "`ag'" == "mean" xhdfe
        }
    }
    cf pat member inv ano g3 xg yg using "`inputs_g'"
    restore
    display "E1A_PASS `threads'"
}

if inlist("`step'", "", "E2") {
    * The unique cells in the first two rows carry one and two replicas.
    * Only the first cell is a singleton. The zero frequency marks out row 3.
    generate int cell = id1
    quietly replace cell = 101 in 1
    quietly replace cell = 102 in 2
    generate double fwt = 1 + mod(_n, 3)
    quietly replace fwt = 1 in 1
    quietly replace fwt = 2 in 2
    quietly replace fwt = 0 in 3
    generate double fractional = fwt + .5
    tempfile weighted_inputs
    quietly save "`weighted_inputs'"

    foreach model in "absorb(cell id2)" "noabsorb" {
        quietly xhdfe y x1 x2 [fw=fwt], `model' `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix table0 = r(table)
        local N = e(N)
        local full = e(N_full)
        local df_a = e(df_a)
        local df_r = e(df_r)
        local singleton = e(num_singletons)
        tempvar sample
        quietly generate byte `sample' = e(sample)
        assert !`sample'[3] & `sample'[2]
        if "`model'" == "absorb(cell id2)" assert !`sample'[1] & `singleton' == 1
        else assert `sample'[1] & `singleton' == 0
        quietly summarize fwt if `sample', meanonly
        assert `N' == r(sum)
        foreach spelling in w we wei weig weigh weight {
            local command "xhdfe y x1 x2 [`spelling'=fwt], `model' `cpu' reghdfecompat"
            quietly `command'
            matrix fitted = r(table)
            assert "`e(cmdline)'" == "`command'" & "`e(wtype)'" == "fweight"
            assert "`e(reghdfe_changes)'" == "weight_frequency" & "`e(opt_compat_ignored)'" == ""
            assert e(N) == `N' & e(N_full) == `full' & e(num_singletons) == `singleton'
            assert e(df_a) == `df_a' & e(df_r) == `df_r' & e(sample) == `sample'
            assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(table0, fitted) == 0
            quietly xhdfe y x1 x2 [`spelling'=fwt], `model' `cpu'
            assert "`e(wtype)'" == "aweight" & missing(e(reghdfecompat))
            display "E2 `model' `spelling' N=`N' singletons=`singleton'"
        }
        quietly drop `sample'
    }

    * Explicit types retain their meaning. The text of an option is not a switch.
    foreach spelling in fw fweight aw aweight pw pweight iw iweight {
        quietly xhdfe y x1 x2 [`spelling'=fwt], absorb(id1 id2) `cpu'
        local type "`e(wtype)'"
        matrix b0 = e(b)
        matrix V0 = e(V)
        quietly xhdfe y x1 x2 [`spelling'=fwt], absorb(id1 id2) `cpu' reghdfecompat
        assert "`e(wtype)'" == "`type'" & "`e(reghdfe_changes)'" == ""
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
    }
    quietly xhdfe y x1 x2 [w=fwt], absorb(id1) `cpu' parallel(2, tmp_path("reghdfecompat [w=fwt]"))
    assert "`e(wtype)'" == "aweight" & missing(e(reghdfecompat))
    quietly xhdfe y x1 x2 [fw=fwt], absorb(id1) `cpu' reghdfecompat parallel(2, tmp_path("[w=fwt]"))
    assert "`e(reghdfe_changes)'" == "" & strpos("`e(opt_compat_ignored)'", "parallel(")
    capture noisily xhdfe y x1 x2 [f=fwt], absorb(id1) `cpu' reghdfecompat
    assert _rc == 198 & "`e(cmd)'" == ""
    capture noisily xhdfe y x1 x2 [fw=fractional], absorb(id1) `cpu'
    local invalid = _rc
    assert `invalid' == 401
    capture noisily xhdfe y x1 x2 [w=fractional], absorb(id1) `cpu' reghdfecompat
    assert _rc == `invalid' & "`e(cmd)'" == ""
    quietly xhdfe y x1 x2 [w=fractional], absorb(id1) `cpu'
    assert "`e(wtype)'" == "aweight"

    * Subscripts, quoted strings, and a previous fit in the condition.
    local condition `"if e(sample) & y > _b[x1]*x1 & x2[_n] < . & "[w=fwt]" != """'
    quietly regress y x1 if period <= 18
    quietly xhdfe y x1 x2 `condition' [fw=fwt], absorb(id1) `cpu'
    matrix b0 = e(b)
    tempvar selected
    quietly generate byte `selected' = e(sample)
    foreach spelling in w fw {
        quietly regress y x1 if period <= 18
        local command `"xhdfe y x1 x2 `condition' [`spelling'=fwt], absorb(id1) `cpu' reghdfecompat"'
        quietly `command'
        mata: st_local("same", strofreal(st_global("e(cmdline)") == st_local("command")))
        assert `same' & e(sample) == `selected' & mreldif(b0, e(b)) == 0
        if "`spelling'" == "w" assert "`e(reghdfe_changes)'" == "weight_frequency"
        else assert "`e(reghdfe_changes)'" == ""
    }

    * The effective frequency weights reach both first-stage refits. Check
    * the note in the visible IV fit and again on replay with the first stage.
    local iv absorb(id1 id2) endogenous(x2) instruments(z z2) first `cpu'
    quietly xhdfe y x1 x2 [fw=fwt], `iv'
    matrix first0 = e(first)
    matrix b0 = e(b)
    matrix V0 = e(V)
    display "E2_IV_BEGIN"
    xhdfe y x1 x2 [w=fwt], `iv' reghdfecompat
    display "E2_IV_END"
    assert "`e(wtype)'" == "fweight" & "`e(reghdfe_changes)'" == "weight_frequency"
    assert "`e(firststage_wvar)'" == "fwt" & strpos(" `e(firststage_options)' ", " reghdfecompat ")
    assert mreldif(first0, e(first)) == 0 & mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
    display "E2_REPLAY_BEGIN"
    xhdfe, first
    display "E2_REPLAY_END"
    assert "`e(reghdfe_changes)'" == "weight_frequency"
    quietly xhdfe y x1 x2 [weight=fwt], absorb(id1 id2) endogenous(x2) instruments(z z2) `cpu' reghdfecompat
    quietly estat firststage
    matrix deferred = r(first)
    assert mreldif(first0, deferred) == 0

    foreach arm in native compat {
        local spelling fw
        local option
        if "`arm'" == "compat" {
            local spelling w
            local option reghdfecompat
        }
        quietly xhdfe y x1 x2 [`spelling'=fwt], absorb(cell id2) `cpu' residuals(`arm'_weight_resid) `option'
        foreach how in xb d xbd residuals {
            quietly predict double `arm'_weight_`how', `how'
        }
    }
    foreach how in xb d xbd residuals {
        assert native_weight_`how' == compat_weight_`how'
    }
    cf person period id1 id2 id3 g2 z z2 x1 x2 y cell fwt fractional using "`weighted_inputs'"
    display "E2_PASS `threads'"
}
if inlist("`step'", "", "E3") {
    preserve
    generate byte freq = 1 + mod(_n, 3)
    quietly replace id2 = . in 1
    quietly replace id3 = . in 2
    tempfile cluster_inputs
    quietly save "`cluster_inputs'"

    * With the native expansion, id3 is nested in an explicit margin.
    * With just the joint cluster, its levels span several id2 values.
    local model y x1 x2, absorb(id3) `cpu'
    quietly xhdfe `model' vce(cluster id2##id3)
    assert missing(e(reghdfecompat)) & "`e(clustvar)'" == "id2 id3 id2#id3"
    assert e(N_clustervars) == 3 & e(N_clust) == 6 & e(df_r) == 5 & e(df_a_nested) == 6
    matrix nativeV = e(V)
    quietly xhdfe `model' vce(cluster id2#id3)
    assert e(N_clustervars) == 1 & e(N_clust) == 90 & e(df_r) == 89 & e(df_a_nested) == 0
    assert mreldif(nativeV, e(V)) > 0
    quietly xhdfe `model' vce(cluster c.(id2##id3))
    assert "`e(clustvar)'" == "id2 id3 id2#id3" & mreldif(nativeV, e(V)) == 0
    capture quietly xhdfe `model' vce(cluster id2##id3##g2)
    assert _rc == 198

    * The physical list uses #. The published names keep the first spelling
    * of each dimension. Explicit margins can appear on either side.
    local forms_joint "id2##id3 i.id2##i.id3"
    local forms_list `""c.(id2##id3)" "c.(i.id2##i.id3)" "i.(id2##id3)" "id2##id3 id2#id3" "id2##id3 id2##id3""'
    local forms_first `""id2#id3 id2##id3""'
    local forms_before `""id2 id2##id3""'
    local forms_after `""id2##id3 id3""'
    local forms_both `""id2 id3 id2##id3""'
    local forms_reverse `""id2##id3 id2 id3""'
    local forms_pair `""id2##id3 g2##period""'
    local forms_triple "id2##id3##g2"
    local forms_plain "id2#id3"
    local labels_joint "id2##id3"
    local labels_list "id2##id3"
    local labels_first "id2#id3"
    local labels_before "id2 id2##id3"
    local labels_after "id2##id3 id3"
    local labels_both "id2 id3 id2##id3"
    local labels_reverse "id2##id3 id2 id3"
    local labels_pair "id2##id3 g2##period"
    local labels_triple "id2##id3##g2"
    local labels_plain "id2#id3"
    tempvar selected
    generate byte `selected' = 0
    foreach case in joint list first before after both reverse pair triple plain {
        local names "`labels_`case''"
        local physical : subinstr local names "##" "#", all
        local changes "cluster_interaction"
        if inlist("`case'", "both", "reverse", "plain") local changes
        quietly xhdfe `model' vce(cluster `physical')
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix T0 = r(table)
        matrix D0 = e(dof_table)
        matrix C0 = e(cluster_diag)
        local rows : rownames C0
        local N = e(N)
        local df_a = e(df_a)
        local df_r = e(df_r)
        local nested = e(df_a_nested)
        local nc = e(N_clust)
        local ways = e(N_clustervars)
        quietly replace `selected' = e(sample)
        assert !`selected'[1] & !`selected'[2]
        foreach form of local forms_`case' {
            foreach option in "vce(cluster `form')" "cluster(`form')" {
                local command "xhdfe `model' `option' reghdfecompat"
                quietly `command'
                matrix T = r(table)
                matrix C = e(cluster_diag)
                local newrows : rownames C
                assert "`e(cmdline)'" == "`command'" & "`e(reghdfe_changes)'" == "`changes'"
                assert "`e(clustvar)'" == "`names'" & e(N_clustervars) == `ways' & e(N_clust) == `nc'
                assert e(N) == `N' & e(df_a) == `df_a' & e(df_r) == `df_r' & e(df_a_nested) == `nested'
                assert e(sample) == `selected' & mreldif(D0, e(dof_table)) == 0
                assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
                assert "`newrows'" == "`rows'" & mreldif(C0, C) == 0
                forvalues j = 1/`ways' {
                    local expected : word `j' of `names'
                    assert "`e(clustvar`j')'" == "`expected'" & e(N_clust`j') == C0[2^(`j'-1),1]
                }
            }
        }
        display "E3 `case' [`names'] ways=`ways' N_clust=`nc' df_a=`df_a' df_r=`df_r'"
    }

    * Both changes together. Use the same joint factor in the first stage
    * and check the visible note on estimation and replay.
    local iv absorb(id1) endogenous(x2) instruments(z z2) `cpu'
    quietly xhdfe y x1 x2 [fw=freq], `iv' cluster(id2#id3) first
    matrix first0 = e(first)
    matrix b0 = e(b)
    matrix V0 = e(V)
    matrix T0 = r(table)
    quietly replace `selected' = e(sample)
    display "E3_IV_BEGIN"
    xhdfe y x1 x2 [w=freq], `iv' cluster(id2##id3) first reghdfecompat
    matrix T = r(table)
    display "E3_IV_END"
    assert "`e(reghdfe_changes)'" == "weight_frequency cluster_interaction" & "`e(wtype)'" == "fweight"
    assert "`e(clustvar1)'" == "id2##id3" & regexm("`e(firststage_options)'", "vce[(]cluster +id2#id3[)]")
    assert strpos(" `e(firststage_options)' ", " reghdfecompat ") & e(sample) == `selected'
    assert mreldif(first0, e(first)) == 0 & mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
    assert mreldif(T0, T) == 0
    display "E3_REPLAY_BEGIN"
    xhdfe, first
    matrix replayed = r(table)
    display "E3_REPLAY_END"
    assert mreldif(T0, replayed) == 0 & "`e(clustvar)'" == "id2##id3"
    quietly xhdfe y x1 x2 [w=freq], `iv' vce(cluster c.(id2##id3)) reghdfecompat
    quietly estat firststage
    matrix deferred = r(first)
    assert mreldif(first0, deferred) == 0 & "`e(clustvar)'" == "id2##id3"
    quietly xhdfe y x1 x2 [w=freq], `iv' cluster(id2##id3) first nosample reghdfecompat
    assert mreldif(first0, e(first)) == 0 & "`e(_firststage_sample)'" == ""

    foreach arm in native compat {
        local option cluster(id2#id3)
        if "`arm'" == "compat" local option cluster(id2##id3) reghdfecompat
        quietly xhdfe `model' `option' residuals(`arm'_joint_resid)
        foreach how in xb d xbd residuals {
            quietly predict double `arm'_joint_`how', `how'
        }
    }
    foreach how in xb d xbd residuals {
        assert native_joint_`how' == compat_joint_`how'
    }
    cf person period id1 id2 id3 g2 z z2 x1 x2 y freq using "`cluster_inputs'"
    restore
    display "E3_PASS `threads'"
}
if inlist("`step'", "", "E4") {
    preserve
    quietly replace id1 = . in 1
    quietly replace id2 = . in 2
    quietly replace id3 = . in 3
    generate byte freq = 1 + mod(_n, 3)
    tempfile absorb_inputs
    quietly save "`absorb_inputs'"

    * Parentheses group the identifiers into one block. The published
    * spelling is separate from the interaction used for estimation.
    local form_b060 "(id1 id2)"
    local form_b061 "i.(id1 id2)"
    local form_b062 "id2#(id3 g2)"
    local form_two "(id1 id2) period"
    local form_pair "(id1 id2) i.(id3 g2)"
    local form_mixed "i.id3 (id1 id2) g2"
    local form_alias "e4cell=(id1 id2)"
    local physical_b060 "id1#id2"
    local physical_b061 "id1#id2"
    local physical_b062 "id2#id3#g2"
    local physical_two "id1#id2 period"
    local physical_pair "id1#id2 id3#g2"
    local physical_mixed "id3 id1#id2 g2"
    local physical_alias "e4reference=id1#id2"
    tempvar selected
    generate byte `selected' = 0
    foreach case in b060 b061 b062 two pair mixed alias {
        local form "`form_`case''"
        local physical "`physical_`case''"
        local expected "`form'"
        if "`case'" == "alias" local expected "(id1 id2)"
        capture noisily xhdfe y x1 x2, absorb(`form') `cpu'
        assert _rc == 198 & "`e(cmd)'" == ""
        quietly xhdfe y x1 x2, absorb(`physical') `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix T0 = r(table)
        matrix D0 = e(dof_table)
        local N = e(N)
        local df_a = e(df_a)
        local df_r = e(df_r)
        local blocks = e(N_hdfe)
        local extended "`e(extended_absvars)'"
        local stripe : colfullnames e(b)
        quietly replace `selected' = e(sample)
        assert !`selected'[2]
        local command "xhdfe y x1 x2, absorb(`form') `cpu' reghdfecompat"
        quietly `command'
        matrix T = r(table)
        local names : colfullnames e(b)
        assert "`e(cmdline)'" == "`command'" & "`e(reghdfe_changes)'" == "absorb_parentheses"
        assert "`e(absvars)'" == "`expected'" & "`e(extended_absvars)'" == "`extended'"
        assert e(N_hdfe) == `blocks' & e(N_hdfe_extended) == `blocks'
        assert e(N) == `N' & e(df_a) == `df_a' & e(df_r) == `df_r' & e(sample) == `selected'
        assert "`names'" == "`stripe'" & mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
        assert mreldif(T0, T) == 0 & mreldif(D0, e(dof_table)) == 0
        if "`case'" == "alias" {
            confirm variable e4cell, exact
            assert "`e(absorb_labels)'" == "e4cell"
            assert e4cell == e4reference
        }
        quietly xhdfe
        matrix replayed = r(table)
        assert mreldif(replayed, T0) == 0 & "`e(absvars)'" == "`expected'"
        display "E4 `case' [`e(absvars)'] [`e(extended_absvars)'] N=`N' df_a=`df_a' df_r=`df_r'"
    }

    * Other expressions and mixed slope lists do not gain a new reading.
    foreach form in "(id1 c.z)" "(id1+id2)" "id1#(id2 c.z)" "id2#(id3 g2)#c.z" ///
        "id2#(id3 g2)##c.z" "i.(id1 id2)#c.z" "(id1#id2 g2)" {
        capture noisily xhdfe y x1 x2, absorb(`form') `cpu' reghdfecompat
        assert _rc == 198 & "`e(cmd)'" == ""
    }
    quietly xhdfe y x1 x2, absorb(id1#(c.z c.z2)) `cpu' reghdfecompat
    assert "`e(reghdfe_changes)'" == "" & "`e(extended_absvars)'" == "id1#c.z id1#c.z2"

    * The first stage uses the joint identifier. Its refits must not
    * repeat the note for the shorthand used in the original call.
    local iv endogenous(x2) instruments(z z2) `cpu'
    quietly xhdfe y x1 x2 [fw=freq], absorb(id1#id2) cluster(id2#id3) `iv' first
    matrix b0 = e(b)
    matrix V0 = e(V)
    matrix first0 = e(first)
    matrix T0 = r(table)
    quietly replace `selected' = e(sample)
    display "E4_IV_BEGIN"
    xhdfe y x1 x2 [w=freq], absorb(i.(id1 id2)) cluster(id2##id3) `iv' first reghdfecompat
    matrix T = r(table)
    display "E4_IV_END"
    assert "`e(reghdfe_changes)'" == "weight_frequency cluster_interaction absorb_parentheses"
    assert "`e(absvars)'" == "i.(id1 id2)" & "`e(extended_absvars)'" == "id1#id2"
    assert regexm("`e(firststage_options)'", "absorb[(] +id1#id2[)]")
    assert strpos(" `e(firststage_options)' ", " reghdfecompat ") & e(sample) == `selected'
    assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
    assert mreldif(first0, e(first)) == 0
    display "E4_REPLAY_BEGIN"
    xhdfe, first
    matrix replayed = r(table)
    display "E4_REPLAY_END"
    assert mreldif(replayed, T0) == 0 & "`e(absvars)'" == "i.(id1 id2)"
    quietly xhdfe y x1 x2 [w=freq], absorb((id1 id2)) cluster(id2##id3) `iv' reghdfecompat
    quietly estat firststage
    matrix deferred = r(first)
    assert mreldif(first0, deferred) == 0 & "`e(absvars)'" == "(id1 id2)"

    foreach arm in native compat {
        local option absorb(id2#id3#g2)
        if "`arm'" == "compat" local option absorb(id2#(id3 g2)) reghdfecompat
        quietly xhdfe y x1 x2, `option' `cpu' residuals(`arm'_group_resid)
        foreach how in xb d xbd residuals {
            quietly predict double `arm'_group_`how', `how'
        }
    }
    foreach how in xb d xbd residuals {
        assert native_group_`how' == compat_group_`how'
    }
    cf person period id1 id2 id3 g2 z z2 x1 x2 y freq using "`absorb_inputs'"
    restore
    display "E4_PASS `threads'"
}
if inlist("`step'", "", "E5") {
    preserve
    quietly replace id1 = . in 1
    quietly replace z = . in 2
    quietly replace z2 = . in 3
    generate double continuous = z
    generate byte keepSlope1 = 9
    generate byte freq = 1 + mod(_n, 3)
    generate double q1 = x2 + rnormal()
    generate double q2 = rnormal()
    tempfile slope_inputs
    quietly save "`slope_inputs'"

    * A pure slope block has two dimensions and no group intercept.
    local form_b140 "id1#c.z#c.z2"
    local form_b141 "i.id1#c.z#c.z2"
    local form_reverse "id1#c.z2#c.z"
    local form_mixed "id2 id1#c.z#c.z2"
    local form_alias "e5dest=id1#c.z#c.z2"
    local physical_b140 "id1#c.(z z2)"
    local physical_b141 "id1#c.(z z2)"
    local physical_reverse "id1#c.(z2 z)"
    local physical_mixed "id2 id1#c.(z z2)"
    local physical_alias "e5ref=id1#c.(z z2)"
    tempvar selected
    generate byte `selected' = 0
    foreach case in b140 b141 reverse mixed alias {
        local form "`form_`case''"
        local physical "`physical_`case''"
        local expected "`form'"
        if "`case'" == "alias" local expected "id1#c.z#c.z2"
        capture noisily xhdfe y x1 x2, absorb(`form') `cpu'
        assert _rc == 198 & "`e(cmd)'" == ""
        quietly xhdfe y x1 x2, absorb(`physical') `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix T0 = r(table)
        matrix D0 = e(dof_table)
        local extended "`e(extended_absvars)'"
        local stripe : colfullnames e(b)
        local N = e(N)
        local df_a = e(df_a)
        local df_r = e(df_r)
        quietly replace `selected' = e(sample)
        assert !`selected'[1] & !`selected'[2] & !`selected'[3]
        local command "xhdfe y x1 x2, absorb(`form') `cpu' reghdfecompat"
        quietly `command'
        matrix T = r(table)
        local names : colfullnames e(b)
        assert "`e(cmdline)'" == "`command'" & "`e(reghdfe_changes)'" == "absorb_slopes"
        assert "`e(absvars)'" == "`expected'" & "`e(extended_absvars)'" == "`extended'"
        local blocks = 1 + ("`case'" == "mixed")
        assert e(N_hdfe) == `blocks' & e(N_hdfe_extended) == `blocks' + 1
        assert e(N) == `N' & e(df_a) == `df_a' & e(df_r) == `df_r' & e(sample) == `selected'
        assert "`names'" == "`stripe'" & mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
        assert mreldif(T0, T) == 0 & mreldif(D0, e(dof_table)) == 0
        if "`case'" != "mixed" assert "`e(indepvars)'" == "x1 x2" & strpos("`names'", "_cons") == 0
        if "`case'" == "alias" assert e5destSlope1 == e5refSlope1
        quietly xhdfe
        matrix replayed = r(table)
        assert mreldif(replayed, T0) == 0 & "`e(absvars)'" == "`expected'"
        display "E5 `case' [`e(absvars)'] [`e(extended_absvars)'] N=`N' df_a=`df_a' df_r=`df_r'"
    }

    * A repeated variable, even under an abbreviation, is an error.
    * Double hashes and mixed slope lists remain outside this convention.
    foreach form in id1##c.z#c.z2 id1#c.z##c.z2 id1#c.z#c.z id1#c.continuous#c.continu ///
        "id1#c.(z z2)#c.x1" id1#c.z#c.(z2) {
        capture noisily xhdfe y x1 x2, absorb(`form') `cpu' reghdfecompat
        assert _rc == 198 & "`e(cmd)'" == ""
    }
    capture noisily xhdfe y x1 x2, absorb(keep=id1#c.z#c.z2) `cpu' reghdfecompat
    assert _rc == 110 & "`e(cmd)'" == ""
    assert keepSlope1 == 9
    quietly xhdfe y x1 x2, absorb(id1#c.(z z2)) `cpu' reghdfecompat
    assert "`e(reghdfe_changes)'" == "" & "`e(absvars)'" == "id1#c.(z z2)"

    * Both refits must use the physical terms. The instruments are distinct
    * from the slope variables. The four changes share one note per display.
    local iv endogenous(x2) instruments(q1 q2) `cpu'
    quietly xhdfe y x1 x2 [fw=freq], absorb(id1#id2 id3#c.(z z2)) cluster(id2#id3) `iv' first
    matrix b0 = e(b)
    matrix V0 = e(V)
    matrix first0 = e(first)
    matrix T0 = r(table)
    quietly replace `selected' = e(sample)
    display "E5_IV_BEGIN"
    xhdfe y x1 x2 [w=freq], absorb((id1 id2) i.id3#c.z#c.z2) cluster(id2##id3) `iv' first reghdfecompat
    matrix T = r(table)
    display "E5_IV_END"
    assert "`e(reghdfe_changes)'" == "weight_frequency cluster_interaction absorb_parentheses absorb_slopes"
    assert "`e(absvars)'" == "(id1 id2) i.id3#c.z#c.z2"
    assert "`e(extended_absvars)'" == "id1#id2 id3#c.z id3#c.z2"
    assert strpos("`e(firststage_options)'", "id1#id2 id3#(c.z c.z2)")
    assert strpos(" `e(firststage_options)' ", " reghdfecompat ") & e(sample) == `selected'
    assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
    assert mreldif(first0, e(first)) == 0
    display "E5_REPLAY_BEGIN"
    xhdfe, first
    matrix replayed = r(table)
    display "E5_REPLAY_END"
    assert mreldif(replayed, T0) == 0 & "`e(absvars)'" == "(id1 id2) i.id3#c.z#c.z2"
    quietly xhdfe y x1 x2 [w=freq], absorb((id1 id2) id3#c.z#c.z2) cluster(id2##id3) `iv' reghdfecompat
    quietly estat firststage
    matrix deferred = r(first)
    assert mreldif(first0, deferred) == 0 & "`e(absvars)'" == "(id1 id2) id3#c.z#c.z2"

    foreach arm in native compat {
        local option absorb(id1#c.(z z2))
        if "`arm'" == "compat" local option absorb(i.id1#c.z#c.z2) reghdfecompat
        quietly xhdfe y x1 x2, `option' `cpu' residuals(`arm'_slope_resid)
        foreach how in xb d xbd residuals {
            quietly predict double `arm'_slope_`how', `how'
        }
    }
    foreach how in xb d xbd residuals {
        assert native_slope_`how' == compat_slope_`how'
    }
    cf person period id1 id2 id3 g2 z z2 x1 x2 y freq continuous keepSlope1 q1 q2 using "`slope_inputs'"
    restore
    display "E5_PASS `threads'"
}
if inlist("`step'", "", "E6") {
    preserve
    generate byte e6weight = 1 + mod(_n, 3)
    quietly replace e6weight = 0 in 1
    generate byte e6fixed = 1
    quietly replace y = y + 3
    quietly replace y = . in 2
    tempfile constant_inputs
    quietly save "`constant_inputs'"

    * Without the option, noconstant still changes the fitted model.
    quietly xhdfe y x1 x2, noabsorb noconstant `cpu'
    matrix through_origin = e(b)
    assert e(df_a) == 0 & e(df_r) == e(N) - 2 & e(report_constant) == 0
    assert missing(e(reghdfecompat))
    quietly xhdfe y x1 x2, noabsorb noconstant `cpu' reghdfecompat
    assert e(df_a) == 1 & e(df_r) == e(N) - 3 & mreldif(through_origin, e(b)) > 0

    * The intercept is fitted. The leading block, including any structural
    * zeros, is exactly the one from the equivalent model with a constant.
    local spec_plain "x1 x2"
    local spec_robust "x1 x2"
    local spec_cluster "x1 x2"
    local spec_multiway "x1 x2"
    local spec_factor "x1 i.g2"
    local spec_fixed "i.e6fixed"
    local spec_weighted "x1 x2 [fw=e6weight]"
    local opt_robust "vce(robust)"
    local opt_cluster "vce(cluster id2)"
    local opt_multiway "vce(cluster id2 period)"
    local opt_weighted "vce(cluster id2#id3)"
    tempvar selected
    generate byte `selected' = 0
    foreach case in plain robust cluster multiway factor fixed weighted {
        local terms "`spec_`case''"
        local options "`opt_`case''"
        quietly xhdfe y `terms', noabsorb `options' `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix M0 = e(omit_reason)
        matrix D0 = e(dof_table)
        matrix T0 = r(table)
        local k = colsof(b0) - 1
        matrix b0 = b0[1,1..`k']
        matrix V0 = V0[1..`k',1..`k']
        matrix M0 = M0[1..`k',1]
        matrix T0 = T0[1...,1..`k']
        local names : colfullnames b0
        local vars = strtrim("`e(indepvars)'")
        if "`case'" == "factor" local vars "x1 2bn.g2"
        if "`case'" == "fixed" local vars "1bn.e6fixed"
        foreach stat in N df_a df_a_initial df_a_levels df_a_exact df_a_redundant df_a_nested ///
            df_r df_r_unadj df_m rank rss tss tss_within r2 r2_a r2_within r2_a_within F p rmse sigma2 ll ll_0 {
            scalar ref_`stat' = e(`stat')
        }
        quietly replace `selected' = e(sample)
        assert !`selected'[2]
        local changes hidden_constant
        if "`case'" == "weighted" {
            local terms "x1 x2 [w=e6weight]"
            local options "vce(cluster id2##id3)"
            local changes "weight_frequency cluster_interaction hidden_constant"
            assert !`selected'[1]
        }
        foreach absorb in "" "noabsorb" {
            local command "xhdfe y `terms', `absorb' noconstant `options' `cpu' reghdfecompat"
            quietly `command'
            matrix T = r(table)
            assert "`e(cmdline)'" == "`command'" & "`e(reghdfe_changes)'" == "`changes'"
            assert e(report_constant) == 0 & e(N_hdfe) == 1 & e(N_hdfe_extended) == 1
            assert "`e(absvars)'" == "_cons" & "`e(extended_absvars)'" == "_cons"
            local stripe : colfullnames e(b)
            assert "`stripe'" == "`names'" & "`e(indepvars)'" == "`vars'"
            assert e(sample) == `selected' & e(df_a) == 1 & e(df_a_exact) == 1
            assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
            assert mreldif(M0, e(omit_reason)) == 0 & mreldif(D0, e(dof_table)) == 0
            foreach stat in N df_a df_a_initial df_a_levels df_a_exact df_a_redundant df_a_nested ///
                df_r df_r_unadj df_m rank rss tss tss_within r2 r2_a r2_within r2_a_within F p rmse sigma2 ll ll_0 {
                assert e(`stat') == scalar(ref_`stat')
            }
            quietly xhdfe
            matrix replay = r(table)
            assert mreldif(T0, replay) == 0
        }
        display "E6 `case' [`names'] N=" e(N) " df_a=" e(df_a) " df_r=" e(df_r) " rank=" e(rank)
    }

    * Absorbed intercepts and pure slopes keep their previous semantics.
    foreach fe in id1 id1#c.z id1##c.z {
        quietly xhdfe y x1 x2, absorb(`fe') noconstant `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        scalar ref_df = e(df_r)
        quietly xhdfe y x1 x2, absorb(`fe') noconstant `cpu' reghdfecompat
        assert "`e(reghdfe_changes)'" == "" & e(report_constant) == 0 & e(df_r) == scalar(ref_df)
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
    }
    quietly xhdfe y x1 x2, noabsorb constant `cpu' reghdfecompat
    assert "`e(reghdfe_changes)'" == "" & e(report_constant) == 1

    * With and without regressors, the hidden constant is the contribution
    * of d. The saved residuals refer to the full fit, including that constant.
    foreach terms in "x1 x2" "" {
        quietly xhdfe y `terms', noabsorb `cpu' residuals(e6full)
        scalar mu = _b[_cons]
        scalar ref_rss = e(rss)
        scalar ref_tss = e(tss)
        scalar ref_df = e(df_r)
        quietly predict double fullxb if e(sample), xb
        local cmd xhdfe y `terms', noconstant `cpu' reghdfecompat residuals
        quietly `cmd'
        local tag "`e(resid_id)'"
        assert "`tag'" != "" & "`tag'" == "`: char _reghdfe_resid[xhdfe_resid_id]'"
        assert e(rss) == scalar(ref_rss) & e(tss) == scalar(ref_tss) & e(df_r) == scalar(ref_df)
        assert _reghdfe_resid == e6full
        foreach how in xb d xbd residuals {
            quietly predict double e6_`how' if e(sample), `how'
        }
        assert e6_residuals == e6full & e6_xbd == y - e6full if e(sample)
        assert abs(e6_d - scalar(mu)) < 1e-12 & abs(e6_xbd - fullxb) < 1e-12 if e(sample)
        if "`terms'" == "" {
            assert e6_xb == 0 if e(sample)
            assert e(df_m) == 0 & e(rank) == 0 & e(df_r) == e(N) - 1 & "`e(indepvars)'" == ""
            foreach matrix in b V omit_reason {
                capture confirm matrix e(`matrix')
                assert _rc == 111
            }
            quietly xhdfe
            quietly `cmd'
            assert "`e(resid_id)'" == "`tag'"
        }
        quietly drop e6full fullxb e6_xb e6_d e6_xbd e6_residuals
    }

    * Include the restricted first stage with no exogenous regressors.
    local iv noabsorb endogenous(x2) instruments(z z2) `cpu'
    foreach terms in "x1 x2" "x2" {
        quietly xhdfe y `terms' [fw=e6weight], `iv' cluster(id2#id3) first
        matrix first0 = e(first)
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix T0 = r(table)
        local k = colsof(b0) - 1
        matrix b0 = b0[1,1..`k']
        matrix V0 = V0[1..`k',1..`k']
        matrix T0 = T0[1...,1..`k']
        quietly replace `selected' = e(sample)
        local model y `terms' [w=e6weight], `iv' cluster(id2##id3) noconstant reghdfecompat
        display "E6_IV_BEGIN `terms'"
        xhdfe `model' first
        matrix T = r(table)
        display "E6_IV_END `terms'"
        assert "`e(reghdfe_changes)'" == "weight_frequency cluster_interaction hidden_constant"
        assert strpos(" `e(firststage_options)' ", " noconstant ") & strpos(" `e(firststage_options)' ", " reghdfecompat ")
        assert e(sample) == `selected' & mreldif(first0, e(first)) == 0
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
        display "E6_REPLAY_BEGIN `terms'"
        xhdfe, first
        matrix replay = r(table)
        display "E6_REPLAY_END `terms'"
        assert mreldif(T0, replay) == 0
        quietly xhdfe `model'
        quietly estat firststage
        matrix deferred = r(first)
        assert mreldif(first0, deferred) == 0
        quietly xhdfe `model' first nosample
        assert mreldif(first0, e(first)) == 0 & "`e(_firststage_sample)'" == ""
    }
    cf person period id1 id2 id3 g2 z z2 x1 x2 y e6weight e6fixed using "`constant_inputs'"
    restore
    display "E6_PASS `threads'"
}
if inlist("`step'", "", "E7") {
    clear
    set seed 20261225
    set obs 300
    generate int pat = _n
    generate int ano = 1 + floor(6*runiform())
    generate byte g3 = 1 + floor(3*runiform())
    generate byte ninv = 1 + floor(4*runiform())
    generate double xg = rnormal()
    generate double zg = rnormal()
    generate double ug = rnormal()
    generate double wg = .5 + 2*runiform()
    expand ninv
    bysort pat: generate byte k = _n
    sort pat k
    generate int inv = 1 + floor(80*runiform())
    bysort pat inv (k): generate byte replica = _n > 1
    drop if replica
    drop replica
    sort pat k
    quietly by pat: replace k = _n
    generate double ainv = sin(inv)
    by pat: egen double sa = mean(ainv)
    generate double yg = .6*xg + sa + .1*ano + .2*zg*(g3 == 2) + ug
    generate long rowid = _n
    generate double wide = 2^40 + inv
    generate str12 strpat = string(pat)
    generate strL strinv = "x"
    forvalues j = 1/12 {
        quietly replace strinv = strinv + strinv
    }
    quietly replace strinv = strinv + string(inv)
    tempfile group_inputs
    quietly save "`group_inputs'"

    * g013 uses the g019 fit only with the compatibility option.
    quietly xhdfe yg xg, group(pat) individual(inv) `cpu'
    assert "`e(individual)'" == "inv" & "`e(absvars)'" == "inv" & missing(e(reghdfecompat))
    assert e(N) == 300 & e(df_a) == 79 & e(df_r) == 220
    matrix native = e(b)
    quietly xhdfe yg xg, group(pat) `cpu'
    assert e(N) == 300 & e(df_a) == 1 & e(df_r) == 298
    assert abs(_b[xg] - .606819705) < 1e-8 & mreldif(native, e(b)) > 0
    matrix g019 = e(b)
    local sorted : sortedby
    tempvar selected
    generate byte `selected' = 0
    foreach effects in "" "absorb(ano)" "absorb(ano g3)" "absorb(ano g3) vce(cluster ano)" {
        quietly xhdfe yg xg, group(pat) `effects' `cpu' reghdfecompat
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix T0 = r(table)
        matrix D0 = e(dof_table)
        local labels "`e(absvars)'"
        local df_a = e(df_a)
        local df_r = e(df_r)
        local count = e(N_hdfe)
        quietly replace `selected' = e(sample)
        foreach spec in "individual(inv)" "i(inv) aggregation(mean)" "individual(wide) aggregation(sum)" "individual(strinv)" {
            local command "xhdfe yg xg, group(pat) `spec' `effects' `cpu' reghdfecompat"
            quietly `command'
            matrix T = r(table)
            assert "`e(cmdline)'" == "`command'" & "`e(reghdfe_changes)'" == "individual_not_absorbed"
            assert "`e(individual)'`e(aggregation)'" == "" & "`e(group)'" == "pat"
            assert "`e(absvars)'" == "`labels'" & "`e(extended_absvars)'" == "`labels'"
            assert e(N_hdfe) == `count' & e(df_a) == `df_a' & e(df_r) == `df_r'
            assert e(N) == 300 & e(sample) == `selected' & e(sample) == (k == 1)
            assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
            assert mreldif(D0, e(dof_table)) == 0 & rowid == _n & "`: sortedby'" == "`sorted'"
        }
        display "E7 [`effects'] `labels' N=" e(N) " df_a=" e(df_a) " df_r=" e(df_r)
    }
    display "E7_FIT_BEGIN"
    xhdfe yg xg, group(pat) individual(inv) `cpu' reghdfecompat
    matrix fitted = r(table)
    display "E7_FIT_END"
    assert mreldif(g019, e(b)) == 0
    display "E7_REPLAY_BEGIN"
    xhdfe
    matrix replayed = r(table)
    display "E7_REPLAY_END"
    assert mreldif(fitted, replayed) == 0 & "`e(reghdfe_changes)'" == "individual_not_absorbed"
    quietly xhdfe yg xg, group(strpat) individual(strinv) `cpu' reghdfecompat
    assert mreldif(g019, e(b)) == 0 & e(sample) == (k == 1) & rowid == _n

    * The first eligible row supplies each group. Exclude missing individual
    * IDs, missing weights and zero frequencies before checking pairs.
    preserve
    generate double member = inv
    generate byte freq = 1 + mod(pat,3)
    by pat: generate byte last = _n == _N
    quietly replace member = . if mod(pat,7) == 1 & k == 1
    quietly replace member = . if mod(pat,7) == 2 & last
    quietly replace freq = 0 if mod(pat,7) == 3 & k == 1
    quietly replace freq = . if mod(pat,7) == 4 & last
    quietly replace member = member[_n-1] if mod(pat,7) == 4 & last & k > 1
    generate byte eligible = !missing(member, freq) & freq > 0
    by pat: generate byte representative = eligible & sum(eligible) == 1
    quietly xhdfe yg xg if !missing(member) [fw=freq], group(pat) absorb(ano) `cpu' residuals(e7ref)
    matrix b0 = e(b)
    matrix V0 = e(V)
    matrix T0 = r(table)
    local N = e(N)
    assert e(sample) == representative
    foreach how in xb d xbd residuals {
        quietly predict double ref_`how' if e(sample), `how'
    }
    quietly xhdfe yg xg [w=freq], group(pat) individual(member) absorb(ano) `cpu' reghdfecompat residuals(e7out)
    matrix T = r(table)
    assert "`e(reghdfe_changes)'" == "weight_frequency individual_not_absorbed"
    assert e(N) == `N' & e(sample) == representative & e7ref == e7out
    assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
    foreach how in xb d xbd residuals {
        quietly predict double got_`how' if e(sample), `how'
        assert got_`how' == ref_`how'
    }
    assert rowid == _n
    restore

    * An explicitly absorbed individual still uses the grouped solver.
    foreach ag in mean sum {
        local model yg xg, group(pat) individual(inv) absorb(ano inv) aggregation(`ag') `cpu'
        quietly xhdfe `model'
        matrix b0 = e(b)
        matrix V0 = e(V)
        quietly replace `selected' = e(sample)
        quietly xhdfe `model' reghdfecompat
        assert "`e(reghdfe_changes)'" == "" & "`e(individual)'" == "inv" & "`e(aggregation)'" == "`ag'"
        assert "`e(absvars)'" == "ano inv" & e(sample) == `selected'
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
    }

    * Duplicate pairs are refused even without the individual effect.
    * A duplicate outside the eligible sample is harmless.
    preserve
    expand 2 in 1, generate(copy)
    foreach who in inv wide strinv {
        foreach effects in "" "absorb(`who')" {
            capture quietly xhdfe yg xg, group(pat) individual(`who') `effects' `cpu' reghdfecompat
            assert _rc == 198 & "`e(cmd)'" == ""
        }
        quietly xhdfe yg xg if !copy, group(pat) individual(`who') `cpu' reghdfecompat
        assert mreldif(g019, e(b)) == 0 & !e(sample) if copy
    }
    restore
    preserve
    foreach invalid in -1 1.5 9007199254740994 {
        quietly replace wide = `invalid' in 1
        capture quietly xhdfe yg xg, group(pat) individual(wide) `cpu' reghdfecompat
        assert _rc == 198 & "`e(cmd)'" == ""
    }
    restore
    foreach bad in "individual(inv)" "group(pat) individual(inv) absorb(ano#c.zg)" ///
        "group(pat) individual(inv) absorb(ano, savefe)" "group(pat) individual(inv) endogenous(xg) instruments(zg)" ///
        "group(pat) individual(inv) aggregation(median)" {
        capture quietly xhdfe yg xg, `bad' `cpu' reghdfecompat
        assert _rc == 198 & "`e(cmd)'" == ""
    }
    foreach changed in xg ano wg {
        preserve
        quietly replace `changed' = `changed' + 1 if k == 2
        capture quietly xhdfe yg xg [aw=wg], group(pat) individual(inv) absorb(ano) `cpu' reghdfecompat
        assert _rc == 198 & "`e(cmd)'" == ""
        restore
    }
    cf pat ano g3 ninv xg zg ug wg k inv ainv sa yg rowid wide strpat strinv using "`group_inputs'"
    display "E7_PASS `threads'"
}
if inlist("`step'", "", "E45B") {
    preserve
    clear
    set seed 2312
    set obs 600
    generate int a = 1 + mod(_n, 7)
    generate int b = 1 + mod(floor(_n/2), 5)
    generate int c = 1 + mod(floor(_n/11), 3)
    generate int g = 1 + mod(_n, 8)
    generate int h = 1 + mod(floor(_n/3), 4)
    generate double x = rnormal() + .2*a
    generate double z = rnormal()
    generate double q = rnormal()
    generate double y = 1 + x - .5*z + .3*a - .2*b + .1*a*b + rnormal()
    generate double w = rnormal() + .3*z
    generate double instrument = x + rnormal()
    generate double instrument2 = rnormal()
    generate byte freq = 1 + mod(_n, 3)
    tempfile inputs45
    quietly save "`inputs45'"

    * A single hash after a parenthesised pair places the outside
    * identifier between the two inside ones. The double hash does not.
    local form_double "a##(b c)"
    local form_middle "(a b)#c"
    local form_last "(a b)##c"
    local form_prefix "i.a#(b c)"
    local form_suffix "a#i.(b c)"
    local form_single "(a)"
    local physical_middle "a#c#b"
    local physical_single "a"
    local form_three "g#c.z#c.w#c.q"
    local form_joint "g#h#c.z#c.w"
    local form_first "c.z#c.w#g"
    local form_split "c.z#g#c.w"
    local form_outer "c.z#g#h#c.w"
    local form_inner "g#c.z#h#c.w"
    local form_reverse "c.w#h#c.z#g"
    local form_mixed "g#c.z#c.w h#c.q"
    local physical_three "g#c.(z w q)"
    local physical_joint "g#h#c.(z w)"
    local physical_first "g#c.(z w)"
    local physical_split "g#c.(z w)"
    local physical_outer "g#h#c.(z w)"
    local physical_inner "g#h#c.(z w)"
    local physical_reverse "h#g#c.(w z)"
    local physical_mixed "g#c.(z w) h#c.q"
    tempvar selected
    generate byte `selected' = 0
    foreach case in double middle last prefix suffix single three joint first split outer inner reverse mixed {
        local form "`form_`case''"
        local physical "`physical_`case''"
        if "`physical'" == "" local physical "a#b#c"
        local change absorb_parentheses
        if strpos("`form'", "c.") local change absorb_slopes
        local regressors x
        if "`change'" == "absorb_parentheses" local regressors x z
        capture noisily xhdfe y `regressors', absorb(`form') `cpu'
        assert _rc == 198 & "`e(cmd)'" == ""
        quietly xhdfe y `regressors', absorb(`physical') `cpu'
        matrix b0 = e(b)
        matrix V0 = e(V)
        matrix T0 = r(table)
        matrix D0 = e(dof_table)
        local labels "`e(dof_labels)'"
        local extended "`e(extended_absvars)'"
        local stripe : colfullnames e(b)
        local rows : rownames D0
        local N = e(N)
        local df_a = e(df_a)
        local df_r = e(df_r)
        local dimensions = e(N_hdfe_extended)
        quietly replace `selected' = e(sample)
        local command "xhdfe y `regressors', absorb(`form') `cpu' reghdfecompat"
        quietly `command'
        matrix T = r(table)
        matrix D = e(dof_table)
        local names : colfullnames e(b)
        local newrows : rownames D
        assert "`e(cmdline)'" == "`command'" & "`e(reghdfe_changes)'" == "`change'"
        assert "`e(absvars)'" == "`form'" & "`e(extended_absvars)'" == "`extended'"
        assert "`e(dof_labels)'" == "`labels'" & "`newrows'" == "`rows'" & "`names'" == "`stripe'"
        assert e(N_hdfe) == 1 + ("`case'" == "mixed") & e(N_hdfe_extended) == `dimensions'
        assert e(N) == `N' & e(df_a) == `df_a' & e(df_r) == `df_r' & e(sample) == `selected'
        assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
        assert mreldif(T0, T) == 0 & mreldif(D0, D) == 0
        if "`case'" == "middle" assert "`e(extended_absvars)'" == "a#c#b"
        if "`case'" == "last" assert "`e(extended_absvars)'" == "a#b#c"
        if "`case'" == "three" assert e(df_a) == 24
        if "`case'" == "joint" assert e(df_a) == 48
        display "E45B `case' [`e(absvars)'] [`e(extended_absvars)'] N=`N' df_a=`df_a' df_r=`df_r'"
    }

    * Mixed slopes and grouped lists remain invalid. Check the names after
    * expansion too: continuous and continu denote the same variable below.
    foreach form in "(a b)#c.q" "a#(b c)#c.q" "(a b)##c.q" "i.(a b)#c.q" ///
        "g##c.z#c.w#c.q" "g#c.z##c.w#c.q" "g#c.z#c.w#c.z" "c.z#c.w#c.q" ///
        "g#h#c.z#c.(w q)" "g#c.z#c.w#c.L.q" "g#c.z#c.w#c.*" "g#c.z#c.w#c.q#c.z" {
        capture noisily xhdfe y x, absorb(`form') `cpu' reghdfecompat
        assert _rc == 198 & "`e(cmd)'" == ""
    }
    generate double continuous = z
    capture noisily xhdfe y x, absorb(c.continuous#g#c.w#c.continu) `cpu' reghdfecompat
    assert _rc == 198 & "`e(cmd)'" == ""

    * Compare named outputs with named outputs, and all three saved slopes
    * with the same three columns from the physical interaction.
    quietly xhdfe y x z, absorb(plain=a#c#b) `cpu'
    quietly xhdfe y x z, absorb(grouped=(a b)#c) `cpu' reghdfecompat
    assert grouped == plain & "`e(absvars)'" == "(a b)#c" & "`e(absorb_labels)'" == "grouped"
    quietly xhdfe y x, absorb(g#c.(z w q), savefe) `cpu'
    matrix b0 = e(b)
    matrix V0 = e(V)
    foreach j in 1 2 3 {
        clonevar reference`j' = __hdfe1__Slope`j'
    }
    quietly xhdfe y x, absorb(g#c.z#c.w#c.q, savefe) `cpu' reghdfecompat
    assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0
    foreach j in 1 2 3 {
        assert reference`j' == __hdfe1__Slope`j'
    }

    * The IV refits take only physical terms. The four changes share a
    * single note in the visible fit and in replay.
    local iv endogenous(x) instruments(instrument instrument2) `cpu'
    quietly xhdfe y x [fw=freq], absorb(a#c#b g#h#c.(z w)) cluster(a#b) `iv' first
    matrix b0 = e(b)
    matrix V0 = e(V)
    matrix first0 = e(first)
    matrix T0 = r(table)
    quietly replace `selected' = e(sample)
    display "E45B_IV_BEGIN"
    xhdfe y x [w=freq], absorb((a b)#c c.z#g#h#c.w) cluster(a##b) `iv' first reghdfecompat
    matrix T = r(table)
    display "E45B_IV_END"
    assert "`e(reghdfe_changes)'" == "weight_frequency cluster_interaction absorb_parentheses absorb_slopes"
    assert "`e(absvars)'" == "(a b)#c c.z#g#h#c.w" & "`e(extended_absvars)'" == "a#c#b g#h#c.z g#h#c.w"
    assert strpos("`e(firststage_options)'", "a#c#b g#h#(c.z c.w)")
    assert strpos(" `e(firststage_options)' ", " reghdfecompat ") & e(sample) == `selected'
    assert mreldif(b0, e(b)) == 0 & mreldif(V0, e(V)) == 0 & mreldif(T0, T) == 0
    assert mreldif(first0, e(first)) == 0
    display "E45B_REPLAY_BEGIN"
    xhdfe, first
    matrix replayed = r(table)
    display "E45B_REPLAY_END"
    assert mreldif(replayed, T0) == 0 & "`e(absvars)'" == "(a b)#c c.z#g#h#c.w"
    quietly xhdfe y x [w=freq], absorb((a b)#c c.z#g#h#c.w) cluster(a##b) `iv' reghdfecompat
    quietly estat firststage
    matrix deferred = r(first)
    assert mreldif(first0, deferred) == 0

    foreach arm in native compat {
        local option absorb(a#c#b g#h#c.(z w))
        if "`arm'" == "compat" local option absorb((a b)#c c.z#g#h#c.w) reghdfecompat
        quietly xhdfe y x, `option' `cpu' residuals(`arm'_resid45)
        foreach how in xb d xbd residuals {
            quietly predict double `arm'_45_`how', `how'
        }
    }
    foreach how in xb d xbd residuals {
        assert native_45_`how' == compat_45_`how'
    }
    cf a b c g h x z q y w instrument instrument2 freq using "`inputs45'"
    restore
    display "E45B_PASS `threads'"
}
display "REGHDFE_COMPAT_CONTRACT_PASS `threads'"
