* cuda_automatic_contract.do <package> <leg>: the choices that a CUDA fit makes with no setting in the reduced-system
* tier, on synthetic panels: the device controller (reducedpcgdevice()), the tiled normal equations (tilednormal()) and
* the joint factor computed on the CPU (optsettings(reduced_pcg_joint_cuda())). In every leg:
*   - e(opt_diagnostics) tells a choice (source 4) from a request (1 option, 2 session), and whether it was used;
*   - a request, on or off, prevails, and leaves the other two choices as they are;
*   - where a choice is not eligible the fit is, bit for bit, the one with it switched off, and nothing was attempted;
*   - the controller and the tiles never change a bit; the factor stays within 1e-9 (b) and 1e-8 (V) of the CPU fit.
* tests/stata/cuda_automatic_contract.sh runs each leg in a fresh process, with the hooks that some of them need, and
* checks that a fit without a trace writes nothing to standard error.
version 16
clear all
set more off
set linesize 200
args ado leg
adopath ++ "`ado'"

* Ten years per person. simple: a firm drawn at random every year; difficult: the firms in turn, as in the simple and
* difficult panels of the fixest benchmarks. The probe refuses the factor in the first and builds it in the second.
* mobile: people who stay, or move to one of the next firms.
program define ca_data
    args design n
    clear
    set seed 20261229
    quietly set obs `n'
    local people = `n'/10
    local firms = round(sqrt(`people'))
    generate long person = 1 + floor((_n - 1)/10)
    generate int year = 1 + mod(_n - 1, 10)
    if ("`design'" == "mobile") {
        local firms = round(`people'/23)
        generate int firm = 1 + mod(floor(person*`firms'/`people') + (year > 5)*(runiform() < .3)*floor(5*runiform()), `firms')
    }
    else if ("`design'" == "simple") generate int firm = 1 + floor(`firms'*runiform())
    else if ("`design'" == "chain") {
        * Few people change firm, and only to the next one: the diagonal stalls.
        local firms = round(`people'/5)
        generate int firm = 1 + mod(floor(person*`firms'/`people') + (year > 5)*(runiform() < .3), `firms')
    }
    else generate int firm = 1 + mod(_n - 1, `firms')
    forvalues k = 1/10 {
        generate double x`k' = rnormal() + .1*mod(person, 7)
    }
    generate double wt = .5 + runiform()
    generate double z = x1 + rnormal()
    generate double y = x1 + .5*x2 + person/`people' + .2*mod(firm, 5) + .1*year + rnormal()
end

* ca_keep <name>: what the comparisons read of the last fit, with its sample observation by observation (s_<name>)
program define ca_keep
    args name
    capture drop s_`name'
    generate byte s_`name' = e(sample)
    matrix b_`name' = e(b)
    matrix V_`name' = e(V)
    matrix o_`name' = e(omit_reason)
    foreach s in N rank df_r df_m df_a precision_certified {
        scalar `s'_`name' = e(`s')
    }
end

* ca_fit <name> <command and options>: the fit on the device; keeps also the residuals (r_<name>) and the iterations
program define ca_fit
    gettoken name 0 : 0
    capture drop r_`name'
    quietly xhdfe `0' residuals(r_`name') gpubackend(cuda) numthreads(4)
    assert e(gpu_used) == 1 & "`e(gpu_backend)'" == "cuda" & "`e(gpu_status)'" == "used" & e(converged) == 1
    ca_keep `name'
    scalar it_`name' = e(iterations)
    scalar status_`name' = e(reduced_pcg_status)
end

* ca_row <row> <request source eligible attempts rejected used reason fallback>: of the last fit; * is not checked
program define ca_row
    gettoken row 0 : 0
    tempname D
    matrix `D' = e(opt_diagnostics)
    local r = rownumb(`D', "`row'")
    local column 0
    local got
    foreach c in 1 2 3 4 5 6 8 9 {
        local got `got' `=`D'[`r', `c']'
    }
    foreach c in 1 2 3 4 5 6 8 9 {
        local ++column
        local want : word `column' of `0'
        if ("`want'" == "*") continue
        if (`D'[`r', `c'] != `want') {
            display as error "`row': [`got'], expected [`0']"
            exit 9
        }
    }
end
local automatic_used 1 4 1 1 0 1 0 0
local device_ineligible 0 4 0 0 0 0 3 7
local joint_ineligible 0 4 0 0 0 0 3 0
local joint_waiting 0 4 1 0 0 0 4 0
local off 0 1 * 0 0 0 2 *

* ca_same <a> <b>: the same sample, the same bits in b, V and the residuals, and the same iterations
program define ca_same
    args a b
    assert s_`a' == s_`b' & N_`a' == N_`b'
    mata: assert(st_matrix("b_`a'") == st_matrix("b_`b'") & st_matrix("V_`a'") == st_matrix("V_`b'"))
    assert r_`a' == r_`b'
    assert it_`a' == it_`b' & status_`a' == status_`b'
end

* ca_near <a> <b>: the contract. The sample (observation by observation), the rank, the degrees of freedom and the omitted regressors are the same;
* these have zeros in b and in V, and the limits hold on the others.
mata:
void ca_near(string scalar a, string scalar b, string scalar db, string scalar dV)
{
    real matrix Va, Vb
    real rowvector ba, bb
    real colvector o, omitted, kept, d

    ba = st_matrix("b_" + a)
    bb = st_matrix("b_" + b)
    Va = st_matrix("V_" + a)
    Vb = st_matrix("V_" + b)
    o = st_matrix("o_" + b)
    assert(st_matrixcolstripe("b_" + a) == st_matrixcolstripe("b_" + b) & st_matrix("o_" + a) == o)
    if (rows(o) < cols(bb)) o = o \ J(cols(bb) - rows(o), 1, 0)
    assert((strpos(st_matrixcolstripe("b_" + b)[.,2], "o.") :> 0) == (o :!= 0))
    omitted = selectindex(o :!= 0)
    if (length(omitted)) {
        assert(!any(ba[omitted']) & !any(Va[omitted,.]) & !any(Va[.,omitted']))
        assert(!any(bb[omitted']) & !any(Vb[omitted,.]) & !any(Vb[.,omitted']))
    }
    kept = selectindex(o :== 0)
    ba = ba[kept']
    bb = bb[kept']
    Va = Va[kept,kept']
    Vb = Vb[kept,kept']
    d = diagonal(Vb)
    assert(min(d) > 0)
    st_numscalar(db, max(abs(ba - bb) :/ rowmax((J(cols(bb), 1, 1), abs(bb')))'))
    st_numscalar(dV, max(abs(Va - Vb) :/ sqrt(d*d')))
}
end
program define ca_near
    args a b
    foreach s in N rank df_r df_m df_a {
        assert `s'_`a' == `s'_`b'
    }
    assert s_`a' == s_`b'
    assert precision_certified_`a' == 1 & precision_certified_`b' == 1
    tempname db dV
    mata: ca_near("`a'", "`b'", "`db'", "`dV'")
    display "`a' against `b': b " %8.1e `db' ", V " %8.1e `dV'
    assert `db' <= 1e-9 & `dV' <= 1e-8
end
program define ca_cpu
    gettoken name 0 : 0
    quietly xhdfe `0' gpubackend(cpu) numthreads(4)
    ca_keep `name'
end

* ca_stop <reason> <command>: a fit whose tier stops for that reason, with each controller and with both side by side
program define ca_stop
    args reason model
    foreach arm in "off reducedpcgdevice(off)" "auto" "lock optsettings(ready_resident_test(lockstep))" {
        gettoken name request : arm
        ca_fit `name' `model' `request'
        assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "`reason'"
        scalar spent_`name' = e(reduced_pcg_discarded_iterations)
        if ("`name'" == "auto") ca_row reduced_pcg_device 1 4 1 1 1 0 5 0
    }
    display "STOP `reason' iterations=" spent_off
    assert spent_auto == spent_off & spent_lock == spent_off
    ca_near auto off
    ca_near lock off
end

local fe absorb(person firm year)
local four y x1-x4, `fe' vce(cluster person)
local ten y x1-x10, `fe' vce(cluster person)
local narrow y x1 x2, `fe' vce(cluster person)
local two y x1-x4, absorb(person firm) vce(cluster person)
local nofactor optsettings(reduced_pcg_joint_cuda(off))

if ("`leg'" == "device") {
    foreach design in simple difficult {
        ca_data `design' 40000
        ca_fit auto `four'
        ca_row reduced_pcg_device `automatic_used'
        assert "`e(performance_alerts)'" == ""
        ca_fit on `four' reducedpcgdevice(on)
        ca_row reduced_pcg_device 1 1 1 1 0 1 0 0
        ca_fit off `four' reducedpcgdevice(off)
        ca_row reduced_pcg_device `off'
        ca_same auto off
        ca_same on off
        ca_cpu cpu `four'
        ca_near auto cpu
        * Five and six regressors, as four.
        foreach last in 5 6 {
            local model y x1-x`last', `fe' vce(cluster person)
            ca_fit auto `model'
            ca_row reduced_pcg_device `automatic_used'
            ca_row reduced_pcg_joint_cuda `joint_waiting'
            ca_fit off `model' reducedpcgdevice(off)
            ca_same auto off
            ca_cpu cpu `model'
            ca_near auto cpu
        }
        * Not eligible: another width, another effect eliminated, two effects, saved effects, and without the stopping
        * rule or the replacement on the device that the controller needs.
        foreach model in "y x1-x3, `fe'" "y x1-x7, `fe'" "y x1-x4, absorb(year firm person)" "y x1-x4, absorb(person firm)" ///
            "y x1-x4, absorb(person firm year, savefe)" "y x1-x4, `fe' optsettings(reduced_pcg_chat_stop(off))" ///
            "y x1-x4, `fe' optsettings(reduced_pcg_cuda_replacement(off))" {
            ca_fit auto `model'
            assert e(reduced_pcg_status) == 1
            ca_row reduced_pcg_device `device_ineligible'
            assert "`e(performance_alerts)'" == ""
            capture drop __hdfe*
            ca_fit off `model' reducedpcgdevice(off)
            capture drop __hdfe*
            ca_same auto off
        }
        * Outside the tier the row says, as before, that nothing evaluated it.
        foreach model in "y x1-x4 [aw=wt], `fe'" "y x1-x4, `fe' tolerancemode(xhdfe-fast)" {
            ca_fit auto `model'
            ca_row reduced_pcg_device . 0 -1 0 0 0 1 0
        }
    }
}
else if ("`leg'" == "tiled") {
    foreach design in simple difficult {
        ca_data `design' 40000
        foreach model in "`four'" "`ten' `nofactor'" "y x1-x4, absorb(person firm)" "y x1, `fe'" {
            ca_fit auto `model'
            ca_row tiled_normal `automatic_used'
            ca_fit on `model' tilednormal(on)
            ca_row tiled_normal 1 1 1 1 0 1 0 0
            ca_fit off `model' tilednormal(off)
            ca_row tiled_normal `off'
            ca_same auto off
            ca_same on off
        }
        * The final check with the tiles is not the one of these fits.
        foreach model in "y x1-x4 [aw=wt], `fe'" "y x1-x4, absorb(person firm year, savefe)" ///
            "y x1-x4, `fe' tolerancemode(xhdfe-fast)" "y x1-x4, `fe' endogenous(x1) instruments(z)" {
            ca_fit auto `model'
            capture drop __hdfe*
            ca_row tiled_normal . 0 -1 0 0 0 1 0
        }
    }
}
else if ("`leg'" == "joint") {
    * The choice waits for a stall (the leg of that name). Without one the fit has the bits of the fit without the factor,
    * at every width. A setting that asks for the factor has the probe: it builds it in the first panel, with fewer
    * products than without it, and refuses it in the second. Without regressors nothing is chosen.
    foreach design in difficult simple {
        ca_data `design' 200000
        foreach last in 1 2 3 7 8 10 {
            local model y x1-x`last', `fe' vce(cluster person)
            ca_fit auto `model'
            ca_row reduced_pcg_joint_cuda `joint_waiting'
            assert e(reduced_pcg_status) == 1 & e(reduced_pcg_joint_cpu_used) == 0 & "`e(performance_alerts)'" == ""
            ca_fit off `model' `nofactor'
            ca_row reduced_pcg_joint_cuda `off'
            ca_same auto off
            ca_fit on `model' optsettings(reduced_pcg_joint_cuda(on))
            if ("`design'" == "simple") {
                ca_row reduced_pcg_joint_cuda 1 1 1 1 0 0 4 *
                ca_same on off
                continue
            }
            ca_row reduced_pcg_joint_cuda 1 1 1 1 0 1 0 0
            assert e(reduced_pcg_joint_cpu_used) == 1 & it_on <= it_off
            ca_cpu cpu `model'
            ca_near on cpu
            ca_near off cpu
        }
    }
    quietly xhdfe y, `fe' gpubackend(cuda) numthreads(4) residuals(none_auto)
    ca_row reduced_pcg_joint_cuda `joint_ineligible'
    quietly xhdfe y, `fe' gpubackend(cuda) numthreads(4) residuals(none_off) `nofactor'
    assert none_auto == none_off
    * The joint factor switched off for the fit is off on the device too.
    ca_fit auto `ten' reducedpcgjoint(off)
    ca_row reduced_pcg_joint_cuda `joint_ineligible'
    ca_fit off `ten' `nofactor'
    ca_same auto off
    * Not eligible: five effects, saved effects, weights and an instrument.
    generate int half = mod(person, 2)
    generate int third = mod(person + year, 3)
    foreach model in "y x1-x10, absorb(person firm year half third)" "y x1-x10, absorb(person firm year, savefe)" {
        ca_fit auto `model'
        ca_row reduced_pcg_joint_cuda `joint_ineligible'
        assert e(reduced_pcg_joint_cpu_used) == 0 & "`e(performance_alerts)'" == ""
        capture drop __hdfe*
        ca_fit off `model' `nofactor'
        capture drop __hdfe*
        ca_same auto off
    }
    * Weights that the fit sends to the CPU (weightedcpuroute(on)): nothing is chosen, and the row says what it said.
    quietly xhdfe y x1-x10 [aw=wt], `fe' weightedcpuroute(on) gpubackend(cuda) numthreads(4)
    assert e(gpu_used) == 0
    ca_row reduced_pcg_joint_cuda 0 0 -1 0 0 0 2 *
    foreach model in "y x1-x10 [aw=wt], `fe'" "y x1-x10, `fe' endogenous(x1) instruments(z)" {
        ca_fit auto `model'
        ca_row reduced_pcg_joint_cuda `joint_ineligible'
        assert e(reduced_pcg_joint_cpu_used) == 0 & "`e(performance_alerts)'" == ""
        ca_fit off `model' `nofactor'
        ca_near auto off
    }
    * A CPU fit reports what it did before.
    quietly xhdfe `ten' gpubackend(cpu) numthreads(4)
    ca_row reduced_pcg_joint_cuda 0 0 -1 0 0 0 2 *
    ca_row reduced_pcg_device . 0 -1 0 0 0 1 0
    ca_row tiled_normal . 0 -1 0 0 0 1 0
}
else if ("`leg'" == "widths") {
    * Five to seven columns on the device, beside the host's controller, with a column that is null from the start (fixed:
    * constant within a person) and one that ends before the others (easy), both inside the group. The launcher counts
    * the states and the partial sums compared: three blocks of levels.
    clear
    set seed 20261229
    quietly set obs 200000
    generate long person = 1 + floor((_n - 1)/8)
    generate int year = 1 + mod(_n - 1, 8)
    generate long firm = 1 + floor(9000*runiform())
    forvalues k = 1/6 {
        generate double x`k' = rnormal() + .1*mod(person, 7)
    }
    generate double y = x1 + .5*x2 + person/25000 + .2*mod(firm, 5) + .1*year + rnormal()
    generate double fixed = sin(person)
    generate double u = rnormal()
    quietly xhdfe u, `fe' residuals(e) gpubackend(cpu) numthreads(4)
    generate double easy = e + 1e-8*u
    foreach model in "y x1 fixed easy x2" "y x1 fixed x2 easy x3" "y x1 fixed x2 easy x3 x4" "y x1-x5" "y x1-x6" {
        foreach arm in "off reducedpcgdevice(off)" "auto" "lock optsettings(ready_resident_test(lockstep))" {
            gettoken name request : arm
            ca_fit `name' `model', `fe' vce(cluster person) `request'
            assert e(reduced_pcg_status) == 1
            if ("`name'" == "auto") ca_row reduced_pcg_device `automatic_used'
        }
        ca_same auto off
        ca_same lock off
    }
}
else if ("`leg'" == "host") {
    * What the host does in a fit on CUDA as in one on the CPU: it counts and removes the singletons with the team, copies
    * the rows kept by runs, borrows the cluster column from its effect, forms the right-hand sides in groups, takes the
    * sums of squares beside the cross-products and reuses these, sums the clusters in a fixed size and moves the
    * residuals. Nothing published depends on it: with each switched off, the sample, the bits and the counts are the same.
    clear
    set seed 20261229
    quietly set obs 60000
    generate long person = 1 + floor((_n - 1)/6)
    generate int year = 1 + mod(_n - 1, 6)
    generate long firm = cond(runiform() < .08, 1000 + _n, 1 + floor(300*runiform()))
    quietly drop if mod(person, 4) == 0 & runiform() < .7
    forvalues k = 1/9 {
        generate double x`k' = rnormal() + .1*mod(person, 7)
    }
    generate double wt = .5 + runiform()
    generate int fw = 1 + mod(_n, 3)
    generate double z = x1 + rnormal()
    generate double y = x1 + .5*x2 + person/10000 + .2*mod(firm, 5) + .1*year + rnormal()
    local passes singleton_counts_fused singleton_waves_team filter_runs residuals_move cluster_view ///
        reduced_pcg_rhs_groups fit_stats_beside gram_reuse_narrow cluster_fixed_sum
    local all
    foreach pass of local passes {
        local all `all' `pass'(off)
    }
    * The routes that repeat their bits.
    foreach model in "y x1-x4, `fe' vce(cluster person)" "y x1-x4, `fe' vce(cluster firm)" "y x1-x5, `fe'" ///
        "y x1 x2, `fe' vce(cluster year)" "y x1-x8, `fe' vce(cluster person)" "y x1-x4, `fe' vce(cluster person year)" ///
        "y x1-x4, absorb(person firm) vce(cluster firm)" "y x1-x4, absorb(person firm year, savefe) vce(cluster person)" {
        ca_fit auto `model'
        local singletons = e(num_singletons)
        assert `singletons' > 0
        foreach request in "`all'" "singleton_counts_fused(off)" "singleton_waves_team(off)" "filter_runs(off)" "cluster_view(off)" ///
            "reduced_pcg_rhs_groups(off)" "fit_stats_beside(off)" "gram_reuse_narrow(off)" "cluster_fixed_sum(off)" {
            capture drop __hdfe*
            ca_fit off `model' optsettings(`request')
            assert e(num_singletons) == `singletons'
            ca_same auto off
        }
        capture drop __hdfe*
        * residuals() keeps the copy; without it the vector is moved.
        if (strpos("`model'", "savefe")) continue
        foreach arm in on off {
            quietly xhdfe `model' gpubackend(cuda) numthreads(4) optsettings(residuals_move(`arm'))
            assert e(gpu_used) == 1
            ca_keep `arm'
            scalar rss_`arm' = e(rss)
            if ("`arm'" == "on") assert "`e(opt_setting_outcomes)'" == "residuals_move=used"
        }
        mata: assert(st_matrix("b_on") == st_matrix("b_off") & st_matrix("V_on") == st_matrix("V_off"))
        assert rss_on == rss_off & s_on == s_off
    }
    * Those whose sweeps on the device do not repeat theirs: the sample is the same, and the contract holds.
    foreach model in "y x1-x4 [aw=wt], `fe' vce(cluster person)" "y x1-x4 [fw=fw], `fe'" ///
        "y x1-x4, `fe' endogenous(x1) instruments(z) vce(cluster person)" "y x1-x4, absorb(person firm year##c.x9) vce(cluster person)" {
        ca_fit auto `model'
        ca_fit off `model' optsettings(`all')
        ca_near auto off
    }
    * A request names what ran.
    quietly xhdfe `four' gpubackend(cuda) numthreads(4) ///
        optsettings(singleton_counts_fused(on) singleton_waves_team(on) filter_runs(on) cluster_view(on) ///
            reduced_pcg_rhs_groups(on) gram_reuse_narrow(on) cluster_fixed_sum(on))
    display "HOST `e(opt_setting_outcomes)'"
    foreach pass in singleton_counts_fused singleton_waves_team filter_runs cluster_view ///
        reduced_pcg_rhs_groups gram_reuse_narrow cluster_fixed_sum {
        assert strpos(" `e(opt_setting_outcomes)' ", " `pass'=used ") > 0
    }
    * A fit that asks for the joint factor makes the same passes as one that does not: here the probe refuses the factor,
    * and the fit has the same bits; in the second panel, whose people seldom change firm, it enters.
    local named singleton_counts_fused(on) singleton_waves_team(on) filter_runs(on)
    foreach entered in 0 1 {
        if (`entered') {
            ca_data mobile 40000
            quietly replace firm = 1000 + _n if runiform() < .02
        }
        local model y x1-x8, `fe' vce(cluster person)
        ca_fit auto `model'
        assert e(num_singletons) > 0 & e(reduced_pcg_status) == 1
        ca_row reduced_pcg_joint_cuda `joint_waiting'
        ca_fit on `model' optsettings(reduced_pcg_joint_cuda(on) `named')
        assert e(reduced_pcg_joint_cpu_used) == `entered'
        ca_row reduced_pcg_joint_cuda `=cond(`entered', "1 1 1 1 0 1 0 0", "1 1 1 1 0 0 4 *")'
        foreach pass in singleton_counts_fused singleton_waves_team filter_runs {
            assert strpos(" `e(opt_setting_outcomes)' ", " `pass'=used ") > 0
        }
        if (`entered') ca_near auto on
        else ca_same auto on
        foreach arm in auto on {
            quietly xhdfe `model' gpubackend(cuda) numthreads(4) ///
                optsettings(residuals_move(on) `=cond("`arm'" == "on", "reduced_pcg_joint_cuda(on)", "")')
            assert strpos(" `e(opt_setting_outcomes)' ", " residuals_move=used ") > 0
            ca_keep `arm'
            scalar rss_`arm' = e(rss)
        }
        if (`entered') ca_near auto on
        else {
            mata: assert(st_matrix("b_auto") == st_matrix("b_on") & st_matrix("V_auto") == st_matrix("V_on"))
            assert rss_auto == rss_on & s_auto == s_on
        }
    }
}
else if ("`leg'" == "stall") {
    * One mechanism for these forms: the first attempt keeps the diagonal (with three effects and four to six regressors it
    * is the device controller's). Where it stalls, the tier starts again with the joint factor: rows of two, four and eight
    * lanes, and two groups. Off, the fit goes on from the stall in the chain. A setting that asks for the factor has it in
    * the only attempt, but in the forms of the device controller, where it is not eligible.
    * With four effects and fewer regressors the factor is refused as it is ordered, on the CPU too.
    local sets `""person firm year" "person firm" "person firm zone job""'
    foreach set of local sets {
        local widths = cond("`set'" == "person firm year", "1 2 3 4 6 7 8 10", cond("`set'" == "person firm", "1 3 4 8", "4 7"))
        ca_data chain 100000
        generate int zone = 1 + mod(person, 211)
        generate int job = 1 + mod(floor(person/7) + (year > 7)*(runiform() < .5), 97)
        local three = "`set'" == "person firm year"
        foreach last of local widths {
            local device = `three' & inrange(`last', 4, 6)
            local model y x1-x`last', absorb(`set') vce(cluster person)
            ca_fit auto `model'
            display "STALL `set' `last': iterations " it_auto " alerts `e(performance_alerts)'"
            ca_row reduced_pcg_joint_cuda `automatic_used'
            if (`device') ca_row reduced_pcg_device 1 4 1 1 1 0 5 7
            else ca_row reduced_pcg_device `device_ineligible'
            assert e(reduced_pcg_status) == 1 & e(reduced_pcg_joint_cpu_used) == 1 & e(reduced_pcg_discarded_iterations) == 0
            ca_cpu cpu `model'
            ca_near auto cpu
            ca_fit off `model' `nofactor'
            assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "stall"
            assert inlist(e(reduced_pcg_discarded_iterations), 100, 150, 200)
            capture noisily ca_near off cpu  // reported: the chain that such a fit had, and has with the factor off
            ca_fit on `model' optsettings(reduced_pcg_joint_cuda(on))
            assert e(reduced_pcg_joint_cpu_used) == !`device'
            if (`device') assert "`e(reduced_pcg_reason)'" == "stall"
            else ca_near on cpu
        }
    }
    * The check of the factor refuses a column with large effects if it reads the null directions: the fit goes on from the
    * stall, as with the factor off. By default it is read without them.
    ca_data chain 100000
    forvalues k = 1/10 {
        generate double large`k' = x`k' + 100*(mod(firm, `k' + 3) + mod(person, 11)/`k')
    }
    foreach model in "y large1-large4, `fe'" "y large1-large10, `fe'" {
        ca_cpu cpu `model'
        ca_fit auto `model'
        ca_row reduced_pcg_joint_cuda `automatic_used'
        ca_near auto cpu
        ca_fit refused `model' optsettings(reduced_pcg_joint_null(off))
        ca_row reduced_pcg_joint_cuda 1 4 1 1 1 0 5 1
        assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "stall" & e(reduced_pcg_joint_cpu_used) == 0
        ca_near refused cpu
    }
    * A decline for another reason brings no second attempt.
    ca_data simple 200000
    foreach model in "`four'" "`narrow'" {
        ca_fit auto `model' maxiter(6)
        ca_row reduced_pcg_joint_cuda `joint_waiting'
        assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "ceiling"
    }
}
else if ("`leg'" == "stall_scope") {
    * Weights, an instrument, saved effects, slopes, group(), xhdfe-fast, and the joint factor or the tier switched off:
    * the choice is not eligible, and a tier that stalls has no second attempt. The launcher finds none in the trace.
    ca_data chain 100000
    generate long team = 1 + floor((_n - 1)/5)
    foreach v in firm y x1 x2 {
        quietly bysort team (year): generate double team_`v' = `v'[1]
    }
    foreach model in "y x1-x4 [aw=wt], `fe'" "y x1-x4 [fw=year], `fe'" "y x1-x4, `fe' endogenous(x1) instruments(z)" ///
        "y x1-x4, absorb(person firm year, savefe)" "y x1-x4, absorb(person firm##c.x5 year)" ///
        "y x1-x4, `fe' tolerancemode(xhdfe-fast)" "y x1-x4, `fe' reducedpcgjoint(off)" "y x1-x4, `fe' reducedpcg(off)" ///
        "team_y team_x1 team_x2, absorb(person team_firm) group(team)" {
        quietly xhdfe `model' gpubackend(cuda) numthreads(4) optsettings(reduced_pcg_trace(1))
        assert e(gpu_used) == 1 & e(reduced_pcg_joint_cpu_used) == 0
        display "SCOPE `model': tier " e(reduced_pcg_status) " `e(reduced_pcg_reason)'"
        ca_row reduced_pcg_joint_cuda `joint_ineligible'
        capture drop __hdfe*
    }
}
else if ("`leg'" == "stall_limits") {
    * The stall is read at the hundredth iteration. A limit of 99 stops the tier before it, and brings no second attempt;
    * with 100 and 101 the second attempt has the whole limit. Without the factor none of the three is enough. The launcher
    * reads the reasons in the trace.
    ca_data chain 100000
    ca_cpu cpu `two'
    foreach limit in 99 100 101 {
        capture ca_fit off `two' maxiter(`limit') `nofactor'
        assert _rc == 498
        capture ca_fit auto `two' maxiter(`limit') optsettings(reduced_pcg_trace(1))
        if (`limit' == 99) assert _rc == 498
        else {
            assert _rc == 0
            ca_row reduced_pcg_joint_cuda `automatic_used'
            ca_near auto cpu
        }
    }
}
else if ("`leg'" == "stall_refused") {
    * The launcher makes the second attempt fail: XHDFE_TEST_REDUCED_PCG_JOINT=fail:order, the factor is refused while it is
    * built; =force,fail:restart, once it exists; XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=certificate, by the certificate. The fit
    * goes on from the stall as with the factor off, and nothing is charged to it for the second attempt.
    ca_data chain 100000
    foreach model in "y x1-x4, `fe'" "y x1 x2, `fe'" "y x1-x10, `fe'" "y x1-x4, absorb(person firm)" {
        foreach name in auto off {
            ca_fit `name' `model' `=cond("`name'" == "off", "`nofactor'", "")'
            assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "stall" & e(reduced_pcg_joint_cpu_used) == 0
            assert inlist(e(reduced_pcg_discarded_iterations), 100, 150)
            local spent_`name' = e(reduced_pcg_discarded_iterations)
            if ("`name'" == "auto") ca_row reduced_pcg_joint_cuda 1 4 1 1 1 0 5 1
            display "STALL_REFUSED `name' iterations " it_`name' " alerts `e(performance_alerts)'"
        }
        assert `spent_auto' == `spent_off'
        ca_near auto off
    }
}
else if (inlist("`leg'", "stall_traced", "stall_untraced")) {
    * The second attempt refused, with the trace: by the certificate, once the factor has been applied, or for lack of memory
    * as it starts (XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=certificate, =memory). The launcher reads one final line in each fit,
    * and it is the first attempt's, whole; without the trace, nothing. The first model has the controller of the device,
    * the other two the host's.
    ca_data chain 100000
    foreach model in "y x1-x4, `fe'" "y x1 x2, `fe'" "y x1-x10, `fe'" {
        ca_fit auto `model' `=cond("`leg'" == "stall_traced", "optsettings(reduced_pcg_trace(1))", "")'
        assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "stall" & e(reduced_pcg_joint_cpu_used) == 0
        display "TRACED iterations " e(reduced_pcg_discarded_iterations)
    }
}
else if ("`leg'" == "reuse") {
    * Without a cluster, with nine regressors, over 4,194,304 rows and the automatic number of threads, the regression can
    * take the products of the collinearity check. Off, nothing is prepared for it: the launcher reads the profile.
    clear
    set seed 20261229
    quietly set obs 4200000
    generate long person = 1 + floor((_n - 1)/10)
    generate int firm = 1 + floor(2000*runiform())
    forvalues k = 1/9 {
        generate double x`k' = rnormal()
    }
    generate double y = x1 + .5*x2 + mod(person, 100)/50 + .2*mod(firm, 5) + rnormal()
    foreach arm in on off {
        quietly xhdfe y x1-x9, absorb(person firm) gpubackend(cuda) optsettings(profile_cpu(on) gram_reuse_narrow(`arm'))
        assert e(gpu_used) == 1 & "`e(opt_setting_outcomes)'" == "profile_cpu=consulted gram_reuse_narrow=" + cond("`arm'" == "on", "used", "consulted")
        ca_keep `arm'
    }
    mata: assert(st_matrix("b_on") == st_matrix("b_off") & st_matrix("V_on") == st_matrix("V_off"))
}
else if ("`leg'" == "grouped") {
    * A fit with group() keeps out of the passes that an ordinary fit on CUDA has taken from the CPU since 29dec2026: the reuse
    * of the cross-products, the fixed cluster sum and the means of the constant in one pass. The launcher reads the
    * last, which has no setting, in the profile.
    clear
    set seed 20261229
    quietly set obs 60000
    generate long team = 1 + floor((_n - 1)/3)
    generate long member = 1 + floor(6000*runiform())
    generate int firm = 1 + mod(team, 97)
    generate int year = 1 + mod(floor(team/97) + mod(team, 5), 11)
    generate int block = 1 + floor(team/50)  // in the order of the data, as the fixed sum needs
    foreach v in x1 x2 noise {
        generate double `v' = rnormal()
        quietly bysort team (member): replace `v' = `v'[1]
    }
    generate double y = x1 + .5*x2 + .1*firm + .2*year + noise
    quietly bysort team member: keep if _n == 1
    local asked gram_reuse_narrow(on) cluster_fixed_sum(on)
    foreach model in "y x1 x2, absorb(firm year) vce(cluster block)" "y x1 x2, absorb(firm year) group(team) vce(cluster block)" ///
        "y x1 x2, absorb(firm year member) group(team) individual(member) vce(cluster block)" {
        quietly xhdfe `model' gpubackend(cuda) numthreads(4) optsettings(`asked' profile_cpu(on))
        assert e(gpu_used) == 1
        display "GROUPED `e(opt_setting_outcomes)'"
        local ordinary = !strpos("`model'", "group(")
        assert (strpos("`e(opt_setting_outcomes)'", "gram_reuse_narrow=used") > 0) == `ordinary'
        assert (strpos("`e(opt_setting_outcomes)'", "cluster_fixed_sum=used") > 0) == `ordinary'
        ca_keep on
        quietly xhdfe `model' gpubackend(cuda) numthreads(4) optsettings(gram_reuse_narrow(off) cluster_fixed_sum(off))
        ca_keep off
        ca_near on off
    }
}
else if ("`leg'" == "restarted") {
    * XHDFE_TEST_CUDA_CG_BREAKDOWN=1 stops the first conjugate gradients of the process before their first step, and with
    * cuda_tail_handover(force) the CPU makes the projection again from the original data. The fit is then the CPU's (status
    * 9), and takes none of the passes after the absorption that fits on CUDA have taken since 29dec2026, even where a
    * setting asks for them. In the next fit the hook is spent: the CPU ends the work of the device, and they run.
    ca_data mobile 40000
    local asked cluster_fixed_sum(on) gram_reuse_narrow(on) fit_stats_beside(on) residuals_move(on)
    ca_cpu cpu `four'
    foreach name in restarted continued {
        quietly xhdfe `four' reducedpcg(off) gpubackend(cuda) numthreads(4) ///
            convergence(`=cond("`name'" == "restarted", "reghdfe", "auto")') ///
            optsettings(cuda_tail_handover(force) `asked' profile_cpu(on))
        display "RESTARTED `name': status " e(gpu_status_code) " used " e(gpu_used) " tail `e(cuda_tail)' `e(opt_setting_outcomes)'"
        assert e(gpu_attempted) == 1 & e(gpu_used) == ("`name'" == "continued")
        assert e(gpu_status_code) == cond("`name'" == "restarted", 9, 1)
        assert "`e(cuda_tail)'" == cond("`name'" == "restarted", "host-mlsmr-restart", "host-mlsmr")
        foreach pass in cluster_fixed_sum gram_reuse_narrow fit_stats_beside residuals_move {
            if ("`name'" == "restarted") assert !strpos(" `e(opt_setting_outcomes)' ", " `pass'=used ")
        }
        foreach pass in cluster_fixed_sum gram_reuse_narrow residuals_move {
            if ("`name'" == "continued") assert strpos(" `e(opt_setting_outcomes)' ", " `pass'=used ") > 0
        }
        ca_keep `name'
        ca_near `name' cpu
    }
}
else if ("`leg'" == "maxiter") {
    * The limits just before and after the probe reads iterations 6 and 12: what the fit accepted without the factor it
    * accepts with the choice, and with the same bits and iterations where the factor is not in the published result.
    foreach design in simple difficult {
        ca_data `design' 40000
        foreach width in ten narrow {
            foreach limit in 5 6 7 8 11 12 13 14 15 16 20 40 100 1000 {
                capture ca_fit off ``width'' `nofactor' maxiter(`limit')
                local without = _rc
                capture ca_fit auto ``width'' maxiter(`limit')
                local with = _rc
                local used .
                local iterations .
                if (!`with') {
                    local used = e(reduced_pcg_joint_cpu_used)
                    local iterations = it_auto
                }
                display "MAXITER `design' `width' limit=`limit' without=`without' with=`with' factor=`used' iterations=`iterations'"
                assert `with' == 0 | `with' == `without'
                if (`with') continue
                assert it_auto <= `limit'
                if (`without' | `used') continue
                ca_same auto off
            }
        }
    }
    * The tier stops at this limit and the sweeps converge within it. A request spends the limit on its attempt, whose
    * factor the probe refused, and the fit is refused; the choice spends nothing.
    ca_data simple 200000
    capture ca_fit on `ten' maxiter(6) optsettings(reduced_pcg_joint_cuda(on))
    assert _rc == 498
    foreach name in off auto {
        ca_fit `name' `ten' maxiter(6) `=cond("`name'" == "off", "`nofactor'", "")'
        assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "ceiling"
        assert e(reduced_pcg_discarded_iterations) == 6 & e(iterations) <= 6
    }
    ca_row reduced_pcg_joint_cuda `joint_waiting'
    ca_near auto off
}
else if ("`leg'" == "firststage") {
    * The auxiliary fits of an instrumental-variables regression do not choose the factor, even after a stall. The same
    * model does so as a fit of its own.
    ca_data chain 100000
    quietly xhdfe y x1-x9, `fe' endogenous(x1) instruments(z) gpubackend(cuda) numthreads(4) first
    ca_row reduced_pcg_joint_cuda `joint_ineligible'
    local snapshot `"`e(opt_firststage_settings)'"'
    local first x1 x2-x9 z, `fe' gpubackend(cuda) numthreads(4)
    quietly xhdfe :xhdfe_firststage: `first' optsettings(`snapshot')
    assert e(gpu_used) == 1 & "`e(reduced_pcg_reason)'" == "stall" & e(reduced_pcg_joint_cpu_used) == 0
    ca_row reduced_pcg_joint_cuda 0 0 -1 0 0 0 2 *
    quietly xhdfe `first'
    ca_row reduced_pcg_joint_cuda `automatic_used'
}
else if ("`leg'" == "isolation") {
    * Each choice is switched off alone, by the fit and by the session, and the other two stay as they are.
    ca_data difficult 40000
    ca_fit auto `four'
    ca_fit off `four' reducedpcgdevice(off)
    ca_row reduced_pcg_device `off'
    ca_row tiled_normal `automatic_used'
    ca_fit off `four' tilednormal(off)
    ca_row reduced_pcg_device `automatic_used'
    ca_row tiled_normal `off'
    ca_fit off `ten' `nofactor'
    ca_row reduced_pcg_joint_cuda `off'
    ca_row tiled_normal `automatic_used'
    ca_fit off `ten' reducedpcgdevice(off) tilednormal(off)
    ca_row reduced_pcg_joint_cuda `joint_waiting'
    global XHDFE_READY_RESIDENT_TEST off
    ca_fit off `four'
    ca_row reduced_pcg_device 0 2 * 0 0 0 2 *
    ca_row tiled_normal `automatic_used'
    macro drop XHDFE_READY_RESIDENT_TEST
    global XHDFE_ORIGINAL_NORMAL_TILED 0
    ca_fit off `four'
    ca_row tiled_normal 0 2 * 0 0 0 2 *
    ca_row reduced_pcg_device `automatic_used'
    macro drop XHDFE_ORIGINAL_NORMAL_TILED
    global XHDFE_OPTSETTINGS "reduced_pcg_joint_cuda(off) original_normal_tiled(on)"
    ca_fit off `ten'
    ca_row reduced_pcg_joint_cuda 0 2 * 0 0 0 2 *
    ca_row tiled_normal 1 2 1 1 0 1 0 0
    macro drop XHDFE_OPTSETTINGS
    * Where a setting of optsettings() came from.
    ca_fit off `four' optsettings(original_normal_tiled(on) ready_resident_test(device))
    ca_row tiled_normal 1 1 1 1 0 1 0 0
    ca_row reduced_pcg_device 1 1 1 1 0 1 0 0
    ca_fit off `four' optsettings(original_normal_tiled(off) ready_resident_test(off))
    ca_row tiled_normal `off'
    ca_row reduced_pcg_device `off'
}
else if ("`leg'" == "environment") {
    * The launcher sets XHDFE_ORIGINAL_NORMAL_TILED=0 and XHDFE_READY_RESIDENT_TEST=off, and in another run =0, which
    * switches the controller off as well. They act only on request.
    ca_data difficult 40000
    ca_fit auto `four'
    ca_row tiled_normal `automatic_used'
    ca_row reduced_pcg_device `automatic_used'
    ca_fit off `four' optsettings(compatibility(environment))
    ca_row tiled_normal 0 3 * 0 0 0 2 *
    ca_row reduced_pcg_device 0 3 * 0 0 0 2 *
    ca_same auto off
}
else if ("`leg'" == "budget") {
    * XHDFE_TEST_READY_RESIDENT_BUDGET=1: no memory for the controller. The choice is then not eligible; a request is
    * declined, as before.
    ca_data difficult 40000
    foreach model in "`four'" "y x1-x6, `fe'" {
        ca_fit off `model' reducedpcgdevice(off)
        ca_fit auto `model'
        ca_row reduced_pcg_device `device_ineligible'
        assert "`e(performance_alerts)'" == ""
        ca_same auto off
    }
}
else if ("`leg'" == "late") {
    * XHDFE_TEST_READY_RESIDENT_LATE=1: the controller fails once the card works. The attempt is recorded, and the host's
    * controller repeats the solve.
    ca_data difficult 40000
    foreach model in "`four'" "y x1-x6, `fe'" {
        ca_fit off `model' reducedpcgdevice(off)
        ca_fit auto `model'
        ca_row reduced_pcg_device 1 4 1 1 1 0 5 7
        assert "`e(performance_alerts)'" == "reduced_pcg_device=late"
        ca_same auto off
    }
}
else if ("`leg'" == "requested") {
    * The two hooks above under a request: the launcher runs this leg with each.
    ca_data difficult 40000
    ca_fit off `four' reducedpcgdevice(off)
    ca_fit on `four' reducedpcgdevice(on)
    ca_row reduced_pcg_device 1 1 1 1 1 0 5 7
    ca_same on off
}
else if ("`leg'" == "null") {
    * The check of the factor reads the energy of the residual. Rounding along the exact null directions of the reduced
    * system makes it refuse a column with large effects, or one that the effects absorb (here, the indicators of six
    * groups of firms). It is read without them, as on the CPU; optsettings(reduced_pcg_joint_null(off)) restores the
    * refusal, after which the fit goes to the fallback. Here with a setting that asks for the factor.
    ca_data mobile 40000
    forvalues k = 1/5 {
        generate byte absorbed`k' = mod(firm, 6) == `k'
    }
    forvalues k = 1/10 {
        generate double large`k' = x`k' + 100*(mod(firm, `k' + 3) + mod(person, 11)/`k')
    }
    foreach model in "y large1-large10, `fe'" "y x1-x4 absorbed1-absorbed5, `fe'" {
        ca_fit on `model' optsettings(reduced_pcg_joint_cuda(on))
        ca_row reduced_pcg_joint_cuda 1 1 1 1 0 1 0 0
        assert "`e(performance_alerts)'" == ""
        ca_cpu cpu `model'
        ca_near on cpu
        mata: assert(sum(st_matrix("o_on") :!= 0) == ("`model'" == "y x1-x4 absorbed1-absorbed5, `fe'" ? 5 : 0))
        ca_fit off `model' `nofactor'
        ca_near on off
        assert it_on < it_off
        ca_fit on `model' optsettings(reduced_pcg_joint_cuda(on) reduced_pcg_joint_null(off))
        display "NULL `e(opt_setting_outcomes)' iterations " it_on " against " it_off
        assert strpos(" `e(opt_setting_outcomes)' ", " reduced_pcg_joint_null=consulted ") > 0
        ca_row reduced_pcg_joint_cuda 1 1 1 1 1 0 5 1
        assert e(reduced_pcg_status) == 2
        ca_near on off
    }
    * Where nothing was refused, nothing changes.
    foreach design in mobile difficult {
        ca_data `design' 40000
        ca_fit on `ten' optsettings(reduced_pcg_joint_cuda(on))
        ca_row reduced_pcg_joint_cuda 1 1 1 1 0 1 0 0
        ca_fit off `ten' optsettings(reduced_pcg_joint_cuda(on) reduced_pcg_joint_null(off))
        ca_row reduced_pcg_joint_cuda 1 1 1 1 0 1 0 0
        ca_same on off
    }
}
else if ("`leg'" == "lockstep") {
    * optsettings(ready_resident_test(lockstep)) runs the host's controller beside the device's and compares every state
    * and partial sum. The first panel has 40 000 firms: above 32 768 levels in an effect that stays, the kernels on the
    * host ask for memory ahead. In the other two the tier stops, at the limit of iterations and for a stall: both
    * controllers stop at the same iteration, so an automatic fit does not repeat the solve.
    clear
    set seed 20261229
    quietly set obs 400000
    generate long person = 1 + floor((_n - 1)/8)
    generate int year = 1 + mod(_n - 1, 8)
    generate long firm = 1 + floor(40000*runiform())
    forvalues k = 1/4 {
        generate double x`k' = rnormal() + .1*mod(person, 7)
    }
    generate double y = x1 + .5*x2 + person/50000 + .2*mod(firm, 5) + .1*year + rnormal()
    foreach arm in "off reducedpcgdevice(off)" "auto" "lock optsettings(ready_resident_test(lockstep))" {
        gettoken name request : arm
        ca_fit `name' `four' `request'
        assert e(reduced_pcg_status) == 1
        assert e(N_hdfe) == 3
    }
    quietly levelsof firm if e(sample)
    assert r(r) >= 32768
    ca_same auto off
    ca_same lock off
    ca_data simple 200000
    ca_stop ceiling "`four' maxiter(6)"
    clear
    set seed 290
    quietly set obs 400000
    generate long person = 1 + floor((_n - 1)/12)
    generate int year = 1 + mod(_n - 1, 12)
    generate double move = runiform()
    generate double step = runiform()
    generate long firm = .
    quietly bysort person (year): replace firm = 1 + mod(floor(person*4167/33334), 4167) if _n == 1
    quietly by person (year): replace firm = cond(move < .06, 1 + mod(firm[_n - 1] + floor(20*step), 4167), firm[_n - 1]) if _n > 1
    forvalues k = 1/4 {
        generate double x`k' = rnormal() + .1*mod(firm, 7) + .02*year
    }
    generate double y = x1 - .5*x2 + sin(person) + cos(firm) + year/10 + rnormal()
    ca_stop stall "`four' reducedpcgjoint(off)"
    * The factor allowed, the same panel: the second attempt.
    ca_fit auto `four'
    ca_row reduced_pcg_joint_cuda `automatic_used'
    ca_cpu cpu `four'
    ca_near auto cpu
}
else if ("`leg'" == "certificate") {
    * XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=certificate: the certificate refuses an attempt whose factor was applied, after
    * its own check had accepted it. A request keeps its decline, and the fallback has what is left of maxiter(). The
    * automatic choice is in the leg stall_certificate.
    ca_data difficult 40000
    foreach model in "`ten'" "`narrow'" {
        ca_fit off `model' `nofactor'
        ca_fit on `model' optsettings(reduced_pcg_joint_cuda(on))
        ca_row reduced_pcg_joint_cuda 1 1 1 1 1 0 5 1
        assert e(reduced_pcg_status) == 2 & "`e(reduced_pcg_reason)'" == "certificate" & e(reduced_pcg_joint_cpu_used) == 0
        assert strpos(" `e(opt_diagnostic_detail)' ", " reduced_pcg_joint_cuda=certificate ") > 0
        ca_near on off
    }
}
else if ("`leg'" == "breakdown") {
    * A package built with -DXHDFE_TEST_ZERO_CURVATURE_AT=4 reads the curvature p'Sp as zero at the fourth iteration, in
    * the controller of the host and in that of the device. They refuse the same column, there and for that reason, and
    * the fits go on alike. The launcher reads the column in the trace.
    global XHDFE_OPTSETTINGS "reduced_pcg_trace(1)"
    ca_data difficult 40000
    foreach model in "`four'" "y x1-x6, `fe'" {
        ca_stop breakdown "`model'"
        assert spent_off == 3
    }
}
else if ("`leg'" == "restart") {
    * A column read again without its null component that still fails, starts its directions again, takes one more
    * product on the device and only then passes, beside a column that had stopped before the factor and is reopened
    * (easy: next to nothing of it is left to project). The launcher reads both in the records of the check, by the
    * same fit without the null directions.
    ca_data mobile 40000
    forvalues k = 1/7 {
        generate double large`k' = rnormal() + .1*mod(person, 7) + 100*(mod(firm, `k' + 3) + mod(person, 11)/`k')
    }
    generate double u = rnormal()
    quietly xhdfe u, `fe' residuals(e) gpubackend(cpu) numthreads(4)
    generate double easy = e + 1e-8*u
    quietly replace y = large1 + .5*large2 + .1*year + rnormal()
    ca_fit on y easy large1-large7, `fe' optsettings(reduced_pcg_trace(1) reduced_pcg_joint_cuda(on))
    ca_row reduced_pcg_joint_cuda 1 1 1 1 0 1 0 0
    ca_cpu cpu y easy large1-large7, `fe'
    ca_near on cpu
    ca_fit off y easy large1-large7, `fe' optsettings(reduced_pcg_trace(1) reduced_pcg_joint_cuda(on) reduced_pcg_joint_null(off))
    ca_row reduced_pcg_joint_cuda 1 1 1 1 1 0 5 1
    ca_near on off
}
else if ("`leg'" == "trace") {
    * The launcher reads the lines: a choice and a request name themselves in the trace.
    ca_data difficult 40000
    ca_fit auto `four' optsettings(reduced_pcg_trace(1))
    ca_fit on `four' reducedpcgdevice(on) optsettings(reduced_pcg_trace(1))
    ca_data chain 100000
    ca_fit auto `ten' optsettings(reduced_pcg_trace(1))
    ca_fit on `ten' optsettings(reduced_pcg_trace(1) reduced_pcg_joint_cuda(on))
}
else {
    display as error "unknown leg `leg'"
    exit 198
}
display "CUDA_AUTOMATIC_PASS `leg'"
