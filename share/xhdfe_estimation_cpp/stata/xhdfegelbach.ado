*! version 1.7.3  02jan2027
*! Gelbach (2016) conditional decomposition, HDFE-aware (xhdfe backend).
*! Same compiled implementation as Python xhdfe.gelbach and R xhdfe_gelbach;
*! inference matches Gelbach's b1x2 (unadjusted/robust/cluster, gamma0/cov0).

program define xhdfegelbach, rclass
    version 14.0
    // Test the final name after sortpreserve and the inner program's
    // temporaries have been released, including previously freed names.
    _xhdfegelbach_run `0'
    local output "`r(sample_variable)'"
    if (substr("`output'", 1, 2) == "__") {
        capture confirm variable `output', exact
        if (_rc) {
            return clear
            di as err "generate() output `output' conflicts with a temporary name"
            exit 198
        }
    }
    return add
end

program define _xhdfegelbach_run, rclass sortpreserve
    version 14.0
    syntax varname(numeric) [if] [in] [aweight fweight /], x1(varlist numeric) ///
        [ x2groups(string) fes(varlist numeric) COMMONFES(varlist numeric) ///
          vce(string) cluster(varname numeric) ///
          gamma0 cov0 ABSorbedtargets(varlist numeric) tol(real 1e-8) ///
          threads(integer 0) GPU VERBose FOCAL(varlist numeric) ///
          SHARES(string) SHARETOL(real 1e-12) SHARETMIN(real 3.0) ///
          FEVARMIN(real 0.35) Level(cilevel) ///
          CONNected(string) CONNectivityfes(varlist numeric min=2 max=2) ///
          SAMPLEAudit GENerate(name) WEIGHTEDCPUROUTE(string) COMPATibility(string) ]

    // The XHDFE_* variables of the process act only on request (package I, 2.43.0), as in xfepout.
    local compatibility = lower(strtrim("`compatibility'"))
    if ("`compatibility'" == "") local compatibility "stata"
    if (!inlist("`compatibility'", "stata", "environment")) {
        di as err "option compatibility() must be stata or environment"
        exit 198
    }
    local runtime_environment = "`compatibility'" == "environment"

    local weightedcpuroute = lower(strtrim(`"`weightedcpuroute'"'))
    if ("`weightedcpuroute'" != "" & !inlist("`weightedcpuroute'", "on", "off")) {
        di as err "weightedcpuroute() must be on or off"
        exit 198
    }

    local y `varlist'
    if ("`generate'" != "") {
        capture confirm new variable `generate'
        if (_rc) {
            di as err "generate() must name a new variable"
            exit 110
        }
    }
    local sample_requested = ("`sampleaudit'" != "" | "`generate'" != "")
    if ("`x2groups'" == "" & "`fes'" == "") {
        di as err "specify x2groups() and/or fes()"
        exit 198
    }
    if ("`vce'" == "") local vce "unadjusted"
    if (!inlist("`vce'", "unadjusted", "robust", "cluster")) {
        di as err "vce() must be unadjusted, robust or cluster"
        exit 198
    }
    if ("`vce'" == "cluster" & "`cluster'" == "") {
        di as err "vce(cluster) requires cluster()"
        exit 198
    }
    if ("`vce'" != "cluster" & "`cluster'" != "") {
        di as err "cluster() requires vce(cluster)"
        exit 198
    }
    if (!(`tol' > 0) | missing(`tol')) {
        di as err "tol() must be finite and strictly positive"
        exit 198
    }
    if (`threads' < 0) {
        di as err "threads() must be nonnegative"
        exit 198
    }
    local shares = lower(trim("`shares'"))
    if ("`shares'" != "" & !inlist("`shares'", "base", "base_fixed", "movement")) {
        di as err "shares() must be base, base_fixed, or movement"
        exit 198
    }
    if (`sharetol' < 0 | missing(`sharetol')) {
        di as err "sharetol() must be finite and nonnegative"
        exit 198
    }
    if (`sharetmin' < 0 | missing(`sharetmin')) {
        di as err "sharetmin() must be finite and nonnegative"
        exit 198
    }
    if (`fevarmin' < 0 | missing(`fevarmin')) {
        di as err "fevarmin() must be finite and nonnegative"
        exit 198
    }
    local connected = lower(trim("`connected'"))
    if ("`connected'" == "") local connected "diagnose"
    if (!inlist("`connected'", "diagnose", "require")) {
        di as err "connected() must be diagnose or require"
        exit 198
    }
    if ("`connectivityfes'" != "") {
        unab connectivityfes : `connectivityfes'
        local connectivity_count : word count `connectivityfes'
        if (`connectivity_count' != 2) {
            di as err "connectivityfes() requires exactly two FE variables"
            exit 198
        }
        local duplicate_connectivity : list dups connectivityfes
        if ("`duplicate_connectivity'" != "") {
            di as err "connectivityfes() entries must be distinct"
            exit 198
        }
        local invalid_connectivity : list connectivityfes - fes
        if ("`invalid_connectivity'" != "") {
            di as err "connectivityfes() must select variables from fes(): `invalid_connectivity'"
            exit 198
        }
    }
    local nfe_connectivity : word count `fes'
    if ("`connected'" == "require" & ///
        (`nfe_connectivity' != 2 | "`commonfes'" != "")) {
        di as err "connected(require) requires exactly two FE dimensions, both added in fes(), and no commonfes(); this split is not yet certified with common FEs or a multiway added-FE design"
        exit 198
    }
    local focal_requested = ("`focal'" != "")
    if (`focal_requested') {
        unab focal : `focal'
        local invalid_focal : list focal - x1
        if ("`invalid_focal'" != "") {
            di as err "focal() must be a subset of x1(): `invalid_focal'"
            exit 198
        }
    }
    else local focal "`x1'"

    * parse x2groups("name = varlist : name2 = varlist2") like b1x2's x2delta
    local gnames
    local x2vars
    local gsizes
    if ("`x2groups'" != "") {
        if (ustrregexm("`x2groups'", "^\s*:|:\s*$|:\s*:")) {
            di as err "x2groups() cannot contain empty blocks"
            exit 198
        }
        tokenize "`x2groups'", parse(":")
        while ("`1'" != "") {
            if ("`1'" != ":") {
                gettoken gname rest : 1, parse("=")
                gettoken eq gvars : rest, parse("=")
                local gname = trim("`gname'")
                local gvars = trim("`gvars'")
                if ("`gname'" == "" | "`gvars'" == "") {
                    di as err "each x2groups() block must be name = varlist"
                    exit 198
                }
                capture confirm name `gname'
                if (_rc) {
                    di as err "x2groups() block name `gname' is not a valid Stata name"
                    exit 198
                }
                unab gvars : `gvars'
                // sortpreserve adds a private order column visible to wildcards.
                local gvars : list gvars - _sortindex
                if ("`gvars'" == "") {
                    di as err "x2groups() block `gname' contains no input variables"
                    exit 198
                }
                confirm numeric variable `gvars'
                local gnames "`gnames' `gname'"
                local x2vars "`x2vars' `gvars'"
                local gsizes "`gsizes' `: word count `gvars''"
            }
            macro shift
        }
    }
    foreach f of local fes {
        local gnames "`gnames' `f'"
    }
    local duplicate_commonfes : list dups commonfes
    if ("`duplicate_commonfes'" != "") {
        di as err "commonfes() entries must be distinct: `duplicate_commonfes'"
        exit 198
    }
    local fe_overlap : list commonfes & fes
    if ("`fe_overlap'" != "") {
        di as err "an FE variable may not appear in both commonfes() and fes(): `fe_overlap'"
        exit 198
    }
    local duplicate_vars : list dups x2vars
    if ("`duplicate_vars'" != "") {
        di as err "x2 variables may not appear in more than one block: `duplicate_vars'"
        exit 198
    }
    local overlap : list x1 & x2vars
    if ("`overlap'" != "") {
        di as err "variables may not appear in both x1() and x2groups(): `overlap'"
        exit 198
    }
    local invalid_absorbed : list absorbedtargets - x1
    if ("`invalid_absorbed'" != "") {
        di as err "absorbedtargets() must be a subset of x1(): `invalid_absorbed'"
        exit 198
    }
    if ("`absorbedtargets'" != "" & "`fes'" == "") {
        di as err "absorbedtargets() requires fes()"
        exit 198
    }
    local all_block_names "`gnames' `commonfes'"
    local duplicate_names : list dups all_block_names
    if ("`duplicate_names'" != "") {
        di as err "x2, common-FE and added-FE names must be unique: `duplicate_names'"
        exit 198
    }
    local gsizes_csv : subinstr local gsizes " " ",", all
    local gsizes_csv = trim("`gsizes_csv'")
    local gsizes_csv : subinstr local gsizes_csv " " "", all

    // Evaluate the condition and weight once, while caller results are available.
    // Let mark validate the stored weights and exclude zeros and missings.
    local has_weight = ("`weight'" != "")
    if (`has_weight') {
        tempvar selected wvar touse
        mark `selected' `if' `in'
        quietly gen double `wvar' = `exp' if `selected'
        mark `touse' if `selected' [`weight'=`wvar']
        markout `touse' `varlist'
        drop `selected'
    }
    else marksample touse
    markout `touse' `x1' `x2vars' `commonfes' `fes' `cluster'
    quietly count if `touse'
    if (r(N) == 0) error 2000
    local samplepass
    if ("`generate'" != "") {
        tempvar sample_kept
        quietly gen byte `sample_kept' = .
        quietly replace `sample_kept' = 0 if `touse'
        local samplepass "`sample_kept'"
    }

    // Only nonnegative int32 codes pass through. Compact all other categorical
    // codes to 1..N labels. Gelbach's decomposition depends only on category
    // membership, so this is an exact relabelling with unchanged estimates.
    local id_recoded 0
    local commonfes_use
    foreach src of local commonfes {
        quietly summarize `src' if `touse', meanonly
        local need = (r(N) > 0 & (r(min) < 0 | r(max) > 2147483647))
        if (!`need') {
            quietly count if `touse' & `src' != floor(`src')
            local need = (r(N) > 0)
        }
        if (`need') {
            tempvar idc
            quietly egen long `idc' = group(`src') if `touse'
            local commonfes_use "`commonfes_use' `idc'"
            local id_recoded 1
        }
        else local commonfes_use "`commonfes_use' `src'"
    }
    local fes_use
    local cluster_use "`cluster'"
    foreach src of local fes {
        quietly summarize `src' if `touse', meanonly
        local need = (r(N) > 0 & (r(min) < 0 | r(max) > 2147483647))
        if (!`need') {
            quietly count if `touse' & `src' != floor(`src')
            local need = (r(N) > 0)
        }
        if (`need') {
            tempvar idc
            quietly egen long `idc' = group(`src') if `touse'
            local fes_use "`fes_use' `idc'"
            local id_recoded 1
        }
        else local fes_use "`fes_use' `src'"
    }
    if ("`cluster'" != "") {
        quietly summarize `cluster' if `touse', meanonly
        local need = (r(N) > 0 & (r(min) < 0 | r(max) > 2147483647))
        if (!`need') {
            quietly count if `touse' & `cluster' != floor(`cluster')
            local need = (r(N) > 0)
        }
        if (`need') {
            tempvar clc
            quietly egen long `clc' = group(`cluster') if `touse'
            local cluster_use "`clc'"
            local id_recoded 1
        }
    }
    if (`id_recoded') {
        di as txt "note: FE/cluster ids outside nonnegative int32 range or non-integer recoded to compact integers (groups and results unchanged)"
    }

    local p : word count `x1'
    local q : word count `x2vars'
    local ncommonfe : word count `commonfes'
    local nfe : word count `fes'
    local k1 = `p' + 1
    local G : word count `gnames'
    local nx2g = `G' - `nfe'
    local gamma_rows 0
    foreach gsize of local gsizes {
        if (`gsize' > `gamma_rows') local gamma_rows = `gsize'
    }
    local focal_indices
    foreach target of local focal {
        local pos : list posof "`target'" in x1
        local idx0 = `pos' - 1
        local focal_indices "`focal_indices' `idx0'"
    }
    local focal_indices = trim("`focal_indices'")
    local nabs : word count `absorbedtargets'
    local connectivity_pair_csv
    if ("`connectivityfes'" != "") {
        local connectivity_fe1 : word 1 of `connectivityfes'
        local connectivity_fe2 : word 2 of `connectivityfes'
        local connectivity_fe1_pos : list posof "`connectivity_fe1'" in fes
        local connectivity_fe2_pos : list posof "`connectivity_fe2'" in fes
        local connectivity_fe1_index = `connectivity_fe1_pos' - 1
        local connectivity_fe2_index = `connectivity_fe2_pos' - 1
        local connectivity_pair_csv ///
            "`connectivity_fe1_index',`connectivity_fe2_index'"
    }
    local absorbed_indices
    foreach target of local absorbedtargets {
        local pos : list posof "`target'" in x1
        local idx = `pos' - 1
        local absorbed_indices "`absorbed_indices' `idx'"
    }
    local absorbed_indices_csv : subinstr local absorbed_indices " " ",", all
    local absorbed_indices_csv = trim("`absorbed_indices_csv'")
    local absorbed_indices_csv : subinstr local absorbed_indices_csv " " "", all

    tempname D SE TOT BBASE BFULL ABS COV TOTCOV FEAGG
    tempname FERATIO NEARMASK BASECOV COVDB COVTB GAMMA
    tempname BETA2 BETA2COV AUXLOAD LOADDIAG LOADZ LOADP LOADEVAL
    tempname BETA2WALD GRADNORM REGVALID REGSTATUS
    matrix `D' = J(`k1', `G', .)
    matrix `SE' = J(`k1', `G', .)
    matrix `TOT' = J(`k1', 2, .)
    matrix `BBASE' = J(1, `p', .)
    matrix `BFULL' = J(1, `p', .)
    matrix `ABS' = J(1, `p', .)
    matrix `COV' = J(`G' * `k1', `G' * `k1', .)
    matrix `TOTCOV' = J(`k1', `k1', .)
    matrix `FERATIO' = J(1, `p', .)
    matrix `NEARMASK' = J(1, `p', .)
    matrix `BASECOV' = J(`k1', `k1', .)
    matrix `COVDB' = J(`G' * `k1', `k1', .)
    matrix `COVTB' = J(`k1', `k1', .)
    if (`nx2g' > 0) {
        matrix `GAMMA' = J(`gamma_rows', `nx2g', .)
        matrix `BETA2' = J(1, `q', .)
        matrix `BETA2COV' = J(`q', `q', .)
        matrix `AUXLOAD' = J(`k1', `q', .)
        matrix `LOADDIAG' = J(`nx2g', 3, .)
        matrix `LOADZ' = J(`k1', `nx2g', .)
        matrix `LOADP' = J(`k1', `nx2g', .)
        matrix `LOADEVAL' = J(`k1', `nx2g', .)
        matrix `BETA2WALD' = J(`nx2g', 3, .)
        matrix `GRADNORM' = J(`k1', `nx2g', .)
        matrix `REGVALID' = J(`k1', `nx2g', .)
        matrix `REGSTATUS' = J(`k1', `nx2g', .)
    }

    local cfg "cfg=task=gelbach;p=`p';q=`q';ncommonfe=`ncommonfe';nfe=`nfe';has_cluster=`=("`cluster'"!="")';"
    local cfg "`cfg'has_weight=`has_weight';weight_type=`weight';"
    local cfg "`cfg'group_sizes=`gsizes_csv';vce=`vce';"
    local cfg "`cfg'gamma0=`=("`gamma0'"!="")';cov0=`=("`cov0'"!="")';"
    local cfg "`cfg'absorbed_x1=`absorbed_indices_csv';tol=`tol';num_threads=`threads';"
    if ("`connectivity_pair_csv'" != "") ///
        local cfg "`cfg'connectivity_fe_pair=`connectivity_pair_csv';"
    local cfg "`cfg'require_connected=`=("`connected'"=="require")';"
    local cfg "`cfg'use_gpu=`=("`gpu'"!="")';verbose=`=("`verbose'"!="")';"
    local cfg "`cfg'runtime_environment=`runtime_environment';"
    if ("`weightedcpuroute'" == "on") local cfg "`cfg'weighted_cpu_route=1;"
    local cfg "`cfg'capture_sample_provenance=`sample_requested';"
    local cfg "`cfg'has_sample_output=`=("`generate'"!="")';"
    local cfg "`cfg'dmat=`D';semat=`SE';totmat=`TOT';bbasemat=`BBASE';bfullmat=`BFULL';"
    local cfg "`cfg'absmat=`ABS';covmat=`COV';totcovmat=`TOTCOV';"
    local cfg "`cfg'feratiomat=`FERATIO';nearmaskmat=`NEARMASK';"
    local cfg "`cfg'basecovmat=`BASECOV';covdbmat=`COVDB';covtbmat=`COVTB';"
    if (`nx2g' > 0) {
        local cfg "`cfg'gammamat=`GAMMA';beta2mat=`BETA2';"
        local cfg "`cfg'beta2covmat=`BETA2COV';auxloadmat=`AUXLOAD';"
        local cfg "`cfg'loaddiagmat=`LOADDIAG';loadzmat=`LOADZ';loadpmat=`LOADP';"
        local cfg "`cfg'loadevalmat=`LOADEVAL';beta2waldmat=`BETA2WALD';"
        local cfg "`cfg'gradnormmat=`GRADNORM';regvalidmat=`REGVALID';"
        local cfg "`cfg'regstatusmat=`REGSTATUS';"
    }

    quietly findfile xhdfe.ado
    local plugin_path "`r(fn)'"
    local plugin_path = substr("`plugin_path'", 1, length("`plugin_path'") - length("xhdfe.ado")) + "xhdfe.plugin"
    // `program ... , plugin using()' does not expand a leading ~ the way
    // `confirm file' does, so a tilde'd PLUS dir (the Unix default ~/ado/plus)
    // makes the load fail with r(601). Expand it here so the confirm, the
    // stale-path guard, and the load all see one absolute path.
    if (substr(`"`plugin_path'"', 1, 1) == "~") {
        local __plugin_home : env HOME
        if (`"`__plugin_home'"' != "") {
            local plugin_path : subinstr local plugin_path "~" `"`__plugin_home'"'
        }
    }
    capture confirm file "`plugin_path'"
    if (_rc) {
        di as err "xhdfe.plugin not found next to xhdfe.ado"
        exit _rc
    }
    local plugin_prog "__xhdfe_plugin_dispatch"
    if ("$XHDFE_PLUGIN_PATH_INTERNAL" != "" & "$XHDFE_PLUGIN_PATH_INTERNAL" != "`plugin_path'") {
        di as err "xhdfegelbach: the active session is still bound to an older xhdfe.plugin path"
        di as err "xhdfegelbach: restart Stata to use the current one (discard does not unload the plugin)"
        exit 498
    }
    capture program `plugin_prog', plugin using("`plugin_path'")
    local plugin_bind_rc = _rc
    if (`plugin_bind_rc' & `plugin_bind_rc' != 110) {
        di as err "xhdfe.plugin could not be loaded from `plugin_path'"
        exit `plugin_bind_rc'
    }
    global XHDFE_PLUGIN_PATH_INTERNAL "`plugin_path'"
    // A plugin of an earlier version ignores compatibility() and reads the process environment in every call.
    // A session keeps the plugin it loaded first, even after the file is replaced and discard.
    if (!`plugin_bind_rc' | `"$XHDFE_AUX_COMPAT_PLUGIN_INTERNAL"' != `"`plugin_path'"') {
        local xhdfe_buildinfo_aux_compat
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_aux_compat'" != "1") {
            di as err "xhdfegelbach: the plugin loaded in this session does not support compatibility()"
            di as err "xhdfegelbach: restart Stata to load the plugin installed with this ado (discard does not unload the plugin)"
            exit 498
        }
        global XHDFE_AUX_COMPAT_PLUGIN_INTERNAL `"`plugin_path'"'
    }
    // The ado and its plugin go together: a plugin of an earlier revision can return numbers that this ado would report as
    // its own. A session keeps the plugin it loaded first, even after the file is replaced and discard.
    if (!`plugin_bind_rc' | `"$XHDFE_PLUGIN_REVISION_INTERNAL"' != `"20270102 `plugin_path'"') {
        local xhdfe_buildinfo_revision
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_revision'" != "20270102") {
            di as err "xhdfegelbach: xhdfe.plugin and xhdfegelbach.ado are not of the same revision"
            di as err "xhdfegelbach: restart Stata; if this message returns, install xhdfe again or rebuild the plugin"
            exit 498
        }
        global XHDFE_PLUGIN_REVISION_INTERNAL `"20270102 `plugin_path'"'
    }

    local wpass ""
    if (`has_weight') local wpass "`wvar'"
    // The plugin writes fixed scalar names. Preserve existing numeric and
    // string scalars, including those sharing a name with a variable.
    local plugin_scalars identity_gap n_common_fes common_fes_applied ///
        intercept_inf n_obs_input n_obs n_obs_eff n_singletons_dropped ///
        n_mobility_components largest_mob_n largest_mob_share largest_mob_wshare ///
        fe_split_identified connectivity_fe1 connectivity_fe2 connectivity_explicit ///
        df_full df_base n_clusters feclass_tol near_fe_warn_upper fewG_threshold ///
        abs_inf_valid abs_fe_index regular_all_valid regularity_alpha converged ///
        threads_requested threads_effective recovery_thr_eff fullfit_threads_used ///
        fullfit_workers_active recovery_threads_used recovery_workers_active ///
        cov_threads_used cov_workers_active threads_used workers_active ///
        thread_capacity openmp_enabled thread_limit_code gpu_requested gpu_used ///
        gpu_status_code gpu_attempted gpu_absorption_converged ///
        gpu_absorption_iterations cuda_tail_code
    foreach name of local plugin_scalars {
        capture confirm scalar __xgel_`name'
        if (!_rc) {
            tempname saved_`name'
            scalar `saved_`name'' = scalar(__xgel_`name')
        }
    }
    nobreak {
    capture noisily break {
    plugin call `plugin_prog' `y' `x1' `x2vars' ///
        `commonfes_use' `fes_use' `cluster_use' `wpass' `samplepass' ///
        if `touse', "`cfg'"

    local connectivity_fe_indices
    local connectivity_fes_used
    if (scalar(__xgel_connectivity_fe1) >= 0) {
        local connectivity_fe1_pos = scalar(__xgel_connectivity_fe1) + 1
        local connectivity_fe2_pos = scalar(__xgel_connectivity_fe2) + 1
        local connectivity_fe1_name : word `connectivity_fe1_pos' of `fes'
        local connectivity_fe2_name : word `connectivity_fe2_pos' of `fes'
        local connectivity_fe_indices ///
            "`=scalar(__xgel_connectivity_fe1)' `=scalar(__xgel_connectivity_fe2)'"
        local connectivity_fes_used ///
            "`connectivity_fe1_name' `connectivity_fe2_name'"
    }

    matrix rownames `D' = `x1' _cons
    matrix colnames `D' = `gnames'
    matrix rownames `SE' = `x1' _cons
    matrix colnames `SE' = `gnames'
    matrix rownames `TOT' = `x1' _cons
    matrix colnames `TOT' = delta se
    matrix colnames `BBASE' = `x1'
    matrix colnames `BFULL' = `x1'
    matrix colnames `ABS' = `x1'
    matrix colnames `FERATIO' = `x1'
    matrix colnames `NEARMASK' = `x1'
    local fe_variance_status ""
    local fe_variance_failed 0
    forvalues c = 1/`p' {
        if (`nfe' > 0 & ///
            (missing(`FERATIO'[1, `c']) | `FERATIO'[1, `c'] <= `fevarmin')) {
            local fe_variance_status ///
                "`fe_variance_status' conditional_only_between_fe_dominant"
            local fe_variance_failed 1
        }
        else {
            local fe_variance_status ///
                "`fe_variance_status' valid_first_order"
        }
    }
    local fe_variance_status = trim("`fe_variance_status'")

    // The backend classification is authoritative.  Never infer an imposed
    // zero merely from the user's request: a shared-core classification bug
    // must be visible and must not be relabelled by the ado layer.
    local nabs 0
    local absorbed_backend_indices
    local absorbed_backend_names
    forvalues c = 1/`p' {
        if (`ABS'[1, `c'] == 1) {
            local ++nabs
            local idx0 = `c' - 1
            local absorbed_backend_indices "`absorbed_backend_indices' `idx0'"
            local xname : word `c' of `x1'
            local absorbed_backend_names "`absorbed_backend_names' `xname'"
        }
    }
    local absorbed_backend_indices = trim("`absorbed_backend_indices'")
    local absorbed_backend_names = trim("`absorbed_backend_names'")
    local covnames
    foreach g of local gnames {
        foreach x in `x1' _cons {
            local covnames "`covnames' `g':`x'"
        }
    }
    matrix rownames `COV' = `covnames'
    matrix colnames `COV' = `covnames'
    matrix rownames `TOTCOV' = `x1' _cons
    matrix colnames `TOTCOV' = `x1' _cons
    matrix rownames `BASECOV' = `x1' _cons
    matrix colnames `BASECOV' = `x1' _cons
    matrix rownames `COVDB' = `covnames'
    matrix colnames `COVDB' = `x1' _cons
    matrix rownames `COVTB' = `x1' _cons
    matrix colnames `COVTB' = `x1' _cons
    if (`nx2g' > 0) {
        local gamma_rownames
        forvalues c = 1/`gamma_rows' {
            local gamma_rownames "`gamma_rownames' coefficient`c'"
        }
        local gamma_colnames
        forvalues g = 1/`nx2g' {
            local gname : word `g' of `gnames'
            local gamma_colnames "`gamma_colnames' `gname'"
        }
        matrix rownames `GAMMA' = `gamma_rownames'
        matrix colnames `GAMMA' = `gamma_colnames'
        matrix colnames `BETA2' = `x2vars'
        matrix rownames `BETA2COV' = `x2vars'
        matrix colnames `BETA2COV' = `x2vars'
        matrix rownames `AUXLOAD' = `x1' _cons
        matrix colnames `AUXLOAD' = `x2vars'
        matrix rownames `LOADDIAG' = `gamma_colnames'
        matrix colnames `LOADDIAG' = ss_ratio rank condition_number
        foreach M in LOADZ LOADP LOADEVAL GRADNORM REGVALID REGSTATUS {
            matrix rownames ``M'' = `x1' _cons
            matrix colnames ``M'' = `gamma_colnames'
        }
        matrix rownames `BETA2WALD' = `gamma_colnames'
        matrix colnames `BETA2WALD' = statistic df pvalue
    }

    if (`nfe' > 0) {
        matrix `FEAGG' = J(`k1', 2, .)
        local first_fe = `G' - `nfe' + 1
        tempname fec fev
        forvalues r = 1/`k1' {
            scalar `fec' = 0
            scalar `fev' = 0
            forvalues g = `first_fe'/`G' {
                scalar `fec' = scalar(`fec') + `D'[`r', `g']
                local gr = (`g' - 1) * `k1' + `r'
                forvalues h = `first_fe'/`G' {
                    local hr = (`h' - 1) * `k1' + `r'
                    scalar `fev' = scalar(`fev') + `COV'[`gr', `hr']
                }
            }
            matrix `FEAGG'[`r', 1] = scalar(`fec')
            if (!missing(scalar(`fev'))) ///
                matrix `FEAGG'[`r', 2] = sqrt(max(0, scalar(`fev')))
        }
        matrix rownames `FEAGG' = `x1' _cons
        matrix colnames `FEAGG' = delta se
    }
    if (`fe_variance_failed') {
        local fe_note "WARNING: conditional FE-block and mixed-total normal intervals are diagnostic only because x1_fe_collinear_ratio is at or below fevarmin(). Use xhdfegelbachbootstrap, method(pairs), for the calibrated alternative."
        if ("`xgel_notes'" == "") local xgel_notes "`fe_note'"
        else local xgel_notes "`xgel_notes' `fe_note'"
    }

    // Optional empirical-reporting layer. It is pure post-processing of the
    // certified delta/covariance objects and never changes a fit or a matrix
    // returned by the core. Shares remain signed and are not renormalized.
    tempname SHARE SHARESE SHARELO SHAREHI SHAREDEF SHARERESID ///
        SHARET SHAREVALID
    local share_se_type ""
    local share_undefined 0
    local share_weak 0
    local share_interval_status ""
    if ("`shares'" != "") {
        matrix `SHARE' = J(`k1', `G', .)
        matrix `SHARESE' = J(`k1', `G', .)
        matrix `SHARELO' = J(`k1', `G', .)
        matrix `SHAREHI' = J(`k1', `G', .)
        matrix `SHAREDEF' = J(`k1', 1, 0)
        matrix `SHARERESID' = J(1, `p', .)
        matrix `SHARET' = J(`k1', 1, .)
        matrix `SHAREVALID' = J(`k1', 1, 0)
        local alpha = (100 - `level') / 200
        local zcrit = invnormal(1 - `alpha')
        if ("`shares'" == "base") ///
            local share_se_type "joint_base_covariance_delta_method"
        else if ("`shares'" == "base_fixed") ///
            local share_se_type "fixed_base_denominator_scaling"
        else local share_se_type "joint_covariance_delta_method"

        forvalues r = 1/`k1' {
            local denom .
            if (inlist("`shares'", "base", "base_fixed") & `r' <= `p') ///
                local denom = `BBASE'[1, `r']
            else if ("`shares'" == "movement") local denom = `TOT'[`r', 1]
            if (!missing(`denom') & abs(`denom') > `sharetol') {
                local denom_se .
                if (inlist("`shares'", "base", "base_fixed") & `r' <= `p' & ///
                    !missing(`BASECOV'[`r', `r'])) ///
                    local denom_se = sqrt(max(0, `BASECOV'[`r', `r']))
                else if ("`shares'" == "movement" & !missing(`TOTCOV'[`r', `r'])) ///
                    local denom_se = sqrt(max(0, `TOTCOV'[`r', `r']))
                if (!missing(`denom_se')) {
                    if (`denom_se' > 0) ///
                        matrix `SHARET'[`r', 1] = abs(`denom') / `denom_se'
                    else matrix `SHARET'[`r', 1] = c(maxdouble)
                }
                if (!missing(`SHARET'[`r', 1]) & ///
                    `SHARET'[`r', 1] >= `sharetmin') {
                    matrix `SHAREVALID'[`r', 1] = 1
                }
                matrix `SHAREDEF'[`r', 1] = 1
                if (inlist("`shares'", "base", "base_fixed") & `r' <= `p') {
                    matrix `SHARERESID'[1, `r'] = `BFULL'[1, `r'] / `denom'
                }
                forvalues g = 1/`G' {
                    matrix `SHARE'[`r', `g'] = `D'[`r', `g'] / `denom'
                    if ("`shares'" == "base_fixed") {
                        matrix `SHARESE'[`r', `g'] = `SE'[`r', `g'] / abs(`denom')
                    }
                    else if ("`shares'" == "base") {
                        tempname sharevar
                        local gr = (`g' - 1) * `k1' + `r'
                        scalar `sharevar' = ///
                            `COV'[`gr', `gr'] / (`denom' * `denom') + ///
                            (`D'[`r', `g'] * `D'[`r', `g'] * ///
                                `BASECOV'[`r', `r']) / ///
                                (`denom' * `denom' * `denom' * `denom') - ///
                            (2 * `D'[`r', `g'] * `COVDB'[`gr', `r']) / ///
                                (`denom' * `denom' * `denom')
                        if (!missing(scalar(`sharevar'))) ///
                            matrix `SHARESE'[`r', `g'] = sqrt(max(0, scalar(`sharevar')))
                    }
                    else if ("`shares'" == "movement") {
                        tempname sharevar
                        scalar `sharevar' = 0
                        forvalues h = 1/`G' {
                            local gh = -`D'[`r', `g'] / (`denom' * `denom')
                            if (`h' == `g') local gh = `gh' + 1 / `denom'
                            local hi = (`h' - 1) * `k1' + `r'
                            forvalues l = 1/`G' {
                                local gl = -`D'[`r', `g'] / (`denom' * `denom')
                                if (`l' == `g') local gl = `gl' + 1 / `denom'
                                local li = (`l' - 1) * `k1' + `r'
                                scalar `sharevar' = scalar(`sharevar') + ///
                                    `gh' * `COV'[`hi', `li'] * `gl'
                            }
                        }
                        if (!missing(scalar(`sharevar'))) ///
                            matrix `SHARESE'[`r', `g'] = sqrt(max(0, scalar(`sharevar')))
                    }
                    if (!missing(`SHARESE'[`r', `g'])) {
                        matrix `SHARELO'[`r', `g'] = `SHARE'[`r', `g'] - ///
                            `zcrit' * `SHARESE'[`r', `g']
                        matrix `SHAREHI'[`r', `g'] = `SHARE'[`r', `g'] + ///
                            `zcrit' * `SHARESE'[`r', `g']
                    }
                }
            }
            else if (`r' <= `p') local share_undefined 1
        }
        foreach M in SHARE SHARESE SHARELO SHAREHI {
            matrix rownames ``M'' = `x1' _cons
            matrix colnames ``M'' = `gnames'
        }
        matrix rownames `SHAREDEF' = `x1' _cons
        matrix colnames `SHAREDEF' = defined
        matrix rownames `SHARET' = `x1' _cons
        matrix colnames `SHARET' = denominator_t
        matrix rownames `SHAREVALID' = `x1' _cons
        matrix colnames `SHAREVALID' = valid_first_order
        matrix colnames `SHARERESID' = `x1'
        forvalues r = 1/`k1' {
            if (`SHAREVALID'[`r', 1] == 1) {
                local share_interval_status ///
                    "`share_interval_status' valid_first_order"
            }
            else {
                local share_interval_status ///
                    "`share_interval_status' weak_denominator_delta_method_unreliable"
            }
        }
        local share_interval_status = trim("`share_interval_status'")
        // Match tidy() in the Python/R frontends: the aggregate warning and
        // returned scalar SE label apply to rows selected for reporting, not
        // to an unreported intercept or non-focal X1 row.
        local share_check_names "`x1' _cons"
        if (`ncommonfe' > 0) local share_check_names "`x1'"
        if (`focal_requested') local share_check_names "`focal'"
        local share_coefnames "`x1' _cons"
        foreach share_coef of local share_check_names {
            local share_r : list posof "`share_coef'" in share_coefnames
            if (`SHAREDEF'[`share_r', 1] == 1 & ///
                `SHAREVALID'[`share_r', 1] != 1) {
                local share_weak 1
            }
        }
        if (`share_weak') {
            local share_se_type ///
                "`share_se_type'_weak_denominator_diagnostic_only"
        }
    }

    // Human-facing display.  Keep the numerical API entirely in r(); this
    // panel only reorganizes the same matrices into one readable block per
    // coefficient and therefore has no estimator or precision side effects.
    local coefnames "`x1' _cons"
    local display_coefs "`coefnames'"
    if (`ncommonfe' > 0) local display_coefs "`x1'"
    if (`focal_requested') local display_coefs "`focal'"
    local cov_word = cond(`nx2g' == 1, "block", "blocks")
    local fe_word = cond(`nfe' == 1, "fixed effect", "fixed effects")

    local vce_display "`vce'"
    if ("`vce'" == "cluster") local vce_display "clustered by `cluster'"
    if ("`gamma0'" != "") local vce_display "`vce_display', gamma0"
    if ("`cov0'" != "") local vce_display "`vce_display', cov0"
    if (`has_weight') local vce_display "`vce_display'; `weight'"

    local gpu_status "not_requested"
    if (scalar(__xgel_gpu_status_code) == 1) local gpu_status "used"
    else if (scalar(__xgel_gpu_status_code) == 2) local gpu_status "unavailable"
    else if (scalar(__xgel_gpu_status_code) == 3) local gpu_status "not_converged"
    else if (scalar(__xgel_gpu_status_code) == 4) local gpu_status "failed"
    else if (scalar(__xgel_gpu_status_code) == 5) local gpu_status "cpu_cache"
    else if (scalar(__xgel_gpu_status_code) == 6) local gpu_status "not_applicable"
    else if (scalar(__xgel_gpu_status_code) == 7) local gpu_status "weighted_cpu_route"
    else if (scalar(__xgel_gpu_status_code) == 9) local gpu_status "cpu_restart_after_cuda"
    local cuda_tail "none"
    if (scalar(__xgel_cuda_tail_code) == 1) local cuda_tail "device-lsmr"
    else if (scalar(__xgel_cuda_tail_code) == 2) local cuda_tail "host-mlsmr"
    else if (scalar(__xgel_cuda_tail_code) == 3) local cuda_tail "host-mlsmr-restart"
    local gpu_backend = cond(scalar(__xgel_gpu_used) == 1, "cuda", "cpu")
    local backend_display = upper("`gpu_backend'")
    if ("`gpu'" != "" & "`gpu_status'" != "used") {
        if ("`gpu_status'" == "unavailable") local backend_display "CPU (CUDA unavailable)"
        else if ("`gpu_status'" == "not_converged") local backend_display "CPU (CUDA did not converge)"
        else if ("`gpu_status'" == "failed") local backend_display "CPU (CUDA failed)"
        else if ("`gpu_status'" == "cpu_cache") local backend_display "CPU (cached result)"
        else if ("`gpu_status'" == "not_applicable") local backend_display "CPU (CUDA not applicable)"
        else if ("`gpu_status'" == "weighted_cpu_route") local backend_display "CPU (weighted fit, CPU route)"
    }
    if ("`gpu_status'" == "cpu_restart_after_cuda") local backend_display "CPU (restart after CUDA attempt)"
    else if ("`cuda_tail'" == "host-mlsmr") local backend_display "CUDA + CPU MLSMR"

    di as txt _n "{hline 78}"
    di as res "Gelbach decomposition of coefficient movement"
    di as txt "{hline 78}"
    di as txt "Outcome: " as res "`y'" as txt "    Observations: " ///
        as res %12.0fc scalar(__xgel_n_obs_eff)
    if (`ncommonfe' > 0) {
        di as txt "Common fixed effects (base and full): " as res "`commonfes'"
        di as txt "Base model: " as res "`y' on `x1', absorbing commonfes()"
    }
    else di as txt "Base model: " as res "`y' on `x1' (with intercept)"
    di as txt "Full model adds: " as res `nx2g' as txt " covariate `cov_word', " ///
        as res `nfe' as txt " absorbed `fe_word'"
    if (`nabs' > 0) {
        di as txt "Estimand: " as res "absorbed-target allocation"
        di as txt "Full-model coefficient(s) imposed at zero, not estimated: " ///
            as res "`absorbed_backend_names'"
    }
    di as txt "Inference: " as res "`vce_display'"
    if (`nx2g' > 0) {
        if (scalar(__xgel_regular_all_valid) == 1) {
            di as txt "Product regularity: " as res ///
                "conservative gate passed for all observed-X2 contribution cells"
        }
        else {
            di as txt "Product regularity: " as err ///
                "NOT ESTABLISHED for at least one observed-X2 contribution cell"
            di as err "  Flagged normal-theory SEs/CIs/p-values are diagnostic only; inspect r(regular_inference_valid)."
        }
    }
    if (`fe_variance_failed') {
        di as err "FE variance status: conditional_only_between_fe_dominant; conditional FE-block and mixed-total intervals are diagnostic only."
    }
    di as txt "Computation: " as res "`backend_display'" as txt ", " ///
        as res %5.0f scalar(__xgel_threads_used) as txt " thread(s)"
    if (`sample_requested') {
        di as txt "Retained-sample audit: " as res "`xgel_sample_hash'" ///
            as txt " (" as res "`xgel_sample_hash_algorithm'" as txt ")"
    }
    di as txt "Movement = base coefficient - full coefficient; block contributions sum to it."
    if (`ncommonfe' > 0) {
        di as txt "Intercept row: " as res "not reported" ///
            as txt " (depends on common-FE normalization); slope identity and inference are available."
    }
    di as txt "Interpretation: specification accounting, not causal mediation."
    if (`focal_requested') {
        di as txt "Reported focal coefficient(s): " as res "`focal'" ///
            as txt "  (all x1() columns remain in both models)"
    }
    if ("`shares'" != "") {
        local share_label = cond("`shares'" == "movement", ///
            "total movement", "base coefficient")
        di as txt "Shares: signed fraction of " as res "`share_label'" ///
            as txt "; displayed as percent; never truncated or renormalized."
        if (`share_weak') {
            di as err "Share interval status: weak denominator; delta-method intervals are diagnostic only. Use xhdfegelbachbootstrap, method(pairs)."
        }
        else if ("`shares'" == "base") {
            di as txt "Share inference: full delta method using Var(b_base) and Cov(delta,b_base)."
        }
        else if ("`shares'" == "base_fixed") {
            di as txt "Share inference: component SE scaled holding the reported base coefficient fixed."
        }
        else di as txt "Share inference: delta method using the joint component covariance."
    }
    if (scalar(__xgel_converged) != 1) {
        di as err "Status: NOT CONVERGED; values below are shown for diagnosis only."
    }

    foreach coef of local display_coefs {
        local r : list posof "`coef'" in coefnames
        di as txt _n "Coefficient: " as res "`coef'"
        if (`r' <= `p') {
            di as txt %18s "" %14s "Base" %14s "Full" ///
                %14s "Movement" %14s "Std. err."
            if (`ABS'[1, `r'] == 1) {
                di as res %18s "" %14.7g `BBASE'[1, `r'] ///
                    %14s "0 (imposed)" %14.7g `TOT'[`r', 1] ///
                    %14.7g `TOT'[`r', 2]
            }
            else {
                di as res %18s "" %14.7g `BBASE'[1, `r'] ///
                    %14.7g `BFULL'[1, `r'] %14.7g `TOT'[`r', 1] ///
                    %14.7g `TOT'[`r', 2]
            }
        }
        else {
            di as txt "Intercept movement: " as res %14.7g `TOT'[`r', 1] ///
                as txt "    Std. err.: " as res %14.7g `TOT'[`r', 2]
        }
        if (`r' <= `p') {
            local row_fe_variance_status : word `r' of `fe_variance_status'
            if ("`row_fe_variance_status'" == ///
                "conditional_only_between_fe_dominant") {
                di as err "  FE interval qualifier: diagnostic_only_between_fe_dominant"
            }
        }
        if ("`shares'" != "") {
            if (`SHAREDEF'[`r', 1] == 1 & `SHAREVALID'[`r', 1] != 1) {
                di as err "  Share qualifier: weak_denominator_delta_method_unreliable"
            }
        }

        if ("`shares'" == "") {
            di as txt "{hline 64}"
            di as txt %-36s "Added block" %14s "Contribution" %14s "Std. err."
            di as txt "{hline 64}"
        }
        else {
            di as txt "{hline 78}"
            di as txt %-34s "Added block" %14s "Contribution" ///
                %14s "Std. err." %14s "Share (%)"
            di as txt "{hline 78}"
        }
        if (`nx2g' > 0) {
            di as txt "Covariate blocks"
            local row_reg_warning 0
            forvalues g = 1/`nx2g' {
                local gname : word `g' of `gnames'
                local rowlabel "  `gname'"
                if (`REGVALID'[`r', `g'] != 1) {
                    local rowlabel "  `gname' *"
                    local row_reg_warning 1
                }
                if ("`shares'" == "") {
                    di as txt %-36s "`rowlabel'" as res ///
                        %14.7g `D'[`r', `g'] %14.7g `SE'[`r', `g']
                }
                else {
                    di as txt %-34s "`rowlabel'" as res ///
                        %14.7g `D'[`r', `g'] %14.7g `SE'[`r', `g'] ///
                        %14.3f (100 * `SHARE'[`r', `g'])
                }
            }
            if (`row_reg_warning') {
                di as err "  * first-order product regularity not established; normal inference is diagnostic only"
            }
        }
        if (`nfe' > 0) {
            local first_fe = `G' - `nfe' + 1
            di as txt "Absorbed fixed effects"
            forvalues g = `first_fe'/`G' {
                local gname : word `g' of `gnames'
                local rowlabel "  `gname'"
                if ("`shares'" == "") {
                    di as txt %-36s "`rowlabel'" as res ///
                        %14.7g `D'[`r', `g'] %14.7g `SE'[`r', `g']
                }
                else {
                    di as txt %-34s "`rowlabel'" as res ///
                        %14.7g `D'[`r', `g'] %14.7g `SE'[`r', `g'] ///
                        %14.3f (100 * `SHARE'[`r', `g'])
                }
            }
            if ("`shares'" == "") {
                di as txt %-36s "  All fixed effects (subtotal)" as res ///
                    %14.7g `FEAGG'[`r', 1] %14.7g `FEAGG'[`r', 2]
            }
            else {
                local fe_share 0
                forvalues g = `first_fe'/`G' {
                    local fe_share = `fe_share' + `SHARE'[`r', `g']
                }
                di as txt %-34s "  All fixed effects (subtotal)" as res ///
                    %14.7g `FEAGG'[`r', 1] %14.7g `FEAGG'[`r', 2] ///
                    %14.3f (100 * `fe_share')
            }
        }
        if ("`shares'" == "") {
            di as txt "{hline 64}"
            di as txt %-36s "Total movement" as res ///
                %14.7g `TOT'[`r', 1] %14.7g `TOT'[`r', 2]
            di as txt "{hline 64}"
        }
        else {
            local total_share 0
            forvalues g = 1/`G' {
                local total_share = `total_share' + `SHARE'[`r', `g']
            }
            di as txt "{hline 78}"
            di as txt %-34s "Total movement" as res ///
                %14.7g `TOT'[`r', 1] %14.7g `TOT'[`r', 2] ///
                %14.3f (100 * `total_share')
            di as txt "{hline 78}"
        }
    }
    if (`share_undefined') {
        local share_note "WARNING: at least one requested share denominator is within sharetol(); its shares and confidence intervals are undefined and returned missing."
        if ("`xgel_notes'" == "") local xgel_notes "`share_note'"
        else local xgel_notes "`xgel_notes' `share_note'"
    }
    if (`share_weak') {
        local share_note "WARNING: at least one defined share denominator has |t| below sharetmin(); first-order delta-method intervals are diagnostic only. Use xhdfegelbachbootstrap, method(pairs), for the calibrated alternative."
        if ("`xgel_notes'" == "") local xgel_notes "`share_note'"
        else local xgel_notes "`xgel_notes' `share_note'"
    }

    di as txt _n "Result status"
    if (scalar(__xgel_converged) == 1) {
        di as txt "  Converged: " as res "yes"
    }
    else {
        di as txt "  Converged: " as err "NO"
    }
    di as txt "  Summation check (max absolute residual): " ///
        as res %10.3e scalar(__xgel_identity_gap)
    if (`nfe' > 0) {
        di as txt "  FE standard errors are conditional on the recovered FE estimates."
    }
    if (`nfe' == 1) {
        di as txt "  FE X1-row split: " as res "`xgel_fe_split_status'"
    }
    else if (`nfe' >= 2) {
        di as txt "  FE mobility components (`connectivity_fes_used'): " ///
            as res %9.0fc scalar(__xgel_n_mobility_components)
        di as txt "  Largest component: " ///
            as res %12.0fc scalar(__xgel_largest_mob_n) as txt " rows (" ///
            as res %6.2f (100 * scalar(__xgel_largest_mob_share)) ///
            as txt "%); largest weight share " ///
            as res %6.2f (100 * scalar(__xgel_largest_mob_wshare)) as txt "%"
        di as txt "  Selected FE pair: " ///
            as res "`xgel_connectivity_pair_status'" ///
            as txt "; connected mode " as res "`xgel_connected_mode'"
        if (scalar(__xgel_fe_split_identified) == 1) {
            di as txt "  FE X1-row split: " as res "`xgel_fe_split_status'"
        }
        else {
            di as txt "  FE X1-row split: " as err "`xgel_fe_split_status'"
        }
    }
    if (scalar(__xgel_converged) != 1) {
        di as err "warning: computation did not pass all convergence checks; do not interpret these results"
        if ("`xgel_notes'" != "") di as err "details: `xgel_notes'"
    }
    else if (strpos(lower("`xgel_notes'"), "warning:") > 0) {
        di as err "`xgel_notes'"
    }
    di as txt "{hline 78}"

    local absorbed_inf_valid = scalar(__xgel_abs_inf_valid)
    return scalar identity_gap = scalar(__xgel_identity_gap)
    return scalar n_common_fes = scalar(__xgel_n_common_fes)
    return scalar common_fes_applied = scalar(__xgel_common_fes_applied)
    return scalar intercept_inference_available = ///
        scalar(__xgel_intercept_inf)
    return scalar n_obs_input = scalar(__xgel_n_obs_input)
    return scalar n_obs = scalar(__xgel_n_obs)
    return scalar n_obs_effective = scalar(__xgel_n_obs_eff)
    return scalar n_singletons_dropped = scalar(__xgel_n_singletons_dropped)
    return scalar n_mobility_components = ///
        scalar(__xgel_n_mobility_components)
    return scalar largest_mobility_component_n_obs = ///
        scalar(__xgel_largest_mob_n)
    return scalar largest_mobility_component_share = ///
        scalar(__xgel_largest_mob_share)
    return scalar largest_mobility_weight_share = ///
        scalar(__xgel_largest_mob_wshare)
    return scalar fe_split_identified = ///
        scalar(__xgel_fe_split_identified)
    return scalar connectivity_fe1_index = ///
        scalar(__xgel_connectivity_fe1)
    return scalar connectivity_fe2_index = ///
        scalar(__xgel_connectivity_fe2)
    return scalar connectivity_pair_explicit = ///
        scalar(__xgel_connectivity_explicit)
    return scalar df_full = scalar(__xgel_df_full)
    return scalar df_base = scalar(__xgel_df_base)
    return scalar n_clusters = scalar(__xgel_n_clusters)
    return scalar fe_collinear_ss_ratio_tol = scalar(__xgel_feclass_tol)
    return scalar near_fe_warn_upper = ///
        scalar(__xgel_near_fe_warn_upper)
    return scalar few_cluster_warning_threshold = ///
        scalar(__xgel_fewG_threshold)
    return scalar absorbed_target_inference_valid = scalar(__xgel_abs_inf_valid)
    return scalar absorbing_fe_index = scalar(__xgel_abs_fe_index)
    return scalar regular_inference_all_valid = ///
        scalar(__xgel_regular_all_valid)
    return scalar regularity_test_alpha = ///
        scalar(__xgel_regularity_alpha)
    return scalar converged = scalar(__xgel_converged)
    return scalar tol = `tol'
    return scalar focal_selection_explicit = `focal_requested'
    return scalar conf_level = `level' / 100
    return scalar share_tol = `sharetol'
    return scalar share_t_min = `sharetmin'
    return scalar fe_variance_ratio_min = `fevarmin'
    return scalar sample_info_requested = `sample_requested'
    foreach name in threads_requested threads_effective ///
        fullfit_threads_used recovery_threads_used threads_used ///
        thread_capacity openmp_enabled thread_limit_code gpu_used ///
        gpu_status_code gpu_attempted gpu_absorption_converged ///
        gpu_absorption_iterations cuda_tail_code {
        return scalar `name' = scalar(__xgel_`name')
    }
    return scalar recovery_threads_effective = ///
        scalar(__xgel_recovery_thr_eff)
    return scalar covariance_threads_used = scalar(__xgel_cov_threads_used)
    return scalar fullfit_parallel_workers_active = ///
        scalar(__xgel_fullfit_workers_active)
    return scalar recovery_parallel_workers_active = ///
        scalar(__xgel_recovery_workers_active)
    return scalar cov_parallel_workers_active = ///
        scalar(__xgel_cov_workers_active)
    return scalar parallel_workers_active = scalar(__xgel_workers_active)
    return local thread_limit_reason "`xgel_thread_limit_reason'"
    return scalar gpu_requested = scalar(__xgel_gpu_requested)
    return local compatibility "`compatibility'"
    return local vce "`vce'"
    return local groups "`gnames'"
    return local common_fes "`commonfes'"
    if (`sample_requested') {
        return local sample_hash "`xgel_sample_hash'"
        return local sample_hash_algorithm "`xgel_sample_hash_algorithm'"
        return local sample_index_scope "marked_input_rows_zero_based"
    }
    if ("`generate'" != "") return local sample_variable "`generate'"
    return local intercept_status "`xgel_intercept_status'"
    return local x1_names "`x1'"
    return local focal_indices "`focal_indices'"
    return local focal_names "`focal'"
    local estimand "coefficient_movement"
    local identity_status "exact_ols"
    if (`nabs' > 0) {
        local estimand "absorbed_target_allocation"
        local identity_status "exact_ols_constrained"
    }
    if (`ncommonfe' > 0) ///
        local identity_status "exact_ols_conditional_common_fes"
    local b_full_status
    local focal_status
    local x_pos 0
    foreach x of local x1 {
        local ++x_pos
        local is_abs = (`ABS'[1, `x_pos'] == 1)
        if (`is_abs') {
            local b_full_status "`b_full_status' imposed_zero"
            local focal_status "`focal_status' absorbed"
        }
        else {
            local b_full_status "`b_full_status' estimated"
            local focal_status "`focal_status' identified"
        }
    }
    local b_full_status = trim("`b_full_status'")
    local focal_status = trim("`focal_status'")
    local observed_se_type "full"
    if ("`gamma0'" != "") local observed_se_type "gamma0"
    else if ("`cov0'" != "" & "`vce'" != "unadjusted") local observed_se_type "cov0"
    local total_se_type "`observed_se_type'"
    if (`nfe' > 0) {
        if ("`gamma0'" != "" | `nx2g' == 0) local total_se_type "conditional_gamma0"
        else if ("`cov0'" != "" & "`vce'" != "unadjusted") ///
            local total_se_type "mixed_cov0_observed_conditional_fe"
        else local total_se_type "mixed_full_observed_conditional_fe"
    }
    if (`nabs' > 0) local total_se_type "target_exact_base_vce_mixed_components"
    if (`fe_variance_failed' & `nfe' > 0) {
        local total_se_type ///
            "`total_se_type'_conditional_only_diagnostic"
    }
    local inference_status "not_applicable"
    if (`nabs' > 0) {
        if (`absorbed_inf_valid' == 1) ///
            local inference_status "clustered_at_absorbing_fe"
        else local inference_status "warning_unsupported_vce_or_cluster"
    }
    return local estimand "`estimand'"
    return local identity_status "`identity_status'"
    return local absorbed_targets "`absorbed_backend_indices'"
    return local absorbed_target_names "`absorbed_backend_names'"
    return local b_full_status "`b_full_status'"
    return local focal_status "`focal_status'"
    return local observed_se_type "`observed_se_type'"
    return local total_se_type "`total_se_type'"
    return local inference_status "`inference_status'"
    return local causal_interpretation "no"
    local fe_se_type "conditional_gamma0"
    if (`fe_variance_failed' & `nfe' > 0) {
        local fe_se_type ///
            "`fe_se_type'_conditional_only_diagnostic"
    }
    return local fe_se_type "`fe_se_type'"
    return local fe_variance_status "`fe_variance_status'"
    return local fe_variance_status_order "x1() column order"
    return local fe_split_status "`xgel_fe_split_status'"
    return local connected_mode "`xgel_connected_mode'"
    return local connectivity_fes "`connectivity_fes_used'"
    return local connectivity_fe_indices "`connectivity_fe_indices'"
    return local connectivity_pair_status ///
        "`xgel_connectivity_pair_status'"
    return local mobility_component_scope "`xgel_mobility_component_scope'"
    return local gpu_backend "`gpu_backend'"
    return local gpu_status "`gpu_status'"
    return local cuda_tail "`cuda_tail'"
    if (`nx2g' > 0) {
        return local regular_inference_status ///
            "`xgel_regular_inference_status'"
        return local regular_inference_status_order ///
            "group-major; x1() rows then _cons within each observed block"
        return local regular_inference_codebook ///
            "-2=not_applicable_common_fe_intercept -1=not_certified 0=nonregular_not_ruled_out 1=regular_beta_nonzero 2=regular_loading_nonzero"
    }
    if ("`shares'" != "") {
        return local share_denominator "`shares'"
        return local share_se_type "`share_se_type'"
        return local share_interval_status "`share_interval_status'"
        return local share_interval_status_order ///
            "x1() rows then _cons"
        return local share_units "fraction"
        return matrix share_denominator_t = `SHARET'
        return matrix share_interval_status_code = `SHAREVALID'
        return matrix residual_share = `SHARERESID'
        return matrix share_defined = `SHAREDEF'
        return matrix share_ci_high = `SHAREHI'
        return matrix share_ci_low = `SHARELO'
        return matrix share_se = `SHARESE'
        return matrix share = `SHARE'
    }
    if ("`xgel_notes'" != "") return local notes "`xgel_notes'"
    return matrix total = `TOT'
    return matrix total_cov = `TOTCOV'
    return matrix cov_total_bbase = `COVTB'
    return matrix cov_delta_bbase = `COVDB'
    return matrix base_cov = `BASECOV'
    return matrix cov = `COV'
    if (`nx2g' > 0) {
        return matrix regular_inference_status_code = `REGSTATUS'
        return matrix regular_inference_valid = `REGVALID'
        return matrix contribution_gradient_norm = `GRADNORM'
        return matrix beta2_wald = `BETA2WALD'
        return matrix auxiliary_loading_test_evaluated = `LOADEVAL'
        return matrix auxiliary_loading_pvalue = `LOADP'
        return matrix auxiliary_loading_max_abs_z = `LOADZ'
        return matrix auxiliary_loading_diagnostics = `LOADDIAG'
        return matrix auxiliary_loadings = `AUXLOAD'
        return matrix beta2_cov = `BETA2COV'
        return matrix beta2 = `BETA2'
        return matrix gamma = `GAMMA'
    }
    return matrix b_full = `BFULL'
    return matrix b_base = `BBASE'
    return matrix absorbed_mask = `ABS'
    return matrix x1_near_collinear_mask = `NEARMASK'
    return matrix x1_fe_collinear_ratio = `FERATIO'
    if (`nfe' > 0) return matrix fe_total = `FEAGG'
    return matrix se = `SE'
    return matrix delta = `D'
    }
    local rc = _rc
    foreach name of local plugin_scalars {
        if ("`saved_`name''" != "") scalar __xgel_`name' = scalar(`saved_`name'')
        else capture scalar drop __xgel_`name'
    }
    if (!`rc' & "`generate'" != "") {
        capture rename `sample_kept' `generate'
        local rc = _rc
    }
    if (`rc') {
        return clear
        exit `rc'
    }
    }
end
