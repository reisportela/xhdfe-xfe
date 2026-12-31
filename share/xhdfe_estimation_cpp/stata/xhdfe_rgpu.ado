*! version 2.47.0 31dec2026
program define xhdfe_rgpu, eclass
    version 16.0
    quietly timer list
    local watch 100
    local wall .
    while (`watch' > 0) {
        if (missing(r(nt`watch')) & missing(r(t`watch'))) continue, break
        local --watch
    }
    if (`watch' > 0) quietly timer on `watch'

    local output = cond(c(noisily), "noisily", "quietly")
    capture `output' _xhdfe_rgpu_fit `0'
    local rc = _rc
    if (`watch' > 0) {
        quietly timer off `watch'
        quietly timer list `watch'
        local wall = r(t`watch')
        quietly timer clear `watch'
    }
    if (`rc') exit `rc'
    if ("`rgpu_fallback'" != "") {
        c_local rgpu_fallback "`rgpu_fallback'"
        c_local rgpu_fallback_detail "`rgpu_fallback_detail'"
        exit
    }
    ereturn scalar rgpu_wall_seconds = `wall'
    c_local rgpu_display `rgpu_display'
    c_local rgpu_optline `"`rgpu_optline'"'
    c_local rgpu_backend_source `rgpu_backend_source'
    c_local rgpu_backend_setting "`rgpu_backend_setting'"
end

program define _xhdfe_rgpu_fit, eclass
    version 16.0
    local automatic = (substr(strtrim(`"`0'"'), 1, 13) == ":xhdfeupload:")
    if (`automatic') gettoken dispatch 0 : 0
    local rgpu_cmdline : copy local 0
    _parse comma rgpu_model rgpu_optline : 0
    local rgpu_options : copy local rgpu_optline
    mata: _xhdfe_rgpu_flags(st_local("rgpu_options"))
    local 0 : copy local rgpu_optline
    capture syntax [, TOLerance(passthru) MAXITer(passthru) *]
    local opt_source_rc = _rc
    local rgpu_optline
    if (!`opt_source_rc') {
        if (`"`tolerance'"' != "") local rgpu_optline "tolerance"
        if (`"`maxiter'"' != "") local rgpu_optline "`rgpu_optline' maxiter"
    }
    local 0 : copy local rgpu_cmdline
    if (`automatic') {
        capture syntax varlist(min=1 numeric) [if] [in] [aw fw pw iw], ///
            [A(string asis) AB(string asis) ABSorb(string asis) NOAbsorb ///
            VCE(string asis) CLuster(string asis) ROBust NOConstant CONStant ///
            NOSAMPle KEEPSINGletons TOLerance(passthru) MAXITer(integer 100000) ///
            GPUBACKEND(string) TOLERANCEMode(string) OPTSETTINGS(string asis) NOWARN TIMEit ///
            Level(real `c(level)') NOHeader NOTABle NOFOOTnote NOOMITTED NOEMPty ///
            NOCI NOPValues NOALLBASElevels NOBASElevels BASElevels ALLBASElevels CFORMAT(string asis) ///
            PFORMAT(string asis) SFORMAT(string asis) FVWrap(integer 0) ///
            VSQUISH NOLSTRetch NOFVLABEL ///
            NOABBREV ABBREV NOCNSReport CNSReport FULLCNSReport ///
            CODING VERSUS COMPARE MARKDOWN CITYPE(passthru) *]
        if (_rc) {
            c_local rgpu_fallback "model-syntax"
            c_local rgpu_fallback_detail "the model or syntax is outside the resident path"
            exit
        }
        if (`fvwrap' < 0) {
            di as err "fvwrap() must be a nonnegative integer"
            exit 198
        }
        // A value in quotes is the value, as in xhdfe.ado, and takes the route of the same call without them.
        mata: _xhdfe_rgpu_unquote("a ab absorb vce cluster cformat pformat sformat", "optsettings")
        // As in xhdfe.ado: the shortest text of the level typed, for cilevel.
        local level = strtrim(string(`level', "%15.0g"))
        local rgpu_names `varlist'
        local rgpu_qualifiers `"`if' `in'"'
        if (`"`optsettings'$XHDFE_OPTSETTINGS"' != "") {
            _xhdfe_optsettings `"`optsettings'"'
        }
        _xhdfe_rgpu_backend 1 "`gpubackend'" "`rt_gpu_backend'" "`rt_src_gpu_backend'"
        local mode = lower(strtrim("`tolerancemode'"))
        local mode : subinstr local mode "_" "-", all
        if (inlist("`mode'", "reghdfe", "comparable")) local mode "reghdfe-comparable"
        local tolerancemode `mode'
        local model_columns : word count `rgpu_names'
        if ("`weight'" != "") {
            local rgpu_fallback "weights"
            local rgpu_fallback_detail "the resident estimator is unweighted"
        }
        else if (`"`options'"' != "") {
            gettoken option : options, parse("( ,")
            if (!regexm(`"`option'"', "^[A-Za-z_][A-Za-z_0-9]*$")) local option "specification"
            local rgpu_fallback "option-`option'"
            local rgpu_fallback_detail "the requested `option' option requires the conventional estimator"
        }
        else if ("`rgpu_backend'" != "cuda") {
            local rgpu_fallback "backend-request"
            local rgpu_fallback_detail "the resolved backend is `rgpu_backend'"
        }
        else if ("`mode'" != "" & "`mode'" != "reghdfe-comparable") {
            local rgpu_fallback "tolerance-mode"
            local rgpu_fallback_detail "tolerancemode() specifies a different estimator"
        }
        else if (("`noconstant'" != "" & ("`constant'" != "" | `model_columns' == 1)) | ///
                (("`a'" != "") + ("`ab'" != "") + ("`absorb'" != "") > 1) | ///
                ("`noabsorb'" != "" & "`a'`ab'`absorb'" != "") | ///
                ((`"`vce'"' != "") + (`"`cluster'"' != "") + ("`robust'" != "") > 1)) {
            local rgpu_fallback "model-specification"
            local rgpu_fallback_detail "the model specification is outside the resident path"
        }
        if ("`rgpu_fallback'" != "") {
            c_local rgpu_fallback "`rgpu_fallback'"
            c_local rgpu_fallback_detail "`rgpu_fallback_detail'"
            exit
        }
        if ("`a'" != "") local absorb `"`a'"'
        if ("`ab'" != "") local absorb `"`ab'"'
        if (strpos(`"`absorb'"', ",") | strpos(`"`absorb'"', char(34))) {
            c_local rgpu_fallback "absorb-specification"
            c_local rgpu_fallback_detail "absorb() uses suboptions or syntax outside the resident path"
            exit
        }
        local resolved_fes
        foreach fe of local absorb {
            capture confirm name `fe'
            if (!_rc) capture unab resolved_fe : `fe', min(1) max(1)
            if (_rc) {
                c_local rgpu_fallback "absorb-specification"
                c_local rgpu_fallback_detail "absorb() must contain plain numeric variables in the current frame"
                exit
            }
            local resolved_fes `resolved_fes' `resolved_fe'
        }
        local absorb : list retokenize resolved_fes
        foreach fmt in cformat pformat sformat {
            if (`"``fmt''"' != "") confirm numeric format ``fmt''
        }
    }
    else {
        // Explicit rgpu nosample can use a snapshot even if the live frame is
        // empty. Its if and in qualifiers belong to the captured data.
        _parse comma head options : 0
        while (`"`head'"' != "") {
            gettoken token head : head, bind quotes
            if (inlist(`"`token'"', "if", "in")) {
                local rgpu_qualifiers `"`token' `head'"'
                continue, break
            }
            if (substr(`"`token'"', 1, 1) == "[") {
                di as err "xhdfe, rgpu does not support weights"
                exit 198
            }
            local model `"`model' `token'"'
        }
        local 0 `"`model' `options'"'
        syntax namelist(min=1 name=rgpu_names), RGPU [ABSorb(string asis) NOAbsorb ///
            VCE(string asis) CLuster(string asis) ROBust NOConstant ///
            NOSAMPle KEEPSINGletons TOLerance(passthru) MAXITer(integer 100000) ///
            GPUBACKEND(string) TOLERANCEMode(string) NUMThreads(string) THReads(string) OPTSETTINGS(string asis) ///
            Level(cilevel) NOHeader NOTABle NOFOOTnote NOCI NOPValues TIMEit ///
            NOABBREV ABBREV NOCNSReport CNSReport FULLCNSReport NOALLBASElevels NOBASElevels ///
            CODING VERSUS COMPARE MARKDOWN CITYPE(passthru)]
        mata: _xhdfe_rgpu_unquote("absorb vce cluster", "optsettings")
        if (`"`optsettings'$XHDFE_OPTSETTINGS"' != "") {
            _xhdfe_optsettings `"`optsettings'"'
        }
        _xhdfe_rgpu_backend 0 "`gpubackend'" "`rt_gpu_backend'" "`rt_src_gpu_backend'"
    }

    if (`"`tolerancemode'"' != "" & lower(strtrim(`"`tolerancemode'"')) != "reghdfe-comparable") {
        di as err "xhdfe, rgpu supports tolerancemode(reghdfe-comparable)"
        exit 198
    }
    if (`"`numthreads'`threads'"' != "") {
        di as err "xhdfe, rgpu does not use the native estimator's CPU thread options"
        exit 198
    }
    if ("`noabsorb'" != "" & `"`absorb'"' != "") {
        di as err "xhdfe, rgpu: specify absorb() or noabsorb"
        exit 198
    }
    if (`"`tolerance'"' == "" & strpos(`"`rgpu_options'"', "tol")) _xhdfe_rgpu_tolerance omitted `rgpu_options'
    else _xhdfe_rgpu_tolerance initial `tolerance'
    if (missing(`tolerance') | `tolerance' <= 0 | `maxiter' <= 0 | missing(`maxiter')) {
        di as err "xhdfe, rgpu: tolerance() and maxiter() must be positive"
        exit 198
    }
    if (`"`absorb'"' != "") {
        foreach name of local absorb {
            capture confirm name `name'
            if (_rc) {
                di as err "xhdfe, rgpu: absorb() takes names of resident numeric columns"
                exit 198
            }
        }
    }
    if ((`"`vce'"' != "") + (`"`cluster'"' != "") + ("`robust'" != "") > 1) {
        di as err "xhdfe, rgpu: specify one variance estimator"
        exit 198
    }
    if (`"`cluster'"' != "") local vce `"cluster `cluster'"'
    if ("`robust'" != "") local vce robust
    if (`"`vce'"' == "") local vce unadjusted
    gettoken rgpu_vce rgpu_clusters : vce, bind quotes
    local rgpu_clusters : list retokenize rgpu_clusters
    if (`automatic') {
        local rgpu_vce = lower("`rgpu_vce'")
        if (inlist("`rgpu_vce'", "cl", "clu", "clus", "clust", "cluste", "clustered")) local rgpu_vce cluster
        if (inlist("`rgpu_vce'", "homoskedastic", "classical")) local rgpu_vce unadjusted
        if ("`rgpu_vce'" == "hc1") local rgpu_vce robust
    }
    if ("`rgpu_vce'" == "ols") local rgpu_vce unadjusted
    if !(inlist(`"`rgpu_vce'"', "unadjusted", "robust", "cluster")) | ///
        (("`rgpu_vce'" == "cluster") != (`"`rgpu_clusters'"' != "")) {
        if (`automatic') {
            c_local rgpu_fallback "variance-estimator"
            c_local rgpu_fallback_detail "the requested variance estimator is outside the resident path"
            exit
        }
        di as err "xhdfe, rgpu supports vce(unadjusted), vce(robust), and vce(cluster varname)"
        exit 198
    }
    if (`"`rgpu_clusters'"' != "") {
        if (substr("`rgpu_clusters'", 1, 2) == "c.") local rgpu_clusters = substr("`rgpu_clusters'", 3, .)
        local nclusters : word count `rgpu_clusters'
        capture confirm name `rgpu_clusters'
        if (_rc | `nclusters' != 1 | (`automatic' & strpos(`"`rgpu_clusters'"', ","))) {
            if (`automatic') {
                c_local rgpu_fallback "cluster-specification"
                c_local rgpu_fallback_detail "the resident estimator requires one plain numeric clustering variable"
                exit
            }
            di as err "xhdfe, rgpu supports one numeric clustering column"
            exit 198
        }
        if (`automatic') {
            capture unab cluster_name : `rgpu_clusters', min(1) max(1)
            if (_rc) {
                c_local rgpu_fallback "cluster-specification"
                c_local rgpu_fallback_detail "the clustering variable is absent or ambiguous in the current frame"
                exit
            }
            local rgpu_clusters `cluster_name'
        }
    }

    // The snapshot comparison runs on a team on the hosts qualified for
    // parallel Stata reads, the test of xhdfeupload's capture; elsewhere, and
    // with optsettings(parallel_read(off)), it stays serial.
    local rgpu_compare_threads 1
    if (c(os) == "Unix" & c(machine_type) == "PC (64-bit x86-64)" & c(edition_real) == "MP" & ///
        c(stata_version) == 19.5 & c(born_date) == "04 Nov 2026" & ///
        "`rt_parallel_read'" != "0" & c(processors) > 1) {
        local rgpu_compare_threads = c(processors)
    }
    tempname b V dof_table omit_reason binding_prog compare_prog cluster_diag
    tempvar sample rgpu_selection
    _xhdfe_rgpu_load
    python: import xhdfe_rgpu_bridge; xhdfe_rgpu_bridge.estimate()
    if ("`rgpu_rc'" != "") exit `rgpu_rc'
    if ("`rgpu_fallback'" != "") {
        c_local rgpu_fallback "`rgpu_fallback'"
        c_local rgpu_fallback_detail "`rgpu_fallback_detail'"
        exit
    }

    gettoken depvar indepvars : rgpu_names
    matrix colnames `b' = `rgpu_coef_names'
    matrix rownames `V' = `rgpu_coef_names'
    matrix colnames `V' = `rgpu_coef_names'
    local posting_sample
    if ("`nosample'" == "") local posting_sample "esample(`sample')"
    ereturn post `b' `V', `posting_sample' obs(`rgpu_N') dof(`rgpu_df_r') depname(`depvar') buildfvinfo
    ereturn local cmd xhdfe
    ereturn local cmdline `"xhdfe `rgpu_cmdline'"'
    ereturn local title "HDFE Linear regression"
    ereturn local depvar `depvar'
    ereturn local indepvars `indepvars'
    ereturn local absorb `absorb'
    ereturn local absvars `absorb'
    ereturn local extended_absvars `absorb'
    ereturn local dofmethod all
    ereturn local model ols
    ereturn local predict xhdfe_rgpu_post
    ereturn local estat_cmd xhdfe_rgpu_post
    ereturn local marginsnotok _ALL
    ereturn local gpu_backend cuda
    ereturn local gpu_backend_requested cuda
    ereturn local gpu_status used
    ereturn local gpu_device `"`rgpu_device'"'
    ereturn local tolerance_mode reghdfe-comparable
    ereturn local rgpu_version `rgpu_version'
    ereturn local rgpu_provider `rgpu_provider'
    ereturn local rgpu_absorption_method `rgpu_absorption_method'
    ereturn local rgpu_sample_binding `rgpu_sample_binding'
    ereturn scalar rgpu = 1
    ereturn scalar gpu_used = 1
    ereturn scalar gpu_attempted = 1
    ereturn scalar report_constant = ("`noconstant'" == "")
    ereturn scalar drop_singletons = ("`keepsingletons'" == "")

    foreach stat of local rgpu_stats {
        gettoken value rgpu_values : rgpu_values
        ereturn scalar `stat' = `value'
    }
    ereturn scalar ic = e(iterations)
    ereturn scalar gpu_absorption_converged = e(converged)
    ereturn scalar gpu_absorption_iterations = e(iterations)
    ereturn scalar df_a_initial = e(df_a_levels)
    if ("`rgpu_vce'" == "unadjusted") ereturn local vce ols
    else {
        ereturn local vce `rgpu_vce'
        ereturn local vcetype Robust
    }
    if ("`rgpu_vce'" == "cluster") {
        ereturn local clustvar `rgpu_clusters'
        ereturn scalar N_clustervars = 1
        ereturn scalar N_clust1 = e(N_clust)
        if (`automatic') {
            matrix `cluster_diag' = (e(N_clust))
            matrix rownames `cluster_diag' = `rgpu_clusters'
            ereturn matrix cluster_diag = `cluster_diag'
        }
    }
    local dof_rows `absorb'
    if ("`rgpu_has_dof_table'" == "" & "`noconstant'" == "") {
        matrix `dof_table' = (1, 0, 1, 0, 0)
        local dof_rows _cons
        ereturn scalar N_hdfe = 1
    }
    if ("`dof_rows'" != "") {
        matrix rownames `dof_table' = `dof_rows'
        matrix colnames `dof_table' = Categories Redundant "Num Coefs" "Inexact?" "Nested?"
        ereturn matrix dof_table = `dof_table'
        ereturn local dof_labels `dof_rows'
    }
    ereturn scalar N_hdfe_extended = e(N_hdfe)
    if ("`rgpu_has_omissions'" != "") {
        matrix rownames `omit_reason' = `rgpu_coef_names'
        if (`automatic') matrix colnames `omit_reason' = reason
        ereturn matrix omit_reason = `omit_reason'
    }
    if (`automatic') {
        ereturn local upload_route resident
        ereturn local predict xhdfe_p
        ereturn local estat_cmd xhdfe_estat
        ereturn local footnote xhdfe__footnote
        ereturn local marginsnotok "Residuals SCore"
        ereturn local dofmethod "pairwise clusters continuous"
        ereturn local absorb_labels `absorb'
        ereturn scalar gpu_status_code = 1
        ereturn scalar saturated = 0
        ereturn local saturation_basis design_df
        if ("`nowarn'" != "") ereturn local nowarn nowarn
        ereturn scalar ll = .
        ereturn scalar ll_0 = .
        if (e(rss) > 0 & e(tss_within) > 0 & !missing(e(rss), e(tss_within))) {
            ereturn scalar ll   = -0.5 * (e(N)*ln(2*_pi) + e(N)*ln(e(rss)/e(N)) + e(N))
            ereturn scalar ll_0 = -0.5 * (e(N)*ln(2*_pi) + e(N)*ln(e(tss_within)/e(N)) + e(N))
        }
    }
    local display , level(`level') `noheader' `notable' `nofootnote' `noci' `nopvalues'
    local display `"`display' `abbrev' `noabbrev' `cnsreport' `nocnsreport' `fullcnsreport' `noallbaselevels' `nobaselevels' `coding' `versus' `compare' `markdown' `citype'"'
    local display `"`display' `noomitted' `noempty' `baselevels' `allbaselevels' `vsquish' `nolstretch' `nofvlabel'"'
    foreach fmt in cformat pformat sformat {
        if (`"``fmt''"' != "") local display `"`display' `fmt'(``fmt'')"'
    }
    if (`automatic' & "`fvwrap'" != "" & real("`fvwrap'") > 0) local display `"`display' fvwrap(`fvwrap')"'
    c_local rgpu_display `"`display'"'
    c_local rgpu_optline `"`rgpu_optline'"'
    c_local rgpu_backend_source `rgpu_backend_source'
    c_local rgpu_backend_setting "`rgpu_backend_setting'"
    if ("`timeit'" != "") {
        di as txt "Resident GPU fit, including inference: " as res %10.4f e(rgpu_fit_seconds) as txt " s"
        di as txt "Estimation-sample validation and marker: " as res %10.4f e(rgpu_sample_seconds) as txt " s"
    }
end

program define _xhdfe_rgpu_backend
    version 16.0
    args automatic dedicated configured configured_source
    local dedicated = lower(strtrim("`dedicated'"))
    local legacy = lower(strtrim(`"$XHDFE_GPU_BACKEND"'))
    local backend cuda
    local source = cond(`automatic', 4, 1)
    local setting
    if ("`configured_source'" != "") local setting not_read
    if ("`dedicated'" != "") {
        local backend "`dedicated'"
        local source 1
        if ("`configured_source'" != "") local setting overridden
    }
    else if (!`automatic') {
        if ("`configured_source'" == "1" & inlist("`configured'", "cpu", "metal")) {
            di as err "xhdfe, rgpu conflicts with optsettings(gpu_backend(`configured'))"
            exit 198
        }
        if (inlist("`configured'", "cpu", "metal", "cuda")) local setting overridden
    }
    else if (inlist("`configured_source'", "1", "2")) {
        local backend "`configured'"
        local source "`configured_source'"
        local setting used
    }
    else if (inlist("`legacy'", "cpu", "cuda", "metal")) {
        local backend "`legacy'"
        local source 2
        if ("`configured_source'" != "") local setting overridden
    }
    else if (inlist("`configured'", "cpu", "cuda", "metal")) {
        local backend "`configured'"
        local source "`configured_source'"
        local setting used
    }
    if (!`automatic' & "`backend'" != "cuda") {
        di as err "xhdfe, rgpu requires gpubackend(cuda) when a backend is specified"
        exit 198
    }
    c_local rgpu_backend "`backend'"
    c_local rgpu_backend_source "`source'"
    c_local rgpu_backend_setting "`setting'"
end

// Subprograms of xhdfe.ado are private to that file.
program define _xhdfe_rgpu_tolerance
    version 16.0
    gettoken initial 0 : 0
    // passthru loses the empty argument of tol(). Keep the original error.
    if ("`initial'" == "omitted") {
        syntax [, *]
        while (`"`options'"' != "") {
            gettoken token options : options, bind quotes
            if (regexm(`"`token'"', "^tol(erance|eranc|eran|era|er|e)?[(][)]$")) {
                di as err "option tolerance() incorrectly specified"
                exit 198
            }
        }
        local 0
    }
    if (strtrim(`"`0'"') == "") {
        // Preserve the text of the default in the first-stage options.
        syntax [, TOLerance(real 1e-8)]
        c_local tolerance `tolerance'
        exit
    }
    // Screen the text before any numeric conversion. In particular, Stata
    // can join digits across spaces and can evaluate names in an expression.
    local 0 `", `0'"'
    syntax [, TOLerance(string asis)]
    mata: _xhdfe_rgpu_unquote("", "tolerance")
    mata: st_local("argument", strtrim(st_local("tolerance")))
    if (!regexm(`"`argument'"', "^[0-9eEdD.*/^()+ -]+$") | regexm(`"`argument'"', "(^|[^0-9.])[eEdD]") | ///
        regexm(`"`argument'"', "[0-9.] +[0-9.eEdD]|[eEdD][+-]? +[0-9.+-]")) {
        di as err "tolerance() requires a number or a numerical expression"
        exit 198
    }

    // Keep this conversion in step with _xhdfe_tolerance in xhdfe.ado.
    local 0 ", tolerance(`argument')"
    capture syntax [, TOLerance(real 1e-8)]
    if (!_rc) {
        c_local tolerance `tolerance'
        exit
    }
    capture local value : display %24.16e (`argument')
    if (_rc) {
        di as err "tolerance() requires a number or a numerical expression"
        exit 198
    }
    local tolerance = strtrim("`value'")
    if (missing(real("`tolerance'")) | real("`tolerance'") <= 0) {
        di as err "tolerance() must evaluate to a positive number"
        exit 198
    }
    c_local tolerance `tolerance'
end

program define _xhdfe_rgpu_mark
    gettoken target 0 : 0
    capture noisily mark `target' `0'
    c_local rgpu_mark_rc `=_rc'
end

capture mata drop _xhdfe_rgpu_flags()
mata:
// As in _xhdfe_aliases(), only names outside quoted text and arguments count.
void _xhdfe_rgpu_flags(string scalar text)
{
    string scalar ch, name, separators
    real scalar pos, start, depth, simple, compound, size, nowarn, nocnsreport

    if (!strpos(strlower(text), "no")) return
    size = strlen(text)
    separators = " ,()" + char(9) + char(34) + char(96)
    depth = simple = compound = 0
    nowarn = nocnsreport = 0
    for (pos = 1; pos <= size; pos++) {
        ch = substr(text, pos, 1)
        if (simple) {
            if (ch == char(34)) simple = 0
            continue
        }
        if (ch == char(96) & substr(text, pos + 1, 1) == char(34)) {
            compound++
            pos++
            continue
        }
        if (compound) {
            if (ch == char(34) & substr(text, pos + 1, 1) == char(39)) {
                compound--
                pos++
            }
            continue
        }
        if (ch == char(34)) simple = 1
        else if (ch == "(") depth++
        else if (ch == ")" & depth) depth--
        else if (!depth & !strpos(separators, ch)) {
            start = pos
            while (pos <= size & !strpos(separators, substr(text, pos, 1))) pos++
            name = substr(text, start, pos - start)
            // Stata syntax can consume a second no form as the negation
            // of the first one. Only inspect complete, top-level names.
            name = strlower(name)
            if (name == "nowarn") nowarn++
            if (substr(name, 1, 6) == "nocnsr") nocnsreport++
            if (regexm(name, "^nono(reg|partial|warn|cnsr)") | nowarn > 1 | nocnsreport > 1) {
                errprintf("option %s not allowed\n", substr(text, start, pos - start))
                exit(198)
            }
            pos--
        }
    }
}
end

capture mata drop _xhdfe_rgpu_unquote()
mata:
// As _xhdfe_unquote() in xhdfe.ado, which says why; the functions of an ado-file are its own.
void _xhdfe_rgpu_unquote(string scalar words, string scalar whole)
{
    string rowvector names, parts
    string scalar text
    real scalar i, n

    n = cols(tokens(words))
    names = tokens(words), tokens(whole)
    for (i = 1; i <= cols(names); i++) {
        text = st_local(names[i])
        if (!strpos(text, char(34))) continue
        parts = tokens(text)
        if (i > n) {
            if (cols(parts) == 1) st_local(names[i], parts)
            continue
        }
        // Again for a second layer, a quoted text that holds quotes.
        text = invtokens(tokens(invtokens(parts)))
        if (strpos(text, char(34))) {
            errprintf("%s() has a quotation mark inside a word\n", names[i])
            exit(198)
        }
        st_local(names[i], text)
    }
}
end
