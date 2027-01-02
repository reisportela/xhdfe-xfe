*! version 1.10.3  02jan2027
*! AKM estimation + leave-out (KSS) variance decomposition on the xhdfe backend.
*! Default numerical semantics follow Saggio's LeaveOutTwoWay (Kline-Saggio-Soelvsten 2020);
*! identical compiled core as the Python py_hdfe_v11.akm_kss and R xhdfe_akm_kss.

program define xhdfeakm, rclass sortpreserve
    version 14.0
    syntax varname(numeric) [if] [in] [fweight], WORKer(varname numeric) FIRM(varname numeric) ///
        [ CONTROLs(varlist fv ts numeric) LEAVEOUTlevel(string) LEVerages(string)    ///
          DRAWS(integer 200) SEED(string asis) noPRUNE GENerate(name) REPLACE      ///
          THREADS(integer 0) EXACTMAXrows(integer 10000)                             ///
          DIRECTMAXfirms(integer 50000) CGTOL(real 1e-10) FWLTOL(real 1e-10) ///
          SE SENSIM(integer 1000) CI EIGTRACENSIM(integer 100) SIGMALOWess GPU  ///
          VERBose SIGMACentering(string) COMPATibility(string) ]

    // The XHDFE_* variables of the process act only on request (package I, 2.43.0), as in xfepout.
    local compatibility = lower(strtrim("`compatibility'"))
    if ("`compatibility'" == "") local compatibility "stata"
    if (!inlist("`compatibility'", "stata", "environment")) {
        di as err "option compatibility() must be stata or environment"
        exit 198
    }
    local runtime_environment = "`compatibility'" == "environment"

    local y `varlist'
    if ("`sigmacentering'" == "") local sigmacentering "leaveouttwoway"
    if ("`sigmacentering'" == "personyear") local sigmacentering "person_year"
    if (!inlist("`sigmacentering'", "leaveouttwoway", "person_year")) {
        di as err "sigmacentering() must be leaveouttwoway or personyear"
        exit 198
    }
    if ("`sigmacentering'" == "person_year" & "`sigmalowess'" != "") {
        di as err "sigmacentering(personyear) uses worker projection inference; sigmalowess is not supported"
        exit 198
    }
    if ("`sigmacentering'" == "person_year" & "`se'" != "") local ci "ci"
    // syntax's real type rounds large seeds before the bounds check.
    // syntax treats empty parentheses like omission. Inspect only top-level
    // options, without parsing the sample again or matching text inside quotes.
    if (`"`seed'"' == "" & strpos(lower(`"`0'"'), "seed")) {
        _parse comma model opts : 0
        while (`"`opts'"' != "") {
            gettoken opt opts : opts, parse(" ,") bind
            if (regexm(lower(`"`opt'"'), "^seed(\(\))?$")) {
                di as err "seed() requires a number"
                exit 198
            }
        }
    }
    if (`"`seed'"' == "") local seed 20260705
    capture confirm number `seed'
    if (_rc) {
        di as err "seed() must be an integer from 0 to less than 2^64"
        exit 198
    }
    if (`seed' < 0 | `seed' >= 2^64 | `seed' != floor(`seed')) {
        di as err "seed() must be an integer from 0 to less than 2^64"
        exit 198
    }
    // The plugin reads the text as typed: without blanks, and with e for the d that Stata also takes in an exponent.
    local seed = subinstr(lower(strtrim("`seed'")), "d", "e", 1)
    // Worker projection uses neither the quadratic simulations nor the trace draws.
    if ("`sigmacentering'" == "leaveouttwoway") {
        if ("`se'`ci'" != "" & `sensim' < 2) {
            di as err "sensim() must be at least 2 with se or ci"
            exit 198
        }
        if ("`ci'" != "" & `eigtracensim' < 1) {
            di as err "eigtracensim() must be at least 1 with ci"
            exit 198
        }
    }
    if (`threads' < 0) {
        di as err "threads() must be nonnegative"
        exit 198
    }
    // Read the weight expression once, while caller results are still available.
    // Let mark validate the stored weights and exclude zeros and missings.
    local has_fweight = ("`weight'" != "")
    if (`has_fweight') {
        tempvar selected fwvar touse
        mark `selected' `if' `in'
        quietly gen double `fwvar' `exp' if `selected'
        mark `touse' if `selected' [`weight'=`fwvar']
        markout `touse' `varlist'
        drop `selected'
    }
    else marksample touse
    markout `touse' `worker' `firm'
    // Factor wildcards can expand to the private sort index. Keep all
    // caller columns, including temporary variables with the same prefix.
    if ("`_sortindex'" != "" & strpos("`controls'", "`_sortindex'")) {
        local user_controls
        foreach term of local controls {
            if (!regexm("`term'", "(^|[.#])`_sortindex'($|#)")) local user_controls `user_controls' `term'
        }
        if ("`user_controls'" == "") error 111
        local controls `user_controls'
    }
    // controls() may contain factor / time-series terms (e.g. i.year). Expand
    // them to numeric columns for the plugin (base/omitted levels dropped, as
    // manual dummies would) and keep the expanded names for the e(b) labels.
    local control_disp "`controls'"
    local control_vars "`controls'"
    if ("`controls'" != "") {
        quietly fvexpand `controls' if `touse'
        local control_disp "`r(varlist)'"
        quietly fvrevar `controls' if `touse', substitute
        local control_vars "`r(varlist)'"
        // The rows in which the levels of the factors were found, before a missing control takes some of them out.
        if ("`control_disp'" != "`controls'") {
            tempvar expanded
            quietly gen byte `expanded' = `touse'
        }
        markout `touse' `control_vars'
    }
    // Worker/firm ids are passed to the plugin as int32 (it relabels them to
    // dense indices internally). Only nonnegative int32 codes pass through.
    // Group all other labels by exact value to preserve the worker-firm graph.
    local worker_use "`worker'"
    local firm_use "`firm'"
    local id_recoded 0
    foreach part in worker firm {
        local src "`worker'"
        if ("`part'" == "firm") local src "`firm'"
        quietly summarize `src' if `touse', meanonly
        local need = (r(N) > 0 & (r(min) < 0 | r(max) > 2147483647))
        if (!`need') {
            quietly count if `touse' & `src' != floor(`src')
            local need = (r(N) > 0)
        }
        if (`need') {
            tempvar idc_`part'
            quietly egen long `idc_`part'' = group(`src') if `touse'
            local `part'_use "`idc_`part''"
            local id_recoded 1
        }
    }
    if (`id_recoded') {
        di as txt "note: negative, non-integer or out-of-range worker/firm ids recoded by exact value"
    }
    if (`has_fweight') {
        if ("`se'`ci'" != "" | inlist("`leaveoutlevel'", "obs", "observation")) {
            di as err "fweights are supported for the match-level point decomposition only (expand the data for se/ci/obs; identical results)"
            exit 198
        }
    }
    quietly count if `touse'
    if (r(N) == 0) {
        error 2000
    }

    if ("`leaveoutlevel'" == "") local leaveoutlevel "match"
    if (!inlist("`leaveoutlevel'", "match", "matches", "obs", "observation")) {
        di as err "leaveoutlevel() must be match or obs"
        exit 198
    }
    if ("`leverages'" == "") local leverages "auto"
    if (!inlist("`leverages'", "auto", "exact", "jla")) {
        di as err "leverages() must be auto, exact or jla"
        exit 198
    }
    local do_prune = cond("`prune'" == "noprune", 0, 1)
    local ncontrols : word count `control_vars'

    local store_effects 0
    if ("`generate'" != "") {
        local store_effects 1
        foreach suff in alpha psi keep {
            confirm name `generate'_`suff'
            capture confirm new variable `generate'_`suff'
            if (_rc & "`replace'" == "") {
                di as err "variable `generate'_`suff' already exists (use replace)"
                exit 110
            }
        }
        if ("`replace'" != "") {
            local timevar : char _dta[_TStvar]
            if ("`timevar'" == "") local timevar : char _dta[tis]
            local panelvar : char _dta[_TSpanel]
            if ("`panelvar'" == "") local panelvar : char _dta[iis]
            local inputs `varlist' `worker' `firm' `timevar' `panelvar'
            // Resolve abbreviated variable names in if and weight expressions.
            // Skip quoted text, result references, scalar names and function names.
            local terms = ustrregexra(`"`if' `exp'"', `""[^"]*""', " ")
            // Extended missings are constants, unlike the suffix of L.a.
            local terms = ustrregexra(`"`terms'"', "(?<![\p{L}\p{N}_.\)])\.[a-z](?![\p{L}\p{N}_])", " ")
            local terms = ustrregexra(`"`terms'"', "(?<![\p{L}\p{N}_])(_b|_se)\s*\[[^\[\]]*\]", " ")
            local terms = ustrregexra(`"`terms'"', "(?i)\b(r|e|s|c|scalar)\s*\([^()]*\)", " ")
            local terms = ustrregexra(`"`terms'"', "[\p{L}_][\p{L}\p{N}_]*\s*\(", " (")
            local terms = ustrregexra(`"`terms'"', "[^\p{L}\p{N}_]+", " ")
            foreach term of local terms {
                capture unab source : `term', max(1)
                if (!_rc) local inputs `inputs' `source'
            }
            if ("`controls'" != "") {
                quietly fvrevar `controls', list
                local inputs `inputs' `r(varlist)'
            }
            foreach suff in alpha psi keep {
                local target `generate'_`suff'
                if (`: list target in inputs') {
                    di as err "generate() output `target' is an input variable"
                    exit 198
                }
                capture confirm variable `target', exact
                if (!_rc) {
                    tempvar old_`suff'
                    local oldnames `oldnames' `target'
                    local backups `backups' `old_`suff''
                }
            }
        }
    }

    tempvar keepvar effalpha effpsi
    local effect_vars ""
    if (`store_effects') {
        quietly gen double `effalpha' = . if `touse'
        quietly gen double `effpsi' = . if `touse'
        local effect_vars "`effalpha' `effpsi'"
    }
    quietly gen byte `keepvar' = . if `touse'
    tempname bmat
    if (`ncontrols' > 0) {
        matrix `bmat' = J(1, `ncontrols', .)
    }

    // Assemble the packed plugin config (task=akm_kss selects the AKM branch).
    local cfg "cfg=task=akm_kss;ncontrols=`ncontrols';store_effects=`store_effects';has_fweight=`has_fweight';"
    local cfg "`cfg'leave_out_level=`leaveoutlevel';leverages=`leverages';"
    local cfg "`cfg'sigma_centering=`sigmacentering';"
    local cfg "`cfg'jla_draws=`draws';seed=`seed';prune=`do_prune';"
    local cfg "`cfg'exact_max_rows=`exactmaxrows';direct_max_firms=`directmaxfirms';"
    if ("`ci'" != "") {
        local se "se"
    }
    if ("`se'" != "") {
        local cfg "`cfg'compute_se=1;se_nsim=`sensim';"
    }
    if ("`ci'" != "") {
        local cfg "`cfg'eigen_diagnostics=1;eig_trace_nsim=`eigtracensim';"
    }
    if ("`sigmalowess'" != "") {
        local cfg "`cfg'se_sigma_lowess=1;"
    }
    if ("`gpu'" != "") {
        local cfg "`cfg'use_gpu=1;"
    }
    if ("`verbose'" != "") {
        local cfg "`cfg'verbose=1;"
    }
    local cfg "`cfg'cg_tol=`cgtol';fwl_tol=`fwltol';num_threads=`threads';"
    local cfg "`cfg'runtime_environment=`runtime_environment';"
    if (`ncontrols' > 0) {
        local cfg "`cfg'b=`bmat';"
    }

    // Bind the plugin to the same directory as the active xhdfe.ado (shared
    // binary with the xhdfe command; same stale-path guards).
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
        di as err "xhdfe.plugin not found next to xhdfe.ado; rebuild the plugin in `plugin_path'"
        exit _rc
    }
    local plugin_prog "__xhdfe_plugin_dispatch"
    if ("$XHDFE_PLUGIN_PATH_INTERNAL" != "" & "$XHDFE_PLUGIN_PATH_INTERNAL" != "`plugin_path'") {
        di as err "xhdfeakm: the active session is still bound to an older xhdfe.plugin path"
        di as err "xhdfeakm: restart Stata to use the current one (discard does not unload the plugin)"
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
            di as err "xhdfeakm: the plugin loaded in this session does not support compatibility()"
            di as err "xhdfeakm: restart Stata to load the plugin installed with this ado (discard does not unload the plugin)"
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
            di as err "xhdfeakm: xhdfe.plugin and xhdfeakm.ado are not of the same revision"
            di as err "xhdfeakm: restart Stata; if this message returns, install xhdfe again or rebuild the plugin"
            exit 498
        }
        global XHDFE_PLUGIN_REVISION_INTERNAL `"20270102 `plugin_path'"'
    }

    local fw_var ""
    if (`has_fweight') {
        local fw_var "`fwvar'"
    }
    if ("`verbose'" != "") {
        di as txt "[xhdfeakm] live progress enabled; entering the C++ backend"
    }
    local smap "gpu_requested gpu_used gpu_status_code fwl_gpu_attempted fwl_gpu_used fwl_gpu_fallback fwl_gpu_status_code fwl_iterations fwl_abs_residual_rel fwl_precision_certified plugin_var_alpha plugin_var_psi plugin_cov agsu_var_alpha agsu_var_psi agsu_cov kss_var_alpha kss_var_psi kss_cov var_y sigma2_ho n_obs n_obs_input n_obs_connected n_workers n_firms n_matches n_movers n_stayers n_rows max_pii mean_pii leverages_exact solver_direct threads_requested threads_effective solver_threads_effective fwl_threads_effective fwl_threads_used solver_threads_used threads_used thread_capacity openmp_enabled thread_limit_code jla_draws seed solver_iterations converged"
    if ("`se'" != "") {
        local smap `smap' se_var_psi se_cov se_var_alpha theta_var_psi theta_cov theta_var_alpha
    }
    if ("`ci'" != "") {
        foreach comp in psi cov alpha {
            foreach nm in lambda1 eigshare1 lindeberg gammasq fstat theta1 ci_lb ci_ub curvature {
                local smap `smap' `nm'_`comp'
            }
        }
    }
    if ("`sigmacentering'" == "person_year" & "`se'" != "") {
        foreach nm in dimension rank clusters max_cluster controls degree critical factor ///
            max_trace max_leverage cov_condition solver_gap bread_reused threads_used workers_active {
            local smap `smap' proj_`nm'
        }
        foreach comp in psi cov {
            foreach nm in nonlinear correction zero_gradient {
                local smap `smap' proj_`nm'_`comp'
            }
        }
    }
    local plugin_scalars `smap' workers_active fwl_workers_active solver_workers_active ///
        samp_threads_req samp_threads_eff samp_threads_used samp_workers_active ///
        samp_thread_capacity samp_openmp_enabled samp_thread_limit_code
    // The plugin writes fixed scalar names. Protect even string scalars and
    // restore them on failure or Break as well as on success.
    foreach name of local plugin_scalars {
        capture confirm scalar __xakm_`name'
        if (!_rc) {
            tempname saved_`name'
            scalar `saved_`name'' = scalar(__xakm_`name')
        }
    }
    nobreak {
        capture noisily break {
            plugin call `plugin_prog' `y' `worker_use' `firm_use' `fw_var' `control_vars' ///
                `effect_vars' `keepvar' if `touse', "`cfg'"
            if ("`xakm_sigma_centering'" != "`sigmacentering'") {
                di as err "xhdfeakm: the loaded plugin does not confirm the requested sigma centring; rebuild or update the matching plugin"
                error 498
            }
            foreach name of local smap {
                return scalar `name' = scalar(__xakm_`name')
            }
            return scalar parallel_workers_active = scalar(__xakm_workers_active)
            return scalar fwl_parallel_workers_active = scalar(__xakm_fwl_workers_active)
            return scalar solver_parallel_workers_active = scalar(__xakm_solver_workers_active)
            return scalar sample_threads_requested = scalar(__xakm_samp_threads_req)
            return scalar sample_threads_effective = scalar(__xakm_samp_threads_eff)
            return scalar sample_threads_used = scalar(__xakm_samp_threads_used)
            return scalar sample_parallel_workers_active = scalar(__xakm_samp_workers_active)
            return scalar sample_thread_capacity = scalar(__xakm_samp_thread_capacity)
            return scalar sample_openmp_enabled = scalar(__xakm_samp_openmp_enabled)
            return scalar sample_thread_limit_code = scalar(__xakm_samp_thread_limit_code)
        }
        local rc = _rc
        foreach name of local plugin_scalars {
            if ("`saved_`name''" != "") scalar __xakm_`name' = scalar(`saved_`name'')
            else capture scalar drop __xakm_`name'
        }
    }
    if (`rc') {
        return clear
        exit `rc'
    }

    // A reporting or publication error must not leave partial results in r().
    local output = cond(c(noisily), "noisily", "quietly")
    capture `output' {
        return local thread_limit_reason "`xakm_thread_limit_reason'"
        return local sample_thread_limit_reason "`xakm_samp_limit_reason'"
        return local gpu_backend "`xakm_gpu_backend'"
        return local gpu_status "`xakm_gpu_status'"
        return local fwl_gpu_status "`xakm_fwl_gpu_status'"
        if ("`sigmacentering'" == "person_year" & "`se'" != "") {
            if ("`xakm_inference_method'" != "worker_projection") {
                di as err "the loaded plugin does not confirm worker projection inference; load the matching release"
                error 198
            }
            return local inference_method "worker_projection"
            return local inference_cluster "worker"
            return local inference_backend "cpu"
            return local se_method "regular_delta"
        }
        // Derived summary per estimator table (pytwoway-style): correlation of
        // effects, var(alpha+psi) and the shares of var(y) explained.
        foreach est in plugin agsu kss {
            local va = return(`est'_var_alpha)
            local vp = return(`est'_var_psi)
            local cv = return(`est'_cov)
            return scalar `est'_corr = cond(`va'>0 & `va'<. & `vp'>0 & `vp'<., ///
                (`cv'/sqrt(max(`va',`vp')))/sqrt(min(`va',`vp')), .)
            return scalar `est'_var_sum = `va' + `vp' + 2 * `cv'
            if (return(var_y) > 0) {
                return scalar `est'_share_alpha = `va' / return(var_y)
                return scalar `est'_share_psi = `vp' / return(var_y)
                return scalar `est'_share_2cov = 2 * `cv' / return(var_y)
            }
        }
        return local leave_out_level "`leaveoutlevel'"
        return local sigma_centering "`xakm_sigma_centering'"
        return local compatibility "`compatibility'"
        return local cmd "xhdfeakm"
        if (`ncontrols' > 0) {
            if (`: word count `control_disp'' == `ncontrols') {
                matrix colnames `bmat' = `control_disp'
                // A level of a factor can have no row among those that the decomposition uses.
                local rows_left 0
                if ("`expanded'" != "" & !matmissing(`bmat')) {
                    quietly count if `expanded' & `keepvar' != 1
                    local rows_left = r(N)
                }
                if (`rows_left') {
                    // The note gives the numbers of the omitted columns in the vector as it was estimated.
                    local listed "control column\(s\) ([0-9,]+)"
                    local omitted ""
                    if (regexm("`xakm_notes'", "`listed'")) local omitted = regexs(1)
                    // The results stand whatever happens to the names.
                    capture _xhdfeakm_used_levels, b(`bmat') expanded(`expanded') keep(`keepvar') controls(`controls') ///
                        terms(`control_disp') omitted(`omitted')
                    if (_rc == 1) error 1
                    if (_rc) di as err "warning: r(b) lists factor levels that have no row among those used"
                    else if (r(changed)) {
                        if ("`r(omitted)'" != "") local xakm_notes = regexr("`xakm_notes'", "`listed'", "control column(s) `r(omitted)'")
                        else local xakm_notes = regexr("`xakm_notes'", "warning: `listed' omitted after FWL because of collinearity; their reported coefficients are zero[.] ", "")
                    }
                }
            }
            else {
                matrix colnames `bmat' = `control_vars'
            }
            return matrix b = `bmat'
        }
        if ("`xakm_notes'" != "") {
            return local notes "`xakm_notes'"
        }

        // Display.
        di as txt ""
        di as txt "AKM + leave-out (KSS) variance decomposition" as res "  (xhdfe backend)"
        di as txt "Leave-out sample: " as res return(n_obs) as txt " obs, " ///
            as res return(n_workers) as txt " workers (" as res return(n_movers) ///
            as txt " movers), " as res return(n_firms) as txt " firms, " ///
            as res return(n_matches) as txt " matches"
        di as txt "{hline 64}"
        di as txt %-14s "estimator" %16s "var(alpha)" %16s "var(psi)" %16s "cov(a,psi)"
        di as txt "{hline 64}"
        di as txt %-14s "plug-in" as res %16.6f return(plugin_var_alpha) %16.6f return(plugin_var_psi) %16.6f return(plugin_cov)
        di as txt %-14s "AGSU (ho)" as res %16.6f return(agsu_var_alpha) %16.6f return(agsu_var_psi) %16.6f return(agsu_cov)
        di as txt %-14s "KSS (he)" as res %16.6f return(kss_var_alpha) %16.6f return(kss_var_psi) %16.6f return(kss_cov)
        if ("`se'" != "") {
            local se_label "  (SE)"
            if ("`sigmacentering'" == "person_year") local se_label "  (delta SE)"
            di as txt %-14s "`se_label'" as res %16.6f return(se_var_alpha) %16.6f return(se_var_psi) %16.6f return(se_cov)
        }
        if ("`ci'" != "") {
            local ci_a = "[" + strofreal(return(ci_lb_alpha), "%8.4f") + "," + strofreal(return(ci_ub_alpha), "%8.4f") + "]"
            local ci_p = "[" + strofreal(return(ci_lb_psi), "%8.4f") + "," + strofreal(return(ci_ub_psi), "%8.4f") + "]"
            local ci_c = "[" + strofreal(return(ci_lb_cov), "%8.4f") + "," + strofreal(return(ci_ub_cov), "%8.4f") + "]"
            local ci_label "  AM 95% CI"
            if ("`sigmacentering'" == "person_year") local ci_label "  joint 95% CI"
            di as txt %-14s "`ci_label'" as res %16s "`ci_a'" %16s "`ci_p'" %16s "`ci_c'"
        }
        di as txt "{hline 64}"
        di as txt "KSS: corr(a,psi) = " as res %7.4f return(kss_corr) ///
            as txt "  var(a+psi) = " as res %9.6f return(kss_var_sum) ///
            as txt "  shares of var(y): a " as res %5.3f return(kss_share_alpha) ///
            as txt " psi " as res %5.3f return(kss_share_psi) ///
            as txt " 2cov " as res %6.3f return(kss_share_2cov)
        local levtxt = cond(return(leverages_exact) == 1, "exact", "JLA (" + string(return(jla_draws)) + " draws, seed " + string(return(seed), "%12.0f") + ")")
        di as txt "var(y) = " as res %-12.6f return(var_y) as txt "  leverages: " as res "`levtxt'"
        if (return(converged) != 1) {
            di as err "warning: the AKM/KSS computation did not fully converge; results may be unreliable"
            if ("`xakm_notes'" != "") {
                di as err "  details: `xakm_notes'"
            }
        }
        else if (strpos(lower("`xakm_notes'"), "warning:") > 0) {
            di as err "`xakm_notes'"
        }
        if (`store_effects') {
            // Publish all three outputs together, after every fallible step.
            label variable `effalpha' "AKM worker effect (leave-out sample)"
            label variable `effpsi' "AKM firm effect (psi, person-year mean 0)"
            label variable `keepvar' "leave-out connected sample flag"
            quietly rename (`oldnames' `effalpha' `effpsi' `keepvar') ///
                (`backups' `generate'_alpha `generate'_psi `generate'_keep)
        }
    }
    local rc = _rc
    if (`rc') {
        return clear
        exit `rc'
    }
end

// The columns of r(b) are those that Stata lists for controls() on the rows that the decomposition uses: a level found only in
// other rows leaves with its column, which was zero, and a base asked for by number, as in ib1., stays without rows. The
// coefficients stand, because the effects and the variance components were computed with them. When the base has no rows, the
// column that the control step left out has the mark of an omitted one. omitted() has the numbers of the omitted columns, and
// r(omitted) the new ones; r(changed) is 0 when every level has rows.
program define _xhdfeakm_used_levels, rclass
    version 14.0
    syntax, B(name) EXPANDED(varname) KEEP(varname) CONTROLS(string) TERMS(string) [OMITTED(string)]
    return scalar changed = 0
    // ib(#4). is the fourth level found, and there can be fewer now. The base of this list is not read.
    local list = ustrregexra("`controls'", "b\(#[0-9]+\)", "b(first)")
    quietly fvexpand `list' if `keep' == 1
    local used "`r(varlist)'"
    mata: _xhdfeakm_compare()
    foreach part of local bases {
        if (`left') continue, break
        gettoken level variable : part, parse("|")
        local variable = substr("`variable'", 2, .)
        quietly count if `keep' == 1 & `variable' == `level'
        if (r(N) > 0) continue
        quietly count if `expanded' & `variable' == `level'
        local left = r(N) > 0
    }
    if (!`left') exit
    tempname kept
    mata: _xhdfeakm_rename("`b'", "`kept'")
    matrix colnames `kept' = `names'
    matrix `b' = `kept'
    return local omitted "`omitted'"
    return scalar changed = 1
end

capture mata drop _xhdfeakm_keys()
capture mata drop _xhdfeakm_compare()
capture mata drop _xhdfeakm_rename()
mata:
// The names of columns without the marks of base and omission.
string rowvector _xhdfeakm_keys(string rowvector names)
{
    return(ustrregexra(ustrregexra(names, "(^|#)([0-9]+)[bno]+", "$1$2"), "(^|#)(c?)o([LFDS][LFDS0-9]*)?[.]", "$1$2$3."))
}

// left is 1 when a term is missing from the list of the rows used, or lost its rows and stays because it was written by hand
// (3.h is 3o.h there). bases has the levels marked as bases in that list, as level|variable.
void _xhdfeakm_compare()
{
    string rowvector terms, used, parts
    real scalar left

    terms = tokens(st_local("terms"))
    used = tokens(st_local("used"))
    left = cols(used) != cols(terms)
    if (!left) {
        if (_xhdfeakm_keys(terms) != _xhdfeakm_keys(used)) _error(3498, "the terms of the two lists differ")
        left = any(ustrregexm(used, "(^|#)[0-9]+o") :& !ustrregexm(used, "(^|#)[0-9]+b[^n]") :& !ustrregexm(terms, "(^|#)[0-9]+o"))
    }
    parts = tokens(subinstr(st_local("used"), "#", " "))
    parts = select(parts, ustrregexm(parts, "^[0-9]+b[^n]"))
    if (cols(parts)) {
        parts = uniqrows(parts')'
        parts = ustrregexra(ustrregexra(parts, "^([0-9]+)b[.]", "$1|"), "^([0-9]+)b", "$1|")
    }
    st_local("bases", invtokens(parts))
    st_local("left", strofreal(left))
}

// The columns in the list of the rows used, with their values and names. Those in omitted take the mark.
void _xhdfeakm_rename(string scalar from, string scalar to)
{
    string rowvector terms, used, names, parts
    real rowvector column, omitted, listed
    real scalar i, j, next

    names = tokens(st_local("terms"))
    terms = _xhdfeakm_keys(names)
    used = _xhdfeakm_keys(tokens(st_local("used")))
    column = J(1, cols(used), 0)
    next = 1
    for (i = 1; i <= cols(terms) & next <= cols(used); i++) {
        if (terms[i] == used[next]) column[next++] = i
    }
    if (next <= cols(used)) _error(3498, "a term of the rows used is not in the expansion")

    omitted = J(1, cols(terms), 0)
    listed = strtoreal(tokens(subinstr(st_local("omitted"), ",", " ")))
    if (cols(listed)) omitted[listed] = J(1, cols(listed), 1)
    omitted = omitted[column]
    names = names[column]
    for (j = 1; j <= cols(names); j++) {
        if (!omitted[j]) continue
        parts = tokens(names[j], "#")
        for (i = 1; i <= cols(parts); i++) {
            // The separator, a base and what is already marked stay as they are.
            if (parts[i] == "#" | ustrregexm(parts[i], "^[0-9]+(b[^n]|bno|o)|^c?o[LFDS0-9]*[.]")) continue
            if (ustrregexm(parts[i], "^[0-9]")) parts[i] = ustrregexra(parts[i], "^([0-9]+)(bn)?", "$1o")
            else if (ustrregexm(parts[i], "^c?[LFDS0-9]*[.]")) parts[i] = ustrregexra(parts[i], "^(c?)", "$1o")
            else parts[i] = "o." + parts[i]
        }
        names[j] = invtokens(parts, "")
    }
    st_matrix(to, st_matrix(from)[column])
    st_local("names", invtokens(names))
    column = select(1..cols(omitted), omitted)
    st_local("omitted", cols(column) ? invtokens(strofreal(column, "%12.0f"), ",") : "")
}
end
