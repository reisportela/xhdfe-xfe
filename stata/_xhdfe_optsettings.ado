*! version 2.47.0 31dec2026
program define _xhdfe_optsettings
    version 16.0
    args fit_settings query
    if ("`query'" == "catalogue") {
        mata: _xhdfe_runtime_show_catalogue()
        exit
    }
    local session_settings : copy global XHDFE_OPTSETTINGS
    local rt_mode stata
    local rt_payload
    local rt_bytes 0
    local rt_requested
    local rt_origins
    local rt_firststage
    local rt_keys gpu_backend sortpreserve parallel_read profile_cpu ///
        reduced_pcg reduced_pcg_cuda reduced_pcg_joint reduced_pcg_joint_cuda reduced_pcg_split ///
        reduced_pcg_runs ready_resident_test original_normal_tiled cuda_slope_cg_accept slope_solver ///
        reduced_pcg_apply_fine parallel_read_pretouch experiment_slope_schur ///
        experiment_slope_network experiment_slope_direct rgpu_projection_cache rgpu_project_once ///
        rcpu_structure rcpu_projection rcpu_subsets
    if ("`query'" == "firststage") {
        mata: _xhdfe_runtime_prepare(1)
        mata: _xhdfe_runtime_views()
    }
    else if (`"`fit_settings'`session_settings'"' != "") {
        mata: _xhdfe_runtime_prepare()
        foreach runtime_key of local rt_environment_keys {
            local runtime_value : environment XHDFE_`runtime_key'
            if (`"`runtime_value'"' != "") mata: _xhdfe_runtime_import()
        }
        mata: _xhdfe_runtime_views()
    }
    foreach field in mode payload bytes requested origins firststage {
        c_local rt_`field' `"`rt_`field''"'
    }
    foreach key of local rt_keys {
        c_local rt_`key' `"`rt_`key''"'
        c_local rt_src_`key' "`rt_src_`key''"
    }
end

mata:
string matrix _xhdfe_runtime_registry()
{
    string matrix spec
    spec = (
        "absorb_input_copy", "switch" \
        "absorption_cache", "path" \
        "absorption_cache_mode", "mode:off auto read write" \
        "accel_guard_always", "switch" \
        "accel_occ", "nonnegative" \
        "auto_2fe_shape", "switch" \
        "auto_cg_dom_share", "real:0 1" \
        "auto_early_routing", "switch" \
        "auto_mlsmr_default_4fe_max_rows", "integer:1 2147483647" \
        "auto_mlsmr_default_max_fes", "integer:1 2147483647" \
        "auto_mlsmr_fast_min_fes", "integer:1 2147483647" \
        "auto_mlsmr_fast_min_rhs", "integer:1 2147483647" \
        "auto_mlsmr_fast_min_rows", "integer:1 2147483647" \
        "auto_mlsmr_fast_rho_max", "real:0 1" \
        "auto_mlsmr_fast_rho_min", "real:0 1" \
        "auto_mlsmr_full_probe", "switch" \
        "auto_mlsmr_min_levels", "integer:1 2147483647" \
        "auto_mlsmr_min_rhs", "integer:1 2147483647" \
        "auto_mlsmr_min_rows", "integer:1 2147483647" \
        "auto_mlsmr_parity_small_n_min_rhs", "integer:1 2147483647" )
    spec = spec \ (
        "auto_mlsmr_parity_small_n_rho_threshold", "real:0 1" \
        "auto_mlsmr_parity_small_n_rows", "integer:1 2147483647" \
        "auto_mlsmr_precision_rho_threshold", "real:0 1" \
        "auto_mlsmr_probe_rows", "integer:1 2147483647" \
        "auto_mlsmr_probe_sweeps", "integer:1 2147483647" \
        "auto_mlsmr_rho_threshold", "real:0 1" \
        "auto_routing_retry", "switch" \
        "auto_rows_per_thread", "integer:1 2147483647" \
        "auto_team_coordination", "switch" \
        "auto_team_registry_dir", "path" \
        "certificate_compact", "switch" \
        "certificate_team", "switch" \
        "certify", "switch" \
        "cg_bail_factor", "greater:1" \
        "cg_iter_cap", "integer:1 2147483647" \
        "cg_slow_mode_continue", "switch" \
        "cluster_columns", "switch" \
        "cluster_fixed_sum", "switch" \
        "cluster_shared_passes", "switch" \
        "cluster_view", "switch" \
        "collinearity_fixed", "switch" \
        "comparable_full_scope", "switch" \
        "cuda_auto_comparable_accuracy_ladder", "switch" \
        "cuda_auto_comparable_accuracy_retry", "switch" \
        "cuda_auto_forward_accuracy_repair", "switch" )
    spec = spec \ (
        "cuda_exact_tree", "switch" \
        "cuda_finish", "switch" \
        "cuda_forward_probe", "switch" \
        "cuda_forward_probe_sweeps", "integer:1 64" \
        "cuda_guard_cg_bail", "switch" \
        "cuda_reghdfe_cg", "switch" \
        "cuda_slope_cg_accept", "switch" \
        "cuda_slope_slow_refine", "switch" \
        "cuda_tail_handover", "mode:off adaptive auto force 0" \
        "cuda_warmup", "switch" \
        "dof_observed_prefix", "switch" \
        "experiment_network_csr_owner", "switch" \
        "experiment_network_scores", "switch" \
        "experiment_panel", "switch" \
        "experiment_panel_audit", "switch" \
        "experiment_periodic_proof", "switch" \
        "experiment_slope_direct", "switch" \
        "experiment_slope_network", "switch" \
        "experiment_slope_schur", "switch" \
        "experiment_slope_trace", "switch" \
        "fe_normalize", "mode:component components reghdfe mean mean_only" \
        "fe_read_facts", "mode:off on verify" \
        "fe_structure_cache", "path" \
        "fe_structure_mode", "mode:off auto read write" \
        "filter_runs", "switch" \
        "fit_stats_beside", "switch" \
        "fit_stats_chunked", "switch" \
        "fused_passes", "switch" \
        "fused_read", "switch" \
        "gate_krylov", "switch" )
    spec = spec \ (
        "gate_mlsmr_on_pcg_bail", "switch" \
        "gi_cuda_reference", "switch" \
        "gi_direct", "switch" \
        "gi_fuse_operator_regions", "switch" \
        "gi_lsmr_trace", "switch" \
        "gpu_backend", "mode:cpu cuda metal" \
        "gpu_cg_auto", "switch" \
        "gpu_cg_nmax", "integer:1 2147483647" \
        "gpu_cg_probe_cap", "integer:1 2147483647" \
        "gpu_mixed_reghdfe_crit", "switch" \
        "gram_reuse_narrow", "switch" \
        "hc_columns", "switch" \
        "huge_pages", "switch" \
        "krylov_probe", "integer:1 2147483647" \
        "mixed_fuse_slopes", "switch" \
        "mlsmr_ac_arena", "switch" \
        "mlsmr_ac_bucket_ordering", "switch" \
        "mlsmr_ac_dedup_degree_updates", "switch" \
        "mlsmr_ac_seed", "integer:1 2147483647" \
        "mlsmr_ac_split_merge", "integer:1 2147483647" \
        "mlsmr_approx_schur_seed", "integer:1 2147483647" \
        "mlsmr_approx_schur_split", "integer:1 2147483647" )
    spec = spec \ (
        "mlsmr_auto_gate", "switch" \
        "mlsmr_auto_min_proj", "integer:1 2147483647" \
        "mlsmr_batch_rhs", "switch" \
        "mlsmr_block_elim", "switch" \
        "mlsmr_build", "mode:assembled reference legacy" \
        "mlsmr_column_scale", "switch" \
        "mlsmr_csr_domain", "switch" \
        "mlsmr_dense_schur_threshold", "integer:1 2147483647" \
        "mlsmr_dense_threshold", "integer:1 2147483647" \
        "mlsmr_disjoint_direct_apply", "switch" \
        "mlsmr_edge_order", "mode:sorted hash" \
        "mlsmr_exact_star_threshold", "integer:1 2147483647" \
        "mlsmr_factor_products", "switch" \
        "mlsmr_full_fallback_max_local_dofs", "integer:1 2147483647" \
        "mlsmr_local_size", "integer:0 2147483647" \
        "mlsmr_lockstep", "switch" \
        "mlsmr_max_local_dofs", "integer:1 2147483647" \
        "mlsmr_parallel_apply", "switch" \
        "mlsmr_parallel_schur", "switch" \
        "mlsmr_parallel_schur_threshold", "integer:1 2147483647" )
    spec = spec \ (
        "mlsmr_reduced_factor", "mode:auto diag diagonal ac approx approx-chol approxchol ic ichol eigen-ic eigen-ichol ldlt simplicial sparse eigen-ldlt full" \
        "mlsmr_ridge", "nonnegative" \
        "mlsmr_skip_pair_dims", "pairs" \
        "mlsmr_skip_tiny_keep_threshold", "integer:0 2147483647" \
        "mobility_mode", "mode:off auto read write" \
        "mobility_profile", "path" \
        "multiway_input_copy", "switch" \
        "multiway_scores_copy", "switch" \
        "ols_fused_cluster", "switch" \
        "original_normal_tiled", "switch" \
        "p8_cpu_retry_accounting", "switch" \
        "p8_cpu_weighted_retry", "switch" \
        "p8_cuda_weighted_completion", "switch" \
        "packed", "switch" \
        "packed_cg_fallback", "switch" \
        "packed_fused", "switch" \
        "packed_max_cols", "integer:1 2147483647" \
        "packed_polish", "switch" \
        "parallel_read", "switch" \
        "parallel_read_dynamic", "switch" \
        "parallel_read_min_values", "integer:0 9007199254740991" )
    spec = spec \ (
        "parallel_read_pretouch", "switch" \
        "parallel_read_twice", "switch" \
        "profile_cpu", "switch" \
        "profile_cuda", "switch" \
        "profile_savefe", "switch" \
        "ready_resident_test", "mode:off lockstep device" \
        "reduced_pcg", "switch" \
        "reduced_pcg_apply_fine", "mode:auto 1 2 3 4 5 6 7 8" \
        "reduced_pcg_chat_stop", "switch" \
        "reduced_pcg_companion", "switch" \
        "reduced_pcg_cuda", "switch" \
        "reduced_pcg_cuda_replacement", "switch" \
        "reduced_pcg_fixed_loops", "switch" \
        "reduced_pcg_full_diagonal", "switch" \
        "reduced_pcg_joint", "switch" \
        "reduced_pcg_joint_blocks", "switch" \
        "reduced_pcg_joint_cuda", "switch" \
        "reduced_pcg_joint_null", "switch" \
        "reduced_pcg_joint_pattern_parallel", "switch" \
        "reduced_pcg_joint_probe_parallel", "switch" \
        "reduced_pcg_joint_values_parallel", "switch" \
        "reduced_pcg_narrow", "switch" \
        "reduced_pcg_prefetch", "integer:0 4096" \
        "reduced_pcg_rhs_groups", "switch" \
        "reduced_pcg_runs", "switch" \
        "reduced_pcg_split", "switch" \
        "reduced_pcg_ssor_setup", "switch" \
        "reduced_pcg_trace", "integer:0 2" \
        "reduced_pcg_weights", "switch" \
        "rcpu_structure", "switch" \
        "rcpu_projection", "switch" \
        "rcpu_subsets", "switch" \
        "rgpu_project_once", "mode:off on verify" \
        "rgpu_projection_cache", "switch" \
        "reghdfe_cg", "switch" \
        "rehdfe_cg", "switch" \
        "residuals_move", "switch" \
        "retained_fe_codes", "mode:off on verify" )
    spec = spec \ (
        "savefe_accurate_projection", "switch" \
        "savefe_projection_first", "switch" \
        "schwarz", "switch" \
        "schwarz_max_local", "integer:1 2147483647" \
        "schwarz_mswitch", "nonnegative" \
        "schwarz_nmin", "integer:1 2147483647" \
        "schwarz_ridge", "nonnegative" \
        "shared_fe_coding", "switch" \
        "singleton_counts_fused", "switch" \
        "singleton_rank", "switch" \
        "singleton_waves_team", "switch" \
        "slope_absorbed_input_scale", "switch" \
        "slope_cg_accept", "switch" \
        "slope_solver", "mode:off schur network direct auto" \
        "slope_team_indexers", "switch" \
        "slow_sweep_retry", "switch" \
        "sortpreserve", "switch" \
        "sparse_rank", "switch" \
        "stata_legacy_residual_refine", "switch" \
        "strict_cuda_legacy_acceptance", "switch" \
        "strict_frozen_stop", "switch" \
        "tls_column_blocks", "switch" \
        "tol_trigger", "mode:change historical 0 1" \
        "uncap_large_n", "switch" \
        "use_krylov", "switch" )
    spec = spec \ (
        "weighted_sweep_finish", "switch" \
        "wide_id_code_in_read", "switch" \
        "wide_id_read", "switch" )
    return(spec)
}

void _xhdfe_runtime_show_catalogue()
{
    string matrix spec
    real scalar i
    spec = _xhdfe_runtime_registry()
    for (i = 1; i <= rows(spec); i++) printf("%-42s %s\n", spec[i,1], spec[i,2])
}

void _xhdfe_runtime_bad(string scalar message)
{
    errprintf("optsettings(): %s\n", message)
    _error(198)
}

string scalar _xhdfe_runtime_value(string scalar key, string scalar kind, string scalar value)
{
    real scalar number
    real rowvector limit
    string scalar lower, clean, home, expanded
    string rowvector pair_list
    real scalar i

    if (kind == "path") {
        if (value == "") _xhdfe_runtime_bad(key + " requires a nonempty path")
        // The plug-in opens the file with the C library, which does not expand ~.
        if (value == "~" | substr(value, 1, 2) == "~/") {
            home = st_macroexpand(char(96) + ":environment HOME" + char(39))
            if (home != "") {
                // The parser screened the typed value but not HOME, so screen the expanded value.
                expanded = home + substr(value, 2, .)
                if (strpos(expanded, char(10)) | strpos(expanded, char(13)) | strpos(expanded, char(34))) {
                    _xhdfe_runtime_bad("unsupported character in " + key)
                }
                return(expanded)
            }
        }
        return(value)
    }
    if (kind == "pairs") {
        if (strlower(value) == "none") return("")
        clean = subinstr(subinstr(value, ",", " "), ";", " ")
        pair_list = tokens(clean)
        if (!length(pair_list)) _xhdfe_runtime_bad(key + " requires pairs or none")
        for (i = 1; i <= length(pair_list); i++) {
            if (!regexm(pair_list[i], "^[0-9]+-[0-9]+$")) {
                _xhdfe_runtime_bad(key + " requires zero-based pairs such as 0-1 or none")
            }
            limit = strtoreal(tokens(subinstr(pair_list[i], "-", " ")))
            if (any(limit :> 2147483647)) _xhdfe_runtime_bad(key + " contains an out-of-range dimension")
        }
        return(invtokens(pair_list))
    }
    lower = strlower(value)
    if (kind == "switch") {
        if (any(tokens("on true yes 1") :== lower)) return("1")
        if (any(tokens("off false no 0") :== lower)) return("0")
        if (key == "parallel_read" & lower == "auto") return(lower)
        _xhdfe_runtime_bad(key + " requires on or off")
    }
    if (substr(kind, 1, 5) == "mode:") {
        if (!any(tokens(substr(kind, 6, .)) :== lower)) {
            _xhdfe_runtime_bad(key + " allows " + substr(kind, 6, .))
        }
        if (key == "cuda_tail_handover" & lower == "off") return("0")
        return(lower)
    }
    number = strtoreal(lower)
    if (missing(number)) _xhdfe_runtime_bad(key + " requires a finite number")
    if (kind == "nonnegative" & number < 0) _xhdfe_runtime_bad(key + " requires a nonnegative number")
    if (substr(kind, 1, 8) == "greater:") {
        if (number <= strtoreal(substr(kind, 9, .))) _xhdfe_runtime_bad(key + " is outside its supported range")
    }
    if (substr(kind, 1, 8) == "integer:") {
        limit = strtoreal(tokens(substr(kind, 9, .)))
        if (number != floor(number) | number < limit[1] | number > limit[2]) {
            _xhdfe_runtime_bad(key + " is outside its supported integer range")
        }
        return(strtrim(strofreal(number, "%21.0f")))
    }
    if (substr(kind, 1, 5) == "real:") {
        limit = strtoreal(tokens(substr(kind, 6, .)))
        if (number < limit[1] | number > limit[2]) _xhdfe_runtime_bad(key + " is outside its supported range")
    }
    return(lower)
}

string matrix _xhdfe_runtime_parse(string scalar text, string scalar origin, string matrix registry)
{
    string matrix entries
    string scalar key, value, ch, entry_origin
    real scalar opening, closing, quoted, depth
    real colvector found

    entries = J(0, 3, "")
    text = strtrim(text)
    while (text != "") {
        opening = strpos(text, "(")
        if (opening <= 1) _xhdfe_runtime_bad("expected a name followed by a value in parentheses")
        key = strlower(strtrim(substr(text, 1, opening - 1)))
        if (key == "rehdfe_cg") key = "reghdfe_cg"
        if (key == "slope_cg_accept") key = "cuda_slope_cg_accept"
        found = selectindex(registry[.,1] :== key)
        if (length(found) != 1) _xhdfe_runtime_bad("unknown control " + key)
        if (any(entries[.,1] :== key)) _xhdfe_runtime_bad("duplicate control " + key)
        depth = 1
        quoted = 0
        closing = opening + 1
        while (closing <= strlen(text)) {
            ch = substr(text, closing, 1)
            if (ch == char(34)) quoted = !quoted
            if (!quoted & ch == "(") depth = depth + 1
            if (!quoted & ch == ")") depth = depth - 1
            if (depth == 0) break
            closing = closing + 1
        }
        if (depth | quoted) _xhdfe_runtime_bad("unclosed value for " + key)
        value = strtrim(substr(text, opening + 1, closing - opening - 1))
        if (substr(value, 1, 1) == char(34) & substr(value, -1, 1) == char(34)) {
            value = substr(value, 2, strlen(value) - 2)
        }
        if (strpos(value, char(10)) | strpos(value, char(13)) | strpos(value, char(34))) {
            _xhdfe_runtime_bad("unsupported character in " + key)
        }
        entry_origin = origin
        if (origin == "snapshot" & key != "snapshot") {
            entry_origin = substr(value, 1, 1)
            if (!any(tokens("1 2 3") :== entry_origin) | substr(value, 2, 1) != "|") {
                _xhdfe_runtime_bad("invalid first-stage origin for " + key)
            }
            value = substr(value, 3, .)
        }
        // Imported legacy spellings already passed the snapshot's original
        // setup. Keep sending them to the same native reader.
        if (entry_origin != "3") value = _xhdfe_runtime_value(key, registry[found[1],2], value)
        entries = entries \ (key, value, entry_origin)
        text = strtrim(substr(text, closing + 1, .))
    }
    return(entries)
}

void _xhdfe_runtime_prepare(| real scalar snapshot)
{
    string matrix registry, session, fit, entries
    string scalar key, value, mode, payload
    string colvector env_keys
    real scalar i
    real colvector found

    if (args() == 0) snapshot = 0
    registry = _xhdfe_runtime_registry()
    mode = "stata"
    if (snapshot) {
        registry = registry \ ("snapshot", "mode:stata environment")
        fit = _xhdfe_runtime_parse(st_local("fit_settings"), "snapshot", registry)
        if (!rows(fit)) _xhdfe_runtime_bad("missing first-stage snapshot")
        if (fit[1,1] != "snapshot") _xhdfe_runtime_bad("missing first-stage snapshot mode")
        mode = fit[1,2]
        entries = select(fit, (fit[.,1] :!= "snapshot") :& (fit[.,1] :!= "reduced_pcg_joint_cuda"))
        if (mode == "stata" & any(entries[.,3] :== "3")) _xhdfe_runtime_bad("invalid first-stage snapshot origin")
        // Ignore environmental origins for switches controlled only by Stata.
        entries = select(entries, (entries[.,1] :!= "rcpu_structure") :& (entries[.,1] :!= "rcpu_projection") :&
                         (entries[.,1] :!= "rcpu_subsets"))
        entries = select(entries, (entries[.,1] :!= "rgpu_project_once") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "rgpu_projection_cache") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "experiment_panel") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "experiment_panel_audit") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "experiment_periodic_proof") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "certificate_compact") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "gram_reuse_narrow") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "fit_stats_beside") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "cluster_columns") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "cluster_fixed_sum") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "hc_columns") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "cluster_view") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "filter_runs") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "residuals_move") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "retained_fe_codes") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "singleton_counts_fused") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "singleton_rank") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "singleton_waves_team") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "reduced_pcg_full_diagonal") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "reduced_pcg_rhs_groups") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "reduced_pcg_ssor_setup") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "parallel_read_dynamic") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "wide_id_code_in_read") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "fe_read_facts") :| (entries[.,3] :!= "3"))
        entries = select(entries, (entries[.,1] :!= "cuda_warmup") :| (entries[.,3] :!= "3"))
    }
    else {
        registry = registry \ ("compatibility", "mode:stata environment") \ ("session", "mode:inherit ignore")
        fit = _xhdfe_runtime_parse(st_local("fit_settings"), "1", registry)
        session = J(0, 3, "")
        found = selectindex(fit[.,1] :== "session")
        if (!length(found)) session = _xhdfe_runtime_parse(st_local("session_settings"), "2", registry)
        else if (fit[found[1],2] == "inherit") {
            session = _xhdfe_runtime_parse(st_local("session_settings"), "2", registry)
        }
        if (any(session[.,1] :== "session")) _xhdfe_runtime_bad("session() is a per-fit control")
        entries = session
        for (i = 1; i <= rows(fit); i++) {
            key = fit[i,1]
            entries = select(entries, entries[.,1] :!= key) \ fit[i,.]
        }
        found = selectindex(entries[.,1] :== "compatibility")
        if (length(found)) mode = entries[found[1],2]
        entries = select(entries, (entries[.,1] :!= "compatibility") :& (entries[.,1] :!= "session"))
    }
    payload = ""
    for (i = 1; i <= rows(entries); i++) {
        key = entries[i,1]
        value = entries[i,2]
        payload = payload + strupper("XHDFE_" + key) + "|" + entries[i,3] + "|" + value + char(10)
    }
    st_local("rt_mode", mode)
    st_local("rt_payload", payload)
    if (mode == "environment" & !snapshot) {
        // These controls are set only by the fit or session in Stata.
        env_keys = select(registry[.,1], (registry[.,1] :!= "compatibility") :&
                          (registry[.,1] :!= "rcpu_structure") :& (registry[.,1] :!= "rcpu_projection") :&
                          (registry[.,1] :!= "rcpu_subsets") :&
                          (registry[.,1] :!= "rgpu_project_once") :&
                          (registry[.,1] :!= "rgpu_projection_cache") :&
                          (registry[.,1] :!= "experiment_panel") :&
                          (registry[.,1] :!= "experiment_panel_audit") :&
                          (registry[.,1] :!= "experiment_periodic_proof") :&
                          (registry[.,1] :!= "certificate_compact") :&
                          (registry[.,1] :!= "session") :& (registry[.,1] :!= "reduced_pcg_joint_cuda") :&
                          (registry[.,1] :!= "reduced_pcg_runs") :& (registry[.,1] :!= "gram_reuse_narrow") :&
                          (registry[.,1] :!= "fit_stats_beside") :& (registry[.,1] :!= "cluster_fixed_sum") :&
                          (registry[.,1] :!= "cluster_columns") :&
                          (registry[.,1] :!= "hc_columns") :&
                          (registry[.,1] :!= "cluster_view") :&
                          (registry[.,1] :!= "filter_runs") :&
                          (registry[.,1] :!= "residuals_move") :& (registry[.,1] :!= "reduced_pcg_full_diagonal") :&
                          (registry[.,1] :!= "retained_fe_codes") :&
                          (registry[.,1] :!= "singleton_counts_fused") :&
                          (registry[.,1] :!= "singleton_rank") :&
                          (registry[.,1] :!= "singleton_waves_team") :&
                          (registry[.,1] :!= "parallel_read_dynamic") :&
                          (registry[.,1] :!= "wide_id_code_in_read") :&
                          (registry[.,1] :!= "fe_read_facts") :&
                          (registry[.,1] :!= "cuda_warmup") :&
                          (registry[.,1] :!= "reduced_pcg_ssor_setup") :&
                          (registry[.,1] :!= "reduced_pcg_rhs_groups"))
        for (i = 1; i <= rows(entries); i++) env_keys = select(env_keys, env_keys :!= entries[i,1])
        st_local("rt_environment_keys", invtokens(strupper(env_keys')))
    }
}

void _xhdfe_runtime_import()
{
    string scalar key, value, payload
    string matrix registry
    real colvector found
    key = strupper(st_local("runtime_key"))
    value = st_local("runtime_value")
    if (strpos(value, char(10)) | strpos(value, char(13)) | strpos(value, char(34))) {
        _xhdfe_runtime_bad("unsupported character in imported XHDFE_" + key)
    }
    // A path imported from the environment gets the treatment of one written in the
    // option (a leading ~ or ~/ expanded, the expanded value screened).
    registry = _xhdfe_runtime_registry()
    found = selectindex(registry[., 1] :== strlower(key))
    if (length(found)) {
        if (registry[found[1], 2] == "path") value = _xhdfe_runtime_value(strlower(key), "path", value)
    }
    payload = st_local("rt_payload") + "XHDFE_" + key + "|3|" + value + char(10)
    st_local("rt_payload", payload)
}

void _xhdfe_runtime_views()
{
    string rowvector ado_keys
    string scalar raw, line, key, value, origin, item, requested, origins, firststage, snapshot_value
    real scalar ending, split

    raw = st_local("rt_payload")
    if (strlen(raw) > 32768) _xhdfe_runtime_bad("configuration exceeds the transport limit")
    st_local("rt_bytes", strofreal(strlen(raw)))
    ado_keys = tokens(st_local("rt_keys"))
    requested = origins = ""
    firststage = "snapshot(" + st_local("rt_mode") + ")"
    while (raw != "") {
        ending = strpos(raw, char(10))
        line = substr(raw, 1, ending - 1)
        raw = substr(raw, ending + 1, .)
        split = strpos(line, "|")
        key = strlower(substr(line, 7, split - 7))
        origin = substr(line, split + 1, 1)
        value = substr(line, split + 3, .)
        item = key + "(" + char(34) + value + char(34) + ")"
        if (key == "mlsmr_skip_pair_dims" & value == "") item = key + "(none)"
        requested = requested + " " + item
        origins = origins + " " + key + "=" + origin
        // Auxiliary IV fits have their own outcome and must not write through
        // the original fit's named caches or mobility profile. The CUDA joint
        // factor is limited to the primary ordinary fit.
        if (!any(tokens("mobility_profile mobility_mode absorption_cache absorption_cache_mode fe_structure_cache " +
                       "fe_structure_mode reduced_pcg_joint_cuda rcpu_structure rcpu_projection rcpu_subsets") :== key)) {
            snapshot_value = value
            if (key == "mlsmr_skip_pair_dims" & origin != "3" & value == "") snapshot_value = "none"
            if (key == "reduced_pcg_apply_fine" & origin == "3" & regexm(value, "^0+$")) snapshot_value = "1"
            firststage = firststage + " " + key + "(" + char(34) + origin + "|" + snapshot_value + char(34) + ")"
        }
        if (any(ado_keys :== key)) {
            st_local("rt_" + key, strlower(value))
            st_local("rt_src_" + key, origin)
        }
    }
    st_local("rt_requested", strtrim(requested))
    st_local("rt_origins", strtrim(origins))
    st_local("rt_firststage", firststage)
}
end
