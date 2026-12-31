*! version 1.16.2 31dec2026
program define xfepout, eclass sortpreserve
    version 16.0

    // xfepout: hdfe-style partialling-out using the xhdfe C++ backend (CPU/GPU).
    // Notes:
    // - This is a building block (like hdfe), so it intentionally prints no table by default.
    // - We require explicit numeric variables in varlist (no factor/time-series operators in the varlist).

    if (`"`0'"' == ", _xhdfegpu_buildinfo") {
        _xfepout_plugin_buildinfo
        foreach key in protocol role cpu cuda sms openmp compiler version {
            c_local xhdfe_buildinfo_`key' `"`xhdfe_buildinfo_`key''"'
        }
        exit
    }

    capture syntax, version
    if (!_rc) {
        quietly _xfepout_package_version
        local version "`r(package_version)'"
        ereturn clear
        di as txt "`version'"
        ereturn local version "`version'"
        exit
    }

    if replay() {
        if ("`e(cmd)'" != "xfepout") error 301
        exit
    }

    // Every failed new attempt leaves no previous estimation result behind.
    // Replay/version stay above. As in xhdfe.ado, the condition of the call may
    // read the earlier results (if e(sample), if y > e(rmse), if y > _b[x]*x):
    // they then stay until _xfepout_estimate has marked the sample, and every
    // other call drops them before syntax and plugin discovery.

    // A failure after the estimation started, implicit or a Break included, leaves no
    // output variable of this call: _xfepout_estimate lists in xfepout_created_vars
    // each name it creates or recreates (the generate() columns, groupvar(), sample(),
    // and the identifiers kept by keepids), and the names are dropped one by one, by
    // their exact names, with e() cleared and the original return code kept. In clear
    // mode the columns already replaced are not restored. Break is recognised only
    // inside the body (break); the cleanup always runs.
    local output = cond(c(noisily), "noisily", "quietly")
    local xfepout_created_vars
    nobreak {
        local reads_results 1
        capture mata: st_local("reads_results", strofreal(_xfepout_reads_results(st_local("0"))))
        // The clearing is within break too: sortpreserve has put its index after
        // the earlier e(sample), so dropping that moves every observation, and
        // nobreak loses a Break pressed meanwhile.
        capture `output' break {
            if (!`reads_results') ereturn clear
            _xfepout_estimate `0'
        }
        local rc = _rc
        if (`rc') {
            ereturn clear
            foreach created of local xfepout_created_vars {
                capture confirm variable `created', exact
                if (!_rc) drop `created'
            }
        }
    }
    if (`rc') exit `rc'
end

program define _xfepout_estimate, eclass
    version 16.0

    local cmdline : copy local 0

    // Normalize aliases only after the first unbound comma.
    _parse comma cmdprefix optline : 0
    mata: st_local("optline", _xfepout_aliases(st_local("optline")))
    local 0 `"`cmdprefix' `optline'"'

    syntax varlist(min=1 numeric) [if] [in] [aw fw pw iw], ///
        ABSorb(string asis) ///
        [ ///
        CLEAR ///
        GENerate(name) ///
        SAMPLE(name) ///
        CLUSTERVars(string asis) ///
        KEEPIDs ///
        KEEPVars(varlist) ///
        VERBOSE(integer 0) ///
        TIMEIT ///
        TOLerance(real 1e-8) ///
        MAXITer(integer 100000) ///
        POOLsize(integer 10) ///
        ACCELeration(string) ///
        TRANSForm(string) ///
        PRUNE ///
        NOWARN ///
        NUMThreads(integer 0) ///
        DEFAULTThreads(integer 0) ///
        MAXThreads(integer 0) ///
        MINParallelrows(integer 20000) ///
        TARGETRowsperthread(integer 0) ///
        GPUBACKEND(string) ///
        ABSORPTIONMethod(string) ///
        SYMmetricsweep ///
        JACOBIRelaxation(real 0) ///
        KEEPsingletons ///
        DOFAdjustments(string asis) ///
        GROUPVAR(name) ///
        MOBILITYPROFile ///
        MOBfile(string) ///
        ABSORPTIONCache(string) ///
        ABSCACHEMode(string) ///
        FESTructurecache ///
        FESCache(string) ///
        FECACHEMODE(string) ///
        COMPATibility(string) ///
        ]
    // A value in quotes is the value, as in xhdfe.ado. Before any of them is read: with the quotes inside,
    // "`clustervars'" != "" is false and the option was ignored.
    mata: _xfepout_unquote("absorb clustervars dofadjustments")

    // The XHDFE_* variables of the process act only on request, as in xhdfe's
    // optsettings(compatibility(environment)).
    local compatibility = lower(strtrim("`compatibility'"))
    if ("`compatibility'" == "") local compatibility "stata"
    if (!inlist("`compatibility'", "stata", "environment")) {
        di as err "option compatibility() must be stata or environment"
        exit 198
    }
    local runtime_environment = "`compatibility'" == "environment"

    local __xfe_profile 0
    if (`runtime_environment') {
        local __xfe_profile_env : environment XHDFE_PROFILE_CPU
        if ("`__xfe_profile_env'" != "" & "`__xfe_profile_env'" != "0") local __xfe_profile 1
        local __xfe_gpu_env : environment XHDFE_GPU_BACKEND
    }
    if (`__xfe_profile') {
        timer clear 99
        timer on 99
    }

    // Mode selection: clear vs generate().
    if (("`clear'" == "") + ("`generate'" == "") != 1) {
        di as err "xfepout error: specify one and only one of: clear or generate(...)"
        exit 198
    }
    if ("`clear'" != "" & "`sample'" != "") {
        di as err "option sample() not compatible with clear"
        exit 198
    }
    if ("`generate'" != "" & "`keepids'" != "") {
        di as err "option keepids not compatible with generate()"
        exit 198
    }
    if ("`generate'" != "" & "`keepvars'" != "") {
        di as err "option keepvars() not compatible with generate()"
        exit 198
    }

    if ("`absorb'" == "") {
        di as err "option absorb() is required"
        exit 198
    }
    local unsupported_het_slopes_msg ///
        "heterogeneous slopes (i.var##c.x, var#c.x) not yet supported in xfepout"

    // Expand keepvars (in clear mode) to a concrete varlist early.
    if ("`keepvars'" != "") {
        quietly ds `keepvars'
        local keepvars `r(varlist)'
    }

    // Weights.
    local has_weight 0
    local wvar
    if ("`weight'" != "") {
        local has_weight 1
        local wvar : subinstr local exp "=" "", all
        // The weight variable by its full name before any list of inputs is built: an
        // abbreviation (with varabbrev on) would escape the protection of the identifiers
        // keepids keeps. A weight that is not one variable keeps its text and fails as before.
        capture unab wvar_full : `wvar', max(1)
        if (!_rc) local wvar "`wvar_full'"
        if (!inlist("`weight'", "aweight", "fweight", "pweight", "iweight")) {
            di as err "unsupported weight type: `weight'"
            exit 198
        }
    }

    // Defaults and aliases.
    local absorptionmethod = lower(strtrim("`absorptionmethod'"))
    // Nothing names a solver: the backend chooses it.
    local allow_mlsmr_repair = inlist("`absorptionmethod'", "", "auto") & ///
        "`transform'" == "" & "`symmetricsweep'" == ""
    if ("`absorptionmethod'" == "") local absorptionmethod "symmetric-gauss-seidel"
    if ("`minparallelrows'" == "") local minparallelrows 20000
    if ("`targetrowsperthread'" == "") local targetrowsperthread 0

    if (`tolerance' <= 0 | `tolerance' >= 1) {
        di as err "tolerance() must be in (0, 1)"
        exit 198
    }
    if (`maxiter' <= 0) {
        di as err "maxiter() must be positive"
        exit 198
    }
    if (`numthreads' < 0) {
        di as err "numthreads() must be >= 0"
        exit 198
    }
    if (`defaultthreads' < 0) {
        di as err "defaultthreads() must be >= 0"
        exit 198
    }
    if (`maxthreads' < 0) {
        di as err "maxthreads() must be >= 0"
        exit 198
    }
    if (`minparallelrows' <= 0) {
        di as err "minparallelrows() must be positive"
        exit 198
    }
    if (`targetrowsperthread' < 0) {
        di as err "targetrowsperthread() must be >= 0"
        exit 198
    }
    if (`jacobirelaxation' < 0) {
        di as err "jacobirelaxation() must be >= 0"
        exit 198
    }
    local method_ok = inlist("`absorptionmethod'", "auto", "gauss-seidel", "gauss_seidel", "gs")
    if (!`method_ok') {
        local method_ok = inlist("`absorptionmethod'", ///
            "symmetric-gauss-seidel", "symmetric_gauss_seidel", "sym", "symmetric", "symgs", "jacobi")
    }
    if (!`method_ok') {
        local method_ok = inlist("`absorptionmethod'", ///
            "mlsmr", "modified-lsmr", "modified_lsmr", "within", "lsmr", "auto-mlsmr", "auto_mlsmr")
    }
    if (!`method_ok') {
        // The other spellings the help lists and the plugin recognises.
        local method_ok = inlist("`absorptionmethod'", ///
            "plain-lsmr", "plain_lsmr", "within-additive", "within_additive", "mlsmr-auto", "mlsmr_auto")
    }
    if (!`method_ok') {
        di as err "absorptionmethod() must be auto, gauss-seidel, symmetric-gauss-seidel, jacobi, mlsmr, lsmr, or auto-mlsmr"
        exit 198
    }

    local gpu_backend ""
    if ("`gpubackend'" != "") {
        local gpu_backend = lower(strtrim("`gpubackend'"))
        if (!inlist("`gpu_backend'", "cpu", "cuda", "metal")) {
            di as err "gpubackend() must be one of cpu, cuda, or metal"
            exit 198
        }
    }

    local drop_singletons 1
    if ("`keepsingletons'" != "") {
        local drop_singletons 0
        if ("`nowarn'" == "") {
            di as err "WARNING: Singleton observations not dropped; statistical significance is biased (http://scorreia.com/reghdfe/nested_within_cluster.pdf)"
        }
    }

    local symmetric_sweep 0
    if ("`symmetricsweep'" != "") local symmetric_sweep 1

    // hdfe-style transform() mapping (optional; affects speed only).
    if ("`transform'" != "") {
        local tr = lower(strtrim("`transform'"))
        if (inlist("`tr'", "sym", "symmetric")) {
            local symmetric_sweep 1
        }
        else if (inlist("`tr'", "kac", "kaczmarz")) {
            // Closest analogue: Gauss-Seidel sweep.
            if ("`absorptionmethod'" == "auto") local absorptionmethod "gauss-seidel"
        }
        else if (inlist("`tr'", "cim", "cimmino")) {
            // Closest analogue: Jacobi (simultaneous projection-like).
            if ("`absorptionmethod'" == "auto") local absorptionmethod "jacobi"
        }
        else {
            di as err "transform() must be kac, cim, or sym"
            exit 198
        }
    }
    // acceleration() and poolsize() are accepted for hdfe compatibility; xfepout uses the xhdfe absorber.

    // Mobility profile cache (same semantics as xhdfe).
    local mobility_profile ""
    local mobility_profile_mode ""
    if ("`mobfile'" != "") {
        local mobility_profile = strtrim("`mobfile'")
        local mobility_profile_mode "auto"
    }
    if ("`mobilityprofile'" != "") {
        if ("`mobility_profile'" == "") {
            local mobility_profile "xfepout_mobility_profile.txt"
        }
        local mobility_profile_mode "write"
    }
    if ("`mobility_profile'" != "") {
        // Strip surrounding quotes to avoid passing literal quotes to the plugin.
        if (substr("`mobility_profile'", 1, 1) == `"""' & ///
            substr("`mobility_profile'", strlen("`mobility_profile'"), 1) == `"""') {
            local mobility_profile = substr("`mobility_profile'", 2, ///
                strlen("`mobility_profile'") - 2)
        }
        // The plug-in opens the file with the C library, which does not expand ~.
        if (`"`mobility_profile'"' == "~" | substr(`"`mobility_profile'"', 1, 2) == "~/") {
            local __path_home : env HOME
            if (`"`__path_home'"' != "") local mobility_profile = `"`__path_home'"' + substr(`"`mobility_profile'"', 2, .)
        }
        if (strpos("`mobility_profile'", ";") > 0) {
            di as err "mobilityprofile path cannot contain ';'"
            exit 198
        }
    }

    // Absorption cache (same semantics as xhdfe).
    local absorption_cache ""
    local absorption_cache_mode ""
    if ("`abscachemode'" != "") {
        local absorption_cache_mode = lower(strtrim("`abscachemode'"))
        if (!inlist("`absorption_cache_mode'", "off", "auto", "read", "write")) {
            di as err "abscachemode() must be off, auto, read, or write"
            exit 198
        }
    }
    if ("`absorptioncache'" != "") {
        local absorption_cache = strtrim("`absorptioncache'")
        if ("`absorption_cache_mode'" == "") {
            local absorption_cache_mode "auto"
        }
    }
    if ("`absorption_cache'" != "") {
        if (substr("`absorption_cache'", 1, 1) == `"""' & ///
            substr("`absorption_cache'", strlen("`absorption_cache'"), 1) == `"""') {
            local absorption_cache = substr("`absorption_cache'", 2, ///
                strlen("`absorption_cache'") - 2)
        }
        // The plug-in opens the file with the C library, which does not expand ~.
        if (`"`absorption_cache'"' == "~" | substr(`"`absorption_cache'"', 1, 2) == "~/") {
            local __path_home : env HOME
            if (`"`__path_home'"' != "") local absorption_cache = `"`__path_home'"' + substr(`"`absorption_cache'"', 2, .)
        }
        if (strpos("`absorption_cache'", ";") > 0) {
            di as err "absorptioncache path cannot contain ';'"
            exit 198
        }
    }
    if ("`absorption_cache_mode'" != "" & ///
        "`absorption_cache_mode'" != "off" & ///
        "`absorption_cache'" == "" & "`mobility_profile'" == "") {
        di as err "abscachemode() requires absorptioncache()/abscachefile() or mobfile()/mobilityfile()/mobilityprofilefile()"
        exit 198
    }

    // Fixed-effect structure cache (same semantics as xhdfe).
    local fe_structure_cache ""
    local fe_structure_cache_mode ""
    if ("`fecachemode'" != "") {
        local fe_structure_cache_mode = lower(strtrim("`fecachemode'"))
        if (!inlist("`fe_structure_cache_mode'", "off", "auto", "read", "write")) {
            di as err "fescachemode() must be off, auto, read, or write"
            exit 198
        }
    }
    if ("`fescache'" != "") {
        local fe_structure_cache = strtrim("`fescache'")
        if ("`fe_structure_cache_mode'" == "") {
            local fe_structure_cache_mode "auto"
        }
    }
    if ("`festructurecache'" != "") {
        if ("`fe_structure_cache'" != "") {
            di as err "festructurecache cannot be combined with fescache()"
            exit 198
        }
        local ado_path ""
        capture findfile xfepout.ado
        if (!_rc) local ado_path "`r(fn)'"
        local cache_dir ""
        if ("`ado_path'" != "") {
            local cache_dir = substr("`ado_path'", 1, strlen("`ado_path'") - strlen("xfepout.ado"))
        }
        if ("`cache_dir'" == "") {
            local cache_dir "`c(pwd)'/"
        }
        local fe_structure_cache "`cache_dir'xfepout_fe_structure_cache.bin"
        if ("`fe_structure_cache_mode'" == "") {
            local fe_structure_cache_mode "auto"
        }
    }
    if ("`fe_structure_cache_mode'" != "" & "`fe_structure_cache'" == "") {
        di as err "fescachemode() requires fescache() or festructurecache"
        exit 198
    }
    if ("`fe_structure_cache'" != "") {
        // Strip surrounding quotes to avoid passing literal quotes to the plugin.
        if (substr("`fe_structure_cache'", 1, 1) == `"""' & ///
            substr("`fe_structure_cache'", strlen("`fe_structure_cache'"), 1) == `"""') {
            local fe_structure_cache = substr("`fe_structure_cache'", 2, ///
                strlen("`fe_structure_cache'") - 2)
        }
        // The plug-in opens the file with the C library, which does not expand ~.
        if (`"`fe_structure_cache'"' == "~" | substr(`"`fe_structure_cache'"', 1, 2) == "~/") {
            local __path_home : env HOME
            if (`"`__path_home'"' != "") local fe_structure_cache = `"`__path_home'"' + substr(`"`fe_structure_cache'"', 2, .)
        }
        if (strpos("`fe_structure_cache'", ";") > 0) {
            di as err "festructurecache path cannot contain ';'"
            exit 198
        }
    }

    // Parse absorb() tokens (supports categorical factor prefixes and #/## interactions).
    local absorb_markvars
    local absorb_ordered
    local absorb_display
    local absorb_raw = strtrim("`absorb'")
    local absorb_vars "`absorb_raw'"
    local absorb_opts ""
    if (strpos("`absorb_raw'", ",") > 0) {
        gettoken absorb_vars absorb_opts : absorb_raw, parse(",")
        local absorb_vars = strtrim("`absorb_vars'")
        local absorb_opts : subinstr local absorb_opts "," "", all
        local absorb_opts = strtrim("`absorb_opts'")
    }
    if ("`absorb_opts'" != "") {
        di as err "absorb() suboptions are not supported in xfepout"
        exit 198
    }
    if ("`absorb_vars'" != "") {
        foreach tok of local absorb_vars {
            local tok = strtrim("`tok'")
            if ("`tok'" == "") continue

            // Match reghdfe/xhdfe: categorical ## in absorb() is treated as
            // the joint FE. Continuous-slope ## is unsupported and rejected.
            local include_main 0
            local tok_clean : subinstr local tok "##" "#", all

            if (strpos("`tok_clean'", "#") > 0) {
                local parts
                local rest "`tok_clean'"
                while ("`rest'" != "") {
                    gettoken part rest : rest, parse("#")
                    if ("`part'" == "#") continue
                    local clean "`part'"
                    if (substr("`clean'", 1, 2) == "c.") {
                        di as err "`unsupported_het_slopes_msg'"
                        exit 198
                    }
                    if (substr("`clean'", 1, 2) == "i.") local clean = substr("`clean'", 3, .)
                    else if (substr("`clean'", 1, 4) == "ibn.") local clean = substr("`clean'", 5, .)
                    else if (substr("`clean'", 1, 3) == "bn.") local clean = substr("`clean'", 4, .)
                    else if (regexm("`clean'", "^ib[0-9]+[.]")) local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                    else if (regexm("`clean'", "^b[0-9]+[.]")) local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                    unab clean_list : `clean'
                    local clean_count : word count `clean_list'
                    if (`clean_count' != 1) {
                        di as err "absorb() interaction component `clean' is ambiguous"
                        exit 198
                    }
                    local clean : word 1 of `clean_list'
                    local parts "`parts' `clean'"
                }
                local nparts : word count `parts'
                if (`nparts' < 2) {
                    di as err "absorb() interactions must have at least two components"
                    exit 198
                }

                foreach component of local parts {
                    local pos : list posof "`component'" in absorb_markvars
                    if (`pos' == 0) local absorb_markvars "`absorb_markvars' `component'"
                    if (`include_main') {
                        local pos : list posof "`component'" in absorb_ordered
                        if (`pos' == 0) local absorb_ordered "`absorb_ordered' `component'"
                    }
                }

                local parts = strtrim("`parts'")
                local inter_token : subinstr local parts " " "#", all
                local pos : list posof "`inter_token'" in absorb_ordered
                if (`pos' == 0) local absorb_ordered "`absorb_ordered' `inter_token'"
            }
            else {
                local clean "`tok_clean'"
                if (substr("`clean'", 1, 2) == "c.") {
                    di as err "`unsupported_het_slopes_msg'"
                    exit 198
                }
                if (substr("`clean'", 1, 2) == "i.") local clean = substr("`clean'", 3, .)
                else if (substr("`clean'", 1, 4) == "ibn.") local clean = substr("`clean'", 5, .)
                else if (substr("`clean'", 1, 3) == "bn.") local clean = substr("`clean'", 4, .)
                else if (regexm("`clean'", "^ib[0-9]+[.]")) local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                else if (regexm("`clean'", "^b[0-9]+[.]")) local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                unab clean_list : `clean'
                local clean_count : word count `clean_list'
                if (`clean_count' != 1) {
                    di as err "absorb() variable `clean' is ambiguous"
                    exit 198
                }
                local clean : word 1 of `clean_list'
                local pos : list posof "`clean'" in absorb_markvars
                if (`pos' == 0) local absorb_markvars "`absorb_markvars' `clean'"
                local pos : list posof "`clean'" in absorb_ordered
                if (`pos' == 0) local absorb_ordered "`absorb_ordered' `clean'"
            }
        }
    }
    local absorb_display "`absorb_ordered'"

    // Parse clustervars() tokens (same grammar as absorb()).
    local cluster_markvars
    local cluster_ordered
    local cluster_display
    if ("`clustervars'" != "") {
        local cluster_raw = strtrim("`clustervars'")
        foreach tok of local cluster_raw {
            local tok = strtrim("`tok'")
            if ("`tok'" == "") continue

            local include_main 0
            if (strpos("`tok'", "##") > 0) local include_main 1
            local tok_clean : subinstr local tok "##" "#", all

            if (strpos("`tok_clean'", "#") > 0) {
                local parts
                local rest "`tok_clean'"
                while ("`rest'" != "") {
                    gettoken part rest : rest, parse("#")
                    if ("`part'" == "#") continue
                    local clean "`part'"
                    if (substr("`clean'", 1, 2) == "c.") {
                        di as err "`unsupported_het_slopes_msg'"
                        exit 198
                    }
                    if (substr("`clean'", 1, 2) == "i.") local clean = substr("`clean'", 3, .)
                    else if (substr("`clean'", 1, 4) == "ibn.") local clean = substr("`clean'", 5, .)
                    else if (substr("`clean'", 1, 3) == "bn.") local clean = substr("`clean'", 4, .)
                    else if (regexm("`clean'", "^ib[0-9]+[.]")) local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                    else if (regexm("`clean'", "^b[0-9]+[.]")) local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                    unab clean_list : `clean'
                    local clean_count : word count `clean_list'
                    if (`clean_count' != 1) {
                        di as err "clustervars() interaction component `clean' is ambiguous"
                        exit 198
                    }
                    local clean : word 1 of `clean_list'
                    local parts "`parts' `clean'"
                }
                local nparts : word count `parts'
                if (`nparts' < 2) {
                    di as err "clustervars() interactions must have at least two components"
                    exit 198
                }
                if (`include_main' & `nparts' > 2) {
                    di as err "clustervars() ## interactions with more than two components are not supported; list the cluster dimensions explicitly"
                    exit 198
                }

                foreach component of local parts {
                    local pos : list posof "`component'" in cluster_markvars
                    if (`pos' == 0) local cluster_markvars "`cluster_markvars' `component'"
                    if (`include_main') {
                        local pos : list posof "`component'" in cluster_ordered
                        if (`pos' == 0) local cluster_ordered "`cluster_ordered' `component'"
                    }
                }

                local parts = strtrim("`parts'")
                local inter_token : subinstr local parts " " "#", all
                local pos : list posof "`inter_token'" in cluster_ordered
                if (`pos' == 0) local cluster_ordered "`cluster_ordered' `inter_token'"
            }
            else {
                local clean "`tok_clean'"
                if (substr("`clean'", 1, 2) == "c.") {
                    di as err "`unsupported_het_slopes_msg'"
                    exit 198
                }
                if (substr("`clean'", 1, 2) == "i.") local clean = substr("`clean'", 3, .)
                else if (substr("`clean'", 1, 4) == "ibn.") local clean = substr("`clean'", 5, .)
                else if (substr("`clean'", 1, 3) == "bn.") local clean = substr("`clean'", 4, .)
                else if (regexm("`clean'", "^ib[0-9]+[.]")) local clean = regexr("`clean'", "^ib[0-9]+[.]", "")
                else if (regexm("`clean'", "^b[0-9]+[.]")) local clean = regexr("`clean'", "^b[0-9]+[.]", "")
                unab clean_list : `clean'
                local clean_count : word count `clean_list'
                if (`clean_count' != 1) {
                    di as err "clustervars() variable `clean' is ambiguous"
                    exit 198
                }
                local clean : word 1 of `clean_list'
                local pos : list posof "`clean'" in cluster_markvars
                if (`pos' == 0) local cluster_markvars "`cluster_markvars' `clean'"
                local pos : list posof "`clean'" in cluster_ordered
                if (`pos' == 0) local cluster_ordered "`cluster_ordered' `clean'"
            }
        }
    }
    local cluster_display "`cluster_ordered'"

    // Sample restriction and missing values.
    marksample touse, strok
    // The condition has been evaluated: the earlier results that it could read
    // (see xfepout) go now. The results below are added to an empty e().
    ereturn clear
    local markvars_raw "`varlist' `absorb_markvars' `cluster_markvars' `wvar'"
    local markvars
    foreach v of local markvars_raw {
        local pos : list posof "`v'" in markvars
        if (`pos' == 0) local markvars "`markvars' `v'"
    }
    // Keep string absorb()/cluster()/group()/individual() variables in sample marking.
    markout `touse' `markvars', strok
    if ("`weight'" == "iweight") {
        quietly count if `touse' & `wvar' < 0
        if (r(N) > 0) {
            di as err "negative importance weights are not supported"
            exit 198
        }
    }
    if (`has_weight') {
        quietly replace `touse' = 0 if `wvar' <= 0 | missing(`wvar')
    }
    if (`__xfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=xfepout_sample_marking ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    // Build interaction fixed effects after the estimation sample is defined.
    local absorb_list ""
    if ("`absorb_ordered'" != "") {
        foreach entry of local absorb_ordered {
            if (strpos("`entry'", "#") > 0) {
                local components : subinstr local entry "#" " ", all
                tempvar feint
                quietly egen long `feint' = group(`components') if `touse'
                local absorb_list "`absorb_list' `feint'"
            }
            else {
                local absorb_list "`absorb_list' `entry'"
            }
        }
    }

    // Build interaction cluster variables after the estimation sample is defined.
    local cluster_list ""
    if ("`cluster_ordered'" != "") {
        foreach entry of local cluster_ordered {
            if (strpos("`entry'", "#") > 0) {
                local components : subinstr local entry "#" " ", all
                tempvar clint
                quietly egen long `clint' = group(`components') if `touse'
                local cluster_list "`cluster_list' `clint'"
            }
            else {
                local cluster_list "`cluster_list' `entry'"
            }
        }
    }

    // The plugin is found, loaded and compared with this ado before the first output variable is dropped or created:
    // a refusal here leaves the data as they were.
    // Bind the plugin to the same directory as the active xfepout.ado so we do not
    // silently pick up a stale CPU-only plugin from another adopath entry.
    quietly findfile xfepout.ado
    local plugin_path "`r(fn)'"
    local plugin_path = substr("`plugin_path'", 1, length("`plugin_path'") - length("xfepout.ado")) + "xfepout.plugin"
    // `program ... , plugin using()' does not expand a leading ~ the way
    // `confirm file' does, so a tilde'd PLUS dir (the Unix default ~/ado/plus)
    // makes the load fail with r(601). Expand it here so the confirm, the
    // stale-path guard, and the load all see one absolute path. Only "~" or "~/..."
    // (the user's home); "~other" is left as it is.
    if (`"`plugin_path'"' == "~" | substr(`"`plugin_path'"', 1, 2) == "~/") {
        local __plugin_home : env HOME
        if (`"`__plugin_home'"' != "") {
            local plugin_path = `"`__plugin_home'"' + substr(`"`plugin_path'"', 2, .)
        }
    }
    capture confirm file "`plugin_path'"
    if (_rc) {
        di as err "xfepout.plugin not found next to xfepout.ado; rebuild the plugin in `plugin_path'"
        exit 198
    }
    local plugin_prog "__xfepout_plugin_dispatch"
    if ("$XFEPOUT_PLUGIN_PATH_INTERNAL" != "" & "$XFEPOUT_PLUGIN_PATH_INTERNAL" != "`plugin_path'") {
        di as err "xfepout: the active session is still bound to an older xfepout.plugin path"
        di as err "xfepout: restart Stata to use the current one (discard does not unload the plugin)"
        exit 498
    }
    capture program `plugin_prog', plugin using("`plugin_path'")
    local plugin_bind_rc = _rc
    if (`plugin_bind_rc' & `plugin_bind_rc' != 110) {
        di as err "xfepout.plugin could not be loaded from `plugin_path'"
        exit `plugin_bind_rc'
    }
    global XFEPOUT_PLUGIN_PATH_INTERNAL "`plugin_path'"
    // A plugin of an earlier version ignores compatibility() and reads the process environment in every call.
    // A session keeps the plugin it loaded first, even after the file is replaced and discard.
    if (!`plugin_bind_rc' | `"$XFEPOUT_COMPAT_PLUGIN_INTERNAL"' != `"`plugin_path'"') {
        local xfepout_buildinfo_compat
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xfepout_buildinfo_compat'" != "1") {
            di as err "xfepout: the plugin loaded in this session does not support compatibility()"
            di as err "xfepout: restart Stata to load the plugin installed with this ado (discard does not unload the plugin)"
            exit 498
        }
        global XFEPOUT_COMPAT_PLUGIN_INTERNAL `"`plugin_path'"'
    }
    // The ado and its plugin go together: a plugin of an earlier revision can return numbers that this ado would report as
    // its own. A session keeps the plugin it loaded first, even after the file is replaced and discard.
    if (!`plugin_bind_rc' | `"$XFEPOUT_PLUGIN_REVISION_INTERNAL"' != `"20261231 `plugin_path'"') {
        local xhdfe_buildinfo_revision
        capture plugin call `plugin_prog', "task=buildinfo"
        if (_rc | "`xhdfe_buildinfo_revision'" != "20261231") {
            di as err "xfepout: xfepout.plugin and xfepout.ado are not of the same revision"
            di as err "xfepout: restart Stata; if this message returns, install xhdfe again or rebuild the plugin"
            exit 498
        }
        global XFEPOUT_PLUGIN_REVISION_INTERNAL `"20261231 `plugin_path'"'
    }

    // Encode absorb() and clustervars() IDs only when needed.
    // Numeric raw IDs are passed through to the plugin, which mirrors xhdfe's
    // exact categorical compression for non-integer float/double values.
    // keepids forces materialized IDs so they can be preserved in clear mode.
    local materialize_ids 0
    if ("`keepids'" != "") local materialize_ids 1

    local nfe 0
    // The identifiers kept by keepids are outputs named __xfe_ID#__ and __xfe_CL#__, marked
    // as xfepout's own (characteristic xfepout_keepid), as xhdfe marks __hdfe#__. Every name
    // is checked before the first is created: a name in use is reused (dropped by its exact
    // name and created again) only when it carries the mark and is long and is not an input
    // of this call; any other variable under such a name is refused and never dropped.
    // Without keepids the materialised identifiers are temporary.
    local xfepout_created
    if (`materialize_ids') {
        local keepids_inputs "`varlist' `absorb_markvars' `cluster_markvars' `absorb_list' `cluster_list' `wvar' `keepvars'"
        local keepids_names
        local idx = 0
        local keepids_fe_raw
        if ("`absorb_list'" != "") {
            foreach v of varlist `absorb_list' {
                local ++idx
                local keepids_fe_raw "`keepids_fe_raw' `v'"
                local keepids_names "`keepids_names' __xfe_ID`idx'__"
            }
        }
        local cidx = 0
        if ("`cluster_list'" != "") {
            foreach v of varlist `cluster_list' {
                local ++cidx
                local pos : list posof "`v'" in keepids_fe_raw
                if (`pos' == 0) local keepids_names "`keepids_names' __xfe_CL`cidx'__"
            }
        }
        foreach name of local keepids_names {
            capture confirm new variable `name'
            if (_rc) {
                if (regexm("`keepids_inputs'", "(^|[^a-zA-Z0-9_])`name'([^a-zA-Z0-9_]|$)")) {
                    di as err "keepids output `name' is also an input variable"
                    exit 198
                }
                local owner : char `name'[xfepout_keepid]
                local type : type `name'
                if ("`owner'" != "1" | "`type'" != "long") {
                    di as err "variable `name' already defined and was not created by xfepout keepids"
                    exit 110
                }
            }
        }
    }
    local fe_ids
    local fe_ids_generated
    local fe_raw
    if ("`absorb_list'" != "") {
        local idx = 0
        foreach v of varlist `absorb_list' {
            local ++idx
            local ++nfe
            local fe_raw "`fe_raw' `v'"

            local t : type `v'
            local feid "`v'"
            if (`materialize_ids' | substr("`t'", 1, 3) == "str") {
                if (`materialize_ids') {
                    // Checked above (new, or xfepout's own and not an input): listed before it is
                    // created (see xfepout); an earlier one of xfepout is dropped and created again.
                    local idname "__xfe_ID`idx'__"
                    local xfepout_created `xfepout_created' `idname'
                    c_local xfepout_created_vars `xfepout_created'
                    capture confirm variable `idname', exact
                    if (!_rc) drop `idname'
                }
                else tempvar idname
                if (substr("`t'", 1, 3) == "str" | inlist("`t'", "float", "double")) {
                    quietly egen long `idname' = group(`v') if `touse'
                }
                else {
                    quietly gen long `idname' = `v' if `touse'
                }
                if (`materialize_ids') char `idname'[xfepout_keepid] "1"
                local feid "`idname'"
                local fe_ids_generated "`fe_ids_generated' `idname'"
            }
            local fe_ids "`fe_ids' `feid'"
        }
    }

    local nclust 0
    local clust_ids
    local clust_ids_generated
    local cluster_fe_map
    if ("`cluster_list'" != "") {
        local cidx = 0
        foreach v of varlist `cluster_list' {
            local ++cidx
            local ++nclust
            local cluster_fe_pos -1

            // Reuse absorb() encodings when the same variable appears in absorb() and clustervars().
            local pos : list posof "`v'" in fe_raw
            if (`pos' > 0) {
                local clid : word `pos' of `fe_ids'
                local cluster_fe_pos = `pos' - 1
            }
            else {
                local t : type `v'
                local clid "`v'"
                if (`materialize_ids' | substr("`t'", 1, 3) == "str") {
                    if (`materialize_ids') {
                        // As for __xfe_ID#__ above.
                        local idname "__xfe_CL`cidx'__"
                        local xfepout_created `xfepout_created' `idname'
                        c_local xfepout_created_vars `xfepout_created'
                        capture confirm variable `idname', exact
                        if (!_rc) drop `idname'
                    }
                    else tempvar idname
                    if (substr("`t'", 1, 3) == "str" | inlist("`t'", "float", "double")) {
                        quietly egen long `idname' = group(`v') if `touse'
                    }
                    else {
                        quietly gen long `idname' = `v' if `touse'
                    }
                    if (`materialize_ids') char `idname'[xfepout_keepid] "1"
                    local clid "`idname'"
                    local clust_ids_generated "`clust_ids_generated' `idname'"
                }
            }
            local clust_ids "`clust_ids' `clid'"
            local cluster_fe_map "`cluster_fe_map' `cluster_fe_pos'"
        }
    }
    if (`__xfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=xfepout_fe_cluster_ids ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }

    // Validate public names together and stage outputs until the plugin succeeds.
    local k : word count `varlist'
    local output_names
    if ("`generate'" != "") {
        foreach v of local varlist {
            local output_names "`output_names' `generate'`v'"
        }
    }
    local public_outputs `output_names' `groupvar' `sample'
    local duplicate_outputs : list dups public_outputs
    if ("`duplicate_outputs'" != "") {
        di as err "output variable(s) requested more than once: `duplicate_outputs'"
        exit 110
    }
    foreach name of local public_outputs {
        confirm new variable `name'
    }
    // Checked new: listed before the rename below creates them (see xfepout).
    if ("`public_outputs'" != "") {
        local xfepout_created `xfepout_created' `public_outputs'
        c_local xfepout_created_vars `xfepout_created'
    }
    local out_vars
    foreach v of local varlist {
        tempvar out
        quietly gen double `out' = .
        local out_vars "`out_vars' `out'"
    }
    local store_groupvar = "`groupvar'" != ""
    if (`store_groupvar') {
        tempvar group_out
        quietly gen long `group_out' = .
    }
    tempvar esample
    quietly gen byte `esample' = `touse'

    // Prepare scalars to receive plugin outputs.
    tempname sN sNfull sNs sDfa sDfaL sDfaE sDfaN sIt sConv ///
        sThr sThrReq sThrEff sThrActive sThrCap sOmpEnabled sThrLimitCode ///
        sGpuUsed sGpuStatus sGpuAttempted sGpuAbsConv sGpuAbsIter sCudaTail sMeth ///
        sRetry sRetryFirst sRetryIter
    scalar `sN' = .
    scalar `sNfull' = .
    scalar `sNs' = .
    scalar `sDfa' = .
    scalar `sDfaL' = .
    scalar `sDfaE' = .
    scalar `sDfaN' = .
    scalar `sIt' = .
    scalar `sConv' = .
    scalar `sThr' = .
    scalar `sGpuUsed' = 0
    scalar `sGpuStatus' = 0
    scalar `sGpuAttempted' = 0
    scalar `sCudaTail' = 0
    scalar `sGpuAbsConv' = .
    scalar `sGpuAbsIter' = .
    scalar `sMeth' = .
    scalar `sRetry' = 0
    scalar `sRetryFirst' = 0
    scalar `sRetryIter' = 0

    // Assemble plugin varlist in the exact order expected by the plugin's xfepout mode.
    local plugin_varlist "`varlist' `fe_ids' `clust_ids'"
    if (`has_weight') local plugin_varlist "`plugin_varlist' `wvar'"
    local plugin_varlist "`plugin_varlist' `out_vars'"
    if (`store_groupvar') local plugin_varlist "`plugin_varlist' `group_out'"
    local plugin_varlist "`plugin_varlist' `esample'"

    // Build packed plugin args.
    // Align tolerance handling with xhdfe: pass tolerance directly to backend.
    local tol_backend = `tolerance'
    local cfg "cfg="
    local cfg "`cfg'k=`k';"
    local cfg "`cfg'nfe=`nfe';"
    local cfg "`cfg'nclust=`nclust';"
    local cfg "`cfg'has_weight=`has_weight';"
    if (`has_weight') local cfg "`cfg'weight_type=`weight';"
    local cfg "`cfg'store_groupvar=`store_groupvar';"
    local cfg "`cfg'esample_prefilled=1;"
    local cfg "`cfg'tol=`tol_backend';"
    local cfg "`cfg'max_iter=`maxiter';"
    local cfg "`cfg'num_threads=`numthreads';"
    local cfg "`cfg'drop_singletons=`drop_singletons';"
    local cfg "`cfg'symmetric_sweep=`symmetric_sweep';"
    local cfg "`cfg'absorption_method=`absorptionmethod';"
    if (`allow_mlsmr_repair') local cfg "`cfg'partial_out_allow_mlsmr_repair=1;"
    local cfg "`cfg'jacobi_relaxation=`jacobirelaxation';"
    local cfg "`cfg'default_threads=`defaultthreads';"
    local cfg "`cfg'max_threads=`maxthreads';"
    local cfg "`cfg'min_parallel_rows=`minparallelrows';"
    local cfg "`cfg'target_rows_per_thread=`targetrowsperthread';"
    local cfg "`cfg'runtime_environment=`runtime_environment';"
    if ("`gpu_backend'" != "") local cfg "`cfg'gpu_backend=`gpu_backend';"
    if ("`dofadjustments'" != "") local cfg "`cfg'dofadjustments=`dofadjustments';"
    if ("`cluster_fe_map'" != "") {
        local cluster_fe_map : list retokenize cluster_fe_map
        local cluster_fe_map_cfg : subinstr local cluster_fe_map " " "," , all
        local cfg "`cfg'cluster_fe_map=`cluster_fe_map_cfg';"
    }

    // Optional cache/profile plumbing (same keys used by xhdfe).
    if ("`mobility_profile'" != "") local cfg "`cfg'mobility_profile=`mobility_profile';"
    if ("`mobility_profile_mode'" != "") local cfg "`cfg'mobility_profile_mode=`mobility_profile_mode';"
    if ("`absorption_cache'" != "") local cfg "`cfg'absorption_cache=`absorption_cache';"
    if ("`absorption_cache_mode'" != "") local cfg "`cfg'absorption_cache_mode=`absorption_cache_mode';"
    if ("`fe_structure_cache'" != "") local cfg "`cfg'fe_structure_cache=`fe_structure_cache';"
    if ("`fe_structure_cache_mode'" != "") local cfg "`cfg'fe_structure_cache_mode=`fe_structure_cache_mode';"

    // Output scalars.
    local cfg "`cfg's_N=`sN';"
    local cfg "`cfg's_N_full=`sNfull';"
    local cfg "`cfg's_num_singletons=`sNs';"
    local cfg "`cfg's_df_a=`sDfa';"
    local cfg "`cfg's_df_a_levels=`sDfaL';"
    local cfg "`cfg's_df_a_exact=`sDfaE';"
    local cfg "`cfg's_df_a_nested=`sDfaN';"
    local cfg "`cfg's_iterations=`sIt';"
    local cfg "`cfg's_converged=`sConv';"
    local cfg "`cfg's_threads_used=`sThr';"
    local cfg "`cfg's_threads_requested=`sThrReq';s_threads_effective=`sThrEff';"
    local cfg "`cfg's_parallel_workers_active=`sThrActive';s_thread_capacity=`sThrCap';"
    local cfg "`cfg's_openmp_enabled=`sOmpEnabled';s_thread_limit_code=`sThrLimitCode';"
    local cfg "`cfg's_gpu_used=`sGpuUsed';"
    local cfg "`cfg's_gpu_status_code=`sGpuStatus';s_gpu_attempted=`sGpuAttempted';"
    local cfg "`cfg's_gpu_absorption_converged=`sGpuAbsConv';s_gpu_absorption_iterations=`sGpuAbsIter';"
    local cfg "`cfg's_cuda_tail_code=`sCudaTail';"
    local cfg "`cfg's_method_used=`sMeth';s_auto_routing_retry_status=`sRetry';"
    local cfg "`cfg's_auto_routing_retry_primary_iterations=`sRetryFirst';s_auto_routing_retry_iterations=`sRetryIter';"
    // Package G (G4): the plugin sets to 1 the one of each file it was asked to write and could not.
    tempname fail_fe_structure_cache fail_absorption_cache fail_mobility_profile
    scalar `fail_fe_structure_cache' = 0
    scalar `fail_absorption_cache' = 0
    scalar `fail_mobility_profile' = 0
    local cfg "`cfg's_write_failed_structure=`fail_fe_structure_cache';"
    local cfg "`cfg's_write_failed_absorption=`fail_absorption_cache';s_write_failed_profile=`fail_mobility_profile';"

    if (`__xfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=xfepout_pre_plugin ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }
    if ("`timeit'" != "") {
        timer clear 91
        timer on 91
    }
    capture noisily plugin call `plugin_prog' `plugin_varlist' if `touse', "`cfg'"
    local rc = _rc
    if ("`timeit'" != "") {
        timer off 91
        quietly timer list 91
        di as txt "xfepout: plugin time = " %9.3f r(t91) " seconds"
        timer clear 91
    }
    if (`__xfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=xfepout_plugin_call ms=" %12.3f (1000 * r(t99))
        timer clear 99
        timer on 99
    }
    if (`rc') {
        if (`rc' == 2000) {
            quietly count if `touse'
            if (r(N) == 0) {
                di as err "xfepout: no observations after applying if/in and removing missing values"
            }
            else {
                di as err "xfepout: no observations left for estimation (all observations may have been dropped as singletons)"
            }
        }
        exit `rc'
    }

    local gpu_status_code = scalar(`sGpuStatus')
    local gpu_status "not_requested"
    if (`gpu_status_code' == 1) local gpu_status "used"
    else if (`gpu_status_code' == 2) local gpu_status "backend_unavailable"
    else if (`gpu_status_code' == 3) local gpu_status "gpu_absorption_not_converged"
    else if (`gpu_status_code' == 4) local gpu_status "gpu_backend_failed"
    else if (`gpu_status_code' == 5) local gpu_status "cpu_cache_or_profile_result"
    else if (`gpu_status_code' == 9) local gpu_status "cpu_restart_after_cuda"

    // Every row pruned as a singleton: r(0) and e(N)=0, as before, and the note says so. There was nothing to
    // absorb, so a requested GPU did not run and is not refused below.
    local empty_sample = scalar(`sN') == 0
    if (`empty_sample') {
        // A device asked for by gpubackend() or, with compatibility(environment) and without it, by XHDFE_GPU_BACKEND.
        local requested_backend = cond("`gpu_backend'" != "", "`gpu_backend'", lower(ustrtrim(`"`__xfe_gpu_env'"')))
        if (inlist("`requested_backend'", "cuda", "metal")) local gpu_status "empty_sample"
        di as txt "Note: no observations left for estimation (all observations may have been dropped as singletons)."
        if ("`clear'" != "") di as txt "Note: the data in memory are left without observations."
        else {
            // The partialled-out variables are missing; the marker of sample() is 0.
            local empty_missing : list retokenize output_names
            di as txt "Note: `empty_missing' " cond(`: word count `empty_missing'' == 1, "is", "are") ///
                " missing in every observation."
            if ("`sample'" != "") di as txt "Note: `sample' is 0 in every observation."
        }
    }

    // When the user explicitly requests a GPU backend, do not silently accept
    // CPU results. This catches stale plugin loads, unavailable GPU runtimes,
    // non-converged GPU absorption, and CPU cache/profile reuse.
    if ("`gpu_backend'" != "" & "`gpu_backend'" != "cpu" & scalar(`sGpuUsed') < 0.5 & `gpu_status_code' != 9 & !`empty_sample') {
        local gpu_backend_disp = upper("`gpu_backend'")
        if ("`gpu_status'" == "backend_unavailable") {
            di as err "xfepout: requested gpubackend(`gpu_backend'), but `gpu_backend_disp' was not available at runtime"
            di as err "xfepout: check the GPU device/runtime and that xfepout.plugin was built with `gpu_backend' support"
            di as err "xfepout: if you rebuilt or switched plugins in this session, restart Stata (discard does not unload the plugin)"
        }
        else if ("`gpu_status'" == "gpu_absorption_not_converged") {
            di as err "xfepout: requested gpubackend(`gpu_backend'), but `gpu_backend_disp' absorption did not converge"
            if (scalar(`sGpuAbsIter') < .) {
                di as err "xfepout: `gpu_backend_disp' absorption reached " %9.0g scalar(`sGpuAbsIter') " iterations without convergence"
            }
            if (scalar(`sConv') == 0 & scalar(`sIt') < .) {
                di as err "xfepout: CPU fallback also failed to converge in " %9.0g scalar(`sIt') " iterations"
            }
            else {
                di as err "xfepout: CPU fallback produced a result, but it was rejected because a GPU backend was explicitly requested"
            }
        }
        else if ("`gpu_status'" == "gpu_backend_failed") {
            di as err "xfepout: requested gpubackend(`gpu_backend'), but `gpu_backend_disp' absorption failed before producing a converged result"
            di as err "xfepout: CPU fallback was rejected because a GPU backend was explicitly requested"
        }
        else if ("`gpu_status'" == "cpu_cache_or_profile_result") {
            di as err "xfepout: requested gpubackend(`gpu_backend'), but the effective absorption result came from CPU cache/profile state"
            di as err "xfepout: rerun with matching GPU cache/profile state, disable absorption cache, or clear stale mobility/profile files"
        }
        else {
            di as err "xfepout: requested gpubackend(`gpu_backend') but the effective backend was CPU"
            di as err "xfepout: rebuild the plugin with `gpu_backend' support and ensure the requested backend is available at runtime"
            di as err "xfepout: if you rebuilt or switched plugins in this session, restart Stata (discard does not unload the plugin)"
        }
        exit 498
    }

    // Convergence gate.
    if (scalar(`sConv') != 1) {
        di as err "xfepout: absorber did not converge"
        exit 430
    }

    // Package G (G4, 15dec2026): a cache or profile that was asked for (mode write, or a path given) and could not
    // be written: one note for each, with the path when an option gave it. The results and r(0) stay.
    foreach wfile in fe_structure_cache absorption_cache mobility_profile {
        if (scalar(`fail_`wfile'') == 1) {
            local what = cond("`wfile'" == "fe_structure_cache", "FE-structure cache", subinstr("`wfile'", "_", " ", .))
            if (`"``wfile''"' == "") di as txt "Note: the `what' could not be written; the results are not affected."
            else di as txt "Note: the `what' could not be written to " as res `"``wfile''"' as txt "; the results are not affected."
        }
    }

    if ("`public_outputs'" != "") {
        local staged_outputs
        if ("`generate'" != "") local staged_outputs "`out_vars'"
        if (`store_groupvar') local staged_outputs "`staged_outputs' `group_out'"
        if ("`sample'" != "") local staged_outputs "`staged_outputs' `esample'"
        quietly rename (`staged_outputs') (`public_outputs')
        if ("`generate'" != "") local out_vars "`output_names'"
        if ("`sample'" != "") local esample "`sample'"
    }

    // Copy residualized values back to original vars in clear mode.
    if ("`clear'" != "") {
        local i = 0
        foreach v of local varlist {
            local ++i
            local out : word `i' of `out_vars'
            quietly recast double `v'
            quietly replace `v' = `out' if `esample'
        }
        quietly keep if `esample'

        // Keep transformed variables + ancillary vars.
        local keep_list "`varlist'"
        if ("`keepvars'" != "") local keep_list "`keep_list' `keepvars'"
        if ("`absorb_markvars'" != "") local keep_list "`keep_list' `absorb_markvars'"
        if ("`cluster_markvars'" != "") local keep_list "`keep_list' `cluster_markvars'"
        if (`has_weight') local keep_list "`keep_list' `wvar'"
        if (`store_groupvar') local keep_list "`keep_list' `groupvar'"
        if ("`keepids'" != "") {
            if ("`fe_ids'" != "") local keep_list "`keep_list' `fe_ids'"
            if ("`clust_ids'" != "") local keep_list "`keep_list' `clust_ids'"
        }
        quietly keep `keep_list'
    }

    // Label residualized variables in generate() mode.
    if ("`generate'" != "") {
        local i = 0
        foreach v of local varlist {
            local ++i
            local out : word `i' of `out_vars'
            // Package E (E3): the label is read and written in Mata, never through a macro, so that its text
            // stays literal (quotes, macro references and dollar signs included); the variable's name when it has
            // none. st_varlabel() keeps 80 characters, as label variable does.
            mata: st_varlabel("`out'", "Residuals: " + (st_varlabel("`v'") != "" ? st_varlabel("`v'") : "`v'"))
        }
        if ("`sample'" != "") {
            label var `sample' "[XFEPOUT Sample]"
        }

        // Drop plugin-only id variables (keepids is not allowed with generate()).
        if ("`fe_ids_generated'" != "") capture drop `fe_ids_generated'
        if ("`clust_ids_generated'" != "") capture drop `clust_ids_generated'
    }

    // Stored results (hdfe-compatible subset).
    ereturn scalar df_a = scalar(`sDfa')
    ereturn scalar N_hdfe = `nfe'
    ereturn scalar N = scalar(`sN')
    ereturn scalar N_full = scalar(`sNfull')
    ereturn scalar num_singletons = scalar(`sNs')
    ereturn scalar iterations = scalar(`sIt')
    ereturn scalar converged = scalar(`sConv')
    ereturn scalar threads_used = scalar(`sThr')
    ereturn scalar threads_requested = scalar(`sThrReq')
    ereturn scalar threads_effective = scalar(`sThrEff')
    ereturn scalar parallel_workers_active = scalar(`sThrActive')
    ereturn scalar thread_capacity = scalar(`sThrCap')
    ereturn scalar openmp_enabled = scalar(`sOmpEnabled')
    ereturn scalar thread_limit_code = scalar(`sThrLimitCode')
    local thread_limit_reason "none"
    if (scalar(`sThrLimitCode') == 1) local thread_limit_reason "runtime_capacity"
    else if (scalar(`sThrLimitCode') == 2) local thread_limit_reason "auto_policy"
    else if (scalar(`sThrLimitCode') == 3) local thread_limit_reason "auto_max_threads"
    else if (scalar(`sThrLimitCode') == 4) local thread_limit_reason "openmp_unavailable"
    else if (scalar(`sThrLimitCode') == 6) local thread_limit_reason "auto_team_coordination"
    ereturn local thread_limit_reason "`thread_limit_reason'"
    ereturn scalar gpu_used = scalar(`sGpuUsed')
    ereturn scalar gpu_status_code = scalar(`sGpuStatus')
    ereturn scalar gpu_attempted = scalar(`sGpuAttempted')
    ereturn scalar gpu_absorption_converged = scalar(`sGpuAbsConv')
    ereturn scalar gpu_absorption_iterations = scalar(`sGpuAbsIter')
    ereturn scalar cuda_tail_code = scalar(`sCudaTail')
    ereturn scalar method_used = scalar(`sMeth')
    ereturn scalar auto_retry_status_code = scalar(`sRetry')
    ereturn scalar auto_retry_primary_iterations = scalar(`sRetryFirst')
    ereturn scalar auto_retry_iterations = scalar(`sRetryIter')
    local auto_retry_status "ineligible"
    if (scalar(`sRetry') == 1) local auto_retry_status "below_trigger"
    else if (scalar(`sRetry') == 2) local auto_retry_status "used"
    else if (scalar(`sRetry') == 3) local auto_retry_status "failed"
    else if (scalar(`sRetry') == 4) local auto_retry_status "left_early"
    ereturn local auto_retry_status "`auto_retry_status'"
    ereturn scalar df_a_levels = scalar(`sDfaL')
    ereturn scalar df_a_exact = scalar(`sDfaE')
    ereturn scalar df_a_nested = scalar(`sDfaN')
    local method_name "auto"
    if (scalar(`sMeth') == 1) local method_name "gauss-seidel"
    else if (scalar(`sMeth') == 2) local method_name "symmetric-gauss-seidel"
    else if (scalar(`sMeth') == 3) local method_name "jacobi"
    else if (scalar(`sMeth') == 5) local method_name "lsmr"
    else if (scalar(`sMeth') == 6) local method_name "mlsmr"
    else if (scalar(`sMeth') == 7) local method_name "auto-mlsmr"
    else if (scalar(`sMeth') == 8) local method_name "reduced-pcg"
    else if (scalar(`sMeth') == 9) local method_name "krylov-pcg"
    ereturn local absvars "`absorb_display'"
    ereturn local extended_absvars "`absorb_display'"
    ereturn local absorption_method "`method_name'"
    local cuda_tail "none"
    if (scalar(`sCudaTail') == 1) local cuda_tail "device-lsmr"
    else if (scalar(`sCudaTail') == 2) local cuda_tail "host-mlsmr"
    else if (scalar(`sCudaTail') == 3) local cuda_tail "host-mlsmr-restart"
    ereturn local cuda_tail "`cuda_tail'"
    if ("`cuda_tail'" == "host-mlsmr") ereturn local cuda_tail_source cuda_sweeps
    else if ("`cuda_tail'" == "host-mlsmr-restart") ereturn local cuda_tail_source original_data
    ereturn local gpu_status "`gpu_status'"
    if ("`gpu_backend'" != "") {
        ereturn local gpu_backend_requested "`gpu_backend'"
        if (e(gpu_used) > 0.5) ereturn local gpu_backend "`gpu_backend'"
        else ereturn local gpu_backend "cpu"
    }
    else if (`gpu_status_code' == 9) {
        ereturn local gpu_backend_requested "cuda"
        ereturn local gpu_backend "cpu"
    }
    if (`gpu_status_code' == 9) {
        di as txt "Note: CPU MLSMR restarted absorption from the original data after the CUDA attempt."
    }
    else if ("`cuda_tail'" == "host-mlsmr") {
        di as txt "Note: CUDA sweeps contributed to absorption. CPU MLSMR completed the projection."
    }
    quietly _xfepout_package_version
    ereturn local version "`r(package_version)'"
    ereturn local cmd "xfepout"
    ereturn local cmdline `"xfepout `cmdline'"'
    if (`__xfe_profile') {
        timer off 99
        quietly timer list 99
        di as txt "ado_profile label=xfepout_post_plugin ms=" %12.3f (1000 * r(t99))
        timer clear 99
    }
end

program define _xfepout_plugin_buildinfo
    plugin call __xfepout_plugin_dispatch, "task=buildinfo"
    foreach key in protocol role cpu cuda sms openmp compiler version {
        c_local xhdfe_buildinfo_`key' `"`xhdfe_buildinfo_`key''"'
    }
end

program define _xfepout_package_version, rclass
    version 16.0
    return local package_version "1.16.2 31dec2026"
end

capture mata drop _xfepout_reads_results()
mata:
// As _xhdfe_reads_results() in xhdfe.ado, which says why; the functions of an ado-file are its own.
real scalar _xfepout_reads_results(string scalar text)
{
    string scalar weight

    weight = "\[ *[a-zA-Z]+ *= *\(* *[a-zA-Z_][a-zA-Z0-9_]* *\)* *\]"
    return(strpos(text, char(34)) | strpos(text, "has_eprop") |
        regexm(text, "(^|[^a-zA-Z0-9_])e[^a-zA-Z0-9_]*\(") | strpos(regexr(text, weight, ""), "["))
}
end

capture mata drop _xfepout_aliases()
mata:
// As _xhdfe_aliases() in xhdfe.ado, with xfepout's own names. The standalone
// package has its own copy because the Mata functions of each ado-file are private.
string scalar _xfepout_aliases(string scalar text)
{
    string matrix aliases
    string scalar ch, name, replacement, result, separators
    real scalar pos, start, stop, copied, depth, simple, compound, size, dot, closing
    real colvector found

    aliases = (
        "a", "absorb" \
        "abs", "absorb" \
        "cl", "clustervars" \
        "cluster", "clustervars" \
        "dof", "dofadjustments" \
        "groupv", "groupvar" \
        "iter", "maxiter" \
        "iterate", "maxiter" \
        "iterations", "maxiter" \
        "transf", "transform" \
        "maxiterations", "maxiter" \
        "maxiter", "maxiter" \
        "absorptioncachemode", "abscachemode" \
        "abscachefile", "absorptioncache" \
        "mobilityprofilefile", "mobfile" \
        "mobilityfile", "mobfile" \
        "festructurecachefile", "fescache" \
        "festructurecache", "fescache" \
        "fescachemode", "fecachemode" \
        "festructurecachemode", "fecachemode")

    size = strlen(text)
    separators = " ,()" + char(9) + char(34) + char(96)
    depth = simple = compound = 0
    copied = 1
    result = ""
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
            stop = pos
            while (pos <= size & (substr(text, pos, 1) == " " | substr(text, pos, 1) == char(9))) pos++
            if (substr(text, pos, 1) == "(") {
                found = selectindex(aliases[.,1] :== name)
                if (length(found)) {
                    replacement = aliases[found[1],2]
                    result = result + substr(text, copied, start - copied) + replacement
                    copied = stop
                    // A lone dot asks for the largest solver budget. Replace
                    // just the dot, retaining the spaces around it.
                    if (replacement == "maxiter") {
                        dot = pos + 1
                        while (substr(text, dot, 1) == " " | substr(text, dot, 1) == char(9)) dot++
                        if (substr(text, dot, 1) == ".") {
                            closing = dot + 1
                            while (substr(text, closing, 1) == " " | substr(text, closing, 1) == char(9)) closing++
                            if (substr(text, closing, 1) == ")") {
                                result = result + substr(text, copied, dot - copied) + "1000000000"
                                copied = dot + 1
                            }
                        }
                    }
                }
            }
            pos--
        }
    }
    if (copied == 1) return(text)
    return(result + substr(text, copied, .))
}
end

capture mata drop _xfepout_unquote()
mata:
// As _xhdfe_unquote() in xhdfe.ado.
void _xfepout_unquote(string scalar words)
{
    string rowvector names
    string scalar text
    real scalar i

    names = tokens(words)
    for (i = 1; i <= cols(names); i++) {
        text = st_local(names[i])
        if (!strpos(text, char(34))) continue
        // Twice, for a second layer: a quoted text that holds quotes.
        text = invtokens(tokens(invtokens(tokens(text))))
        if (strpos(text, char(34))) {
            errprintf("%s() has a quotation mark inside a word\n", names[i])
            exit(198)
        }
        st_local(names[i], text)
    }
}
end
