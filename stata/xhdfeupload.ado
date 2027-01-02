*! version 2.48.0 02jan2027
program define xhdfeupload, rclass
    version 16.0
    syntax [varlist(numeric default=none)] [, CLEAR STATUS RAM VRAM OPTSETTINGS(string asis) ///
        ABSorb(varlist numeric) PROJECT(varlist numeric) NUMThreads(passthru) ///
        TOLerance(passthru) MAXIter(passthru) KEEPsingletons]

    if ("`ram'" != "" & "`vram'" != "") {
        di as err "Specify only one of ram and vram"
        exit 198
    }
    local prepare = ("`project'"!="")
    if ("`absorb'`project'`numthreads'`tolerance'`maxiter'`keepsingletons'"!="") {
        if ("`ram'`vram'"=="" | "`varlist'"=="" | "`absorb'"=="" | !`prepare') {
            di as err "Use xhdfeupload varlist, ram or vram with absorb(varlist) and project(varlist)"
            exit 198
        }
        local required : list project | absorb
        local outside : list required - varlist
        local repeat_project : list dups project
        local repeat_absorb : list dups absorb
        if ("`outside'"!="" | "`repeat_project'`repeat_absorb'"!="") {
            di as err "Each project() and absorb() column must be captured and occur once in its list"
            exit 198
        }
    }

    if (("`clear'" != "") + ("`status'" != "") + ("`varlist'" != "") > 1) {
        di as err "Use xhdfeupload varlist to capture, xhdfeupload to inspect, or xhdfeupload, clear to release"
        exit 198
    }
    if ("`varlist'" == "" & `: length local optsettings') {
        di as err "optsettings() requires a varlist for capture"
        exit 198
    }
    mata: _xhdfeupload_unquote()
    local duplicates : list dups varlist
    if ("`duplicates'" != "") {
        di as err "Specify each xhdfeupload column once"
        exit 198
    }
    if ("`varlist'" != "" & _N == 0) error 2000
    if ("`varlist'" != "" & `"`optsettings'$XHDFE_OPTSETTINGS"' != "") {
        _xhdfe_optsettings `"`optsettings'"'
    }
    if ("`vram'" != "" & `prepare') {
        if ("`numthreads'" != "" | "`rt_rgpu_project_once'" == "verify") {
            di as err "VRAM preparation does not support numthreads() or rgpu_project_once(verify)"
            exit 198
        }
        _xhdfeupload_vram_limits, `tolerance' `maxiter'
        if (missing(`tolerance', `maxiter') | `tolerance' <= 0 | `maxiter' <= 0) {
            di as err "VRAM preparation requires positive tolerance() and maxiter()"
            exit 198
        }
        foreach name of local varlist {
            capture local alias : isalias `name'
            if (!_rc & "`alias'" == "1") {
                di as err "VRAM preparation does not support frame aliases"
                exit 198
            }
        }
    }

    if ("`ram'" != "") {
        quietly findfile xhdfe.ado
        local path = substr("`r(fn)'", 1, strlen("`r(fn)'")-9) + "xhdfe.plugin"
        // Stata's plugin loader does not expand the default Unix PLUS prefix.
        // Use the same path for the binding guard and xhdfe itself.
        if (substr(`"`path'"', 1, 2) == "~/") {
            local home : env HOME
            if (`"`home'"' != "") local path = `"`home'"' + substr(`"`path'"', 2, .)
        }
        if ("$XHDFE_PLUGIN_PATH_INTERNAL" != "" & "$XHDFE_PLUGIN_PATH_INTERNAL" != "`path'") {
            di as err "xhdfeupload: restart Stata before switching plugins"
            exit 498
        }
        capture program __xhdfe_plugin_dispatch, plugin using("`path'")
        if !inlist(_rc,0,110) exit _rc
        global XHDFE_PLUGIN_PATH_INTERNAL "`path'"
        local task = cond("`clear'"!="","clear",cond("`varlist'"!="","capture","status"))
        if (`prepare') {
            local xhdfe_buildinfo_ram_prepare
            plugin call __xhdfe_plugin_dispatch, "task=buildinfo"
            if ("`xhdfe_buildinfo_ram_prepare'"!="1") {
                di as err "xhdfeupload: preparation requires the matching RAM plugin in a fresh session"
                exit 498
            }
            local task stage
            local remaining : list varlist - project
            local varlist "`project' `remaining'"
        }
        local readers 1
        if (c(os)=="Unix" & c(machine_type)=="PC (64-bit x86-64)" & c(stata_version)==19.5 & ///
            c(born_date)=="04 Nov 2026" & "`rt_parallel_read'"!="0") local readers = c(processors)
        foreach v of local varlist {
            local type : type `v'
            capture local alias : isalias `v'
            if (!_rc & "`alias'"=="1") {
                di as err "RAM capture does not support frame aliases"
                exit 198
            }
            local columns "`columns' `v':`type'"
        }
        local plugin_cfg_arg "task=ram_`task';frame=`c(frame)';readers=`readers';columns=`columns';"
        // Keep wide column descriptions out of Stata's plugin options buffer.
        if (`: length local plugin_cfg_arg' > 3584) {
            local xhdfe_cfg_payload "cfg=`plugin_cfg_arg'"
            mata: st_local("xhdfe_cfg_bytes", strtrim(strofreal(strlen(st_local("xhdfe_cfg_payload")), "%21.0f")))
            local plugin_cfg_arg "cfg_macro_v1_bytes=`xhdfe_cfg_bytes'"
        }
        local settings
        if (`prepare' & `: length local optsettings') local settings `"optsettings(`optsettings')"'
        // Keep the candidate private until the full report has been delivered.
        // Break is enabled inside the body and cleanup runs under nobreak.
        nobreak {
            capture noisily break {
                plugin call __xhdfe_plugin_dispatch `varlist', "`plugin_cfg_arg'"
                if (`prepare') {
                    quietly xhdfe :ram_prepare: `ram_prepare_ticket' `project', rcpu absorb(`absorb') ///
                        `numthreads' `tolerance' `maxiter' `keepsingletons' `settings'
                    plugin call __xhdfe_plugin_dispatch, "task=ram_inspect;ticket=`ram_prepare_ticket';"
                    local expected : word count `project'
                    if (`ram_prepared' != 1 | `ram_projection_cols' != `expected') {
                        di as err "xhdfeupload: incomplete projection for project()"
                        error 498
                    }
                }
                di as txt "xhdfeupload | RAM | generation `ram_generation' | `ram_N' rows | `ram_columns' columns"
                di as txt "  Bytes   columns `ram_host_bytes'   structure `ram_structure_bytes'   projection `ram_projection_bytes'"
                di as txt "  Capture `ram_capture_seconds' s with `ram_capture_threads' readers"
                if (`ram_prepared') {
                    di as txt "  Prepared `ram_projection_cols' columns | `ram_project_N' rows | `ram_project_iterations' iterations"
                    di as txt "  Preparation `ram_project_seconds' s | absorption `ram_project_absorb_s' s"
                }
                foreach k in active generation N columns host_bytes structure_bytes projection_bytes projection_cols ///
                    capture_threads capture_seconds prepared project_N project_N_full project_singletons ///
                    project_iterations project_certified project_threads project_workers project_method project_seconds ///
                    project_absorb_s project_copy_bytes project_rel {
                    return scalar `k' = `ram_`k''
                }
                return local frame "`ram_frame'"
                return local backend cpu
            }
            local rc = _rc
            if (!`rc' & `prepare') {
                capture noisily plugin call __xhdfe_plugin_dispatch, "task=ram_publish;ticket=`ram_prepare_ticket';"
                local rc = _rc
            }
            if (`rc') {
                if (`prepare') capture plugin call __xhdfe_plugin_dispatch, "task=ram_discard"
                exit `rc'
            }
        }
        exit
    }

    local upload_backend cpu
    local upload_reader none
    local upload_status inactive
    local upload_reason no-snapshot
    local upload_prepared 0
    if ("`vram'" != "") {
        foreach field in projection_cols projection_bytes project_copy_bytes project_N project_N_full ///
            project_singletons project_iterations project_certified project_rel project_seconds ///
            project_absorb_s project_once_used {
            local upload_`field' 0
        }
    }
    foreach field in N columns host_bytes gpu_bytes gpu_ready capture_threads capture_seconds transfer_seconds {
        local upload_`field' 0
    }
    if ("`varlist'" != "") {
        // The resident build targets Linux x86-64. A CPU-only do-file can
        // pass through the command before Stata initialises Python.
        local upload_status unavailable
        if (c(os) != "Unix" | c(machine_type) != "PC (64-bit x86-64)") {
            local upload_reason unsupported-platform
        }
        else if (!fileexists("/dev/nvidiactl") & !fileexists("/dev/dxg")) {
            local upload_reason no-visible-cuda-device
        }
        else {
            capture quietly python: import numpy as _xhdfe_upload_numpy
            local python_rc = _rc
            if (`python_rc' == 1) exit 1
            if (`python_rc') local upload_reason python-environment-unavailable
            else local upload_reason
        }
    }
    local invoke = (("`varlist'" != "" & "`upload_reason'" == "") | ///
        ("`varlist'" == "" & "$XHDFE_UPLOAD_ACTIVE" == "1"))
    if (`invoke') {
        local upload_parallel_threads 1
        if ("`varlist'" != "" & c(os) == "Unix" & c(machine_type) == "PC (64-bit x86-64)" & ///
            c(edition_real) == "MP" & c(stata_version) == 19.5 & c(born_date) == "04 Nov 2026" & ///
            "`rt_parallel_read'" != "0" & c(processors) > 1) {
            local upload_parallel_threads = c(processors)
            foreach name of local varlist {
                capture local is_alias : isalias `name'
                if (_rc | "`is_alias'" != "0") {
                    local upload_parallel_threads 1
                    continue, break
                }
            }
        }
        tempname upload_program
        quietly findfile xhdfeupload.ado
        local rgpu_ado_file `"`r(fn)'"'
        local folder = substr(`"`rgpu_ado_file'"', 1, strlen(`"`rgpu_ado_file'"') - strlen("xhdfeupload.ado"))
        local rgpu_loader_file `"`folder'xhdfe_rgpu_loader.py"'
        local layout = subinstr(`"`folder'"', char(92), "/", .)
        if (!fileexists(`"`rgpu_loader_file'"') & substr(`"`layout'"', -3, .) == "/x/") {
            local rgpu_loader_file `"`layout'../py/xhdfe_rgpu_loader.py"'
        }
        python script `"`rgpu_loader_file'"'
    }
    else if ("`clear'" != "") {
        local upload_status cleared
        local upload_reason
    }

    // Publish a prepared snapshot only after the report and all r() results succeed.
    nobreak {
        capture noisily break {
            if (`invoke') {
                python: import xhdfe_rgpu_bridge; xhdfe_rgpu_bridge._sibling("xhdfe_rgpu_upload").manage()
                if ("`upload_rc'" != "") error `upload_rc'
            }
            if (`prepare') {
                local expected : word count `project'
                if (`upload_prepared' != 1 | `upload_project_certified' != 1 | ///
                    `upload_projection_cols' != `expected') {
                    di as err "xhdfeupload: incomplete CUDA preparation `upload_reason'"
                    error 498
                }
            }
            if ("`upload_status'" == "ready") {
                di as txt "xhdfeupload | CUDA | " as res "`upload_device'" ///
                    as txt " | " as res %15.0fc `upload_N' as txt " observations"
                di as txt "  FP64 bytes per copy " as res %15.0fc `upload_host_bytes' ///
                    as txt " | " as res "`upload_frame'" as txt " | " as res "`upload_names'"
                di as txt "  Capture (" as res "`upload_reader'" as txt ") " ///
                    as res %9.3f `upload_capture_seconds' as txt " s | Transfer " ///
                    as res %9.3f `upload_transfer_seconds' as txt " s"
                if (`upload_prepared') {
                    di as txt "  Prepared `upload_projection_cols' columns | `upload_project_N' rows" ///
                        " | `upload_project_iterations' iterations | `upload_project_method'"
                    di as txt "  Preparation `upload_project_seconds' s | absorption `upload_project_absorb_s' s"
                }
            }
            else if ("`upload_status'" == "unavailable") {
                di as txt "xhdfeupload | CPU | `upload_reason'"
            }
            else if ("`upload_status'" == "cleared") di as txt "xhdfeupload | snapshot released"
            else di as txt "xhdfeupload | no resident snapshot"

            foreach field in N columns host_bytes gpu_bytes gpu_ready capture_threads capture_seconds transfer_seconds {
                return scalar `field' = `upload_`field''
            }
            return scalar active = (`prepare' | "$XHDFE_UPLOAD_ACTIVE" == "1")
            foreach field in names frame device backend status reason {
                return local `field' `"`upload_`field''"'
            }
            return local upload_reader "`upload_reader'"
            if ("`vram'" != "" | `upload_prepared') {
                foreach field in prepared projection_cols projection_bytes project_copy_bytes project_N project_N_full ///
                    project_singletons project_iterations project_certified project_rel project_seconds ///
                    project_absorb_s project_once_used {
                    return scalar `field' = `upload_`field''
                }
                foreach field in project_method project_names project_absorb {
                    return local `field' "`upload_`field''"
                }
            }
        }
        local rc = _rc
        if (!`rc' & `prepare') {
            capture noisily python: xhdfe_rgpu_bridge._sibling("xhdfe_rgpu_upload").publish()
            local rc = _rc
        }
        if (`rc') {
            if (`prepare' & `invoke') capture python: xhdfe_rgpu_bridge._sibling("xhdfe_rgpu_upload").discard()
            exit `rc'
        }
    }
end

program define _xhdfeupload_vram_limits
    version 16.0
    // Keep syntax's implicit varlist and other parser locals out of the capture scope.
    syntax [, TOLerance(real 1e-8) MAXIter(integer 100000)]
    c_local tolerance `tolerance'
    c_local maxiter `maxiter'
end

capture mata drop _xhdfeupload_unquote()
mata:
// xhdfeupload can run before xhdfe. As for the whole argument in _xhdfe_unquote(),
// remove just the outer quotes and leave any quoted settings inside intact.
void _xhdfeupload_unquote()
{
    string scalar text
    string rowvector parts

    text = st_local("optsettings")
    if (!strpos(text, char(34))) return
    parts = tokens(text)
    if (cols(parts) == 1) st_local("optsettings", parts)
}
end
