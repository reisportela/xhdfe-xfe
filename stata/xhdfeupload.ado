*! version 2.43.0 17dec2026
program define xhdfeupload, rclass
    version 16.0
    syntax [varlist(numeric default=none)] [, CLEAR STATUS OPTSETTINGS(string asis)]

    if (("`clear'" != "") + ("`status'" != "") + ("`varlist'" != "") > 1) {
        di as err "Use xhdfeupload varlist to capture, xhdfeupload to inspect, or xhdfeupload, clear to release"
        exit 198
    }
    local duplicates : list dups varlist
    if ("`duplicates'" != "") {
        di as err "Specify each xhdfeupload column once"
        exit 198
    }
    if ("`varlist'" != "" & _N == 0) error 2000
    if ("`varlist'" != "" & `"`optsettings'$XHDFE_OPTSETTINGS"' != "") {
        _xhdfe_optsettings `"`optsettings'"'
    }

    local upload_backend cpu
    local upload_reader none
    local upload_status inactive
    local upload_reason no-snapshot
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
    if (("`varlist'" != "" & "`upload_reason'" == "") | ///
        ("`varlist'" == "" & "$XHDFE_UPLOAD_ACTIVE" == "1")) {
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
        python: import xhdfe_rgpu_bridge; xhdfe_rgpu_bridge._sibling("xhdfe_rgpu_upload").manage()
        if ("`upload_rc'" != "") exit `upload_rc'
    }
    else if ("`clear'" != "") {
        local upload_status cleared
        local upload_reason
    }

    if ("`upload_status'" == "ready") {
        di as txt "xhdfeupload | CUDA | " as res "`upload_device'" ///
            as txt " | " as res %15.0fc `upload_N' as txt " observations"
        di as txt "  FP64 bytes per copy " as res %15.0fc `upload_host_bytes' ///
            as txt " | " as res "`upload_frame'" as txt " | " as res "`upload_names'"
        di as txt "  Capture (" as res "`upload_reader'" as txt ") " ///
            as res %9.3f `upload_capture_seconds' as txt " s | Transfer " ///
            as res %9.3f `upload_transfer_seconds' as txt " s"
    }
    else if ("`upload_status'" == "unavailable") {
        di as txt "xhdfeupload | CPU | `upload_reason'"
    }
    else if ("`upload_status'" == "cleared") di as txt "xhdfeupload | snapshot released"
    else di as txt "xhdfeupload | no resident snapshot"

    foreach field in N columns host_bytes gpu_bytes gpu_ready capture_threads capture_seconds transfer_seconds {
        return scalar `field' = `upload_`field''
    }
    return scalar active = ("$XHDFE_UPLOAD_ACTIVE" == "1")
    foreach field in names frame device backend status reason {
        return local `field' `"`upload_`field''"'
    }
    return local upload_reader "`upload_reader'"
end
