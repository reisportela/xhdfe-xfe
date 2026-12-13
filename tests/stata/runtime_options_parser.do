* The typed registry parses and merges choices without loading an estimator.
version 18
clear all
set more off
quietly set obs 1
local package : environment XHDFE_STATA_ADOPATH
adopath ++ "`package'"
quietly run "`package'/_xhdfe_optsettings.ado"
_xhdfe_optsettings
assert "`rt_mode'" == "stata" & "`rt_payload'" == ""

mata:
void check_runtime_catalogue()
{
    string matrix spec
    string rowvector choices
    string scalar key, kind, value, canonical, wire
    real scalar i

    spec = _xhdfe_runtime_registry()
    assert(rows(uniqrows(spec[.,1])) == rows(spec))
    for (i = 1; i <= rows(spec); i++) {
        key = spec[i,1]
        kind = spec[i,2]
        value = "0"
        if (kind == "switch") value = "on"
        else if (kind == "path") value = "/example/synthetic directory"
        else if (kind == "pairs") value = "0-1"
        else if (substr(kind, 1, 5) == "mode:") {
            choices = tokens(substr(kind, 6, .))
            value = choices[1]
        }
        else if (substr(kind, 1, 8) == "integer:") {
            choices = tokens(substr(kind, 9, .))
            value = choices[1]
        }
        else if (kind == "greater:1") value = "2"
        st_local("fit_settings", key + "(" + char(34) + value + char(34) + ")")
        st_local("session_settings", "")
        _xhdfe_runtime_prepare()
        _xhdfe_runtime_views()
        canonical = key
        if (key == "rehdfe_cg") canonical = "reghdfe_cg"
        else if (key == "slope_cg_accept") canonical = "cuda_slope_cg_accept"
        if (kind == "switch") value = "1"
        if (key == "cuda_tail_handover") value = "0"
        wire = strupper("XHDFE_" + canonical) + "|1|" + value + char(10)
        assert(st_local("rt_payload") == wire)
        assert(st_local("rt_origins") == canonical + "=1")
    }
    printf("RUNTIME_KEYS %g\n", rows(spec))
}
check_runtime_catalogue()
end

global XHDFE_OPTSETTINGS "gpu_backend(cpu) mlsmr_ac_seed(3) reduced_pcg_trace(2)"
_xhdfe_optsettings "gpu_backend(cuda) mlsmr_skip_pair_dims(0-1;0-2) certify(on)"
assert "`rt_gpu_backend'" == "cuda" & "`rt_src_gpu_backend'" == "1"
assert strpos("`rt_origins'", "mlsmr_ac_seed=2") > 0
assert strpos("`rt_origins'", "certify=1") > 0
assert strpos(`"`rt_requested'"', "0-1 0-2") > 0

_xhdfe_optsettings "session(ignore) mlsmr_skip_pair_dims(none)"
assert "`rt_origins'" == "mlsmr_skip_pair_dims=1"
assert "`rt_requested'" == "mlsmr_skip_pair_dims(none)"
assert "`rt_gpu_backend'" == ""

_xhdfe_optsettings
assert "`rt_gpu_backend'" == "cpu" & "`rt_src_gpu_backend'" == "2"
assert strpos("`rt_origins'", "reduced_pcg_trace=2") > 0

foreach bad in "mlsmr_skip_pair_dims(4:oops)" "mlsmr_ac_seed(-1)" "reduced_pcg_trace(3)" ///
    "gpu_backend(unknown)" "gpu_backend(cpu) gpu_backend(cuda)" "absorption_cache()" ///
    "slope_cg_accept(on) cuda_slope_cg_accept(off)" "p7_refine_dump_dir(.)" {
    capture _xhdfe_optsettings `"`bad'"'
    assert _rc == 198
}

xhdfe, resetoptsettings
assert "$XHDFE_OPTSETTINGS" == ""
display "XHDFE_RUNTIME_PARSER_PASS"
