* Direct SPI calls, including both identifier readers. No ado recoding or option guards.
version 16.0
clear all
set more off
args package
if `"`package'"' == "" local package : environment XHDFE_STATA_ADOPATH
display `"`package'/xhdfe.plugin"'
program __akm_sim_plugin, plugin using(`"`package'/xhdfe.plugin"')

set obs 120
generate double x = _n
generate double z = x/20 + sin(x)
generate double y = x + 2*z + cos(2*x)
generate int w = ceil(x/4)
generate byte f = 1 + mod(x-1,4)
generate double flag = .
generate double bad = .
local akm cfg=task=akm_kss;ncontrols=0;store_effects=0;has_fweight=0;num_threads=2;runtime_environment=0;
local graph cfg=task=akm_leave_out_set;has_fweight=0;num_threads=2;runtime_environment=0;

foreach task in akm graph {
    local dep
    if "`task'" == "akm" local dep y
    plugin call __akm_sim_plugin `dep' w f flag, "``task''"
    assert __xakm_n_workers == 30 & __xakm_n_firms == 4
    assert flag == 1
    foreach id in w f {
        local pair bad f
        if "`id'" == "f" local pair w bad
        foreach value in 1+1e-7 1+2^-52 1.5 -1 2147483648 . {
            quietly replace bad = cond(`id' == 2, `value', `id')
            quietly replace flag = .
            scalar __xakm_n_workers = .
            scalar __xakm_n_firms = .
            capture plugin call __akm_sim_plugin `dep' `pair' flag, "``task''"
            local rc = _rc
            assert `rc' == 198
            assert missing(flag) & missing(__xakm_n_workers) & missing(__xakm_n_firms)
        }
    }
}

foreach count in 1 0 -1 {
    quietly replace flag = .
    capture plugin call __akm_sim_plugin y w f flag, "`akm'compute_se=1;se_nsim=`count';"
    local rc = _rc
    assert `rc' == 198 & missing(flag)
}
foreach count in 0 -1 {
    quietly replace flag = .
    capture plugin call __akm_sim_plugin y w f flag, "`akm'se_nsim=20;eigen_diagnostics=1;eig_trace_nsim=`count';"
    local rc = _rc
    assert `rc' == 198 & missing(flag)
}

plugin call __akm_sim_plugin y w f flag, "`akm'compute_se=0;se_nsim=0;eig_trace_nsim=0;"
assert flag == 1
scalar point = __xakm_kss_var_psi
plugin call __akm_sim_plugin y w f flag, "`akm'compute_se=1;se_nsim=2;seed=3;eig_trace_nsim=0;"
assert __xakm_kss_var_psi == point
assert abs(__xakm_se_var_psi - 0.3791075838755525) < 1e-10
plugin call __akm_sim_plugin y w f flag, "`akm'se_nsim=20;eigen_diagnostics=1;eig_trace_nsim=1;"
assert abs(__xakm_eigshare1_psi - .75) < 1e-10
plugin call __akm_sim_plugin y w f flag, "`akm'sigma_centering=person_year;eigen_diagnostics=1;se_nsim=0;eig_trace_nsim=0;"
assert "`xakm_inference_method'" == "worker_projection" & !missing(__xakm_se_var_psi)

generate double huge = y*1e80
generate double interaction = cond(mod(w+f,2),-1,1)
generate double zero = 0
plugin call __akm_sim_plugin huge w f flag, "`akm'compute_se=1;se_nsim=200;"
assert missing(__xakm_se_var_psi)
assert strpos(`"`xakm_notes'"', "var(psi) was non-finite") > 0
foreach outcome in interaction zero {
    plugin call __akm_sim_plugin `outcome' w f flag, "`akm'compute_se=1;se_nsim=2;seed=3;"
    assert __xakm_se_var_psi == 0
    assert (strpos(`"`xakm_notes'"', "var(psi) was negative") > 0) == ("`outcome'" == "interaction")
}
display "AKM_SIMULATION_STATA_CONTRACT PASS"
