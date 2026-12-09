*! version 2.41.0 08dec2026
program define _xhdfe_rgpu_load
    version 16.0
    quietly findfile xhdfe_rgpu.ado
    local rgpu_ado_file `"`r(fn)'"'
    local folder = substr(`"`rgpu_ado_file'"', 1, strlen(`"`rgpu_ado_file'"') - strlen("xhdfe_rgpu.ado"))
    local rgpu_loader_file `"`folder'xhdfe_rgpu_loader.py"'
    local layout = subinstr(`"`folder'"', char(92), "/", .)
    if (!fileexists(`"`rgpu_loader_file'"') & substr(`"`layout'"', -3, .) == "/x/") {
        local rgpu_loader_file `"`layout'../py/xhdfe_rgpu_loader.py"'
    }
    python script `"`rgpu_loader_file'"'
end
