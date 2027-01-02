*! version 2.48.0 02jan2027
program define xhdfe_p, rclass
    // Note: we IGNORE typlist and generate the newvar as double
    // Note: e(resid) is missing outside of e(sample), so we don't need to condition on e(sample)

    // Intercept -score- and replace with -residuals-
    cap syntax anything [if] [in], SCore
    local was_score = !c(rc)
    if (`was_score') {
        // _score_spec uses r() before it returns the output name.
        if (`: length local if') {
            tempvar selected
            mark `selected' `if' `in'
            local if if `selected'
            local in
        }
        // Resolve wildcard names passed by margins
        _score_spec `anything', score
        local 0 `s(varlist)' `if' `in' , residuals
    }

    syntax newvarname [if] [in] [, XB STDP Residuals D XBD DResiduals]

    // Ensure there is only one option
    opts_exclusive "`xb' `stdp' `residuals' `d' `xbd' `dresiduals'"

    // Default option is xb
    cap opts_exclusive "`xb' `stdp' `residuals' `d' `xbd' `dresiduals' placeholder"
    if (!c(rc)) {
        di as text "(option xb assumed; fitted values)"
        local xb "xb"
    }

    local fixed_effects "`e(absvars)'"
    if ("`fixed_effects'" == "") local fixed_effects "`e(absorb)'"

    // Except for xb and stdp, we need the previously computed residuals
    if ("`xb'" == "" & "`stdp'" == "") {
        _assert ("`e(resid)'" != ""), msg("you must add the {bf:residuals()} option to xhdfe before running this prediction")
        conf numeric var `e(resid)', exact
    }

    // dresiduals needs the variable by contract but computes only y - xb.
    if ("`residuals'`d'`xbd'" != "") {
        // Both identifiers are empty for legacy fits.
        local resid_id : char `e(resid)'[xhdfe_resid_id]
        if (`"`resid_id'"' != `"`e(resid_id)'"') {
            di as err "xhdfe: saved residuals in `e(resid)' do not match this fit (different or missing identifier)"
            di as err "use a different residuals(newvar) for each fit you plan to restore"
            exit 459
        }
    }

    // Evaluate the condition before fvrevar changes r() and reuse it for xb.
    if (`: length local if' & "`d'`xbd'`dresiduals'" != "") {
        marksample selected, novarlist
        local if if `selected'
        local in
    }

    if ("`xb'" != "" | "`stdp'" != "") {
        // xb: normal treatment
        PredictXB `varlist' `if' `in', `xb' `stdp'
    }
    else if ("`residuals'" != "") {
        // resid: just return the preexisting variable
        gen double `varlist' = `e(resid)' `if' `in'
        la var `varlist' "Residuals"
        if (`was_score') return local scorevars `varlist'
    }
    else if ("`d'" != "") {
        // d: y - xb - resid
        tempvar xb
        PredictXB `xb' `if' `in', xb
        quietly fvrevar `e(depvar)'
        gen double `varlist' = `r(varlist)' -  `xb' - `e(resid)' `if' `in'
        la var `varlist' "d[`fixed_effects']"
    }
    else if ("`xbd'" != "") {
        // xbd: y - resid
        quietly fvrevar `e(depvar)'
        gen double `varlist' = `r(varlist)' - `e(resid)' `if' `in'
        la var `varlist' "Xb + d[`fixed_effects']"
    }
    else if ("`dresiduals'" != "") {
        // dresid: y - xb
        tempvar xb
        PredictXB `xb' `if' `in', xb
        quietly fvrevar `e(depvar)'
        gen double `varlist' = `r(varlist)' -  `xb' `if' `in'
    }
    else {
        error 100
    }
end

program PredictXB
    syntax newvarname [if] [in], [*]
    cap matrix list e(b)
    if (c(rc)) {
        gen double `varlist' = 0 `if' `in'
    }
    else {
        _predict double `varlist' `if' `in', `options'
    }
end
