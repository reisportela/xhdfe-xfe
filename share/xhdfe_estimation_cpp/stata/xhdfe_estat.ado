*! version 2.47.0 31dec2026
program xhdfe_estat, rclass
    version `=cond(c(version)<14, c(version), 13)'
    if ("`e(cmd)'" != "xhdfe") {
        error 301
    }

    gettoken key 0 : 0, parse(", ")
    local lkey = length(`"`key'"')

    if `"`key'"' == substr("summarize", 1, max(2, `lkey')) {
        syntax [anything] , [*] [noheader]
        // estat_summ confirms every word of e(clustvar) as a variable. During
        // the call an interaction a#b is there as the variables a and b.
        local clustvar "`e(clustvar)'"
        local components : subinstr local clustvar "#" " ", all
        local components : list uniq components
        if (strpos("`clustvar'", "#")) {
            nobreak {
                mata: st_global("e(clustvar)", st_local("components"))
                capture noisily break estat_summ `anything', `options' noheader
                local rc = _rc
                mata: st_global("e(clustvar)", st_local("clustvar"))
            }
            if (`rc') exit `rc'
        }
        else estat_summ `anything', `options' noheader
    }
    else if `"`key'"' == "vce" {
        vce `0'
    }
    else if `"`key'"' == "ic" {
        syntax, [*]
        estat_default ic, df(`=e(df_m)+1') `options'
    }
    else if `"`key'"' == substr("firststage", 1, max(5, `lkey')) {
        _xhdfe_firststage `0'
    }
    else {
        di as error `"invalid subcommand `key'"'
        exit 321
    }
    return add
end

program define _xhdfe_firststage, rclass
    version 16.0
    syntax [, FIRST Level(cilevel)]
    if ("`e(endogenous)'" == "") {
        di as err "estat firststage requires an xhdfe IV regression"
        exit 321
    }
    tempname results gpuused held
    capture confirm matrix e(first)
    local cached = !_rc
    if (`cached' & "`first'" == "") {
        matrix `results' = e(first)
        matrix `gpuused' = e(first_gpu_used)
    }
    else {
        tempvar touse
        // Only a nosample fit still in progress supplies its temporary marker.
        local sample "`e(_firststage_sample)'"
        if ("`sample'" == "") quietly generate byte `touse' = e(sample)
        else quietly generate byte `touse' = `sample'
        quietly count if `touse'
        if (r(N) == 0) {
            di as err "the IV estimation sample is unavailable; specify first or ffirst at estimation time when using nosample"
            exit 498
        }
        local endog "`e(endogenous)'"
        local exog "`e(exogenous)'"
        local inst "`e(instruments)'"
        // Check the declaration without running tsset, which can sort the data.
        if ("`e(firststage_ts)'" != "") {
            local fs_time : char _dta[_TStvar]
            local declaration "`fs_time'"
            if (strpos("`e(firststage_ts)'", "|")) {
                local fs_panel : char _dta[_TSpanel]
                local fs_delta : char _dta[_TSdelta]
                if ("`fs_panel'" == "") local fs_panel : char _dta[iis]
                if ("`fs_time'" == "") local fs_time : char _dta[tis]
                local declaration "`fs_panel'|`fs_time'|`fs_delta'"
            }
            if ("`declaration'" != "`e(firststage_ts)'") {
                di as err "the time declaration for the first stage has changed"
                di as err "restore the original tsset or xtset before refitting, or use the stored summary if available"
                exit 459
            }
        }
        // Older estimates lack these names and retain their original options.
        if ("`e(firststage_inputs)'" != "") confirm variable `e(firststage_inputs)', exact
        local fsopts `"`e(firststage_options)'"'
        local firststage_settings `"`e(opt_firststage_settings)'"'
        local replay
        if (`"`firststage_settings'"' != "") {
            if (strpos(`"`firststage_settings'"', "snapshot(") == 1) local replay replay
            local fsopts `"`fsopts' optsettings(`firststage_settings')"'
        }
        local wopt
        if ("`e(wtype)'" != "") {
            local wexp "`e(wexp)'"
            if ("`e(firststage_wvar)'" != "") local wexp "=`e(firststage_wvar)'"
            local wopt "[`e(wtype)'`wexp']"
        }
        local exogopt
        if ("`exog'" != "") local exogopt "exogenous(`exog')"
        local output = cond(c(noisily), "noisily", "quietly")
        _estimates hold `held', copy restore
        capture `output' _xhdfe_firststage_fit, sample(`touse') ///
            endogenous(`endog') instruments(`inst') `exogopt' ///
            fitoptions(`fsopts') weightoptions(`wopt') `first' `replay' level(`level')
        local rc = _rc
        if (!`rc') {
            matrix `results' = r(first)
            matrix `gpuused' = r(first_gpu_used)
        }
        _estimates unhold `held'
        if (`rc') exit `rc'
    }
    _xhdfe_firststage_display, results(`results')
    return matrix first = `results'
    return matrix first_gpu_used = `gpuused'
end

program define _xhdfe_firststage_fit, rclass
    version 16.0
    syntax, SAMPLE(varname numeric) ENDOGenous(varlist numeric) ///
        INSTRuments(varlist numeric) [EXOGenous(varlist numeric) ///
        FITOptions(string asis) WEIGHTOptions(string asis) FIRST REPLAY Level(cilevel)]
    tempname results gpuused rssu chi2
    local nendog : word count `endogenous'
    matrix `results' = J(5, `nendog', .)
    matrix rownames `results' = pr2 F df df_r pvalue
    matrix colnames `results' = `endogenous'
    matrix `gpuused' = J(2, `nendog', .)
    matrix rownames `gpuused' = unrestricted restricted
    matrix colnames `gpuused' = `endogenous'
    matrix `chi2' = J(1, `nendog', .)
    matrix rownames `chi2' = chi2
    local has_chi2 0
    if ("`replay'" != "") local replay ":xhdfe_firststage:"
    local j 0
    foreach d of local endogenous {
        local ++j
        quietly xhdfe `replay' `d' `exogenous' `instruments' if `sample' `weightoptions', `fitoptions'
        quietly assert e(sample) == `sample'
        scalar `rssu' = e(rss)
        matrix `gpuused'[1, `j'] = e(gpu_used)
        if ("`first'" != "") {
            di as txt _n "First-stage regression of `d'"
            xhdfe, level(`level')
        }
        // Stata omits redundant restrictions and reports the effective rank.
        // Undefined tests (e.g. zero residual df) remain missing.
        capture quietly testparm `instruments'
        if (!_rc) {
            matrix `results'[2, `j'] = r(F)
            matrix `results'[3, `j'] = r(df)
            matrix `results'[4, `j'] = r(df_r)
            matrix `results'[5, `j'] = r(p)
            // When e(df_r) is missing, as after ssc(t.df=inf), the test is a
            // chi-squared one: r(p) is its p-value, and there is no F.
            if (!missing(r(chi2))) {
                matrix `chi2'[1, `j'] = r(chi2)
                local has_chi2 1
            }
        }
        quietly xhdfe `replay' `d' `exogenous' if `sample' `weightoptions', `fitoptions'
        quietly assert e(sample) == `sample'
        matrix `gpuused'[2, `j'] = e(gpu_used)
        if (!missing(e(rss), `rssu') & e(rss) > 0) {
            matrix `results'[1, `j'] = max(0, min(1, 1 - `rssu' / e(rss)))
        }
    }
    // The statistic is a sixth row, there only for these tests.
    if (`has_chi2') matrix `results' = `results' \ `chi2'
    return matrix first = `results'
    return matrix first_gpu_used = `gpuused'
end

program define _xhdfe_firststage_display
    version 16.0
    syntax, RESULTS(name)
    local endog : colnames `results'
    // The row chi2 is there when the tests are chi-squared ones, without a denominator (see _xhdfe_firststage_fit).
    local chi2 = rownumb(`results', "chi2")
    local test = cond(missing(`chi2'), "F-test", "chi-squared test")
    di as txt _n "First-stage tests of excluded instruments"
    di as txt "{hline 79}"
    if (missing(`chi2')) di as txt %16s "Variable" _col(19) %10s "Partial R2" ///
        _col(32) %10s "F" _col(45) %7s "df1" _col(55) %9s "df2" _col(68) %10s "Prob > F"
    else di as txt %16s "Variable" _col(19) %10s "Partial R2" ///
        _col(32) %10s "chi2" _col(45) %7s "df" _col(67) %11s "Prob > chi2"
    di as txt "{hline 79}"
    local j 0
    foreach d of local endog {
        local ++j
        // The denominator degrees of freedom of the inference, whole or not: ssc(t.df=2.5).
        local df2_format = cond(`results'[4,`j'] == int(`results'[4,`j']), "%9.0f", "%9.0g")
        if (missing(`chi2')) di as txt %16s abbrev("`d'", 16) as res ///
            _col(19) %10.6f `results'[1,`j'] _col(32) %10.3f `results'[2,`j'] ///
            _col(45) %7.0f `results'[3,`j'] _col(55) `df2_format' `results'[4,`j'] ///
            _col(68) %10.4f `results'[5,`j']
        else di as txt %16s abbrev("`d'", 16) as res ///
            _col(19) %10.6f `results'[1,`j'] _col(32) %10.3f `results'[`chi2',`j'] ///
            _col(45) %7.0f `results'[3,`j'] _col(68) %10.4f `results'[5,`j']
    }
    di as txt "{hline 79}"
    di as txt "Excluded instruments: `e(instruments)'"
    local clusters
    if ("`e(clustvar)'" != "") local clusters " (`e(clustvar)')"
    di as txt "VCE: `e(vce)'`clusters'"
    if (colsof(`results') > 1) {
        di as txt "Each `test' assesses the excluded instruments in one first-stage equation."
    }
end
