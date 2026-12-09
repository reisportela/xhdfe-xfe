noi di as text "xhdfe certification: compatibility options and singleton behavior"

sysuse auto, clear
drop if missing(rep78)

xhdfe price weight gear_ratio, absorb(turn trunk) vce(robust) ///
    level(90) tolerance(1e-8) acceleration(none) transform(cimmino) prune ///
    noheader notable nofootnote
assert e(drop_singletons) == 1
assert e(num_singletons) == 10
assert e(N) == 59

* level() takes what Stata's estimation commands take, 10 to 99.99 with at most
* two decimals, also a decimal that is not exact in binary (up to 2.39.0,
* level(99.9) stopped the fit with r(198)); the interval is the t interval at
* that level. Other values stop with r(198).
tempname opt_T
foreach L in 99.9 99.99 68.27 97.5 {
    quietly xhdfe price weight gear_ratio, absorb(turn trunk) level(`L')
    assert r(level) == `L'
    matrix `opt_T' = r(table)
    scalar opt_t = invttail(e(df_r), (100 - `L') / 200)
    assert reldif(`opt_T'[5,1], _b[weight] - opt_t * _se[weight]) < 1e-12
    assert reldif(`opt_T'[6,1], _b[weight] + opt_t * _se[weight]) < 1e-12
}
foreach L in 9.99 99.995 100 {
    capture quietly xhdfe price weight gear_ratio, absorb(turn trunk) level(`L')
    assert _rc == 198
}

xhdfe price weight gear_ratio, absorb(turn trunk) vce(robust) ///
    level(90) tolerance(1e-8) acceleration(none) transform(cimmino) prune keepsingletons ///
    noheader notable nofootnote
assert e(drop_singletons) == 0
assert e(num_singletons) == 0
assert e(N) == 69

xhdfe price weight gear_ratio, absorb(turn trunk) tolerance(1e-5) ///
    noheader notable nofootnote
local loose_ic = e(ic)
assert e(ic) < .

xhdfe price weight gear_ratio, absorb(turn trunk) tolerance(1e-10) ///
    noheader notable nofootnote
assert e(ic) < .
assert `loose_ic' <= e(ic)

xhdfe price weight gear_ratio, absorb(turn trunk) tolerance(1e-8) ///
    tolerancemode(reghdfe-comparable) absorptionmethod(auto) noheader notable nofootnote
assert "`e(tolerance_mode)'" == "reghdfe-comparable"
assert e(absorption_method_used) < .

exit
