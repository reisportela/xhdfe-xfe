*! xhdfe example 2.41.0 08dec2026
* Requires Stata 16 or later and the xhdfe package on the ado-path.
* auto ships with Stata. This do-file replaces the data in memory.
version 16.0

sysuse auto, clear
keep if !missing(rep78)
generate double log_price = ln(price)
generate double tonnes = weight * 0.00045359237

* Capture the completed frame. The same do-file runs on a CPU.
xhdfeupload log_price tonnes mpg rep78
xhdfe log_price tonnes mpg, absorb(rep78) vce(robust)
predict double fitted_log_price if e(sample), xb

* Reuse the captured columns for a second specification.
xhdfe log_price tonnes, absorb(rep78) vce(robust)
xhdfeupload, clear
