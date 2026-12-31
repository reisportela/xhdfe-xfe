* The synthetic panel of tests/stata/reduced_pcg_fine_request_contract.sh (package D, 23nov2026):
* about 2.4 M rows, 300 000 workers, 80 000 firms (their rows of the reduced vector take 2.5 MB at
* 4 lanes, so the kernel of the segment pass runs) and 12 years (small levels, so the factor of the
* finer blocks changes the last bits). Public by construction. env: FR_DATA (the .dta to write).
version 18.0
clear all
set more off
local DATA : environment FR_DATA
set seed 20261123
set obs 300000
gen long worker = _n
gen int rows = 4 + floor(9 * runiform())
gen int start = floor(2 * runiform())
gen long home = floor(80000 * runiform())
gen double wfe = rnormal()
expand rows
sort worker, stable
by worker: gen int year = min(start + _n - 1, 11)
gen long firm = cond(runiform() < 0.2, floor(80000 * runiform()), home)
gen double x1 = rnormal()
gen double x2 = 1000 + rnormal()
gen double e = 0.3 * rnormal()
gen long row = _n
sort firm row
by firm: gen double ffe = rnormal() if _n == 1
by firm: replace ffe = ffe[1]
sort year row
by year: gen double yfe = rnormal() if _n == 1
by year: replace yfe = yfe[1]
sort row
gen double y = 0.5 * x1 + 0.01 * x2 + wfe + ffe + yfe + e
keep worker firm year y x1 x2
compress
save "`DATA'", replace
