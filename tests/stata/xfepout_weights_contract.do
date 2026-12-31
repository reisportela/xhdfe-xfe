* xfepout with one weight much larger than the others (24dec2026, docs/LICOES_AUDITORIA_244_20261224.md).
* Its default sweeps used to stop with the light rows still wrong, and said nothing: up to 1.5 standard
* deviations of the residual with one weight of 2^30. Every row is held here to the residual that regress
* leaves with indicators for both effects. A refusal is an answer too, but not the only one.
* The largest limit is that of regress, which itself is 1e-5 away from the exact residual at 2^30.
version 16
clear all
set more off
set linesize 160
args backend
if ("`backend'" == "") local backend cpu
local adopath : env XHDFE_STATA_ADOPATH
if (`"`adopath'"' != "") adopath ++ `"`adopath'"'
which xfepout

foreach power in 0 12 16 20 30 {
    local worst = 0
    local refused = 0
    forvalues seed = 1/12 {
        quietly {
            clear
            set seed `=1000 + `seed''
            set obs 240
            gen long worker = ceil(_n / 8)
            gen long firm = mod(ceil(worker * 8 / 30) + (runiform() < .25) * ceil(7 * runiform()), 8) + 1
            gen double effect = 0
            forvalues j = 1/8 {
                local a = round(rnormal() * 4, 1/256)
                replace effect = `a' if firm == `j'
            }
            gen double x = round(rnormal(), 1/256) + effect
            gen double y = .5 * x + round(rnormal(), 1/256) + 4 * effect
            gen double w = 1
            replace w = 2^`power' if _n == ceil(240 * runiform())
            capture xfepout y x [aweight = w], absorb(worker firm) generate(p_) gpubackend(`backend')
            if (_rc) {
                local ++refused
                continue
            }
            foreach v in y x {
                regress `v' i.worker i.firm [aweight = w]
                predict double e_`v', residuals
                gen double d_`v' = abs(p_`v' - e_`v')
                summarize d_`v', meanonly
                local away = r(max)
                summarize e_`v'
                local worst = max(`worst', `away' / r(sd))
            }
        }
    }
    display "ROWS weight 2^`power': worst " %8.1e `worst' " standard deviations, " `refused' " of 12 refused"
    assert `worst' < cond(`power' < 30, 1e-6, 1e-4)
    assert `refused' < 6
}

display "XFEPOUT_WEIGHTS_CONTRACT_PASS `backend'"
