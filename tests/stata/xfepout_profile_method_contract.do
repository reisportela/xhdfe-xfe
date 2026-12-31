* Package G (G5, 15dec2026): the method xfepout declares when a mobility profile suggests the Krylov-PCG route
* (Astra's reproducer of round 15, L7 and L24), run by tests/stata/xfepout_profile_method_contract.sh. Sixteen rows,
* a = floor((_n-1)/4), b = mod(_n-1,4), x = sin(_n), y = x + a + b + cos(_n); a version-2 standard profile with the
* signature of that structure (0x78392b71f0530e18), written here; xfepout y x, absorb(a b) generate(p_) mobfile()
* absorptionmethod(auto) abscachemode(off) numthreads(1). Cases and what each must give:
*   k1      suggest_krylov=1                      e(method_used) 9, e(absorption_method) krylov-pcg, 4 iterations
*   k0      suggest_krylov=0                      8, reduced-pcg, 1 iteration (an automatic call since 25dec2026)
*   k1_sig  suggest_krylov=1, another signature   2, symmetric-gauss-seidel, 1 iteration (a safe miss)
*   k1_m1   suggest_krylov=1 and maxiter(1)       r(198): the suggested route keeps the budget and is not replaced
*                                                 (stata/xfepout.sthlp, mobfile())
*   k0_m1   suggest_krylov=0 and maxiter(1)       8, reduced-pcg, 1 iteration
* negative: the profile of k1 suggests nothing (suggest_krylov=0), so that k1's checks must fail.
* One line PFM <case> ok|FAIL ... per case, then PFM_DONE.
*   do xfepout_profile_method_contract.do [negative]
* env: XHDFE_STATA_ADOPATH, the package's stata folder.
args negative
version 16
clear all
set more off
set linesize 255
set processors 4
local pkg : environment XHDFE_STATA_ADOPATH
adopath ++ "`pkg'"
which xfepout
capture program drop pfm_data
program define pfm_data
    clear
    set obs 16
    generate long a = floor((_n-1)/4)
    generate long b = mod(_n-1, 4)
    generate double x = sin(_n)
    generate double y = x + a + b + cos(_n)
end
capture program drop pfm_profile
program define pfm_profile
    args file krylov signature
    tempname h
    file open `h' using "`file'", write text replace
    file write `h' "xhdfe_mobility_profile_v2" _n "profile_kind=standard" _n "signature=`signature'" _n
    file write `h' "suggest_krylov=`krylov'" _n
    file close `h'
end
foreach case in k1 k0 k1_sig k1_m1 k0_m1 {
    local krylov = cond(strpos("`case'", "k1"), 1, 0)
    if "`negative'" == "negative" & "`case'" == "k1" local krylov 0
    local signature 0x78392b71f0530e18
    if "`case'" == "k1_sig" local signature 0x78392b71f0530e19
    local maxiter
    if strpos("`case'", "_m1") local maxiter maxiter(1)
    pfm_profile "profile_`case'.txt" `krylov' `signature'
    pfm_data
    capture noisily xfepout y x, absorb(a b) generate(p_) mobfile("profile_`case'.txt") ///
        absorptionmethod(auto) abscachemode(off) numthreads(1) `maxiter'
    local rc = _rc
    local got "rc=`rc'"
    if `rc' == 0 local got "`got' method_used=`=e(method_used)' absorption_method=`e(absorption_method)' iterations=`=e(iterations)'"
    if "`case'" == "k1" local want "rc=0 method_used=9 absorption_method=krylov-pcg iterations=4"
    else if "`case'" == "k1_m1" local want "rc=198"
    else if inlist("`case'", "k0", "k0_m1") local want "rc=0 method_used=8 absorption_method=reduced-pcg iterations=1"
    else local want "rc=0 method_used=2 absorption_method=symmetric-gauss-seidel iterations=1"
    display "PFM `case' " cond("`got'" == "`want'", "ok", "FAIL") " got: `got' | want: `want'"
}
display "PFM_DONE"
