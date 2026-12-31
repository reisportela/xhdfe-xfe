* later_additions.do (24dec2026), run by the comparisons of wide_id_read_contract.do, shared_fe_coding_contract.do and
* esample_marker_contract.do right after their merge, on tag kind name i j value text value_b text_b _merge (the
* reference is the using side, _b). It does for these datasets what later_compare.py does for the text dumps, and says
* why; see also later_switches.sh. All three are beside this file in the repository.
*   - a name that no fit of the reference posts is an addition: listed and left out. A name that the reference posts
*     and this package lacks stays, and fails the comparison;
*   - the scalar F, which since 27dec2026 is posted as missing when it cannot be computed: one that is missing here, in a
*     fit where the reference posts no F, is left out and its fit listed. No other F is.
*   - when the catalogues of settings differ (rows of an e(opt_*) matrix on one side only), the e(opt_*) macros and
*     matrices, which describe the catalogue and the leg's own settings, are left out of both sides;
*   - e(cmdline) begins with the command's name since 2.44: the reference's is compared with that name before it. The
*     absorbed terms are named as they were typed since 2.44 (an earlier package shows a time-series term as its
*     temporary variable, and slopes in e(extended_absvars) unexpanded): e(absvars) and e(extended_absvars) of the
*     fits with slopes are left out of both sides;
*   - a number that differs from the reference's by the rounding of another build is counted, listed and set to it:
*     1e-11 of the largest element for a matrix, 1e-11*max(1, |value|) for a scalar, 25% for the condition numbers of
*     MLSMR and the absolute residual where it stopped, 0.2% for its iterations. Legs of one package against each other
*     get no such allowance.
quietly {
    count if _merge != 3 & kind == "matrix" & substr(name, 1, 4) == "opt_"
    local later_catalogue = r(N) > 0
    if (`later_catalogue') drop if substr(name, 1, 4) == "opt_" & kind != "scalar"
    generate byte later_ref = _merge != 1
    bysort kind name (later_ref): replace later_ref = later_ref[_N]
    generate str64 later_name = kind + ":" + name if !later_ref
    levelsof later_name, local(later_names) clean
    drop if !later_ref
    generate byte later_f = kind == "scalar" & name == "F" & missing(value) & _merge == 1
    levelsof tag if later_f, local(later_ftags) clean
    drop if later_f
    generate byte later_cmd = kind == "macro" & name == "cmdline" & i == 1 & _merge == 3 & ///
        substr(text, 1, 6) == "xhdfe " & substr(text_b, 1, 6) != "xhdfe "
    replace text_b = "xhdfe " + text_b if later_cmd
    replace value_b = value_b + 6 if later_cmd
    drop if "`later_names'" != "" & inlist(name, "absvars", "extended_absvars") & ///
        (strpos(text, "#c.") | strpos(text_b, "#c."))
    generate double later_size = abs(value_b)
    bysort tag kind name (i j): egen double later_max = max(later_size)
    generate double later_allowed = 1e-11 * cond(kind == "matrix", later_max, max(1, later_size))
    replace later_allowed = .25 * later_size if kind == "scalar" & ///
        (substr(name, 1, 15) == "krylov_max_cond" | name == "abs_residual")
    replace later_allowed = .002 * later_size if kind == "scalar" & inlist(name, "iterations", "ic")
    generate byte later_round = "`later_names'" != "" & inlist(kind, "scalar", "matrix") & value != value_b & ///
        !missing(value, value_b) & abs(value - value_b) <= later_allowed & strpos(name, "elapsed") == 0
    levelsof name if later_round, local(later_rounded) clean
    count if later_round
    local later_count = r(N)
    replace value_b = value if later_round
    drop later_*
    sort tag kind name i j
}
noisily display as text "e(opt_*) left out, another catalogue of settings: `later_catalogue'"
noisily display as text "results the reference does not post: `later_names'"
noisily display as text "e(F) missing here and not posted by the reference: `later_ftags'"
noisily display as text "within the rounding of another build: `later_count' (`later_rounded')"
