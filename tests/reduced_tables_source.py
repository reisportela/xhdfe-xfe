"""Project the row tables of the reduced tier (24dec2026) out of the authenticated recurrences.

run_group, run_group_joint and run_group_runs hand each part of the right-hand side and of the residuals to rhs_part and
residual_part (src/reduced_schur_pcg.hpp), which run the former loops, or the same sums over tables of rows with the same
bits (tests/reduced_pcg_null_loops_contract.py). Written back, each call is the loop authenticated before that day. A
call missing, repeated or altered must fail.
"""

EDITS = {
    "right-hand side": (
        "        rhs_part<W>(p, cfg, g, rhs_bounds[static_cast<std::size_t>(b)], rhs_bounds[static_cast<std::size_t>(b) + 1U], "
        "col, width,\n                    origin, vbar, corr, acc, st, &hints);\n",
        "        for (int l = rhs_bounds[static_cast<std::size_t>(b)]; l < rhs_bounds[static_cast<std::size_t>(b) + 1U]; ++l)\n"
        "            rhs_segment<W>(p, g, l, col, width, origin, vbar + static_cast<std::size_t>(l) * W,\n"
        "                           corr + static_cast<std::size_t>(l) * W, acc, st, &hints);\n"),
    "residuals": (
        "        residual_part<W>(p, cfg, g, i0, i1, x, vbar, corr, col, res, width, &rows_ahead);\n",
        "        residual_rows<W>(p, g, i0, i1, x, vbar, corr, col, res, width, nullptr, nullptr, &rows_ahead);\n"),
}


def project_tables(text):
    for name, (tables, loop) in EDITS.items():
        assert text.count(tables) == 1, "The row tables changed: " + name
        text = text.replace(tables, loop, 1)
    for left in ("rhs_part", "residual_part"):
        assert left + "<" not in text, "A call by parts is outside the texts known here: " + left
    return text


def reject_tables_controls(text):
    """Each call removed, repeated or with two arguments exchanged: all must fail."""
    rejected = 0
    for name, (tables, loop) in EDITS.items():
        for changed in (text.replace(tables, "", 1), text.replace(tables, tables + tables, 1), text.replace(tables, loop, 1),
                        text.replace(tables, tables.replace("vbar, corr", "corr, vbar", 1), 1)):
            assert changed != text, "A control of the row tables lost its anchor: " + name
            try:
                project_tables(changed)
            except AssertionError:
                rejected += 1
                continue
            raise AssertionError("Row tables negative control passed: " + name)
    return rejected
