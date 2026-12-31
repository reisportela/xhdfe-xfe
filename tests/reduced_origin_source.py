"""Project the structural origin changes back to the authenticated recurrences."""

BEGIN = '''#if RPCG_REDUCED_ORIGIN
    if (work.origin_plan) {
        bool live[W];
        for (int w = 0; w < W; ++w) live[w] = lane[w].active;
        work.origin_plan->begin_group<W>(g, gv, col0, width, live);
    }
#endif
'''
END = '''
#if RPCG_REDUCED_ORIGIN
    if (work.origin_plan) work.origin_plan->restore<W>(x, col0);
#endif
'''
RUNS_PRODUCT = '''#if RPCG_REDUCED_ORIGIN
            const double* direction = work.origin_plan ? work.origin_plan->right<W>(g, pv) : pv;
            apply_runs<W>(*cfg.runs->runs, g, team, direction, q, *cfg.runs->work);
            if (work.origin_plan) work.origin_plan->left<W>(g, q);
#else
            apply_runs<W>(*cfg.runs->runs, g, team, pv, q, *cfg.runs->work);
#endif
'''
ORIGINAL_RUNS_PRODUCT = "            apply_runs<W>(*cfg.runs->runs, g, team, pv, q, *cfg.runs->work);\n"


def changes(runs=False):
    rhs = "    rep.rhs_seconds += seconds_since(t0);\n"
    finish = "    rep.iterate_seconds += seconds_since(t_iterate);\n    iterating = false;\n"
    edits = [(BEGIN + rhs, rhs), (finish + END, finish)]
    for spaces in (16, 20):
        indent = " " * spaces
        edits.append((indent + "const double physical = work.original_value(i, w, xv);\n" +
                      indent + "acc[2 * W + w] += diag[i] * physical * physical;",
                      indent + "acc[2 * W + w] += diag[i] * xv * xv;"))
    edits += [
        ("ln.s2 = work.origin_energy(ln.w2, w);", "ln.s2 = ln.w2;"),
        ("ln.s2 = work.origin_energy(ln.w2, w) - (fresh[3 * W + w] + fresh[4 * W + w]);",
         "ln.s2 = ln.w2 - (fresh[3 * W + w] + fresh[4 * W + w]);"),
        ("formed_residual_sq<W>(p, g, team, work, work.original_vector<W>(g, x), vbar, corr, T, col, formed_mask, sq);",
         "formed_residual_sq<W>(p, g, team, work, x, vbar, corr, T, col, formed_mask, sq);"),
    ]
    if runs:
        edits.append((RUNS_PRODUCT, ORIGINAL_RUNS_PRODUCT))
    return edits


def project_origin(text, runs=False):
    for current, historical in changes(runs):
        assert text.count(current) == 1, "Origin recurrence block changed: " + current[:80]
        text = text.replace(current, historical, 1)
    return text


def reject_origin_controls(text, runs=False):
    count = 0
    for current, historical in changes(runs):
        for mutated in (historical, current + current, current.replace("work.", "mutated.", 1)):
            assert mutated != current
            try:
                project_origin(text.replace(current, mutated, 1), runs)
            except AssertionError:
                count += 1
                continue
            raise AssertionError("Origin mutation passed: " + current[:80])
    return count
