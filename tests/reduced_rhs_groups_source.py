"""Authenticate the two C1 insertions before the historical source projections.

The old RHS, its Windows specialisation and its reduction remain between the
guards. Remove only the two literal insertions. The subsequent contracts still
authenticate every line that remains.
"""

HINTS = "    const AheadHints hints = position_hints(g, work.prefetch_cells, static_cast<std::size_t>(W));\n"
ROUTE = {"cpu": 'work.ssor ? "ssor" : "jacobi"', "joint": '"joint"', "runs": '"runs"',
         "cuda": '"cuda"', "cuda_device": '"cuda_device"'}
FIRST = {
    "cpu": "    if (p.weights != nullptr) weighted_rhs<W>(",
    "joint": "#if RPCG_RHS_AVX2\n    auto rhs_simd = rhs_avx2_plan<W>(",
    "runs": "    team.run(rparts, [&](int b) {\n",
}
FIRST["cuda"] = FIRST["cuda_device"] = FIRST["runs"]
LAST = "                gv[i] = sum;\n            }\n        });\n    }\n"
FINISH = (
    "#if RPCG_RHS_AVX2\n"
    "    if (p.weights == nullptr) rhs_avx2_finish<W>(rhs_simd, p, cfg, g, team, work, rep, rhs_bounds, col0, width, col, origin, hints, t0);\n"
    "#endif\n"
)
CLOSE = "#if RPCG_RHS_GROUPS\n    }\n#endif\n"
LANES = "    Lane lane[W];\n"


def opening(route):
    return (
        "#if RPCG_RHS_GROUPS\n"
        "    if (!rhs_groups::run(p, cfg, g, team, work, rep, col0, width, W, rhs_bounds, col, origin, hints,\n"
        f"                         {ROUTE[route]})) {{\n"
        "#endif\n"
    )


def project(text, route):
    start = opening(route)
    end = LAST + (FINISH if route == "joint" else "")
    assert text.count(start) == text.count(CLOSE) == 1, "The grouped RHS guards must each occur once"
    assert text.count(HINTS + start + FIRST[route]) == 1, "The grouped RHS must precede the original pass"
    assert text.count(end + CLOSE + LANES) == 1, "The grouped RHS must also guard the reduction"
    old = text.replace(start, "", 1).replace(CLOSE, "", 1)
    assert "rhs_groups" not in old and "RPCG_RHS_GROUPS" not in old, "Unexpected grouped RHS code"
    return old


def project_rhs_groups(text, route):
    old = project(text, route)
    start = opening(route)
    mutants = (
        text.replace(start, "", 1),
        text.replace(start, start + start, 1),
        text.replace(HINTS + start, start + HINTS, 1),
        text.replace(start, start.replace("!rhs_groups", "rhs_groups"), 1),
        text.replace(start, start.replace("col0, width", "width, col0"), 1),
        text.replace(start, start.replace("origin, hints", "hints, origin"), 1),
        text.replace(start, start.replace(ROUTE[route], '"other"'), 1),
        text.replace(start, start.replace("#if RPCG_RHS_GROUPS", "#if 1"), 1),
        text.replace(CLOSE, "", 1),
        text.replace(CLOSE, CLOSE + CLOSE, 1),
        text.replace(CLOSE + LANES, LANES + CLOSE, 1),
        text.replace(CLOSE, CLOSE.replace("    }", "    } else {}"), 1),
    )
    for i, changed in enumerate(mutants):
        assert changed != text, f"RHS negative control {route} {i} lost its anchor"
        try:
            project(changed, route)
        except AssertionError:
            continue
        raise AssertionError(f"RHS negative control {route} {i} passed")
    return old
