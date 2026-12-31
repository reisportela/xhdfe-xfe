"""Authenticate the Windows continuation against the 0268f4d0f recurrences.

The eight consolidated patches replace one CPU and joint search block and
insert eleven exact, guarded blocks in the joint body. Project those edits
back to the historical text before using the existing S1, runs and CUDA
contracts. Each insertion is authenticated at its original surrounding
anchors; the historical and consolidated full-function hashes are retained.
"""
import hashlib


CPU_HISTORICAL = "8280e99c564a3d582e96b721127cc8e7a91469d4790a938c04cfcac0a165d7e0"
CPU_CONSOLIDATED = "2d9c9595bc84c71318e6fd4445e85e6c769396df3410c55fe15dc46af1cbd10d"
JOINT_HISTORICAL = "eb34efab11349611c9e982cf636422e59652528d27a34ae1d4a9f13246d5d21c"
JOINT_CONSOLIDATED = "3326878f490b14cf8366ec3590a2e5464a282f863f848d7ee371c81c736d69fa"

SEARCH_OLD = (
    "        apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);\n"
    "        lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {\n"
    "            const std::size_t base = static_cast<std::size_t>(i) * W;\n"
    "            for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];\n"
    "        });\n"
)
SEARCH_NEW = (
    "        bool compressed = false;\n"
    "#if RPCG_SHORT_INTERVALS\n"
    "        if constexpr (W == 4) compressed = try_short_interval_search(cfg, g, team, pv, q, work, tot);\n"
    "#endif\n"
    "        if (!compressed) {\n"
    "            apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);\n"
    "            lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {\n"
    "                const std::size_t base = static_cast<std::size_t>(i) * W;\n"
    "                for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];\n"
    "            });\n"
    "        }\n"
)
SEARCH_LEFT = "            return finish(Decline::Ceiling);\n        }\n"
SEARCH_RIGHT = "        double alpha[W];\n"

# Ordered by occurrence in run_group_joint. Each row gives the two exact
# anchors, SHA-256 of the inserted text (including final newline), line count,
# and a meaningful mutation for the negative control. The final paired
# branch terminator is separate from the periodic audit/trace block.
JOINT_INSERTIONS = (
    ("rhs_plan",
     "    const AheadHints hints = position_hints(g, work.prefetch_cells, static_cast<std::size_t>(W));\n",
     "    team.run(rparts, [&](int b) {\n",
     "ece1f3086892ecd178cbb6df5844dbe46caa9db96f28dc5c0b6bf631f840d286", 3,
     "rhs_avx2_plan<W>", "rhs_avx2_plan<1>"),
    ("rhs_part",
     "        // precision of the deviations, not of the mean (rhs_segment).\n",
     "        for (int l = rhs_bounds[static_cast<std::size_t>(b)]; l < rhs_bounds[static_cast<std::size_t>(b) + 1U]; ++l)\n",
     "cbeafd9d5c2b4908ea9736bd24987418e0a15d8dbedffe27b5d8668916504147", 4,
     "if (!rhs_avx2_try_part<W>", "if (rhs_avx2_try_part<W>"),
    ("rhs_finish", "        });\n    }\n", "    Lane lane[W];\n",
     "bd8ba6ee4971560428cc7795ad226d5c21f675f143085f4b1108f1826d183411", 3,
     "rhs_avx2_finish<W>", "rhs_avx2_finish<1>"),
    ("direct_gram", "        return false;\n    };\n", "    while (any_active()) {\n",
     "aa71793bd52d5fd7f52071d9b1df9a27c083d82cb93ef4ca3ca9d871b0bdb68d", 18,
     "if (cfg.direct_band && any_active())", "if (cfg.direct_band || any_active())"),
    ("jacobi_count", "        ++k;\n", "        bool candidate[W];\n",
     "b43b1a7984ccee020f04e9765a5c5751c2a93b4b05131925df1373c3a45a5e0c", 3,
     "++rep.escalation.direct.jacobi_steps", "--rep.escalation.direct.jacobi_steps"),
    ("paired_tiles", "    iterating = false;\n\n",
     "    // a1 = mean over each level of e of (v - D2 x) = hi + (delta - mean(D2 x)),\n",
     "c750bd83d09c050c213a20707a0bad32a94a238bd537bc3dda4f4dedc295682b", 28,
     "if constexpr (W == 8)", "if constexpr (W == 4)"),
    ("periodic_residual_plan",
     "    // on every segment; hi stays in vbar, the small part replaces delta.\n"
     "    t0 = std::chrono::steady_clock::now();\n",
     "    const int all_parts = static_cast<int>(g.all_bounds.size()) - 1;\n",
     "68a9903c1ef3a14de18efa1ee6b05df6659538ccfb64a7dd95b7e81224405e16", 28,
     "gram_checked && gram->begin_group", "gram_checked || gram->begin_group"),
    ("periodic_recovery", "    team.run(all_parts, [&](int b) {\n",
     "        for (int l = g.all_bounds[static_cast<std::size_t>(b)]; l < g.all_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {\n",
     "6fbbe270676bf05eecc2d139867c0292931dbe1d749795e1b92f5c02f6ce7b3a", 14,
     "periodic_residual_fp() == residual_controls", "periodic_residual_fp() != residual_controls"),
    ("fused_gram_output",
     "    const AheadHints rows_ahead = row_hints(p, g, work.prefetch_cells, static_cast<std::size_t>(W));\n",
     "    team.run(parts, [&](int b) {\n",
     "36382ae8e62ae8e80796ec1786b914d3fa4332a8eb81a723220d7f328bf44753", 104,
     "if (residual_audit && reuse)", "if (residual_audit || reuse)"),
    ("periodic_audit_and_trace", "    rep.residual_seconds += seconds_since(t0);\n",
     "\n#endif\n    report_lanes();\n    return Decline::None;\n",
     "8d61c3936a59fb5dfea6e5e23630ffdad0260d788a10c6ad097d790f4f1c1a79", 40,
     "if (avx_audit &&", "if (avx_audit ||"),
    ("paired_branch_end", "    rep.residual_seconds += seconds_since(t0);\n\n",
     "    report_lanes();\n    return Decline::None;\n",
     "9a349bbd1a21104f051e34b2c8a9e70cc7fbb50bc19a67781f2a140c386d9438", 1,
     "#endif", "#else"),
)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def restore_search(text):
    assert text.count(SEARCH_NEW) == 1, "Windows interval dispatch changed"
    assert text.count(SEARCH_LEFT + SEARCH_NEW + SEARCH_RIGHT) == 1, "Interval dispatch moved"
    return text.replace(SEARCH_NEW, SEARCH_OLD, 1)


def historical_cpu(text):
    restored = restore_search(text)
    assert digest(restored) == CPU_HISTORICAL, "Historical CPU recurrence changed"
    assert digest(text) == CPU_CONSOLIDATED, "Consolidated CPU recurrence changed"
    return restored


def project_joint(text):
    projected = text
    regions = []
    removed = 0
    for name, left, right, expected, lines, old, new in JOINT_INSERTIONS:
        assert projected.count(left) == projected.count(right) == 1, f"Windows joint {name} lost an anchor"
        begin = projected.index(left) + len(left)
        end = projected.index(right)
        assert begin <= end, f"Windows joint {name} moved"
        block = projected[begin:end]
        assert block.count("\n") == lines and digest(block) == expected, f"Windows joint {name} changed"
        regions.append((name, begin + removed, end + removed, old, new))
        projected = projected[:begin] + projected[end:]
        removed += len(block)
    restored = restore_search(projected)
    assert digest(restored) == JOINT_HISTORICAL, "Historical joint recurrence changed"
    assert digest(text) == JOINT_CONSOLIDATED, "Consolidated joint recurrence changed"
    return restored, regions


def historical_joint(text):
    return project_joint(text)[0]


def search_controls(text):
    assert text.count(SEARCH_NEW) == 1
    return {
        "interval dispatch omitted": text.replace(SEARCH_NEW, SEARCH_OLD, 1),
        "interval dispatch duplicated": text.replace(SEARCH_NEW, SEARCH_NEW + SEARCH_NEW, 1),
        "interval width changed": text.replace(SEARCH_NEW, SEARCH_NEW.replace("W == 4", "W == 8"), 1),
        "interval fallback condition changed": text.replace(SEARCH_NEW, SEARCH_NEW.replace("if (!compressed)", "if (compressed)"), 1),
        "interval search on x": text.replace(SEARCH_NEW, SEARCH_NEW.replace("try_short_interval_search(cfg, g, team, pv, q", "try_short_interval_search(cfg, g, team, x, q"), 1),
    }


def joint_controls(text):
    _, regions = project_joint(text)
    controls = search_controls(text)
    for name, begin, end, old, new in regions:
        block = text[begin:end]
        assert block.count(old) == 1, f"Negative control lost anchor: {name}"
        controls[name + " removed"] = text[:begin] + text[end:]
        controls[name + " duplicated"] = text[:begin] + block + text[begin:]
        controls[name + " altered"] = text[:begin] + block.replace(old, new, 1) + text[end:]
    return controls


def reject_controls(controls, check):
    for name, changed in controls.items():
        try:
            check(changed)
        except AssertionError:
            continue
        raise AssertionError(f"Windows recurrence negative control passed: {name}")
    return len(controls)
