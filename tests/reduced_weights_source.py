"""Project the weighted fits of the reduced tier (24dec2026) out of the authenticated recurrences.

run_group and run_group_joint serve weighted fits with the functions of src/reduced_schur_weighted.hpp. Each place where
they do so is one of the texts below, guarded by p.weights, by a limit that only a weighted fit sets, or by a pass that
only a weighted fit has. Without them the copies are the recurrences authenticated before that day, so a fit without
weights runs the arithmetic it ran. Any other change, or one of these texts missing, repeated or altered, must fail.
"""


def last_pass(indent):
    blank = " " * indent
    return f"\n{blank}if (!p.last_pass) {{\n{blank}    halted = true;\n{blank}    break;\n{blank}}}\n"


# name: (the text with weights, the authenticated text, times in run_group, times in run_group_joint)
EDITS = {
    "right-hand side": (
        "    if (p.weights != nullptr) weighted_rhs<W>(p, cfg, g, team, rhs_bounds, col, width, origin, vbar, corr, gv, x, "
        "stats);\n    else team.run(rparts, [&](int b) {\n",
        "    team.run(rparts, [&](int b) {\n", 1, 1),
    "end of the right-hand side": ("    if (p.weights == nullptr) rhs_avx2_finish<W>(", "    rhs_avx2_finish<W>(", 0, 1),
    "halted": (
        "    bool halted = false;  // the pass ends here, and the next one starts from the residuals of its x\n", "", 1, 1),
    "step and stop kept": ("            work.lane_step[w] = ln.step;\n            work.lane_stop[w] = out.stop;\n", "", 1, 1),
    "scales": (
        "    if (p.weights != nullptr) {\n        const Decline scaled = weighted_scales<W>(p, cfg, g, work, rparts, col0, "
        "width, lane, &rep.decline_column);\n        if (scaled != Decline::None) return finish(scaled);\n    } else {\n",
        "    {\n", 1, 1),
    "Chat of the first residual": ("\n    if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, tot + W);\n", "\n", 1, 1),
    "Chat of an iteration": ("\n        if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, tot + W);\n", "\n", 1, 1),
    "Chat of the replaced residual": (
        "\n            if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, fresh + W);\n", "\n", 1, 1),
    "nothing left": ("        if (!(ln.rho > 0.0) || (p.pass > 0 && nothing_left(cfg, ln))) {\n",
                     "        if (!(ln.rho > 0.0)) {\n", 1, 1),
    "moments": (
        "            if (cfg.moment_stop > 0.0) ln.moments = weighted_moments(cfg, ln, rho, s);\n"
        "            const bool test_chat = ln.chat <= cfg.chat_stop && ln.moments <= 1.0;\n",
        "            const bool test_chat = ln.chat <= cfg.chat_stop;\n", 1, 1),
    "breakdown before the last pass": (last_pass(16), "\n", 1, 1),
    "stall before the last pass": (last_pass(24), "\n", 1, 1),
    "projection before the last pass": (last_pass(28), "\n", 1, 1),
    "leaving a halted pass": ("        if (halted) break;\n", "", 2, 2),
    "largest step": ("            if (cfg.weighted_passes > 1) weighted_step(ln, alpha[w], 2.0 * g.nb * k);\n", "", 1, 1),
    "measure of the progress": (
        "cfg.chat_stop > 0.0 ? std::max(ln.chat / cfg.chat_stop, ln.moments)\n",
        "cfg.chat_stop > 0.0 ? ln.chat / cfg.chat_stop\n", 1, 1),
    "lanes of a halted pass": (
        "    for (int w = 0; w < W && halted; ++w)\n        if (lane[w].active) {\n            lane[w].active = false;\n"
        "            lane[w].iterations = k;\n        }\n", "", 1, 1),
    "recurrence away from its x": (
        "                if (cfg.weighted_passes > 1) ln.detached = rho_new > 4.0 * ln.rho;\n", "", 1, 1),
    "end of a pass that adds nothing": (
        "            if (cfg.weighted_passes > 1 && pass_is_over(ln)) {\n                ln.active = false;\n"
        "                ln.iterations = k;\n                continue;\n            }\n", "", 1, 1),
    "reach of a pass": ("    if (cfg.weighted_passes > 1) weighted_reach<W>(p, g, team, work, x);\n", "", 1, 1),
    # It returns at once in a first pass, the only one of a fit without weights (reduced_pcg_joint_source_contract.py).
    "reach by the factor": (
        "    }\n    factor_reach<W>(p, cfg, g, team, work, rep, lane, r, q, T);\n    for (int w = 0; w < width; ++w) {\n"
        "        Lane& ln = lane[w];\n        if (!ln.active) continue;\n", "", 0, 1),
    "recovered effect": (
        "    if (p.weights != nullptr) weighted_recover<W>(g, team, x, corr, corr);\n"
        "    else team.run(all_parts, [&](int b) {\n", "    team.run(all_parts, [&](int b) {\n", 1, 1),
}


def project_weights(text, joint=False):
    for name, (weighted, plain, single, copy) in EDITS.items():
        times = copy if joint else single
        assert text.count(weighted) == times, "The weighted fits changed: " + name
        text = text.replace(weighted, plain)
    for left in ("weight", "halted", "moments", "p.pass", "detached", "reach"):
        assert left not in text, "A trace of the weighted fits is outside the texts known here: " + left
    return text


def reject_weights_controls(text, joint=False):
    """Each text removed, repeated or without its guard: all must fail."""
    rejected = 0
    for name, (weighted, plain, single, copy) in EDITS.items():
        if (copy if joint else single) == 0:
            continue
        controls = [text.replace(weighted, plain, 1), text.replace(weighted, weighted + weighted, 1)]
        for guard in ("p.weights != nullptr", "p.weights == nullptr", "!p.last_pass", "cfg.weighted_passes > 1", "p.pass > 0",
                      "cfg.moment_stop > 0.0"):
            if guard in weighted:
                controls.append(text.replace(weighted, weighted.replace(guard, "true", 1), 1))
        for changed in controls:
            assert changed != text, "A control of the weighted fits lost its anchor: " + name
            try:
                project_weights(changed, joint)
            except AssertionError:
                rejected += 1
                continue
            raise AssertionError("Weighted negative control passed: " + name)
    return rejected
