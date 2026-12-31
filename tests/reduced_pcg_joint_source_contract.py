"""S1 (perf/joint-factor-20261130; Verifications/fator_conjunto_20261130/astra/ronda02_adjudicacao.md).

run_group_joint<W> (src/reduced_schur_joint.hpp), the recurrence solve() takes only when Config::escalation is set,
must be run_group<W> (src/reduced_schur_pcg.hpp) word for word, under its own name, plus exactly one block: the
out-of-line call to the joint factor right before `bool still[W];` (JOINT_BLOCK). The CPU run_group is authenticated
by the SHA-256 that tests/reduced_cuda_controller_source_contract.py authenticates: the recurrence without S1 is the
control's, by construction. Negative controls (the block removed, duplicated, moved or changed; a change in the
copy's recurrence) must each fail the same check. The private 2.44 Windows consolidation is first projected
back to those authenticated historical recurrences, with its guarded edits checked individually, and so is the line
that hands over the saved effects (tests/reduced_effects_source.py) and the places that serve weighted fits
(tests/reduced_weights_source.py). The Linux cyclic guard is checked before the weights projection because
its comment contains 'reach' and the Windows direct block has its own historical digest.
"""
import hashlib
from pathlib import Path
from reduced_ssor_source import check_bypass, jacobi_body
from reduced_effects_source import project_effects, reject_effects_controls
from reduced_rhs_groups_source import project_rhs_groups
from reduced_tables_source import project_tables, reject_tables_controls
from reduced_weights_source import project_weights, reject_weights_controls
from reduced_origin_source import project_origin, reject_origin_controls
from reduced_windows_source_contract import (
    historical_cpu, historical_joint, joint_controls, reject_controls, search_controls,
)

ROOT = Path(__file__).resolve().parents[1]
# Re-authenticated on 1dec2026 (perf/cpu-overheads-20261130), after review: the only changes since 2.37.1 are
# the requests ahead of the RHS and residual kernels (AheadHints: position_hints and row_hints, passed as their
# last argument), which add no term to any sum; the joint copy and the CUDA controller carry the same lines.
CPU_RUN_GROUP_SHA256 = '02ffe4a67c22a67a239607a164f9ea3123f2df82d0f80c23fb45c107b518c44f'
# The CPU-only opt-in chooses the representation for this one product.
SPLIT_SEARCH = '        apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);'
FULL_SEARCH = '        apply_operator<W>(g, team, pv, q, T, work);'
ANCHOR = '        bool still[W];'
CYCLIC_LEFT = '        if (direct == JointOutcome::Failed) return finish(Decline::Joint);\n'
CYCLIC_GUARD = (
    '#if RPCG_LINUX_CYCLIC\n'
    '        // A group with no active lanes never reaches this point. Never\n'
    '        // continue the ordinary recurrence in temporary worker coordinates.\n'
    '        if (cfg.physical_blocks && direct != JointOutcome::Done) return finish(Decline::Joint);\n'
    '#endif\n'
)
CYCLIC_RIGHT = (
    '#ifdef XHDFE_TIER_FUSED_GRAM\n'
    '        gram_direct = direct == JointOutcome::Done && s.direct && cfg.ground_band && k == 1 &&\n'
)
JOINT_BLOCK = (
    "        // S1: the iteration's decisions are taken; at 3, 6, 7 and 12 one out-of-line call (never\n"
    '        // with the escalation unset, the default).\n'
    '        if (cfg.escalation != nullptr && joint_slot(k) >= 0) {\n'
    '            int k_joint = k;\n'
    '            std::chrono::steady_clock::time_point t_joint = t_iterate;\n'
    '            const JointOutcome joint = joint_step<W>(p, cfg, g, team, work, col0, width, rep, lane, k, max_iter, gv, x,\n'
    '                                                     r, pv, q, T, vbar, corr, col, minv, diag, t_iterate, refresh,\n'
    '                                                     &k_joint, &t_joint);\n'
    '            k = k_joint;\n'
    '            t_iterate = t_joint;\n'
    '            if (joint == JointOutcome::Failed) return finish(Decline::Joint);\n'
    '            if (joint == JointOutcome::Done) break;\n'
    '        }\n'
)


def cpu_run_group():
    text = (ROOT / 'src/reduced_schur_pcg.hpp').read_text()
    a = text.index('template <int W>\ninline Decline run_group(')
    b = text.index('\n}  // namespace internal', a)
    consolidated = project_rhs_groups(text[a:b].rstrip(), "cpu")
    reject_tables_controls(consolidated)
    consolidated = project_tables(consolidated)
    reject_weights_controls(consolidated)
    consolidated = project_weights(consolidated)
    reject_effects_controls(consolidated)
    consolidated = project_effects(consolidated)
    reject_controls(search_controls(consolidated), historical_cpu)
    whole = historical_cpu(consolidated)
    expected = jacobi_body(whole)
    for before, after in (("if (work.ssor != nullptr)", "if (true)"),
                          ("return finish(d);\n    } else {", "return Decline::None;\n    } else {"),
                          ("run_ssor<W>(cfg, g, team, work, x, r", "run_ssor<W>(cfg, g, team, work, r, x")):
        assert whole.count(before) == 1
        try:
            jacobi_body(whole.replace(before, after, 1))
        except AssertionError:
            continue
        raise AssertionError("unauthenticated SSOR dispatch accepted")
    assert expected.count(SPLIT_SEARCH) == 1, 'the CPU split must dispatch only the search direction'
    full_operator = expected.replace(SPLIT_SEARCH, FULL_SEARCH, 1)
    assert hashlib.sha256(full_operator.encode()).hexdigest() == CPU_RUN_GROUP_SHA256, \
        'the CPU run_group changed: review before re-authenticating'
    return expected


def project_cyclic_guard(text):
    """Authenticate the five lines in the whole header before recovering the historical direct block."""
    assert text.count(CYCLIC_GUARD) == 1, 'Linux cyclic guard missing, duplicated or changed'
    assert text.count(CYCLIC_LEFT + CYCLIC_GUARD + CYCLIC_RIGHT) == 1, 'Linux cyclic guard moved'
    return text.replace(CYCLIC_GUARD, '', 1)


def reject_cyclic_controls(text):
    guard = CYCLIC_GUARD
    controls = {
        'omitted': text.replace(guard, '', 1),
        'duplicated': text.replace(guard, guard + guard, 1),
        'duplicated elsewhere': guard + text,
        'moved before the failure check': text.replace(CYCLIC_LEFT + guard, guard + CYCLIC_LEFT, 1),
        'inserted line': text.replace(guard, guard.replace('#endif', '        return finish(Decline::Joint);\n#endif'), 1),
        'macro changed': text.replace(guard, guard.replace('#if RPCG_LINUX_CYCLIC', '#if 1'), 1),
        'condition changed': text.replace(guard, guard.replace('&&', '||'), 1),
        'outcome changed': text.replace(guard, guard.replace('!=', '=='), 1),
        'comment changed': text.replace(guard, guard.replace('never reaches', 'never enters'), 1),
    }
    for name, changed in controls.items():
        assert changed != text, 'A Linux cyclic control lost its anchor: ' + name
        try:
            project_cyclic_guard(changed)
        except AssertionError:
            continue
        raise AssertionError('Linux cyclic negative control passed: ' + name)
    return len(controls)


def joint_run_group(text):
    a = text.index('template <int W>\ninline Decline run_group_joint(')
    b = text.index('\n}  // namespace internal', a)
    return text[a:b].rstrip()


def check(joint, cpu):
    expected = cpu.replace('template <int W>\ninline Decline run_group(', 'template <int W>\ninline Decline run_group_joint(', 1)
    assert expected.count(ANCHOR) == 1, 'the anchor of the S1 block must appear once in run_group'
    expected = expected.replace(ANCHOR, JOINT_BLOCK + ANCHOR, 1)
    assert joint.count(JOINT_BLOCK) == 1, 'the S1 block must appear exactly once in run_group_joint'
    assert joint == expected, 'run_group_joint drifted from run_group plus the S1 block: review before regenerating'


def negative_controls(joint):
    def once(text, old, replacement):
        assert text.count(old) == 1, 'a negative control lost its anchor: ' + old[:60]
        return text.replace(old, replacement, 1)
    fresh = 'acc[3 * W + w] += xv * gv[base + w];'
    refresh = 'const bool refresh = any_candidate || periodic || any_enter;'
    return {
        'block removed': once(joint, JOINT_BLOCK, ''),
        'block duplicated': once(joint, JOINT_BLOCK, JOINT_BLOCK + JOINT_BLOCK),
        'block moved after the update of p': once(once(joint, JOINT_BLOCK, ''), '        if (cfg.force_decline_iterate) return finish(Decline::Forced);',
                                                    JOINT_BLOCK + '        if (cfg.force_decline_iterate) return finish(Decline::Forced);'),
        'block condition changed': once(joint, 'if (cfg.escalation != nullptr && joint_slot(k) >= 0) {',
                                        'if (joint_slot(k) >= 0) {'),
        'fresh sums changed': once(joint, fresh, 'acc[3 * W + w] += xv * xv;'),
        'refresh condition changed': once(joint, refresh, 'const bool refresh = any_candidate || periodic;'),
    }


def main():
    cpu = cpu_run_group()
    adapter = (ROOT / 'src/reduced_schur_pcg.cpp').read_text()
    check_bypass(adapter)
    for removed in ('*ssor_bypassed = true;', ' || bypassed'):
        try:
            check_bypass(adapter.replace(removed, '', 1))
        except AssertionError:
            continue
        raise AssertionError('ordinary retry guard removed undetected: ' + removed)
    source = (ROOT / 'src/reduced_schur_joint.hpp').read_text()
    projected = project_cyclic_guard(source)
    cyclic_controls = reject_cyclic_controls(source)
    reach = source[source.index('void factor_reach('):]
    assert reach[reach.index(' {\n') + 3:].startswith('    const double theta = rep.escalation.theta;\n    if (p.pass == 0 || '), \
        'factor_reach must leave a first pass, and so every fit without weights, as it is'
    consolidated = project_rhs_groups(joint_run_group(projected), "joint")
    tables_controls = reject_tables_controls(consolidated)
    consolidated = project_tables(consolidated)
    weights_controls = reject_weights_controls(consolidated, joint=True)
    consolidated = project_weights(consolidated, joint=True)
    reject_effects_controls(consolidated)
    consolidated = project_effects(consolidated)
    origin_controls = reject_origin_controls(consolidated)
    consolidated = project_origin(consolidated)
    new_controls = reject_controls(joint_controls(consolidated), historical_joint)
    joint = historical_joint(consolidated)
    check(joint, cpu)
    controls = negative_controls(joint)
    for name, mutated in controls.items():
        try:
            check(mutated, cpu)
        except AssertionError:
            continue
        raise AssertionError('negative control passed the check: ' + name)
    print(f'S1_JOINT_SOURCE_PARITY_PASS run_group_joint = run_group + one block, CPU reference authenticated, '
          f'{len(controls)} joint, 3 SSOR dispatch and 2 bypass negative controls rejected; '
          f'5 Windows CPU, {new_controls} Windows joint, {origin_controls} origin, {weights_controls} weights and '
          f'{tables_controls} row tables and {cyclic_controls} Linux cyclic controls rejected')


if __name__ == '__main__':
    main()
