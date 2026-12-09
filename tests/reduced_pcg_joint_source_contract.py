"""S1 (perf/joint-factor-20261130; Verifications/fator_conjunto_20261130/astra/ronda02_adjudicacao.md).

run_group_joint<W> (src/reduced_schur_joint.hpp), the recurrence solve() takes only when Config::escalation is set,
must be run_group<W> (src/reduced_schur_pcg.hpp) word for word, under its own name, plus exactly one block: the
out-of-line call to the joint factor right before `bool still[W];` (JOINT_BLOCK). The CPU run_group is authenticated
by the SHA-256 that tests/reduced_cuda_controller_source_contract.py authenticates: the recurrence without S1 is the
control's, by construction. Negative controls (the block removed, duplicated, moved or changed; a change in the
copy's recurrence) must each fail the same check.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Re-authenticated on 1dec2026 (perf/cpu-overheads-20261130), after review: the only changes since 2.37.1 are
# the requests ahead of the RHS and residual kernels (AheadHints: position_hints and row_hints, passed as their
# last argument), which add no term to any sum; the joint copy and the CUDA controller carry the same lines.
CPU_RUN_GROUP_SHA256 = '02ffe4a67c22a67a239607a164f9ea3123f2df82d0f80c23fb45c107b518c44f'
# The CPU-only opt-in chooses the representation for this one product.
SPLIT_SEARCH = '        apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);'
FULL_SEARCH = '        apply_operator<W>(g, team, pv, q, T, work);'
ANCHOR = '        bool still[W];'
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
    expected = text[a:b].rstrip()
    assert expected.count(SPLIT_SEARCH) == 1, 'the CPU split must dispatch only the search direction'
    full_operator = expected.replace(SPLIT_SEARCH, FULL_SEARCH, 1)
    assert hashlib.sha256(full_operator.encode()).hexdigest() == CPU_RUN_GROUP_SHA256, \
        'the CPU run_group changed: review before re-authenticating'
    return expected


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
    joint = joint_run_group((ROOT / 'src/reduced_schur_joint.hpp').read_text())
    check(joint, cpu)
    controls = negative_controls(joint)
    for name, mutated in controls.items():
        try:
            check(mutated, cpu)
        except AssertionError:
            continue
        raise AssertionError('negative control passed the check: ' + name)
    print(f'S1_JOINT_SOURCE_PARITY_PASS run_group_joint = run_group + one block, CPU reference authenticated, '
          f'{len(controls)} negative controls rejected')


if __name__ == '__main__':
    main()
