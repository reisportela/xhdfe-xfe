"""Reject unreviewed drift from the unchanged CPU recurrence and stopping rules.

The CUDA tier's run_group (src/reduced_schur_pcg_cuda_controller.hpp) must equal the CPU
run_group (src/reduced_schur_pcg.hpp) after exactly two substitutions (package 3-lite,
17 November 2026): the iterative product on pv and the residual replacement on x go to the
adapter, each exactly once and with these arguments,

    iterative_operator.template apply<W>(g, team, pv, q, T, work);
    iterative_operator.template apply_replacement<W>(g, team, x, q, T, work);

and after the signature adaptations. The CPU reference is authenticated by the SHA-256 of
its run_group text, so that editing both copies at once cannot erase the evidence of a
change. Negative controls (an omitted, duplicated or misdirected call; a change in the fresh
sums, in a mask or in the refresh condition) must each fail the same check.

Re-authenticated on 15dec2026 (pre-release corrections, package H; Astra's round 25, A5, read
the two recurrences in full): the CUDA run_group of the joint factor (S1 on the device) adds,
and only these, to the CPU text:
  - the signature: the template parameters Hybrid and IterativeOperator, and the arguments
    iterative_operator, joint_bytes, joint_steps and joint_probed;
  - the debit of a begun step, max(k + 1), right before the iterative product;
  - the Hybrid block right before `still`: the Search context, the product handed to
    joint_step, the call (with false where the CPU passes refresh: a full CPU replacement at
    the hand-over to the factor) and its two exits, Failed and Done; since 29dec2026 a third, of the attempt that
    follows a stall, once the probe can no longer hand over.
Each is matched as a whole, in its place, exactly once; removing, moving or altering one fails
(the negative controls below).

The private 2.44 Windows CPU specialization is authenticated and projected
back to its historical CPU recurrence before the unchanged CUDA comparison. The
line that hands over the saved effects (tests/reduced_effects_source.py) must be
in both texts, once and in its place, and leaves them first.

Since 29dec2026 the CUDA controllers form the right-hand sides in groups of columns before their original pass, as the
CPU's do: the same two literal insertions (tests/reduced_rhs_groups_source.py), removed before the comparison. The
device controller (stata/src/shadow_controller.hpp) must carry the same RHS pass, line for line.
"""
import hashlib
from pathlib import Path
from reduced_effects_source import project_effects, reject_effects_controls
from reduced_rhs_groups_source import project_rhs_groups
from reduced_tables_source import project_tables
from reduced_weights_source import project_weights
from reduced_ssor_source import jacobi_body
from reduced_windows_source_contract import historical_cpu

ROOT = Path(__file__).resolve().parents[1]
# Re-authenticated on 1dec2026 (perf/cpu-overheads-20261130), after review: the only changes since 2.37.1 are
# the requests ahead of the RHS and residual kernels (AheadHints: position_hints and row_hints, passed as their
# last argument), which add no term to any sum; the joint copy and the CUDA controller carry the same lines.
CPU_RUN_GROUP_SHA256 = '02ffe4a67c22a67a239607a164f9ea3123f2df82d0f80c23fb45c107b518c44f'
# The CPU-only opt-in chooses the representation for this one product.
SPLIT_SEARCH = '        apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);'
FULL_SEARCH = '        apply_operator<W>(g, team, pv, q, T, work);'
ITERATIVE = 'iterative_operator.template apply<W>(g, team, pv, q, T, work);'
REPLACEMENT = 'iterative_operator.template apply_replacement<W>(g, team, x, q, T, work);'
CUDA_HEAD = 'template <int W, bool Hybrid, class IterativeOperator>\ninline Decline run_group('
SOLVE = '\ntemplate<bool Hybrid = false, class IterativeOperator>\ninline Report solve('
SIGNATURE_CUDA = (
    'template <int W, bool Hybrid, class IterativeOperator>\n'
    'inline Decline run_group(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,\n'
    '                         Work& work, int col0, int width, Report& rep, IterativeOperator& iterative_operator,\n'
    '                         std::size_t joint_bytes, int* joint_steps, bool* joint_probed) {\n')
SIGNATURE_CPU = (
    'template <int W>\n'
    'inline Decline run_group(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,\n'
    '                         Work& work, int col0, int width, Report& rep) {\n')
DEBIT = ('        // Debit a begun step even if the device or a later check declines it.\n'
         '        if constexpr (Hybrid) *joint_steps = std::max(*joint_steps, k + 1);\n')
STILL = '        bool still[W];\n'
HYBRID = '''        if constexpr (Hybrid) {
            if (joint_slot(k) >= 0) {
                struct Search {
                    IterativeOperator& op;
                    const Geometry& geometry;
                    const Team& team;
                    double* scratch;
                    Work& work;
                    int& steps;
                } search{iterative_operator, g, team, T, work, *joint_steps};
                const JointSearchProduct product{&search,
                    [](void* context, const double* in, double* out, int step) {
                        auto& state = *static_cast<Search*>(context);
                        state.steps = std::max(state.steps, step);
                        state.op.template apply<W>(state.geometry, state.team, in, out, state.scratch, state.work);
                    }, joint_bytes, joint_probed};
                const JointOutcome outcome = joint_step<W>(p, cfg, g, team, work, col0, width, rep,
                    lane, k, max_iter, gv, x, r, pv, q, T, vbar, corr, col, minv, diag,
                    t_iterate, false, &k, &t_iterate, product);
                if (outcome == JointOutcome::Failed) return finish(Decline::Joint);
                if (outcome == JointOutcome::Done) break;
                // The attempt that follows a stall ends as soon as the factor can no longer enter the group that had stalled:
                // at a build refused there or before it, or past the last probe there. A group that takes the factor has left
                // above, so this one goes on without it, whatever the groups before it did. Those after it are not cut: the
                // first attempt never reached them.
                if (cfg.joint_stalled_column >= col0 &&
                    (rep.escalation.closed || (k >= kJointProbeLate && cfg.joint_stalled_column < col0 + width)))
                    return finish(Decline::Stall);
            }
        }
'''


def cpu_run_group():
    old = (ROOT / 'src/reduced_schur_pcg.hpp').read_text()
    a = old.index('template <int W>\ninline Decline run_group(')
    b = old.index('\n}  // namespace internal', a)
    text = project_rhs_groups(old[a:b].rstrip(), "cpu")
    text = project_weights(project_tables(text))
    reject_effects_controls(text)
    expected = jacobi_body(historical_cpu(project_effects(text)))
    assert expected.count(SPLIT_SEARCH) == 1, 'the CPU split must dispatch only the search direction'
    expected = expected.replace(SPLIT_SEARCH, FULL_SEARCH, 1)
    digest = hashlib.sha256(expected.encode()).hexdigest()
    assert digest == CPU_RUN_GROUP_SHA256, 'the CPU run_group changed: review before re-authenticating'
    return expected


def admitted_insertion(text, block, before, what):
    """The block, exactly once, and right before `before`; the text without it."""
    assert text.count(block) == 1, f'the {what} must appear exactly once, unaltered'
    assert text.count(block + before) == 1, f'the {what} must stay in its place'
    return text.replace(block, '', 1)


def check(new, expected):
    a = new.index(CUDA_HEAD)
    b = new.index(SOLVE, a)
    actual = project_effects(project_rhs_groups(new[a:b].rstrip(), "cuda"))
    assert actual.startswith(SIGNATURE_CUDA), 'the signature of the CUDA run_group changed'
    actual = SIGNATURE_CPU + actual[len(SIGNATURE_CUDA):]
    actual = admitted_insertion(actual, DEBIT, '        ' + ITERATIVE, 'debit of a begun step')
    actual = admitted_insertion(actual, HYBRID, STILL, 'Hybrid block')
    assert actual.count(ITERATIVE) == 1, 'the iterative product must go to the adapter exactly once, on pv'
    assert actual.count(REPLACEMENT) == 1, 'the replacement must go to the adapter exactly once, on x'
    actual = actual.replace(ITERATIVE, 'apply_operator<W>(g, team, pv, q, T, work);', 1)
    actual = actual.replace(REPLACEMENT, 'apply_operator<W>(g, team, x, q, T, work);', 1)
    assert actual == expected, 'CPU recurrence/stopping drift: review before regenerating'


def negative_controls(new):
    """Each mutation of the CUDA controller's text that must fail the check."""
    def once(text, old, replacement):
        assert text.count(old) == 1, 'a negative control lost its anchor: ' + old
        return text.replace(old, replacement, 1)
    fresh = 'acc[3 * W + w] += xv * gv[base + w];'
    mask = '                    if (!act[w]) continue;\n                    const double rv = gv[base + w] - q[base + w];'
    refresh = 'const bool refresh = any_candidate || periodic || any_enter;'
    product = '        ' + ITERATIVE + '\n'
    exits = ('                if (outcome == JointOutcome::Failed) return finish(Decline::Joint);\n'
             '                if (outcome == JointOutcome::Done) break;\n')
    return {
        'replacement omitted': once(new, REPLACEMENT, ''),
        'replacement duplicated': once(new, REPLACEMENT, REPLACEMENT + '\n            ' + REPLACEMENT),
        'replacement on p': once(new, REPLACEMENT, REPLACEMENT.replace('(g, team, x,', '(g, team, pv,')),
        'replacement on r': once(new, REPLACEMENT, REPLACEMENT.replace('(g, team, x,', '(g, team, r,')),
        'replacement as the iterative entry': once(new, REPLACEMENT, ITERATIVE.replace('pv,', 'x,')),
        'replacement back on the CPU': once(new, REPLACEMENT, 'apply_operator<W>(g, team, x, q, T, work);'),
        'iterative product omitted': once(new, ITERATIVE, ''),
        'iterative product on x': once(new, ITERATIVE, ITERATIVE.replace('pv,', 'x,')),
        'fresh sums changed': once(new, fresh, 'acc[3 * W + w] += xv * xv;'),
        'mask dropped': once(new, mask, mask.replace('if (!act[w]) continue;\n', '')),
        'refresh condition changed': once(new, refresh, 'const bool refresh = any_candidate || periodic;'),
        # 15dec2026: the admitted insertions removed, moved or altered, and the signature altered.
        'signature without joint_probed': once(new, SIGNATURE_CUDA,
                                               SIGNATURE_CUDA.replace(', bool* joint_probed', '')),
        'debit removed': once(new, DEBIT, ''),
        'debit after the product': once(new, DEBIT + product, product + DEBIT),
        'debit of k': once(new, DEBIT, DEBIT.replace('k + 1', 'k')),
        'debit duplicated': once(new, DEBIT, DEBIT + DEBIT),
        'Hybrid block removed': once(new, HYBRID, ''),
        'Hybrid block after still': once(new, HYBRID + STILL, STILL + HYBRID),
        'Hybrid block with refresh': once(new, HYBRID, HYBRID.replace('t_iterate, false,', 't_iterate, refresh,')),
        'Hybrid block without the step count': once(new, HYBRID,
                                                    HYBRID.replace('state.steps = std::max(state.steps, step);\n', '')),
        'Hybrid exits swapped': once(new, exits, exits.replace('Failed', 'Done', 1).replace('Done) break', 'Failed) break')),
        'Hybrid block duplicated': once(new, HYBRID, HYBRID + HYBRID),
    }


def main():
    expected = cpu_run_group()
    new = (ROOT / 'src/reduced_schur_pcg_cuda_controller.hpp').read_text()
    check(new, expected)
    assert expected.count('apply_operator<W>(g, team, x, q, T, work);') == 1, 'the CPU replacement must remain in the reference'
    a = new.index(CUDA_HEAD)
    host = project_rhs_groups(new[a:new.index(SOLVE, a)].rstrip(), "cuda")
    reject_effects_controls(host)
    device = (ROOT / 'stata/src/shadow_controller.hpp').read_text()
    device = project_rhs_groups(device[device.index('inline Decline run_group('):device.index('inline Report solve(')], "cuda_device")
    begin, end = '    // RHS pass, by segment', '    rep.rhs_seconds += seconds_since(t0);'
    assert host[host.index(begin):host.index(end)] == device[device.index(begin):device.index(end)], \
        'the RHS pass of the device controller differs from the host controller'
    controls = negative_controls(new)
    for name, mutated in controls.items():
        try:
            check(mutated, expected)
        except AssertionError:
            continue
        raise AssertionError('negative control passed the check: ' + name)
    print('CUDA_CONTROLLER_SOURCE_PARITY_PASS two substitutions, the signature, the debit and the Hybrid block '
          f'admitted, CPU reference authenticated, {len(controls)} negative controls rejected')


if __name__ == '__main__':
    main()
