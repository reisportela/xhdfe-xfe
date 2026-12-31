"""Package F, hypothesis 1 (15dec2026; Verifications/pos_2420_20261214/f/ of the worktree pos-2420-meses-20261215).

run_group_runs<W> (src/reduced_schur_runs.hpp), the recurrence solve() takes only when Config::runs is set (the CPU
adapter, where the fit's switch HdfeOptions::reduced_pcg_runs allows it), must be run_group_joint<W>
(src/reduced_schur_joint.hpp) word for word, under its own name, plus exactly three blocks (the name is the only
other difference; round 19 of the Astra counted four textual differences, three of them functional):

  SEARCH  the search product and its curvature: through the runs once admitted, else the lines of today (the
          record of the attempt is kept before the product, so that it survives an exception);
  REFRESH one line after the replacement's operator pass r = g - S x, which stays on the cells: its count;
  ADMIT   right before `bool still[W];` (after the joint factor's block): the iterations done, kept apart from the
          Report, and the late admission, once, at the end of the iteration whose probe closed (with the operator's
          applies so far, which the Report learns only when the group ends: round 19, finding 2).

The historical run_group_joint is run_group plus one block (tests/reduced_pcg_joint_source_contract.py,
which authenticates run_group). The Windows continuation adds guarded paths to CPU and joint but retains
the historical runs recurrence. The verified projection of that joint body is the reference here. The line that hands
over the saved effects (tests/reduced_effects_source.py) is the same in both and leaves both before the comparison.
The Linux cyclic guard is authenticated and projected out of the joint header before the weights projection.
Negative controls (each block removed, duplicated, moved or changed; a change in the copy's recurrence) must each
fail the same check.
"""
import hashlib
from pathlib import Path
from reduced_windows_source_contract import historical_joint
from reduced_pcg_joint_source_contract import project_cyclic_guard, reject_cyclic_controls
from reduced_effects_source import project_effects, reject_effects_controls
from reduced_rhs_groups_source import project_rhs_groups
from reduced_tables_source import project_tables, reject_tables_controls
from reduced_weights_source import project_weights
from reduced_origin_source import project_origin, reject_origin_controls

ROOT = Path(__file__).resolve().parents[1]

SEARCH_OLD = (
    '        apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);\n'
    '        lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {\n'
    '            const std::size_t base = static_cast<std::size_t>(i) * W;\n'
    '            for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];\n'
    '        });\n'
)
SEARCH_NEW = (
    '        // Package F (hypothesis 1): once admitted, the search product goes through the runs and the curvature\n'
    '        // reads the direction centred on its components; before that, the product and the sums of today. What\n'
    '        // the attempt did is kept in Config::runs before the product, so that it survives an exception.\n'
    '        const bool compressed = cfg.runs->runs != nullptr;\n'
    '        const Decline injected = runs_before_product(*cfg.runs, k, compressed);\n'
    '        if (injected != Decline::None) return finish(injected);\n'
    '        if (compressed) {\n'
    '            const auto runs_t0 = std::chrono::steady_clock::now();\n'
    '            apply_runs<W>(*cfg.runs->runs, g, team, pv, q, *cfg.runs->work);\n'
    '            runs_curvature<W>(*cfg.runs->runs, team, work.units.data(), pv, q, tot);\n'
    '            cfg.runs->compressed_seconds += seconds_since(runs_t0);\n'
    '        } else {\n'
    '            apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);\n'
    '            lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {\n'
    '                const std::size_t base = static_cast<std::size_t>(i) * W;\n'
    '                for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];\n'
    '            });\n'
    '        }\n'
)
REFRESH_OLD = '            apply_operator<W>(g, team, x, q, T, work);\n'
REFRESH_NEW = (
    '            apply_operator<W>(g, team, x, q, T, work);\n'
    '            ++cfg.runs->replacements;  // package F: the replacement stays on the cells\n'
)
ANCHOR = '        bool still[W];\n'
ADMIT_BLOCK = (
    '        // Package F (hypothesis 1): the iterations done, kept apart from the Report; the late admission, once, at\n'
    '        // the end of the iteration whose probe closed (6 or 12).\n'
    '        cfg.runs->last_k = k;\n'
    '        if (cfg.runs->runs == nullptr && !cfg.runs->tried && rep.escalation.closed)\n'
    '            runs_admit<W>(cfg, g, team, rep, lane, width, k, work.hinted_applies);\n'
)
JOINT_HEAD = 'template <int W>\ninline Decline run_group_joint('
RUNS_HEAD = 'template <int W>\ninline Decline run_group_runs('
RUNS_FUNCTION_SHA256 = "8b28ee14bc0962f82a7fd6f2e302a13740c22071bcd33017d48a3c53e57d39ee"
RUNS_REGION_SHA256 = "715c4754ea36ae824ba68e09fa411fdfdc8bc62a3f89981e2749ab668cdb6a86"


def function(text, head):
    """The function starting at `head`, through its closing brace in column 0 and that line's end."""
    a = text.index(head)
    b = text.index('\n}\n', a) + 3
    return text[a:b]


def expected_copy(joint):
    """run_group_joint's text turned into run_group_runs: the name and the three blocks."""
    assert joint.startswith(JOINT_HEAD)
    out = RUNS_HEAD + joint[len(JOINT_HEAD):]
    for old, new in ((SEARCH_OLD, SEARCH_NEW), (REFRESH_OLD, REFRESH_NEW), (ANCHOR, ADMIT_BLOCK + ANCHOR)):
        assert out.count(old) == 1, 'an anchor of the package F blocks must appear once in run_group_joint: ' + old[:60]
        out = out.replace(old, new, 1)
    return out


def check(runs, joint):
    expected = expected_copy(joint)
    for block in (SEARCH_NEW, REFRESH_NEW, ADMIT_BLOCK):
        assert runs.count(block) == 1, 'a package F block must appear exactly once in run_group_runs: ' + block[:60]
    assert runs == expected, 'run_group_runs drifted from run_group_joint plus the package F blocks: review, regenerate'


def negative_controls(runs):
    def once(text, old, replacement):
        assert text.count(old) == 1, 'a negative control lost its anchor: ' + old[:60]
        return text.replace(old, replacement, 1)
    return {
        'search block removed': once(runs, SEARCH_NEW, SEARCH_OLD),
        'refresh count removed': once(runs, REFRESH_NEW, REFRESH_OLD),
        'admission removed': once(runs, ADMIT_BLOCK, ''),
        'admission duplicated': once(runs, ADMIT_BLOCK, ADMIT_BLOCK + ADMIT_BLOCK),
        'admission moved after the update of p': once(once(runs, ADMIT_BLOCK, ''),
                                                       '        if (cfg.force_decline_iterate) return finish(Decline::Forced);',
                                                       ADMIT_BLOCK + '        if (cfg.force_decline_iterate) return finish(Decline::Forced);'),
        'admission condition changed': once(runs, '!cfg.runs->tried && rep.escalation.closed)', '!cfg.runs->tried)'),
        'compressed curvature changed': once(runs, 'runs_curvature<W>(*cfg.runs->runs, team, work.units.data(), pv, q, tot);',
                                             'lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) { acc[0] += pv[i] * q[i]; });'),
        'joint block removed': once(runs, '        if (cfg.escalation != nullptr && joint_slot(k) >= 0) {',
                                    '        if (false) {'),
        'refresh condition changed': once(runs, 'const bool refresh = any_candidate || periodic || any_enter;',
                                          'const bool refresh = any_candidate || periodic;'),
    }


def main():
    source = (ROOT / 'src/reduced_schur_joint.hpp').read_text()
    current_joint = function(project_cyclic_guard(source), JOINT_HEAD)
    cyclic_controls = reject_cyclic_controls(source)
    current_joint = project_rhs_groups(current_joint, "joint")
    joint = historical_joint(project_origin(project_effects(project_weights(project_tables(current_joint.rstrip()), joint=True)))) + '\n'
    source = (ROOT / 'src/reduced_schur_runs.hpp').read_text()
    current_runs = project_rhs_groups(function(source, RUNS_HEAD), "runs")
    reject_tables_controls(current_runs)
    current_runs = project_tables(current_runs)
    reject_effects_controls(current_runs)
    current_runs = project_effects(current_runs)
    origin_controls = reject_origin_controls(current_runs, runs=True)
    runs = project_origin(current_runs, runs=True)
    begin = source.index(RUNS_HEAD)
    end = source.index('\n}  // namespace internal', begin)
    region = project_rhs_groups(source[begin:end].rstrip(), "runs")
    region = project_origin(project_effects(project_tables(region)), runs=True)
    assert hashlib.sha256(region.encode()).hexdigest() == RUNS_REGION_SHA256, \
        'The historical runs region changed'
    assert hashlib.sha256(runs.encode()).hexdigest() == RUNS_FUNCTION_SHA256, 'The historical runs body changed'
    check(runs, joint)
    controls = negative_controls(runs)
    for name, mutated in controls.items():
        try:
            check(mutated, joint)
        except AssertionError:
            continue
        raise AssertionError('negative control passed the check: ' + name)
    print(f'F1_RUNS_SOURCE_PARITY_PASS run_group_runs = run_group_joint + three blocks, '
          f'{len(controls)} historical, {origin_controls} origin and {cyclic_controls} Linux cyclic controls rejected')


if __name__ == '__main__':
    main()
