// S1 (perf/joint-factor-20261130): the translation unit of the recurrence with the joint factor's probe
// (src/reduced_schur_joint.hpp). solve() reaches it only when Config::escalation is set.

#include "reduced_schur_joint.hpp"

namespace hdfe {
namespace reduced_pcg {
namespace internal {

// Package F, hypothesis 1 (src/reduced_schur_runs.cpp): the recurrence with the runs product.
Decline run_group_runs_dispatch(int lanes, const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                Work& work, int col0, int width, Report& rep);

Decline run_group_joint_dispatch(int lanes, const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                 Work& work, int col0, int width, Report& rep) {
    if (cfg.runs != nullptr) return run_group_runs_dispatch(lanes, p, cfg, g, team, work, col0, width, rep);
    switch (lanes) {
        case 1: return run_group_joint<1>(p, cfg, g, team, work, col0, width, rep);
        case 2: return run_group_joint<2>(p, cfg, g, team, work, col0, width, rep);
        case 4: return run_group_joint<4>(p, cfg, g, team, work, col0, width, rep);
#if RPCG_FIXED_LOOPS
        case 3: return run_group_joint<3>(p, cfg, g, team, work, col0, width, rep);
        case 5: return run_group_joint<5>(p, cfg, g, team, work, col0, width, rep);
        case 6: return run_group_joint<6>(p, cfg, g, team, work, col0, width, rep);
        case 7: return run_group_joint<7>(p, cfg, g, team, work, col0, width, rep);
#endif
        default: return run_group_joint<8>(p, cfg, g, team, work, col0, width, rep);
    }
}

}  // namespace internal
}  // namespace reduced_pcg
}  // namespace hdfe
