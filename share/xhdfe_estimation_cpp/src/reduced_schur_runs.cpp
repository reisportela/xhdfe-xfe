// Package F, hypothesis 1 (15dec2026): the translation unit of the recurrence with the runs product
// (src/reduced_schur_runs.hpp), apart from the joint factor's unit so that the code generated for the default
// recurrence (run_group_joint, src/reduced_schur_joint.cpp) does not change with it. solve() reaches it through
// run_group_joint_dispatch only when Config::runs is set (the CPU adapter, where the fit's switch,
// HdfeOptions::reduced_pcg_runs, and the static admission allow it).

#include "reduced_schur_runs.hpp"

namespace hdfe {
namespace reduced_pcg {
namespace internal {

Decline run_group_runs_dispatch(int lanes, const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                Work& work, int col0, int width, Report& rep) {
    switch (lanes) {
        case 1: return run_group_runs<1>(p, cfg, g, team, work, col0, width, rep);
        case 2: return run_group_runs<2>(p, cfg, g, team, work, col0, width, rep);
        case 4: return run_group_runs<4>(p, cfg, g, team, work, col0, width, rep);
#if RPCG_FIXED_LOOPS
        case 3: return run_group_runs<3>(p, cfg, g, team, work, col0, width, rep);
        case 5: return run_group_runs<5>(p, cfg, g, team, work, col0, width, rep);
        case 6: return run_group_runs<6>(p, cfg, g, team, work, col0, width, rep);
        case 7: return run_group_runs<7>(p, cfg, g, team, work, col0, width, rep);
#endif
        default: return run_group_runs<8>(p, cfg, g, team, work, col0, width, rep);
    }
}

}  // namespace internal
}  // namespace reduced_pcg
}  // namespace hdfe
