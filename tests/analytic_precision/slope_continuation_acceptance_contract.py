"""Exercise the real slope continuation and refusal guard with saved solve states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]

# The doors by which a first solve ends, and what the trace must say of it: the hand-off of its CUDA sweeps to the block CG (0
# none, 1 divergence, 2 the iteration cap), its work and the decision. The limit is kSlowSweepIterations, 200.
DOORS = {
    'Slow by its own stop': ('0', 1042, 'continue-slow-primary'),
    'Slow by divergence': ('1', 1042, 'continue-slow-primary'),
    'Slow by the cap': ('2', 1042, 'continue-slow-primary'),
    'At the limit by its own stop': ('0', 200, 'return-primary'),
    'At the limit by divergence': ('1', 200, 'return-primary'),
    'At the limit by the cap': ('2', 200, 'return-primary'),
    'Past the limit by its own stop': ('0', 201, 'continue-slow-primary'),
    'Past the limit by divergence': ('1', 201, 'continue-slow-primary'),
    'Past the limit by the cap': ('2', 201, 'continue-slow-primary'),
    'Slow block CG from the start': ('0', 215, 'continue-slow-primary'),
    'Slow sweeps without acceleration': ('0', 3027, 'continue-slow-primary'),
    'Slow cold restart': ('0', 255, 'continue-slow-primary'),
    'Budget gone in the finishing sweeps': ('0', 850, 'return-primary'),
    'One iteration left after the finishing sweeps': ('0', 850, 'continue-slow-primary'),
}
# The cases in which a slow first solve is returned, and the cause that the trace must name.
CAUSES = {
    'Refinement not converged': 'no_convergence',
    'Budget ends in the refinement': 'no_convergence',
    'Refinement not certified': 'certificate_or_slope_target',
    'Refinement off target': 'certificate_or_slope_target',
    'Refinement without device memory': 'memory',
    'Refinement without host memory': 'host_memory',
    'Setting on, refinement discarded': 'no_convergence',
    'Setting on, refinement without memory': 'host_memory',
}

FIXTURE = r'''
namespace hdfe { namespace detail {
namespace opt = optimisation;
using OptFeature = opt::Feature;
SlopeAutoHandover* slope_auto_handover_current() noexcept { return nullptr; }

// handoff: why the CUDA sweeps left for the block CG (1 divergence, 2 the iteration cap). omitted: the sweeps that
// `iterations` leaves out, for the work ledger. status, device_iterations and out_of_memory: what the mixed absorber
// returns of a device attempt that failed. throws: 'm' std::bad_alloc, 'l' std::logic_error.
struct Solve { int iterations; bool converged; bool certified; double block;
    double aggregate = 4.5348549629472517e-13; int handoff = 0; long long omitted = 0;
    int status = 1; int device_iterations = -1; bool out_of_memory = false; char throws = 0; };
std::vector<Solve> script;
std::vector<HdfeOptions> calls;
bool gpu = false;

AbsorptionResult absorb_fixed_effects_v6_mixed(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>&, const Eigen::VectorXd*,
    const HdfeOptions& options, AbsorptionMethod method,
    const std::vector<HeterogeneousSlopeTerm>&) {
    if (calls.size() >= script.size()) throw std::logic_error("unexpected solve");
    if (method != AbsorptionMethod::GaussSeidel)
        throw std::logic_error("changed method");
    const auto& spec = script[calls.size()];
    calls.push_back(options);
    if (options.slope_stage_work != nullptr) *options.slope_stage_work += spec.omitted;
    if (calls.size() == 2) {  // a contribution of the refinement to the fit's record
        opt::start(OptFeature::CgRestart);
        opt::accept(OptFeature::CgRestart, 3);
    }
    if (spec.throws == 'm') throw std::bad_alloc();
    if (spec.throws == 'l') throw std::logic_error("scripted");
    AbsorptionResult result;
    result.cuda_it_handoff_reason = spec.handoff;
    result.cuda_out_of_memory = spec.out_of_memory;
    result.iterations = spec.iterations;
    result.converged = spec.converged;
    result.slope_block_residual_rel = spec.block;
    result.abs_residual_rel = spec.aggregate;
    result.y_tilde = Eigen::VectorXd::Constant(y.size(), calls.size() + 0.125);
    result.X_tilde = Eigen::MatrixXd::Constant(X.rows(), X.cols(), calls.size() + 0.25);
    result.fe_alpha_y = {Eigen::VectorXd::Constant(2, calls.size() + 0.5)};
    result.sweep_order_used = {1, 0};
    result.gpu_attempted = gpu;
    result.gpu_used = gpu && spec.status == 1;
    result.gpu_absorption_converged = gpu && spec.converged;
    result.gpu_status_code = gpu ? spec.status : 0;
    result.gpu_absorption_iterations = !gpu ? 0 : spec.device_iterations < 0 ? spec.iterations : spec.device_iterations;
    return result;
}

// The certificate outputs are scripted evidence; its arithmetic is tested elsewhere.
void certify_absorption_result(
    const Eigen::Ref<const Eigen::VectorXd>&,
    const Eigen::Ref<const Eigen::MatrixXd>&,
    const std::vector<Eigen::VectorXi>&, const Eigen::VectorXd*,
    const HdfeOptions& options, const std::vector<HeterogeneousSlopeTerm>&,
    AbsorptionResult& result, const GroupIndividualStructure*, bool) {
    // The certificate allocates: running it on a device attempt that failed could hide that failure.
    const int status = script.at(calls.size()-1).status;
    if (status == 2 || status == 4) throw std::logic_error("certificate of a failed device attempt");
    result.slope_block_checked = options.tolerance_mode != ToleranceMode::XhdfeFast;
    result.precision_certified = result.slope_block_checked
        ? script.at(calls.size()-1).certified
        : (result.converged && std::isfinite(result.abs_residual_rel) &&
           result.abs_residual_rel <= 8*options.tol);
}
}}
'''

SEED_ADAPTER = r'''
namespace hdfe { namespace detail {
static AbsorptionResult absorb_fixed_effects_v6_mixed_impl(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,const Eigen::VectorXd* weights,
    const HdfeOptions& options,AbsorptionMethod method,
    const std::vector<HeterogeneousSlopeTerm>& slopes,const AbsorptionResult* seed) {
    if (seed && (weights || options.retain_fixed_effects || !seed->converged ||
                 seed->gpu_used || seed->gpu_attempted))
        throw std::logic_error("seed outside CPU continuation domain");
    if (!y.array().isConstant(1.0,0.0) || !X.array().isConstant(1.0,0.0))
        throw std::logic_error("continuation replaced original inputs");
    return absorb_fixed_effects_v6_mixed(y,X,fes,weights,options,method,slopes);
}
}}
'''

CONTROLS = r'''
namespace {
int failures = 0, cases = 0;
void check(bool ok, const std::string& label) {
    if (!ok) { std::cerr << "FAIL " << label << '\n'; ++failures; }
}
using namespace hdfe;
using namespace hdfe::detail;

// marked: the primary absorption of a fit with regressors and no saved effects, as the regressor marks it.
AbsorptionResult solve(const HdfeOptions& options, const std::vector<Solve>& states, bool device,
                       const Eigen::VectorXd* weights = nullptr, bool marked = true, int columns = 2) {
    script = states; calls.clear(); gpu = device;
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(3);
    const Eigen::MatrixXd X = Eigen::MatrixXd::Ones(3, columns);
    std::vector<Eigen::VectorXi> fes{Eigen::VectorXi::Zero(3)};
    std::vector<HeterogeneousSlopeTerm> slopes(1);
    const ScopedSlopeSlowRefine scope(marked);
    return absorb_fixed_effects_v6(y, X, fes, weights, options, AbsorptionMethod::GaussSeidel, slopes);
}

// published: the solve whose state is returned, the last one unless it is given.
void exercise(const std::string& name, HdfeOptions options,
              std::vector<Solve> states, std::vector<double> tolerances,
              bool accepted, bool device = false, int published = -1, bool marked = true, int columns = 2) {
    ++cases;
    std::cerr << "@@ " << name << '\n';
    const std::size_t kept = published < 0 ? states.size() : std::size_t(published) + 1;
    auto result = solve(options, states, device, nullptr, marked, columns);
    bool admitted = true;
    try { hdfe::v11::require_accepted_absorption(options, result, "fixture"); }
    catch (const std::runtime_error&) { admitted = false; }
    check(admitted == accepted, name+" admission");
    check(calls.size() == states.size(), name+" solve count");
    int total = 0;
    for (std::size_t i=0; i<calls.size(); ++i) {
        check(calls[i].max_iter == options.max_iter-total, name+" remaining budget");
        // A device attempt that did not converge (status 3) counts what it left apart, within its budget.
        total += states[i].status == 3 ? std::min(calls[i].max_iter, states[i].device_iterations) : states[i].iterations;
        check(std::abs(calls[i].tol-tolerances.at(i)) <= 1e-14*tolerances.at(i),
              name+" unchanged stage target");
        check(calls[i].tolerance_mode == options.tolerance_mode, name+" mode");
        check(calls[i].from_auto == (i==0 && options.from_auto), name+" routing");
        check(calls[i].retain_fixed_effects == options.retain_fixed_effects,
              name+" retain FE");
        // 2.38.1: the acceptance of a stalled CG stage's iterate reaches automatic refinement stages of
        // reghdfe-comparable fits only (never the primary, an explicit criterion, xhdfe-fast or the switch off;
        // fits with retained effects are excluded by the regressor, not here).
        const bool expect_accept = i > 0 &&
            options.tolerance_mode == ToleranceMode::ReghdfeComparable && options.from_auto &&
            options.convergence_criterion == ConvergenceCriterion::Auto &&
            options.cuda_slope_cg_accept != ReducedPcgRequest::Off;
        check((calls[i].slope_stage_accept != nullptr) == expect_accept, name+" stalled-iterate acceptance scope");
        // 2.38.1 (Astra round 02): every solve of the continuation, the first one included, carries the work ledger
        // that the acceptance's budget check reads, and all carry the same one.
        check(calls[i].slope_stage_work != nullptr && calls[i].slope_stage_work == calls[0].slope_stage_work,
              name+" work ledger on every solve");
    }
    check(result.iterations == total, name+" accumulated iterations");
    check(result.slope_accuracy_retry_stages == int(states.size()-1), name+" stages");
    check(result.slope_accuracy_retry_iterations == total-states[0].iterations, name+" stage iterations");
    check(result.slope_internal_tolerance == calls[kept-1].tol, name+" tolerance of the solve returned");
    check(result.y_tilde.array().isConstant(kept+0.125, 0), name+" y unchanged");
    check(result.X_tilde.array().isConstant(kept+0.25, 0), name+" X unchanged");
    check(result.fe_alpha_y[0].array().isConstant(kept+0.5, 0), name+" alphas unchanged");
    check(result.sweep_order_used == std::vector<int>({1,0}), name+" sweep order");
    check(result.abs_residual_rel == states[kept-1].aggregate ||
          (std::isnan(result.abs_residual_rel) && std::isnan(states[kept-1].aggregate)),
          name+" residual diagnostic");
    const bool failed = states[kept-1].status == 2 || states[kept-1].status == 4;  // never certified
    check(result.slope_block_checked == (options.tolerance_mode != ToleranceMode::XhdfeFast && !failed),
          name+" certificate scope");
    if (accepted) {
        check(result.converged && result.precision_certified, name+" real final flags");
        check(result.gpu_used == device, name+" backend retained");
        if (device) {
            check(result.gpu_status_code == 1 && result.gpu_absorption_converged,
                  name+" device status retained");
            check(result.gpu_absorption_iterations == total, name+" device iterations");
        }
    } else {
        check(!result.converged || !result.precision_certified, name+" rejected state");
        // 4: the device failed. 2 would send the fit to the CPU.
        const int visible = states.back().status == 2 || states.back().status == 4 ? 4 : 3;
        if (device && states.size()>1)
            check(!result.gpu_used && result.gpu_status_code==visible,
                  name+" device failure remains visible");
    }
}

// An exception that leaves the continuation, from its second solve.
template <typename Expected>
void leaves(const std::string& name, const HdfeOptions& options, const std::vector<Solve>& states) {
    ++cases;
    bool seen = false;
    try { solve(options, states, true); }
    catch (const Expected&) { seen = calls.size() == 2; }
    check(seen, name+" exception");
}

// The device solves of one fit under optsettings(cuda_slope_slow_refine()), and what e(opt_setting_outcomes) says of it.
// contributes: the published solve is the refinement, whose contributions to the fit's record stay.
void setting(const std::string& name, const char* value, const HdfeOptions& options, const std::vector<Solve>& states,
             std::size_t solves, const std::string& outcome, bool contributes = false,
             const Eigen::VectorXd* weights = nullptr, bool device = true, bool marked = true) {
    ++cases;
    std::cerr << "@@ " << name << '\n';
    const RuntimeControls controls(RuntimeControls::Values{{"XHDFE_CUDA_SLOPE_SLOW_REFINE", {value, RuntimeOrigin::Option}}},
                                   false, opt::observe_setting);
    ScopedAuditEnvironment environment(controls);
    opt::FitLog log;
    opt::Scope scope(&log);
    const auto result = solve(options, states, device, weights, marked);
    check(calls.size() == solves && result.converged && result.precision_certified, name+" solves");
    const auto found = log.setting_outcomes.find(controls.find("XHDFE_CUDA_SLOPE_SLOW_REFINE"));
    check(outcome == (found == log.setting_outcomes.end() ? "not_read" : found->second), name+" outcome");
    const auto& row = log[OptFeature::CgRestart];
    check(row.used == int(contributes) && row.accepted == int(contributes) &&
          row.rejected == int(solves == 2 && !contributes), name+" contributions");
}
}

int main() {
    HdfeOptions fast;
    fast.tol=1e-8; fast.max_iter=100000; fast.from_auto=true;
    fast.tolerance_mode=ToleranceMode::XhdfeFast;
    fast.convergence_criterion=ConvergenceCriterion::Auto;
    const std::vector<Solve> primary={{30,true,false,1.3525671445292131e-5}};
    exercise("Fast accepts historical aggregate",fast,primary,{1e-8},true);
    exercise("Fast retains CUDA state",fast,primary,{1e-8},true,true);
    auto save=fast; save.retain_fixed_effects=true;
    exercise("Fast retained FE state",save,primary,{1e-8},true);
    for (auto criterion : {ConvergenceCriterion::NormChange,
                           ConvergenceCriterion::Reghdfe, ConvergenceCriterion::Both}) {
        auto explicit_rule=fast; explicit_rule.convergence_criterion=criterion;
        exercise("Fast explicit criterion no block retry",explicit_rule,primary,{1e-8},true);
    }
    auto explicit_method=fast; explicit_method.from_auto=false;
    exercise("Fast explicit method",explicit_method,primary,{1e-8},true);
    auto no_budget=fast; no_budget.max_iter=30;
    exercise("Fast accepted at budget boundary",no_budget,primary,{1e-8},true);
    for (double aggregate : {9e-8, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
        exercise("Fast aggregate failure refuses",no_budget,
                 {{30,true,false,0.0,aggregate}},{1e-8},false);
        exercise("Fast CUDA aggregate failure refuses",no_budget,
                 {{30,true,false,0.0,aggregate}},{1e-8},false,true);
    }
    exercise("Fast nonconvergence refuses",fast,{{30,false,false,0.0}},{1e-8},false);
    exercise("Fast repairs failed aggregate without block polishing",fast,
             {{30,true,false,1e-5,9e-8},{40,true,false,1e-5,1e-9}},
             {1e-8,1e-10},true);
    exercise("Fast CUDA repairs failed aggregate",fast,
             {{30,true,false,1e-5,9e-8},{40,true,false,1e-5,1e-9}},
             {1e-8,1e-10},true,true);
    std::vector<Solve> exhausted(5, {30,true,false,1e-5,9e-8});
    exercise("Fast exhausted aggregate repair refuses",fast,exhausted,
             {1e-8,1e-10,1e-12,1e-13,1e-15},false);

    auto comparable=fast; comparable.tolerance_mode=ToleranceMode::ReghdfeComparable;
    const std::vector<Solve> comp={{30,true,false,1e-5},{62,true,false,2e-6},
        {122,true,false,1e-7},{146,true,false,9e-8},
        {183,true,false,9e-9},{200,true,true,3.68e-9}};
    const std::vector<double> ctol={1e-8,1e-10,1e-11,1e-13,1e-14,1e-15};
    exercise("Comparable own certificate",comparable,comp,ctol,true);
    exercise("Comparable CUDA state retention",comparable,comp,ctol,true,true);
    auto comparable_save=comparable; comparable_save.retain_fixed_effects=true;
    exercise("Comparable retained FE state",comparable_save,comp,ctol,true);
    for (auto flags : {std::pair<bool,bool>{true,false},{false,true},{false,false}}) {
        auto bad=comp; bad.back().converged=flags.first; bad.back().certified=flags.second;
        if (!flags.second) bad.back().block=9e-8;
        exercise("Comparable invalid final flags",comparable,bad,ctol,false);
        exercise("Comparable invalid device flags",comparable,bad,ctol,false,true);
    }
    auto wrong_mode=comp; wrong_mode.back().block=3.68e-8;
    wrong_mode.back().certified=false;
    exercise("Fast limit cannot pass Comparable",comparable,wrong_mode,ctol,false);
    auto limited=comparable; limited.max_iter=743;
    exercise("Comparable certified at budget boundary",limited,comp,ctol,true);
    auto accept_off=comparable; accept_off.cuda_slope_cg_accept=ReducedPcgRequest::Off;
    exercise("Comparable with slopecgaccept(off)",accept_off,comp,ctol,true,true);
    auto accept_on=comparable; accept_on.cuda_slope_cg_accept=ReducedPcgRequest::On;
    exercise("Comparable with slopecgaccept(on)",accept_on,comp,ctol,true,true);
    auto short_budget=comparable; short_budget.max_iter=30;
    exercise("Comparable no remaining budget",short_budget,primary,{1e-8},false);
    exercise("Comparable already accepted",comparable,{{30,true,true,5e-10}},{1e-8},true);
    auto explicit_rule=comparable; explicit_rule.convergence_criterion=ConvergenceCriterion::NormChange;
    exercise("Comparable explicit first certified stage",explicit_rule,
             {{30,true,false,1e-5},{62,true,true,3.68e-9}},{1e-8,1e-10},true);

    // 29dec2026: a first solve on CUDA that worked past kSlowSweepIterations gets one refinement stage although it met
    // every target, whatever ended its sweeps, and is the one returned when that stage gives nothing better. Its work
    // counts the sweeps that `iterations` leaves out when the block CG ends the solve, here in 23 steps.
    auto first=[](int handoff,int work) {
        const int iterations=handoff == 0 ? work : 23;
        return Solve{iterations,true,true,8.4e-10,1.4e-10,handoff,work-iterations};
    };
    const Solve slow=first(2,1042), refined{195,true,true,3.5e-12,6.8e-13,2,1019};
    const std::vector<double> one_stage={1e-8,1e-10};
    for (auto door : {std::pair<int,std::string>{0,"by its own stop"},{1,"by divergence"},{2,"by the cap"}}) {
        exercise("Slow "+door.second,comparable,{first(door.first,1042),refined},one_stage,true,true);
        exercise("At the limit "+door.second,comparable,{first(door.first,200)},{1e-8},true,true);
        exercise("Past the limit "+door.second,comparable,{first(door.first,201),refined},one_stage,true,true);
    }
    // The other ways to a slow solve on the device leave no hand-off: a block CG chosen from the start, sweeps without
    // acceleration, and a cold restart, whose iterations count the broken CG stage but not the sweeps before it.
    auto unnamed=[](int iterations,long long omitted) {
        return Solve{iterations,true,true,8.4e-10,1.4e-10,0,omitted};
    };
    exercise("Slow block CG from the start",comparable,{unnamed(209,6),refined},one_stage,true,true);
    exercise("Slow sweeps without acceleration",comparable,{unnamed(3021,6),refined},one_stage,true,true);
    exercise("Slow cold restart",comparable,{unnamed(189,66),refined},one_stage,true,true);
    auto attempt=[](int status,int device_iterations,bool out_of_memory=false) {
        return Solve{0,false,false,0.0,0.0,0,0,status,device_iterations,out_of_memory};
    };
    auto throwing=[](char kind) { return Solve{0,false,false,0.0,0.0,0,0,1,-1,false,kind}; };
    for (auto tol : {std::pair<double,double>{1e-6,1e-8},{1e-9,1e-11}}) {
        auto other=comparable; other.tol=tol.first;
        exercise("Slow first solve at another tolerance",other,{slow,refined},{tol.first,tol.second},true,true);
    }
    exercise("Slow first solve that missed the target",comparable,{{46,true,true,1.04e-9,1.9e-10,2,1019},refined},
             one_stage,true,true);
    exercise("Refinement not converged",comparable,{slow,attempt(3,40)},one_stage,true,true,0);
    exercise("Refinement not certified",comparable,{slow,{195,true,false,9e-9}},one_stage,true,true,0);
    exercise("Refinement off target",comparable,{slow,{195,true,true,2e-9}},one_stage,true,true,0);
    exercise("Refinement without device memory",comparable,{slow,attempt(4,0,true)},one_stage,true,true,0);
    exercise("Refinement without host memory",comparable,{slow,throwing('m')},one_stage,true,true,0);
    // 23 iterations, and 477 that the device counts apart: 500 are published, with one stage of 477.
    auto budget=comparable; budget.max_iter=500;
    exercise("Budget ends in the refinement",budget,{first(2,223),attempt(3,477)},one_stage,true,true,0);
    budget.max_iter=1042;
    exercise("Budget gone in the omitted sweeps",budget,{slow},{1e-8},true,true);
    budget.max_iter=1043;
    exercise("One iteration left after the omitted sweeps",budget,{slow,refined},one_stage,true,true);
    // 844 iterations and the six finishing sweeps: maxiter(850) leaves nothing, and maxiter(851) a stage of seven, because
    // the stage's budget is what the published count leaves.
    budget.max_iter=850;
    exercise("Budget gone in the finishing sweeps",budget,{unnamed(844,6)},{1e-8},true,true);
    budget.max_iter=851;
    exercise("One iteration left after the finishing sweeps",budget,{unnamed(844,6),refined},one_stage,true,true);
    // Not hidden behind the first solve: a device that failed or is gone, and any other exception.
    exercise("Device failure in the refinement",comparable,{slow,attempt(4,0)},one_stage,false,true);
    exercise("Device gone before the refinement",comparable,{slow,attempt(2,0)},one_stage,false,true);
    leaves<std::logic_error>("Other host failure in the refinement",comparable,{slow,throwing('l')});
    leaves<std::bad_alloc>("Host memory in an ordinary continuation",comparable,{{30,true,false,1e-5},throwing('m')});
    // Outside: auxiliary solves and fits without regressors, the CPU, tolerance(1e-10) or below, an explicit rule or
    // method, saved effects, weights and the fast mode.
    exercise("Projection of a fit with saved effects",comparable,{slow},{1e-8},true,true,-1,false);
    exercise("Refinement of stored residuals",comparable,{slow},{1e-8},true,true,-1,false,0);
    exercise("Fit without regressors",comparable,{slow},{1e-8},true,true,-1,true,0);
    auto published_at_once=[&](const std::string& name,const HdfeOptions& options,Solve state,bool device=true) {
        exercise(name,options,{state},{options.tol},true,device);
    };
    published_at_once("Slow on the CPU",comparable,slow,false);
    auto tight=comparable; tight.tol=1e-10;
    const Solve tight_slow{23,true,true,8.4e-11,1.4e-11,2,1019};
    published_at_once("Slow at 1e-10",tight,tight_slow);
    auto by_name=comparable; by_name.from_auto=false;
    published_at_once("Slow under an explicit method",by_name,slow);
    published_at_once("Slow under an explicit criterion",explicit_rule,slow);
    published_at_once("Slow with saved effects",comparable_save,slow);
    published_at_once("Slow in the fast mode",fast,slow);

    const Eigen::VectorXd weights=Eigen::VectorXd::Constant(3,2.0);
    budget.max_iter=1042;
    for (int handoff : {0,1,2}) {
        setting("Setting on, slow","1",comparable,{first(handoff,1042),refined},2,"used",true);
        setting("Setting off, slow","0",comparable,{first(handoff,1042)},1,"consulted");
        setting("Setting on, at the limit","1",comparable,{first(handoff,200)},1,"consulted");
    }
    setting("Setting on, refinement discarded","1",comparable,{slow,attempt(3,40)},2,"used");
    setting("Setting on, refinement without memory","1",comparable,{slow,throwing('m')},2,"used");
    setting("Setting on, budget gone","1",budget,{slow},1,"consulted");
    setting("Setting on, 1e-10","1",tight,{tight_slow},1,"not_read");
    setting("Setting on, weights","1",comparable,{slow},1,"not_read",false,&weights);
    setting("Setting on, CPU","1",comparable,{slow},1,"not_read",false,nullptr,false);
    setting("Setting on, auxiliary solve","1",comparable,{slow},1,"not_read",false,nullptr,true,false);
    std::cout << "cases=" << cases << " failures=" << failures << '\n';
    return failures != 0;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='source tree with include/, src/ and bundled Eigen')
    parser.add_argument('--source', type=Path, help='absorption source; defaults to ROOT/src/fe_absorption.cpp')
    parser.add_argument('--cxx', default='c++', help='C++ compiler executable')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.source = (args.source or args.root/'src/fe_absorption.cpp').resolve()
    source = args.source.read_text()
    core = (args.root/'src/hdfe_regressor_v11.cpp').read_text()
    begin = source.index('\nAbsorptionResult absorb_fixed_effects_v6(')
    end = source.index('\n    const int n = static_cast<int>(y.size());', begin)
    wrapper = source[begin:end]+'\nthrow std::logic_error("fixture requires slopes");\n}\n'
    begin = source.index('double effective_absorption_tolerance(')
    end = source.index('\ndouble krylov_parity_tolerance(', begin)
    effective = source[begin:end]
    # The switches the wrapper reads: 2.38.1's acceptance of a stalled CG stage's iterate, and the refinement of a slow first
    # solve.
    begin = source.index('static bool cuda_slope_cg_accept_on(')
    end = source.index('\nstatic AbsorptionResult absorb_fixed_effects_v6_mixed_impl(', begin)
    effective += '\n' + source[begin:end]
    begin = core.index('void require_accepted_absorption(')
    guard = core[begin:core.index('\nstd::string group_failure_criteria(', begin)]
    args.out.mkdir(parents=True, exist_ok=False)
    harness = args.out/'contract.cpp'
    executable = args.out/'contract'
    harness.write_text('#include <algorithm>\n#include <chrono>\n#include <cmath>\n#include <iostream>\n'
                       '#include <limits>\n#include <new>\n#include <sstream>\n#include <stdexcept>\n'
                       '#include "fe_absorption.hpp"\n'
                       '#include "fit_optimisation_log.hpp"\n#include "slope_auto.hpp"\n'
                       '#include "hdfe/audit_environment.hpp"\n'+FIXTURE+SEED_ADAPTER+
                       '\nnamespace hdfe { namespace detail {\n'+effective+wrapper+'\n}}\n'
                       'namespace hdfe { namespace v11 {\n'+guard+'\n}}\n'+CONTROLS)
    command = [args.cxx, '-std=c++17', '-O2', '-ffast-math', '-fno-finite-math-only',
               '-fopenmp', '-I'+str(args.root/'include'), '-I'+str(args.root/'src'), '-I'+str(args.root/'r/xhdfe/src/eigen'),
               str(harness), '-o', str(executable)]
    with (args.out/'compile.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
    run = subprocess.run([str(executable)], text=True, capture_output=True, timeout=10,
                         env={**os.environ, 'XHDFE_SLOPE_STAGE_TRACE': '1'})
    (args.out/'stdout.log').write_text(run.stdout)
    (args.out/'stderr.log').write_text(run.stderr)
    # The trace says what each door did, and why a slow first solve was the one returned.
    doors, causes, case = {}, {}, None
    for line in run.stderr.splitlines():
        fields = dict(re.findall(r' (\w+)=(\S+)', line))
        if line.startswith('@@ '):
            case = line[3:]
        elif case in DOORS and fields.get('solve') == 'primary':
            doors[case] = fields['cuda_handoff'], int(fields['work']), fields['decision']
        elif fields.get('decision') == 'return-first-solve':
            causes[case] = fields['cause']
    passed = run.returncode == 0 and doors == DOORS and causes == CAUSES
    for name, found, expected in (('doors', doors, DOORS), ('causes', causes, CAUSES)):
        if found != expected:
            print(name, found)
    result = dict(status='PASS' if passed else 'FAIL', returncode=run.returncode, doors=doors, causes=causes,
                  source=str(args.source.resolve()), source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
                  core_sha256=hashlib.sha256(core.encode()).hexdigest(), command=command,
                  stdout=run.stdout, stderr=run.stderr, new_estimator_fits=0,
                  scope='Actual slope wrapper and refusal guard; scripted solve/certificate outputs. GPU metadata controls do not execute CUDA.')
    with (args.out/'RESULT.json').open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({'status':result['status'], 'out':str(args.out), 'stdout':run.stdout}))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
