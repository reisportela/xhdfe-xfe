#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

pairs=(
  "src/dkraay_covariance.hpp:stata/src/dkraay_covariance.hpp"
  "src/dkraay_covariance.hpp:r/xhdfe/src/dkraay_covariance.hpp"
  "src/dkraay_covariance.hpp:share/xhdfe_estimation_cpp/src/dkraay_covariance.hpp"
  "src/dkraay_covariance.hpp:share/xhdfe_estimation_cpp/stata/src/dkraay_covariance.hpp"
  "src/n1_continuation.hpp:stata/src/n1_continuation.hpp"
  "src/n1_continuation.hpp:r/xhdfe/src/n1_continuation.hpp"
  "src/n1_continuation.hpp:share/xhdfe_estimation_cpp/src/n1_continuation.hpp"
  "src/n1_continuation.hpp:share/xhdfe_estimation_cpp/stata/src/n1_continuation.hpp"
  "src/iv_input.hpp:stata/src/iv_input.hpp"
  "src/iv_input.hpp:r/xhdfe/src/iv_input.hpp"
  "src/iv_input.hpp:share/xhdfe_estimation_cpp/src/iv_input.hpp"
  "src/iv_input.hpp:share/xhdfe_estimation_cpp/stata/src/iv_input.hpp"
  "src/wide_covariance.hpp:stata/src/wide_covariance.hpp"
  "src/wide_covariance.hpp:r/xhdfe/src/wide_covariance.hpp"
  "src/wide_covariance.hpp:share/xhdfe_estimation_cpp/src/wide_covariance.hpp"
  "src/wide_covariance.hpp:share/xhdfe_estimation_cpp/stata/src/wide_covariance.hpp"
  "src/akm_lincom_projection.hpp:stata/src/akm_lincom_projection.hpp"
  "src/akm_lincom_projection.hpp:r/xhdfe/src/akm_lincom_projection.hpp"
  "src/akm_lincom_projection.hpp:share/xhdfe_estimation_cpp/src/akm_lincom_projection.hpp"
  "src/akm_lincom_projection.hpp:share/xhdfe_estimation_cpp/stata/src/akm_lincom_projection.hpp"
  "src/fe_absorption.cpp:stata/src/fe_absorption.cpp"
  "src/ac_arena_storage.hpp:stata/src/ac_arena_storage.hpp"
  "src/ac_arena_storage.hpp:r/xhdfe/src/ac_arena_storage.hpp"
  "src/ac_arena_storage.hpp:share/xhdfe_estimation_cpp/src/ac_arena_storage.hpp"
  "src/ac_arena_storage.hpp:share/xhdfe_estimation_cpp/stata/src/ac_arena_storage.hpp"
  "src/lockstep_memory_plan.hpp:stata/src/lockstep_memory_plan.hpp"
  "src/lockstep_memory_plan.hpp:r/xhdfe/src/lockstep_memory_plan.hpp"
  "src/lockstep_memory_plan.hpp:share/xhdfe_estimation_cpp/src/lockstep_memory_plan.hpp"
  "src/lockstep_memory_plan.hpp:share/xhdfe_estimation_cpp/stata/src/lockstep_memory_plan.hpp"
  "src/fit_optimisation_log.hpp:stata/src/fit_optimisation_log.hpp"
  "src/fit_optimisation_log.hpp:r/xhdfe/src/fit_optimisation_log.hpp"
  "src/fit_optimisation_log.hpp:share/xhdfe_estimation_cpp/src/fit_optimisation_log.hpp"
  "src/fit_optimisation_log.hpp:share/xhdfe_estimation_cpp/stata/src/fit_optimisation_log.hpp"
  "src/fe_absorption_cuda_certificate.cpp:stata/src/fe_absorption_cuda_certificate.cpp"
  "src/fe_absorption_cuda_certificate.cu:stata/src/fe_absorption_cuda_certificate.cu"
  "src/fe_absorption_cuda_certificate.cu:share/xhdfe_estimation_cpp/src/fe_absorption_cuda_certificate.cu"
  "src/fe_absorption_cuda_certificate.cu:share/xhdfe_estimation_cpp/stata/src/fe_absorption_cuda_certificate.cu"
  "src/fe_absorption_cuda_certificate.cu:r/xhdfe/src/fe_absorption_cuda_certificate.cu"
  "src/fe_absorption_cuda.cu:stata/src/fe_absorption_cuda.cu"
  "src/fe_absorption_metal.mm:stata/src/fe_absorption_metal.mm"
  "src/hdfe_regressor_v11.cpp:stata/src/hdfe_regressor_v11.cpp"
  "src/ols.cpp:stata/src/ols.cpp"
  "src/iv.cpp:stata/src/iv.cpp"
  "src/wide_float.hpp:stata/src/wide_float.hpp"
  "src/cache_digest.hpp:stata/src/cache_digest.hpp"
  "src/cache_digest.hpp:r/xhdfe/src/cache_digest.hpp"
  "src/cache_digest.hpp:share/xhdfe_estimation_cpp/src/cache_digest.hpp"
  "src/cache_digest.hpp:share/xhdfe_estimation_cpp/stata/src/cache_digest.hpp"
  "src/fe_recovery_scale.hpp:stata/src/fe_recovery_scale.hpp"
  "src/fe_recovery_scale.hpp:r/xhdfe/src/fe_recovery_scale.hpp"
  "src/fe_recovery_scale.hpp:share/xhdfe_estimation_cpp/src/fe_recovery_scale.hpp"
  "src/fe_recovery_scale.hpp:share/xhdfe_estimation_cpp/stata/src/fe_recovery_scale.hpp"
  "include/fe_absorption.hpp:stata/include/fe_absorption.hpp"
  "src/fe_absorption_cuda.hpp:stata/include/fe_absorption_cuda.hpp"
  "src/fe_absorption_cuda.hpp:include/fe_absorption_cuda.hpp"
  # stata/src carries its own copy, found first by the plugin build's includes.
  "src/fe_absorption_cuda.hpp:stata/src/fe_absorption_cuda.hpp"
  "stata/src/fe_absorption_cuda.hpp:share/xhdfe_estimation_cpp/stata/src/fe_absorption_cuda.hpp"
  "include/fe_absorption_cuda.hpp:share/xhdfe_estimation_cpp/include/fe_absorption_cuda.hpp"
  "src/fe_absorption_metal.hpp:stata/include/fe_absorption_metal.hpp"
  "include/hdfe/hdfe_regressor.hpp:stata/include/hdfe/hdfe_regressor.hpp"
  "include/hdfe/hdfe_regressor_v11.hpp:stata/include/hdfe/hdfe_regressor_v11.hpp"
  "include/hdfe/student_t_detail.hpp:stata/include/hdfe/student_t_detail.hpp"
  "include/hdfe/x87_precision.hpp:stata/include/hdfe/x87_precision.hpp"
  "include/hdfe/x87_precision.hpp:share/xhdfe_estimation_cpp/include/hdfe/x87_precision.hpp"
  "include/hdfe/x87_precision.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/x87_precision.hpp"
  "include/hdfe/x87_precision.hpp:r/xhdfe/src/include/hdfe/x87_precision.hpp"
  "include/hdfe/ieee_bits.hpp:stata/include/hdfe/ieee_bits.hpp"
  "include/hdfe/deterministic_parallel.hpp:stata/include/hdfe/deterministic_parallel.hpp"
  "include/hdfe/audit_environment.hpp:stata/include/hdfe/audit_environment.hpp"
  "include/hdfe/parallel_work_observer.hpp:stata/include/hdfe/parallel_work_observer.hpp"
  "include/ols.hpp:stata/include/ols.hpp"
  "include/iv.hpp:stata/include/iv.hpp"
  "src/fe_absorption.cpp:share/xhdfe_estimation_cpp/src/fe_absorption.cpp"
  "src/fe_absorption_cuda_certificate.cpp:share/xhdfe_estimation_cpp/src/fe_absorption_cuda_certificate.cpp"
  "src/fe_absorption_cuda.cu:share/xhdfe_estimation_cpp/src/fe_absorption_cuda.cu"
  "src/hdfe_regressor_v11.cpp:share/xhdfe_estimation_cpp/src/hdfe_regressor_v11.cpp"
  "src/ols.cpp:share/xhdfe_estimation_cpp/src/ols.cpp"
  "src/iv.cpp:share/xhdfe_estimation_cpp/src/iv.cpp"
  "src/wide_float.hpp:share/xhdfe_estimation_cpp/src/wide_float.hpp"
  "include/fe_absorption.hpp:share/xhdfe_estimation_cpp/include/fe_absorption.hpp"
  "src/fe_absorption_cuda.hpp:share/xhdfe_estimation_cpp/src/fe_absorption_cuda.hpp"
  "include/hdfe/hdfe_regressor.hpp:share/xhdfe_estimation_cpp/include/hdfe/hdfe_regressor.hpp"
  "include/hdfe/hdfe_regressor_v11.hpp:share/xhdfe_estimation_cpp/include/hdfe/hdfe_regressor_v11.hpp"
  "include/hdfe/student_t_detail.hpp:share/xhdfe_estimation_cpp/include/hdfe/student_t_detail.hpp"
  "include/hdfe/ieee_bits.hpp:share/xhdfe_estimation_cpp/include/hdfe/ieee_bits.hpp"
  "include/hdfe/deterministic_parallel.hpp:share/xhdfe_estimation_cpp/include/hdfe/deterministic_parallel.hpp"
  "include/hdfe/audit_environment.hpp:share/xhdfe_estimation_cpp/include/hdfe/audit_environment.hpp"
  "include/hdfe/parallel_work_observer.hpp:share/xhdfe_estimation_cpp/include/hdfe/parallel_work_observer.hpp"
  "include/ols.hpp:share/xhdfe_estimation_cpp/include/ols.hpp"
  "include/iv.hpp:share/xhdfe_estimation_cpp/include/iv.hpp"
  "stata/src/fe_absorption.cpp:share/xhdfe_estimation_cpp/stata/src/fe_absorption.cpp"
  "stata/src/fe_absorption_cuda_certificate.cpp:share/xhdfe_estimation_cpp/stata/src/fe_absorption_cuda_certificate.cpp"
  "stata/src/fe_absorption_cuda.cu:share/xhdfe_estimation_cpp/stata/src/fe_absorption_cuda.cu"
  "stata/src/hdfe_regressor_v11.cpp:share/xhdfe_estimation_cpp/stata/src/hdfe_regressor_v11.cpp"
  "stata/src/ols.cpp:share/xhdfe_estimation_cpp/stata/src/ols.cpp"
  "stata/src/iv.cpp:share/xhdfe_estimation_cpp/stata/src/iv.cpp"
  "stata/src/wide_float.hpp:share/xhdfe_estimation_cpp/stata/src/wide_float.hpp"
  "stata/include/fe_absorption.hpp:share/xhdfe_estimation_cpp/stata/include/fe_absorption.hpp"
  "stata/include/fe_absorption_cuda.hpp:share/xhdfe_estimation_cpp/stata/include/fe_absorption_cuda.hpp"
  "stata/include/hdfe/hdfe_regressor.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/hdfe_regressor.hpp"
  "stata/include/hdfe/hdfe_regressor_v11.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/hdfe_regressor_v11.hpp"
  "include/hdfe/student_t_detail.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/student_t_detail.hpp"
  "stata/include/hdfe/ieee_bits.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/ieee_bits.hpp"
  "stata/include/hdfe/deterministic_parallel.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/deterministic_parallel.hpp"
  "stata/include/hdfe/audit_environment.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/audit_environment.hpp"
  "stata/include/hdfe/parallel_work_observer.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/parallel_work_observer.hpp"
  "stata/include/ols.hpp:share/xhdfe_estimation_cpp/stata/include/ols.hpp"
  "stata/include/iv.hpp:share/xhdfe_estimation_cpp/stata/include/iv.hpp"
  "stata/include/xhdfe_stata_buildinfo.hpp:share/xhdfe_estimation_cpp/stata/include/xhdfe_stata_buildinfo.hpp"
  "src/auto_team_registry.cpp:stata/src/auto_team_registry.cpp"
  "src/auto_team_registry.cpp:r/xhdfe/src/auto_team_registry.cpp"
  "src/auto_team_registry.cpp:share/xhdfe_estimation_cpp/src/auto_team_registry.cpp"
  "stata/src/auto_team_registry.cpp:share/xhdfe_estimation_cpp/stata/src/auto_team_registry.cpp"
  "include/hdfe/auto_team_registry.hpp:stata/include/hdfe/auto_team_registry.hpp"
  "include/hdfe/auto_team_registry.hpp:r/xhdfe/src/include/hdfe/auto_team_registry.hpp"
  "include/hdfe/auto_team_registry.hpp:share/xhdfe_estimation_cpp/include/hdfe/auto_team_registry.hpp"
  "stata/include/hdfe/auto_team_registry.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/auto_team_registry.hpp"
  "src/reduced_schur_pcg.cpp:stata/src/reduced_schur_pcg.cpp"
  "src/reduced_schur_pcg.cpp:r/xhdfe/src/reduced_schur_pcg.cpp"
  "src/reduced_schur_pcg.cpp:share/xhdfe_estimation_cpp/src/reduced_schur_pcg.cpp"
  "stata/src/reduced_schur_pcg.cpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_pcg.cpp"
  "src/reduced_schur_pcg.hpp:stata/src/reduced_schur_pcg.hpp"
  "src/reduced_schur_pcg.hpp:r/xhdfe/src/reduced_schur_pcg.hpp"
  "src/reduced_schur_pcg.hpp:share/xhdfe_estimation_cpp/src/reduced_schur_pcg.hpp"
  "stata/src/reduced_schur_pcg.hpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_pcg.hpp"
  "src/reduced_schur_escalation.cpp:stata/src/reduced_schur_escalation.cpp"
  "src/reduced_schur_escalation.cpp:r/xhdfe/src/reduced_schur_escalation.cpp"
  "src/reduced_schur_escalation.cpp:share/xhdfe_estimation_cpp/src/reduced_schur_escalation.cpp"
  "stata/src/reduced_schur_escalation.cpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_escalation.cpp"
  "src/reduced_schur_escalation.hpp:stata/src/reduced_schur_escalation.hpp"
  "src/reduced_schur_escalation.hpp:r/xhdfe/src/reduced_schur_escalation.hpp"
  "src/reduced_schur_escalation.hpp:share/xhdfe_estimation_cpp/src/reduced_schur_escalation.hpp"
  "stata/src/reduced_schur_escalation.hpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_escalation.hpp"
  "src/reduced_schur_joint.cpp:stata/src/reduced_schur_joint.cpp"
  "src/reduced_schur_joint.cpp:r/xhdfe/src/reduced_schur_joint.cpp"
  "src/reduced_schur_joint.cpp:share/xhdfe_estimation_cpp/src/reduced_schur_joint.cpp"
  "stata/src/reduced_schur_joint.cpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_joint.cpp"
  "src/reduced_schur_joint.hpp:stata/src/reduced_schur_joint.hpp"
  "src/reduced_schur_joint.hpp:r/xhdfe/src/reduced_schur_joint.hpp"
  "src/reduced_schur_joint.hpp:share/xhdfe_estimation_cpp/src/reduced_schur_joint.hpp"
  "stata/src/reduced_schur_joint.hpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_joint.hpp"
  "src/reduced_schur_runs.cpp:stata/src/reduced_schur_runs.cpp"
  "src/reduced_schur_runs.cpp:r/xhdfe/src/reduced_schur_runs.cpp"
  "src/reduced_schur_runs.cpp:share/xhdfe_estimation_cpp/src/reduced_schur_runs.cpp"
  "stata/src/reduced_schur_runs.cpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_runs.cpp"
  "src/reduced_schur_runs.hpp:stata/src/reduced_schur_runs.hpp"
  "src/reduced_schur_runs.hpp:r/xhdfe/src/reduced_schur_runs.hpp"
  "src/reduced_schur_runs.hpp:share/xhdfe_estimation_cpp/src/reduced_schur_runs.hpp"
  "stata/src/reduced_schur_runs.hpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_runs.hpp"
  "src/sparse_rank.hpp:stata/src/sparse_rank.hpp"
  "src/sparse_rank.hpp:r/xhdfe/src/sparse_rank.hpp"
  "src/sparse_rank.hpp:share/xhdfe_estimation_cpp/src/sparse_rank.hpp"
  "stata/src/sparse_rank.hpp:share/xhdfe_estimation_cpp/stata/src/sparse_rank.hpp"
  "src/reduced_schur_pcg_entry.hpp:stata/src/reduced_schur_pcg_entry.hpp"
  "src/reduced_schur_pcg_entry.hpp:r/xhdfe/src/reduced_schur_pcg_entry.hpp"
  "src/reduced_schur_pcg_entry.hpp:share/xhdfe_estimation_cpp/src/reduced_schur_pcg_entry.hpp"
  "stata/src/reduced_schur_pcg_entry.hpp:share/xhdfe_estimation_cpp/stata/src/reduced_schur_pcg_entry.hpp"
  "src/schwarz_demean.cpp:stata/src/schwarz_demean.cpp"
  "include/schwarz_demean.hpp:stata/include/schwarz_demean.hpp"
  "src/schwarz_demean.cpp:share/xhdfe_estimation_cpp/src/schwarz_demean.cpp"
  "include/schwarz_demean.hpp:share/xhdfe_estimation_cpp/include/schwarz_demean.hpp"
  "stata/src/schwarz_demean.cpp:share/xhdfe_estimation_cpp/stata/src/schwarz_demean.cpp"
  "stata/include/schwarz_demean.hpp:share/xhdfe_estimation_cpp/stata/include/schwarz_demean.hpp"
  "src/akm_kss.cpp:stata/src/akm_kss.cpp"
  "src/akm_projection.cpp:stata/src/akm_projection.cpp"
  "src/akm_projection.cpp:r/xhdfe/src/akm_projection.cpp"
  "src/akm_projection.cpp:share/xhdfe_estimation_cpp/src/akm_projection.cpp"
  "src/akm_projection.cpp:share/xhdfe_estimation_cpp/stata/src/akm_projection.cpp"
  "include/hdfe/akm_projection.hpp:stata/include/hdfe/akm_projection.hpp"
  "include/hdfe/akm_projection.hpp:r/xhdfe/src/include/hdfe/akm_projection.hpp"
  "include/hdfe/akm_projection.hpp:share/xhdfe_estimation_cpp/include/hdfe/akm_projection.hpp"
  "include/hdfe/akm_projection.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/akm_projection.hpp"
  "include/hdfe/akm_projection_critical.hpp:stata/include/hdfe/akm_projection_critical.hpp"
  "include/hdfe/akm_projection_critical.hpp:r/xhdfe/src/include/hdfe/akm_projection_critical.hpp"
  "include/hdfe/akm_projection_critical.hpp:share/xhdfe_estimation_cpp/include/hdfe/akm_projection_critical.hpp"
  "include/hdfe/akm_projection_critical.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/akm_projection_critical.hpp"
  "include/hdfe/akm_kss.hpp:stata/include/hdfe/akm_kss.hpp"
  "src/akm_kss.cpp:share/xhdfe_estimation_cpp/src/akm_kss.cpp"
  "include/hdfe/akm_kss.hpp:share/xhdfe_estimation_cpp/include/hdfe/akm_kss.hpp"
  "stata/src/akm_kss.cpp:share/xhdfe_estimation_cpp/stata/src/akm_kss.cpp"
  "stata/include/hdfe/akm_kss.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/akm_kss.hpp"
  "src/akm_kss_cuda.cu:stata/src/akm_kss_cuda.cu"
  "include/hdfe/akm_kss_cuda.hpp:stata/include/hdfe/akm_kss_cuda.hpp"
  "src/akm_kss_cuda.cu:share/xhdfe_estimation_cpp/src/akm_kss_cuda.cu"
  "include/hdfe/akm_kss_cuda.hpp:share/xhdfe_estimation_cpp/include/hdfe/akm_kss_cuda.hpp"
  "stata/src/akm_kss_cuda.cu:share/xhdfe_estimation_cpp/stata/src/akm_kss_cuda.cu"
  "stata/include/hdfe/akm_kss_cuda.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/akm_kss_cuda.hpp"
  "stata/src/xhdfe_plugin.cpp:share/xhdfe_estimation_cpp/stata/src/xhdfe_plugin.cpp"
  "stata/src/xhdfe_akm_id.hpp:share/xhdfe_estimation_cpp/stata/src/xhdfe_akm_id.hpp"
  "stata/src/xhdfe_wide_id_rank.hpp:share/xhdfe_estimation_cpp/stata/src/xhdfe_wide_id_rank.hpp"
  "stata/src/xfe_plugin.cpp:share/xhdfe_estimation_cpp/stata/src/xfe_plugin.cpp"
  "include/hdfe/akm_kss_am_tabulation.hpp:stata/include/hdfe/akm_kss_am_tabulation.hpp"
  "include/hdfe/akm_kss_am_tabulation.hpp:share/xhdfe_estimation_cpp/include/hdfe/akm_kss_am_tabulation.hpp"
  "stata/include/hdfe/akm_kss_am_tabulation.hpp:share/xhdfe_estimation_cpp/stata/include/hdfe/akm_kss_am_tabulation.hpp"
  "src/fe_absorption.cpp:r/xhdfe/src/fe_absorption.cpp"
  "src/fe_absorption_cuda_certificate.cpp:r/xhdfe/src/fe_absorption_cuda_certificate.cpp"
  "src/fe_absorption_cuda.cu:r/xhdfe/src/fe_absorption_cuda.cu"
  "src/fe_absorption_cuda.hpp:r/xhdfe/src/fe_absorption_cuda.hpp"
  "src/fe_absorption_metal.hpp:r/xhdfe/src/fe_absorption_metal.hpp"
  "src/hdfe_regressor_v11.cpp:r/xhdfe/src/hdfe_regressor_v11.cpp"
  "src/iv.cpp:r/xhdfe/src/iv.cpp"
  "src/wide_float.hpp:r/xhdfe/src/wide_float.hpp"
  "src/ols.cpp:r/xhdfe/src/ols.cpp"
  "src/schwarz_demean.cpp:r/xhdfe/src/schwarz_demean.cpp"
  "include/fe_absorption.hpp:r/xhdfe/src/include/fe_absorption.hpp"
  "include/fe_absorption_cuda.hpp:r/xhdfe/src/include/fe_absorption_cuda.hpp"
  "include/hdfe/hdfe_regressor.hpp:r/xhdfe/src/include/hdfe/hdfe_regressor.hpp"
  "include/hdfe/hdfe_regressor_v11.hpp:r/xhdfe/src/include/hdfe/hdfe_regressor_v11.hpp"
  "include/hdfe/student_t_detail.hpp:r/xhdfe/src/include/hdfe/student_t_detail.hpp"
  "include/hdfe/ieee_bits.hpp:r/xhdfe/src/include/hdfe/ieee_bits.hpp"
  "include/hdfe/deterministic_parallel.hpp:r/xhdfe/src/include/hdfe/deterministic_parallel.hpp"
  "include/hdfe/audit_environment.hpp:r/xhdfe/src/include/hdfe/audit_environment.hpp"
  "include/hdfe/parallel_work_observer.hpp:r/xhdfe/src/include/hdfe/parallel_work_observer.hpp"
  "include/iv.hpp:r/xhdfe/src/include/iv.hpp"
  "include/ols.hpp:r/xhdfe/src/include/ols.hpp"
  "include/schwarz_demean.hpp:r/xhdfe/src/include/schwarz_demean.hpp"
  "src/akm_kss.cpp:r/xhdfe/src/akm_kss.cpp"
  "src/akm_kss_cuda.cu:r/xhdfe/src/akm_kss_cuda.cu"
  "include/hdfe/akm_kss.hpp:r/xhdfe/src/include/hdfe/akm_kss.hpp"
  "include/hdfe/akm_kss_cuda.hpp:r/xhdfe/src/include/hdfe/akm_kss_cuda.hpp"
  "include/hdfe/akm_kss_am_tabulation.hpp:r/xhdfe/src/include/hdfe/akm_kss_am_tabulation.hpp"
  "tools/check_verifier_device_fma.sh:r/xhdfe/src/check_verifier_device_fma.sh"
  # The share/ tree ships a Stata ado/sthlp alongside the C++ it mirrors, and
  # nothing checked them: they sat at 2.21.0 25jul2026 while the C++ beside
  # them was refreshed twice, so an offline build from share/ would have
  # driven a current plugin with a two-release-old ado (04aug2026 audit F-2).
  "stata/xhdfe.ado:share/xhdfe_estimation_cpp/stata/xhdfe.ado"
  "stata/xhdfe.sthlp:share/xhdfe_estimation_cpp/stata/xhdfe.sthlp"
  "stata/xhdfe.pkg:share/xhdfe_estimation_cpp/stata/xhdfe.pkg"
  "stata/xfepout.pkg:share/xhdfe_estimation_cpp/stata/xfepout.pkg"
  "stata/stata.toc:share/xhdfe_estimation_cpp/stata/stata.toc"
)

# Every Stata frontend and its runtime sources accompany the mirrored command.
while read -r marker name rest; do
  [[ "${marker}" == "f" || "${marker}" == "F" ]] || continue
  case "${name}" in
    *.ado|*.sthlp|*.do|*.sh|*.py|*.cu|*.cuh)
      pairs+=("stata/${name}:share/xhdfe_estimation_cpp/stata/${name}")
      ;;
  esac
done < "stata/xhdfe.pkg"
while read -r marker name rest; do
  [[ "${marker}" == "f" ]] || continue
  case "${name}" in
    *.ado|*.sthlp) pairs+=("stata/${name}:share/xhdfe_estimation_cpp/stata/${name}") ;;
  esac
done < "stata/xfepout.pkg"

# Report EVERY divergent pair before exiting. The previous exit-on-first
# behaviour systematically understated the remaining work: fixing the reported
# pair and re-running produced a new DIFF instead of green (WP0 finding F-09).
# The opt-in solvers are mirrored even in CPU-only packages. Keep their
# complete private source families under the same exact-byte contract.
for source in reduced_schur_pcg_cuda.cu \
              reduced_schur_pcg_cuda.hpp reduced_schur_pcg_cuda_controller.cpp \
              reduced_schur_pcg_cuda_controller.hpp reduced_schur_pcg_cuda_layout.hpp \
              reduced_schur_pcg_cuda_memory.hpp \
              mixed_network.hpp mixed_network_impl.hpp network_device.hpp network_cuda.cu \
              slope_auto.hpp; do
  for mirror in stata/src r/xhdfe/src share/xhdfe_estimation_cpp/src \
                share/xhdfe_estimation_cpp/stata/src; do
    pairs+=("src/${source}:${mirror}/${source}")
  done
done
# The Windows CPU consolidation adds a guarded reduced-tier dependency
# closure. Every core source has the same bytes in all four mirrors, even
# when the corresponding build does not enable the Windows specialization.
for source in moment_kernels.hpp reduced_schur_border.hpp reduced_schur_short.hpp band_geometry.hpp bounded_amd.hpp certificate_pair.hpp certificate_triple.hpp \
              cluster_scores.hpp direct_joint.hpp fe_absorption.cpp fe_read_facts.hpp grounded_values.hpp \
              hdfe_regressor_v11.cpp kernel_projection.hpp ols.cpp paired_tiles.hpp \
              paired_tiles_state.hpp periodic_avx2.hpp periodic_band.hpp periodic_counts.hpp \
              periodic_five.hpp periodic_operator.hpp periodic_prep.hpp periodic_residual.hpp \
              post_absorb.hpp post_absorb_tiles.hpp raw_mean.hpp raw_producer.hpp raw_scan.hpp \
              raw_scan_kernel.hpp reduced_schur_escalation.cpp reduced_schur_escalation.hpp \
              reduced_schur_joint.hpp reduced_schur_origin.hpp reduced_schur_pcg.cpp reduced_schur_pcg.hpp \
              reduced_schur_weighted.hpp reduced_schur_wide_order.hpp reduced_schur_window_ldlt.hpp \
              reduced_schur_pcg_entry.hpp reduced_schur_runs.hpp reduced_schur_ssor.hpp \
              retained_fe_codes.hpp rhs_avx2.hpp small_cluster_ols.hpp ssor_auto_scope.hpp tier_buffers.hpp \
              tier_gram.hpp tier_precode.hpp tier_raw_stats.hpp verification_products.hpp; do
  for mirror in stata/src r/xhdfe/src share/xhdfe_estimation_cpp/src \
                share/xhdfe_estimation_cpp/stata/src; do
    pairs+=("src/${source}:${mirror}/${source}")
  done
done
# The opt-in Stata resident build needs this guarded dependency closure.
for source in cuda_support.hpp lockstep_controller.hpp shadow_controller.hpp \
              shadow_iteration.cu shadow_iteration.hpp; do
  pairs+=("stata/src/${source}:share/xhdfe_estimation_cpp/stata/src/${source}")
done
status=0
for pair in "${pairs[@]}"; do
  left="${pair%%:*}"
  right="${pair#*:}"
  if [[ ! -f "${left}" || ! -f "${right}" ]]; then
    echo "MISSING ${left} ${right}" >&2
    status=1
    continue
  fi
  if ! cmp -s "${left}" "${right}"; then
    echo "DIFF ${left} ${right}" >&2
    # `|| true`: under set -e -o pipefail the diff exit status (1 on
    # divergence) would kill the loop at the FIRST divergent pair,
    # silently re-introducing the exit-on-first behaviour F-09 removed.
    diff -u "${left}" "${right}" | sed -n '1,40p' >&2 || true
    status=1
  fi
done

if [[ ${status} -ne 0 ]]; then
  echo "C++ core alignment FAILED: see DIFF/MISSING lines above." >&2
  exit 1
fi

echo "C++ core alignment OK: Python, Stata plugin, R, and share mirrors match."
