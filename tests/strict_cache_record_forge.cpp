// Package D (round 10, 14dec2026), test-only: rewrites one absorption-cache record with a valid digest, so that
// tests/strict_partial_out_cache_contract.py can hand a strict-residual reader a record whose key and digest are
// right and whose identification or transform is not (the stored method code, the LSMR or MLSMR provenance state,
// the CPU-refinement flag, and an offset added to some rows of the stored y~). The record's own reader and writer
// are those of the regressor, compiled into this program from its source (a unity build), so the format and the
// digest are the library's own; the key is copied from the record read. Built by the harness against the library
// under test, as tests/strict_partial_out_cache_fixture.cpp is:
//   c++ -std=gnu++17 -O1 -fopenmp -march=native -DHDFE_USE_OPENMP -DNDEBUG -DHDFE_GPU_BACKEND_DEFAULT='"cpu"'
//       -I<include> -isystem <eigen> tests/strict_cache_record_forge.cpp <libxhdfe.a> -o <forge>
//   <forge> <in.cache> <out.cache> <fe_count> <code> <state> <refined 0|1> <first_row> <end_row> <offset>
// Prints one line: FORGE ok=1 v5=<0|1> code=... state=... refined=... rows=<first>-<end> offset=...
#include "../src/hdfe_regressor_v11.cpp"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 10) {
        std::cerr << "usage: forge in out fe_count code state refined first_row end_row offset\n";
        return 2;
    }
    using namespace hdfe::v11;
    const std::string in_path(argv[1]), out_path(argv[2]);
    const int fe_count = std::atoi(argv[3]);
    const int code = std::atoi(argv[4]);
    const std::int32_t state = std::atoi(argv[5]);
    const bool refined = std::atoi(argv[6]) != 0;
    const int first = std::atoi(argv[7]), end = std::atoi(argv[8]);
    const double offset = std::strtod(argv[9], nullptr);

    std::ifstream in(in_path, std::ios::binary);
    char magic[kAbsorptionCacheMagicSize] = {};
    in.read(magic, sizeof(magic));
    AbsorptionCacheKey key;
    std::int32_t nobs = 0, cols = 0, design_cols = 0;
    in.read(reinterpret_cast<char*>(&key.sig1), sizeof(key.sig1));
    in.read(reinterpret_cast<char*>(&key.sig2), sizeof(key.sig2));
    in.read(reinterpret_cast<char*>(&key.tail[0]), sizeof(key.tail[0]));
    in.read(reinterpret_cast<char*>(&key.tail[1]), sizeof(key.tail[1]));
    in.read(reinterpret_cast<char*>(&nobs), sizeof(nobs));
    in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    in.read(reinterpret_cast<char*>(&design_cols), sizeof(design_cols));
    if (!in) return 3;
    in.close();
    key.legacy_v5 = std::strncmp(magic, kAbsorptionCacheMagicV5, sizeof(magic)) == 0;

    AbsorptionCacheRecord record;
    const char* why = "invalid_record";
    if (!read_absorption_cache(in_path, key, nobs, cols, design_cols, fe_count, record, &why)) {
        std::cerr << "FORGE read failed: " << why << '\n';
        return 4;
    }
    for (int i = std::max(0, first); i < end && i < record.y_tilde.size(); ++i) record.y_tilde[i] += offset;
    hdfe::detail::AbsorptionResult retry;
    retry.auto_routing_retry_policy_enabled = record.auto_routing_retry_policy_enabled;
    retry.auto_routing_retry_eligible = record.auto_routing_retry_eligible;
    retry.auto_routing_retry_fired = record.auto_routing_retry_fired;
    retry.auto_routing_retry_status = record.auto_routing_retry_status;
    retry.auto_routing_retry_primary_method = record.auto_routing_retry_primary_method;
    retry.auto_routing_retry_primary_iterations = record.auto_routing_retry_primary_iterations;
    retry.auto_routing_retry_primary_abs_residual_rel = record.auto_routing_retry_primary_abs_residual_rel;
    retry.auto_routing_retry_iterations = record.auto_routing_retry_iterations;
    retry.auto_routing_retry_abs_residual_rel = record.auto_routing_retry_abs_residual_rel;
    retry.auto_routing_retry_elapsed_seconds = record.auto_routing_retry_elapsed_seconds;
    const bool ok = write_absorption_cache(
        out_path, key, record.y_tilde, record.X_tilde, record.fe_levels, record.sweep_order, design_cols,
        static_cast<hdfe::AbsorptionMethod>(code), record.iterations, record.converged,
        record.krylov_internal_tolerance, record.krylov_max_final_backward_error, record.krylov_max_condition,
        record.krylov_max_condition_times_backward_error, retry, false, refined, nullptr, nullptr, state);
    std::cout << "FORGE ok=" << ok << " v5=" << key.legacy_v5 << " code=" << code << " state=" << state
              << " refined=" << refined << " rows=" << first << '-' << end << " offset=" << offset << '\n';
    return ok ? 0 : 5;
}
