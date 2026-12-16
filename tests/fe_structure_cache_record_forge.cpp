// Package E (volta 2, 15dec2026), test-only: rewrites one v3 FE-structure cache record with a valid digest, so that
// tests/analytic_precision/fe_structure_cache_contract.py can hand the reader records whose digest is right and
// whose structure is not: an entry out of range, out of order or repeated, dimensions that do not cohere, the
// singleton flag, a filter without singleton pruning, and (with frequency weights) a filter that excludes a row of
// frequency two. The digest is the library's own (fe_structure_payload_digest_v3, compiled into this program from
// the regressor's source, a unity build, as tests/strict_cache_record_forge.cpp does), and the identity rewrite
// must give back the writer's bytes. Built against the library under test:
//   c++ -std=gnu++17 -O1 -fopenmp -march=native -DHDFE_USE_OPENMP -DNDEBUG -DHDFE_GPU_BACKEND_DEFAULT='"cpu"'
//       -I<include> -isystem <eigen> tests/fe_structure_cache_record_forge.cpp <libxhdfe.a> -o <forge>
//   <forge> <in> <out> identity
//   <forge> <in> <out> entry <i> <value>          the filter's entry i set to value
//   <forge> <in> <out> header <field> <value>     field: nobs_full, nobs, nfe, drop, keep_count (keep_count also cuts
//                                                 the last entries, or repeats the last one, so the layout stays whole)
//   <forge> <in> <out> prefix <count>             the filter 0, 1, ..., count-1, with nobs and keep_count = count
//   <forge> <in> <out> replace <row_out> <row_in> the filter without row_out and with row_in, in increasing order
// Prints one line: FORGE ok=1 op=<op> nobs_full=... nobs=... nfe=... drop=... keep_count=...
#include "../src/hdfe_regressor_v11.cpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: forge in out identity|entry i v|header field v|prefix count|replace out in\n";
        return 2;
    }
    using namespace hdfe::v11;
    std::ifstream in(argv[1], std::ios::binary);
    std::array<char, kFeStructureCacheMagicSize> magic{};
    in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (!in || magic != fe_structure_magic(kFeStructureCacheMagic)) {
        std::cerr << "FORGE not a v3 record\n";
        return 3;
    }
    FeStructureDigest signature{};
    in.read(reinterpret_cast<char*>(signature.data()), static_cast<std::streamsize>(signature.size()));
    std::int32_t h[5] = {0, 0, 0, 0, 0};  // nobs_full, nobs, nfe, drop, keep_count
    in.read(reinterpret_cast<char*>(h), sizeof(h));
    if (!in || h[4] < 0) return 3;
    std::vector<int> kept(static_cast<std::size_t>(h[4]));
    if (h[4] > 0) in.read(reinterpret_cast<char*>(kept.data()), static_cast<std::streamsize>(4) * h[4]);
    FeStructureDigest stored{};
    in.read(reinterpret_cast<char*>(stored.data()), static_cast<std::streamsize>(stored.size()));
    if (!in || in.peek() != std::char_traits<char>::eof()) return 3;
    in.close();

    const std::string op(argv[3]);
    if (op == "identity") {
    } else if (op == "entry" && argc == 6) {
        kept.at(static_cast<std::size_t>(std::atoi(argv[4]))) = std::atoi(argv[5]);
    } else if (op == "header" && argc == 6) {
        const std::string field(argv[4]);
        const int value = std::atoi(argv[5]);
        if (field == "nobs_full") h[0] = value;
        else if (field == "nobs") h[1] = value;
        else if (field == "nfe") h[2] = value;
        else if (field == "drop") h[3] = value;
        else if (field == "keep_count" && value >= 0) {
            const int last = kept.empty() ? 0 : kept.back();
            kept.resize(static_cast<std::size_t>(value), last);
            h[4] = value;
        } else {
            return 2;
        }
    } else if (op == "prefix" && argc == 5) {
        const int count = std::atoi(argv[4]);
        if (count < 0) return 2;
        kept.resize(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) kept[static_cast<std::size_t>(i)] = i;
        h[1] = count;
        h[4] = count;
    } else if (op == "replace" && argc == 6) {
        const int row_out = std::atoi(argv[4]), row_in = std::atoi(argv[5]);
        const auto at = std::find(kept.begin(), kept.end(), row_out);
        if (at == kept.end() || std::find(kept.begin(), kept.end(), row_in) != kept.end()) return 4;
        kept.erase(at);
        kept.insert(std::upper_bound(kept.begin(), kept.end(), row_in), row_in);
    } else {
        return 2;
    }

    const FeStructureDigest digest =
        fe_structure_payload_digest_v3(signature, h[0], h[1], h[2], h[3] != 0, kept, 1, nullptr);
    std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
    out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
    out.write(reinterpret_cast<const char*>(signature.data()), static_cast<std::streamsize>(signature.size()));
    out.write(reinterpret_cast<const char*>(h), sizeof(h));
    if (!kept.empty())
        out.write(reinterpret_cast<const char*>(kept.data()), static_cast<std::streamsize>(4 * kept.size()));
    out.write(reinterpret_cast<const char*>(digest.data()), static_cast<std::streamsize>(digest.size()));
    if (!out) return 5;
    std::cout << "FORGE ok=1 op=" << op << " nobs_full=" << h[0] << " nobs=" << h[1] << " nfe=" << h[2]
              << " drop=" << h[3] << " keep_count=" << h[4] << " entries=" << kept.size() << std::endl;
    return 0;
}
