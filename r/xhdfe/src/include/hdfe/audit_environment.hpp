#ifndef HDFE_AUDIT_ENVIRONMENT_HPP
#define HDFE_AUDIT_ENVIRONMENT_HPP

#include <array>
#include <cerrno>
#include <cctype>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace hdfe {
namespace detail {

enum class RuntimeOrigin : unsigned char { Builtin = 0, Option = 1, StataGlobal = 2, Environment = 3 };

struct RuntimeSetting {
    std::string value;
    RuntimeOrigin origin;
};

class RuntimeControls {
public:
    using Values = std::map<std::string, RuntimeSetting, std::less<>>;
    using Observe = void (*)(const RuntimeSetting*) noexcept;

    // keyed: false when the choices never were part of a cache key (xfepout's dedicated options: its key stays the
    // one of version 1.14.10, hash_runtime_controls).
    RuntimeControls(Values choices, bool legacy_environment, Observe observe = nullptr, bool keyed = true)
        : choices_(std::move(choices)), legacy_environment_(legacy_environment), observe_(observe), keyed_(keyed) {}

    const RuntimeSetting* find(std::string_view name) const noexcept {
        if (choices_.empty()) return nullptr;
        const auto it = choices_.find(name);
        return it == choices_.end() ? nullptr : &it->second;
    }

    const char* value(const char* name) const noexcept {
        if (const auto* setting = find(name)) {
            if (observe_) observe_(setting);
            return setting->value.c_str();
        }
        return legacy_environment_ ? std::getenv(name) : nullptr;
    }

    bool legacy_environment() const noexcept { return legacy_environment_; }
    bool keyed() const noexcept { return keyed_; }
    const Values& choices() const noexcept { return choices_; }

private:
    const Values choices_;
    const bool legacy_environment_;
    const Observe observe_;
    const bool keyed_;
};

inline const char* runtime_value(const char* name) noexcept;

// These switches were introduced with the performance candidate. A snapshot
// belongs to one fit, including its CPU and CUDA certificate work.
struct AuditEnvironment {
    static constexpr std::size_t kDynamicFallbackFirst = 10;
    static constexpr std::size_t kFlags = 13;
    std::array<const char*, kFlags> names{{
        "XHDFE_CERTIFICATE_TEAM", "XHDFE_GI_FUSE_OPERATOR_REGIONS",
        "XHDFE_HUGE_PAGES", "XHDFE_MLSMR_AC_ARENA",
        "XHDFE_MLSMR_FACTOR_PRODUCTS", "XHDFE_MLSMR_LOCKSTEP",
        "XHDFE_MLSMR_LOCKSTEP_CHECK", "XHDFE_MLSMR_LOCKSTEP_SCAN",
        "XHDFE_MLSMR_STATE_TRACE", "XHDFE_PACKED_FUSED",
        "XHDFE_MLSMR_PARALLEL_APPLY", "XHDFE_MLSMR_DISJOINT_DIRECT_APPLY",
        "XHDFE_MLSMR_CSR_DOMAIN"}};
    std::array<bool, kFlags> flags{{true, false, false, true, true,
                                     true, false, false, false, true,
                                     true, false, true}};
    std::array<bool, kFlags> supplied{};
    std::string build = "assembled";
    std::string edge_order = "sorted";
    bool supplied_build = false;
    bool supplied_edge_order = false;
    int packed_block_bytes = 0;
    const RuntimeControls* controls = nullptr;

    static std::string value(const char* name, const RuntimeControls* controls = nullptr) {
        const char* raw = controls ? controls->value(name) : runtime_value(name);
        if (!raw) return {};  // Unset uses the caller's default; empty fails.
        std::string text(raw);
        const std::size_t first = text.find_first_not_of(" \t\n\r\f\v");
        if (first == std::string::npos) {
            throw std::runtime_error(std::string(name) + " has an empty value");
        }
        const std::size_t last = text.find_last_not_of(" \t\n\r\f\v");
        text = text.substr(first, last - first + 1);
        for (char& c : text) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        return text;
    }

    static bool boolean(const char* name, bool fallback, const RuntimeControls* controls = nullptr) {
        const std::string v = value(name, controls);
        if (v.empty()) return fallback;
        if (v == "1" || v == "on" || v == "true" || v == "yes") return true;
        if (v == "0" || v == "off" || v == "false" || v == "no") return false;
        throw std::runtime_error(std::string(name) + " has invalid value '" + v + "'");
    }

    static std::string choice(const char* name, const char* fallback,
                              const char* first, const char* second,
                              const char* third = nullptr, bool* from_environment = nullptr,
                              const RuntimeControls* controls = nullptr) {
        std::string v = value(name, controls);
        if (from_environment) *from_environment = !v.empty();
        if (v.empty()) return fallback;
        if (v == first || v == second || (third && v == third)) return v;
        throw std::runtime_error(std::string(name) + " has invalid value '" + v + "'");
    }

    static AuditEnvironment read(const RuntimeControls* controls = nullptr) {
        AuditEnvironment out;
        out.controls = controls;
        for (std::size_t i = 0; i < kFlags; ++i) {
            out.supplied[i] = (controls ? controls->value(out.names[i]) : runtime_value(out.names[i])) != nullptr;
            out.flags[i] = boolean(out.names[i], out.flags[i], controls);
        }
        out.build = choice("XHDFE_MLSMR_BUILD", "assembled",
                           "assembled", "reference", "legacy", &out.supplied_build, controls);
        out.edge_order = choice("XHDFE_MLSMR_EDGE_ORDER", "sorted",
                                "sorted", "hash", nullptr, &out.supplied_edge_order, controls);
        const std::string v = value("XHDFE_PACKED_BLOCK_BYTES", controls);
        if (!v.empty()) {
            errno = 0;
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(v.c_str(), &end, 10);
            if (errno || end == v.c_str() || *end != '\0' || v[0] == '-' ||
                parsed > static_cast<unsigned long long>(INT_MAX)) {
                throw std::runtime_error(
                    "XHDFE_PACKED_BLOCK_BYTES has invalid value '" + v + "'");
            }
            out.packed_block_bytes = static_cast<int>(parsed);
        }
        return out;
    }

    bool find_flag(const char* name, bool fallback, bool* found, bool* from_environment = nullptr) const noexcept {
        for (std::size_t i = 0; i < kFlags; ++i) {
            if (std::strcmp(name, names[i]) == 0) {
                *found = true;
                if (from_environment) *from_environment = supplied[i];
                return i >= kDynamicFallbackFirst && !supplied[i]
                           ? fallback : flags[i];
            }
        }
        *found = false;
        return false;
    }
};

inline const AuditEnvironment*& active_audit_environment() noexcept {
    static thread_local const AuditEnvironment* current = nullptr;
    return current;
}

inline const RuntimeControls* active_runtime_controls() noexcept {
    const auto* snapshot = active_audit_environment();
    return snapshot ? snapshot->controls : nullptr;
}

inline const char* runtime_value(const char* name) noexcept {
    const auto* controls = active_runtime_controls();
    return controls ? controls->value(name) : std::getenv(name);
}

// Package C (14dec2026): a path read from a setting, with a leading "~" or "~/"
// replaced by HOME, the way a shell expands it; any other value, and any value
// when HOME is unset or empty, unchanged (spaces included). Applied once, where
// the path is read; an expanded path starts with HOME, so it is never expanded
// twice. "~user" is left alone.
inline std::string expand_home_path(const char* raw) {
    if (raw == nullptr) return std::string();
    std::string value(raw);
    if (value != "~" && value.rfind("~/", 0) != 0) return value;
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') return value;
    return std::string(home) + value.substr(1);
}

template <typename Reader>
auto runtime_cached(Reader reader) {
    if (active_runtime_controls()) return reader();
    static const auto legacy = reader();
    return legacy;
}

class ScopedAuditEnvironment {
public:
    ScopedAuditEnvironment() : previous_(active_audit_environment()) {
        if (!previous_) {
            owned_ = AuditEnvironment::read();
            active_audit_environment() = &owned_;
        }
    }
    explicit ScopedAuditEnvironment(const RuntimeControls& controls)
        : owned_(AuditEnvironment::read(&controls)), previous_(active_audit_environment()) {
        active_audit_environment() = &owned_;
    }
    ~ScopedAuditEnvironment() { active_audit_environment() = previous_; }
    ScopedAuditEnvironment(const ScopedAuditEnvironment&) = delete;
    ScopedAuditEnvironment& operator=(const ScopedAuditEnvironment&) = delete;

private:
    AuditEnvironment owned_;
    const AuditEnvironment* previous_;
};

class ScopedBorrowedAuditEnvironment {
public:
    explicit ScopedBorrowedAuditEnvironment(const AuditEnvironment* inherited)
        : previous_(active_audit_environment()) {
        if (inherited) active_audit_environment() = inherited;
    }
    ~ScopedBorrowedAuditEnvironment() { active_audit_environment() = previous_; }

private:
    const AuditEnvironment* previous_;
};

inline bool audit_flag(const char* name, bool fallback, bool* found, bool* from_environment = nullptr) {
    const AuditEnvironment* current = active_audit_environment();
    if (current) return current->find_flag(name, fallback, found, from_environment);
    static const AuditEnvironment defaults;
    (void)defaults.find_flag(name, fallback, found);
    if (!*found) return fallback;
    const AuditEnvironment snapshot = AuditEnvironment::read();
    const bool result = snapshot.find_flag(name, fallback, found, from_environment);
    return *found ? result : fallback;
}

inline std::string audit_choice(const char* name, bool* from_environment = nullptr) {
    const AuditEnvironment* current = active_audit_environment();
    const bool build = std::strcmp(name, "XHDFE_MLSMR_BUILD") == 0;
    if (!current) {
        const AuditEnvironment snapshot = AuditEnvironment::read();
        if (from_environment) *from_environment = build ? snapshot.supplied_build : snapshot.supplied_edge_order;
        return build ? snapshot.build : snapshot.edge_order;
    }
    if (from_environment) *from_environment = build ? current->supplied_build : current->supplied_edge_order;
    return build ? current->build : current->edge_order;
}

inline int audit_packed_block_bytes() {
    const AuditEnvironment* current = active_audit_environment();
    return current ? current->packed_block_bytes
                   : AuditEnvironment::read().packed_block_bytes;
}

}  // namespace detail
}  // namespace hdfe

#endif
