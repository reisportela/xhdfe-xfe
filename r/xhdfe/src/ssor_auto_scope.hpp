#ifndef HDFE_SSOR_AUTO_SCOPE_HPP
#define HDFE_SSOR_AUTO_SCOPE_HPP

namespace hdfe::detail {

// The Stata fit's omission request. Keep the public HdfeOptions layout and
// the default in the other interfaces intact.
enum class AutomaticSsorRequest { Off, Omitted, DefaultAlternatives };

inline AutomaticSsorRequest& automatic_ssor_request() noexcept {
    static thread_local auto requested = AutomaticSsorRequest::Off;
    return requested;
}

class ScopedAutomaticSsor {
public:
    explicit ScopedAutomaticSsor(AutomaticSsorRequest requested) noexcept : previous_(automatic_ssor_request()) {
        automatic_ssor_request() = requested;
    }
    ~ScopedAutomaticSsor() { automatic_ssor_request() = previous_; }
    ScopedAutomaticSsor(const ScopedAutomaticSsor&) = delete;
    ScopedAutomaticSsor& operator=(const ScopedAutomaticSsor&) = delete;

private:
    AutomaticSsorRequest previous_;
};

}  // namespace hdfe::detail

#endif
