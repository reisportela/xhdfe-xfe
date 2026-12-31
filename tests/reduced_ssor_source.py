"""Authenticate the SSOR dispatch before comparing the unchanged Jacobi recurrence."""
import hashlib

# The whole function including the new dispatch. The existing joint and CUDA
# contracts independently authenticate the original function after extraction.
WITH_DISPATCH = "8280e99c564a3d582e96b721127cc8e7a91469d4790a938c04cfcac0a165d7e0"
BEGIN = """    iterating = true;
    if (work.ssor != nullptr) {
        const Decline d = run_ssor<W>(cfg, g, team, work, x, r, pv, q, T, lane, width, k, rep);
        if (d != Decline::None) return finish(d);
    } else {
    bool live[W];"""
END = """        if (cfg.force_decline_iterate) return finish(Decline::Forced);
    }
    }
    rep.iterate_seconds += seconds_since(t_iterate);"""


def jacobi_body(text):
    if hashlib.sha256(text.encode()).hexdigest() != WITH_DISPATCH:
        raise AssertionError("review the complete CPU run_group including the SSOR guard")
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) >= text.index(END):
        raise AssertionError("the SSOR dispatch must wrap only the Jacobi iteration")
    return text.replace(BEGIN, "    iterating = true;\n    bool live[W];", 1).replace(
        END, END.replace("    }\n    }\n", "    }\n", 1), 1
    )


def check_bypass(text):
    """A declined ordinary solve must not be repeated as a failed SSOR solve."""
    cursor = 0
    for guard in (
        "if (ssor_trial && report.ssor.normal_route) {",
        "*ssor_bypassed = true;",
        "ssor_trial = false;",
        "if (!report.solved) return decline(",
        "if (bypassed) throw;",
        "if (experimental || bypassed) return experimental;",
        'trial.replace("ssor", optimisation::FullOperator);',
    ):
        pos = text.find(guard, cursor)
        if pos < 0:
            raise AssertionError("ordinary decline no longer propagated before SSOR retry: " + guard)
        cursor = pos + len(guard)
