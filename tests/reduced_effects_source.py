"""Project the hand-over of the saved effects (23dec2026) out of the authenticated recurrences.

The three CPU recurrences end with one line more than the text authenticated before that day: store_effects keeps the
effects of the group when the adapter asks for them, and does nothing otherwise. It is the last statement before the
reports, after every residual, and writes outside the recurrence, so the copies are compared without it. The controller
of the GPU tier has had the same line since 25dec2026, when it began to hand over effects too.
"""

STORE = "    store_effects<W>(p, g, team, x, vbar, corr, col0, width);\n"
RESIDUALS = "    rep.residual_seconds += seconds_since(t0);\n"
REPORTS = "    report_lanes();\n    return Decline::None;\n"


def project_effects(text):
    ends = sum(text.count(STORE + gap + REPORTS) for gap in ("\n", "#endif\n"))
    assert text.count("store_effects") == ends == 1, "The hand-over of the saved effects changed"
    return text.replace(STORE, "", 1)


def reject_effects_controls(text):
    """The line removed, repeated, moved before the residuals are done or given other arguments: each must fail."""
    without = text.replace(STORE, "", 1)
    residuals = without.rindex(RESIDUALS)
    controls = {
        "removed": without,
        "duplicated": text.replace(STORE, STORE + STORE, 1),
        "moved": without[:residuals] + STORE + without[residuals:],
        "altered": text.replace(STORE, STORE.replace("corr", "vbar", 1), 1),
    }
    for name, changed in controls.items():
        assert changed != text, "The control of the saved effects lost its anchor: " + name
        try:
            project_effects(changed)
        except AssertionError:
            continue
        raise AssertionError("Saved-effects negative control passed: " + name)
    return len(controls)
