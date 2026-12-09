"""The resident bridge reports a break as r(1) (Astra round 05, 1dec2026).

    python3 -I -B tests/analytic_precision/resident_bridge_report.py <stata dir>

xhdfe, rgpu ran its Python under _report, which turned the binding's errors into rgpu_rc and let a BreakError reach the
do-file as Python's r(7102); xhdfeupload already reported a break as 1. With a stand-in sfi module, every outcome of
_report is checked: a break or a keyboard interrupt sets rgpu_rc to 1; the binding's errors to 498; a declined route
sets the fallback locals and no code.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def main():
    stata = Path(sys.argv[1]).resolve(strict=True)
    local = {}

    class BreakError(Exception):
        pass

    sfi = ModuleType("sfi")
    sfi.BreakError = BreakError
    sfi.Macro = SimpleNamespace(setLocal=lambda name, value: local.__setitem__(name, value),
                                getLocal=lambda name: local.get(name, ""))
    for name in ("Data", "Frame", "Matrix", "SFIToolkit"):
        setattr(sfi, name, SimpleNamespace())
    sys.modules["sfi"] = sfi
    spec = spec_from_file_location("bridge_under_test", stata / "xhdfe_rgpu_bridge.py")
    bridge = module_from_spec(spec)
    sys.modules["bridge_under_test"] = bridge  # its dataclasses look their module up
    sys.path.insert(0, str(stata))
    spec.loader.exec_module(bridge)

    def outcome(exc):
        local.clear()

        def operation():
            raise exc

        bridge._report(operation)
        return dict(local)

    failures = 0
    for exc, expected in ((BreakError("break"), {"rgpu_rc": "1"}), (KeyboardInterrupt(), {"rgpu_rc": "1"}),
                          (RuntimeError("binding"), {"rgpu_rc": "498"}), (OSError("io"), {"rgpu_rc": "498"})):
        got = outcome(exc)
        ok = got == expected
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'} {type(exc).__name__}: {got}")
    declined = outcome(bridge.RouteDeclined("reason", "detail")) if hasattr(bridge, "RouteDeclined") else None
    if declined is not None:
        ok = "rgpu_rc" not in declined and "rgpu_fallback" in declined
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'} RouteDeclined: {declined}")
    print("RESIDENT_BRIDGE_REPORT " + ("PASS" if failures == 0 else f"FAIL {failures}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
