"""Check the compiled reader, and its parallel snapshot comparison, with SDK faults and owner-only callbacks."""

from ctypes import CDLL, c_char_p, c_int, c_void_p
from importlib.util import module_from_spec, spec_from_file_location
from itertools import count
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np


def main():
    package = Path(sys.argv[1]).resolve(strict=True)
    shim = CDLL(str(Path(sys.argv[2]).resolve(strict=True)))
    plugin_path = package / "xhdfe_rgpu_binding_abi2.plugin"
    plugin = CDLL(str(plugin_path))
    plugin.stata_call.argtypes = (c_int, c_void_p)
    plugin.stata_call.restype = c_int
    shim.install_spi.argtypes = (c_void_p,)
    shim.install_spi.restype = None
    shim.inject_fault.argtypes = (c_int,)
    shim.inject_fault.restype = None
    shim.called_from_worker.restype = c_int
    shim.install_spi(plugin.pginit)
    rows, names, program = 524309, ("a", "b", "c", "d"), "__test_spi_capture"

    # Stata's side: _rc after each command, the locals that read it, the
    # handles dropped. define_* impose the code of a program define, call_* the
    # code of a plugin call that never reaches this binary, for the team's
    # handle (_c2) or the serial one; UNREADABLE leaves the local empty.
    UNREADABLE = object()
    state = {"rc": 0, "locals": {}, "define_c2": 0, "define_serial": 0, "call_c2": None, "call_serial": None,
             "drops": []}
    names_taken = count()

    def execute(command):
        if command.startswith("capture quietly program define "):
            team = command.split()[4].rstrip(",").endswith("_c2")
            state["rc"] = state["define_c2" if team else "define_serial"]
        elif command.startswith("capture program drop "):
            state["drops"].append(command.split()[-1])
        elif command.startswith("local ") and command.endswith(" = _rc"):
            state["locals"][command.split()[1]] = "" if state["rc"] is UNREADABLE else str(state["rc"])
        elif command.startswith("capture quietly plugin call "):
            imposed = state["call_c2" if command.split()[4].endswith("_c2") else "call_serial"]
            if imposed is not None:
                state["rc"] = imposed
                return
            words = command.split(", ", 1)[1].split()
            assert words[0] in ("capture", "compare") and tuple(words[2:]) == names
            argv = (c_char_p * len(words))(*(word.encode() for word in words))
            state["rc"] = plugin.stata_call(len(words), argv)

    class BreakError(Exception):
        pass

    sfi = ModuleType("sfi")
    sfi.BreakError = BreakError
    sfi.Data = SimpleNamespace(getObsTotal=lambda: rows, getVarIndex=names.index,
                               getVarName=names.__getitem__, getVarType=lambda _: "double")
    sfi.Macro = SimpleNamespace(getLocal=lambda name: state["locals"].get(name, ""))
    sfi.SFIToolkit = SimpleNamespace(stata=execute, getTempName=lambda: f"__test_rc{next(names_taken)}")
    sys.modules["sfi"] = sfi
    spec = spec_from_file_location("test_binding", package / "xhdfe_rgpu_binding.py")
    binding = module_from_spec(spec)
    spec.loader.exec_module(binding)

    host = np.empty((len(names), rows), dtype=np.float64)
    shim.inject_fault(0)
    assert binding.capture_frame(names, host, program) is True
    reference = host.view(np.uint64).copy()
    special = np.array([0x7ff8000000000000, 0x7ff8000000000000, 0x8000000000000000,
                        0x7ff8000000000001, 0x7ff0000000000000], dtype=np.uint64)
    np.testing.assert_array_equal(reference[:, :5], np.tile(special, (len(names), 1)))

    def capture(expected, requested=4):
        assert binding.capture_frame_parallel(names, host, program, requested) == expected
        assert not shim.called_from_worker()
        np.testing.assert_array_equal(host.view(np.uint64), reference)

    capture((4, False))
    shim.inject_fault(1)
    capture((1, True))
    # A break code from a worker's read only is a read code: the owner repeats the
    # serial capture, which completes (Astra rounds 04 and 05, 1dec2026).
    shim.inject_fault(5)
    capture((1, True))
    for fault, expected in ((2, RuntimeError), (3, BreakError), (4, BreakError)):
        shim.inject_fault(fault)
        try:
            binding.capture_frame_parallel(names, host, program, 4)
        except expected:
            assert not shim.called_from_worker()
        else:
            raise AssertionError(f"Capture accepted fault {fault}")
        shim.inject_fault(0)
        capture((4, False))

    # The parallel snapshot comparison (1dec2026): with a team, the verdict and
    # code of the serial comparison, and owner-only callbacks.
    indices = tuple(range(len(names)))
    size = rows * len(names) * 8
    serial = binding.NativeBinding(plugin_path, program, module=binding._CAPTURE_MODULE, abi=2)
    # A release installation may have only the ABI-2 binary. Exercise the
    # same authenticated comparison, including the serial fallback.
    legacy = binding._BINARY
    binding._BINARY = package / "missing_abi1.plugin"
    try:
        standalone = binding.native_binding(host, program)
        assert standalone.label == "native-fp64-v2"
        assert standalone.program != program + "_c2"
        assert binding.compare_frame(standalone, host, indices, names, program, 4) == (0, size, 4)
        assert binding.compare_frame(standalone, host, indices, names, program, 1) == (0, size, 1)
    finally:
        binding._BINARY = legacy

    def compare(expected, requested=4):
        got = binding.compare_frame(serial, host, indices, names, program, requested)
        assert got == expected, (got, expected)
        assert not shim.called_from_worker()

    shim.inject_fault(0)
    compare((0, size, 4))
    compare((0, size, 1), requested=1)
    assert serial.compare(host, indices, names) == (0, size)
    shim.inject_fault(1)  # a worker's read fails: the owner repeats the serial comparison
    compare((0, size, 1))
    shim.inject_fault(2)  # every read of that value fails: the serial code
    compare((609, 0, 1))
    assert serial.compare(host, indices, names)[0] == 609
    shim.inject_fault(3)  # the SPI reports a break
    compare((1, 0, 1))
    shim.inject_fault(0)
    writable = host.copy()
    for row in (7, 3 * 16384 + 11, rows - 1):  # a difference in the first, a middle and the last block
        bits = writable.view(np.uint64)
        bits[1, row] ^= np.uint64(1)
        got = binding.compare_frame(serial, writable, indices, names, program, 4)
        assert got[0] == 459 and serial.compare(writable, indices, names)[0] == 459, (row, got)
        assert not shim.called_from_worker()
        bits[1, row] ^= np.uint64(1)
    compare((0, size, 4))

    # Astra round 01 (1dec2026). A value at or above missing whose snapshot
    # differs is found by the owner on the value read; with a later break code
    # from the SPI the verdict stays the serial one (459), and a break code
    # from a worker's read alone is not an interruption.
    writable = host.copy()
    writable.view(np.uint64)[0, 1] = np.float64(42.0).view(np.uint64)  # row 1 is missing in the frame
    for fault in (0, 3):
        shim.inject_fault(fault)
        got = binding.compare_frame(serial, writable, indices, names, program, 4)
        assert got[0] == 459 and serial.compare(writable, indices, names)[0] == 459, (fault, got)
        assert not shim.called_from_worker()
    shim.inject_fault(5)
    compare((0, size, 1))
    # The owner classifies the value read: a cell is read once, never twice.
    shim.inject_fault(6)
    compare((0, size, 4))
    shim.inject_fault(6)
    assert serial.compare(host, indices, names) == (0, size)
    shim.inject_fault(0)
    # The native call with one reader reports one reader, also on a difference.
    with serial._attach():
        assert serial.native.compare_parallel(host, indices, names, program, 1)[:3] == (0, size, 1)
        assert serial.native.compare_parallel(writable, indices, names, program, 1)[:3] == (459, 0, 1)
    assert not shim.called_from_worker()

    # Astra round 02. A break that arrives during the comparison is observed at
    # the next wave (here) or block (in series); a recorded difference before
    # it takes precedence, as in series.
    shim.inject_fault(7)
    assert serial.compare(host, indices, names)[0] == 1
    shim.inject_fault(7)
    assert binding.compare_frame(serial, host, indices, names, program, 4)[0] == 1
    shim.inject_fault(7)
    assert serial.compare(writable, indices, names)[0] == 459
    shim.inject_fault(7)
    assert binding.compare_frame(serial, writable, indices, names, program, 4)[0] == 459
    shim.inject_fault(0)
    assert not shim.called_from_worker()

    # Attaching the team's handle: Stata code 1 is a break; another code falls
    # back to the serial comparison (one reader); 110 (a retained handle) proceeds.
    for code, expected in ((1, BreakError), (198, (0, size, 1)), (110, (0, size, 4))):
        state["define_c2"] = code
        try:
            got = binding.compare_frame(serial, host, indices, names, program, 4)
        except BreakError:
            got = BreakError
        state["define_c2"] = 0
        assert got == expected, (code, got)

    # Astra round 03 (1dec2026), arbitration. A block whose first value at or
    # above missing differs and that also holds a later ordinary difference,
    # with a break arriving in the same wave: 459, as in series. A break that
    # arrives in the last wave: 1, as in series (the team looks once more after
    # its last wave). A break that arrives while the very last cell is read:
    # the serial comparison has begun its last block and finishes; the team
    # still observes it.
    mixed = host.copy()
    mixed.view(np.uint64)[0, 1] = np.float64(42.0).view(np.uint64)
    mixed.view(np.uint64)[3, 16383] ^= np.uint64(1)
    shim.inject_fault(7)
    assert serial.compare(mixed, indices, names)[0] == 459
    shim.inject_fault(7)
    assert binding.compare_frame(serial, mixed, indices, names, program, 4)[0] == 459
    shim.inject_fault(8)
    assert serial.compare(host, indices, names)[0] == 1
    shim.inject_fault(8)
    assert binding.compare_frame(serial, host, indices, names, program, 3)[0] == 1
    shim.inject_fault(9)
    assert serial.compare(host, indices, names) == (0, size)
    shim.inject_fault(9)
    assert binding.compare_frame(serial, host, indices, names, program, 4)[0] == 1
    shim.inject_fault(0)
    assert not shim.called_from_worker()

    # Astra round 03, the handle. Stata code 1 from the plugin call is a break,
    # also when the call never reached this binary (a break before Stata enters
    # the plugin, or a retained handle to another binary that returns 1);
    # another code from a call that did not reach it falls back to the serial
    # comparison; an unreadable code keeps the original error. The team's handle
    # is never dropped (Astra round 05: inside the ado a code 0 can be a private
    # subprogram beside a global program of the same name); with an unreadable
    # code when it is defined, the comparison is serial.
    for call, expected in ((1, BreakError), (198, (0, size, 1))):
        state["call_c2"], state["drops"] = call, []
        try:
            got = binding.compare_frame(serial, host, indices, names, program, 4)
        except BreakError:
            got = BreakError
        state["call_c2"] = None
        assert got == expected, (call, got)
        assert program + "_c2" not in state["drops"], state["drops"]
    state["call_c2"] = UNREADABLE
    try:
        binding.compare_frame(serial, host, indices, names, program, 4)
    except RuntimeError as exc:
        assert str(exc) == binding._UNAUTHENTICATED, exc
    else:
        raise AssertionError("A plugin call with an unreadable code fell back to the serial comparison")
    state["call_c2"], state["define_c2"], state["drops"] = None, UNREADABLE, []
    assert binding.compare_frame(serial, host, indices, names, program, 4) == (0, size, 1)
    assert program + "_c2" not in state["drops"], state["drops"]
    state["define_c2"] = 0

    # A module refused for its ABI stays in sys.modules: its reuse is refused
    # as well, and the comparison is serial.
    def never(*_):
        raise AssertionError("The team of a module with another ABI was called")

    real_module = sys.modules[binding._CAPTURE_MODULE]
    for declared in ({"ABI": 99}, {}):  # another ABI, or none at all (Astra round 04)
        sys.modules[binding._CAPTURE_MODULE] = SimpleNamespace(
            __file__=str(plugin_path), compare_parallel=never, COMPARE_PARALLEL_API=1, **declared)
        try:
            assert binding.compare_frame(serial, host, indices, names, program, 4) == (0, size, 1)
        finally:
            sys.modules[binding._CAPTURE_MODULE] = real_module
    # The check is not cached: the loaded module itself, its ABI changed, is refused (Astra round 04).
    real_module.ABI = 99
    try:
        assert binding.compare_frame(serial, host, indices, names, program, 4) == (0, size, 1)
    finally:
        real_module.ABI = 2
    compare((0, size, 4))

    # Astra round 04 (1dec2026). The SPI's own 459 from a worker's read is a
    # read code, not a difference: the owner repeats the serial comparison,
    # which validates every byte (10), or returns the owner's code (11).
    # Astra round 06 (1dec2026): the owner's own read returning 1 once, with the
    # break flag clear, is a break in series and in parallel, in the capture and
    # in the comparison; only another member's 1 is a read code the owner repeats.
    shim.inject_fault(12)
    try:
        binding.capture_frame_parallel(names, host, program, 4)
    except BreakError:
        pass
    else:
        raise AssertionError("A 1 from the owner's own read was not a break in the capture")
    assert not shim.called_from_worker()
    shim.inject_fault(0)
    capture((4, False))
    shim.inject_fault(12)
    assert serial.compare(host, indices, names)[0] == 1
    shim.inject_fault(12)
    assert binding.compare_frame(serial, host, indices, names, program, 4)[0] == 1
    assert not shim.called_from_worker()
    shim.inject_fault(10)
    compare((0, size, 1))
    shim.inject_fault(11)
    compare((609, 0, 1))
    assert serial.compare(host, indices, names)[0] == 609
    shim.inject_fault(0)
    # The serial binding keeps the same rule as the team's handle: a retained
    # handle (110) is used and kept; Stata code 1 from the definition or from a
    # call that never reached this binary is a break; another definition code
    # is an error that leaves the handle alone; only an observed 0 drops it.
    def serial_case(define, call):
        state["define_serial"], state["call_serial"], state["drops"] = define, call, []
        try:
            got = binding.compare_frame(serial, host, indices, names, program, 1)
        except BreakError:
            got = BreakError
        except RuntimeError as exc:
            got = ("RuntimeError", str(exc))
        state["define_serial"], state["call_serial"] = 0, None
        return got, program in state["drops"]

    assert serial_case(110, None) == ((0, size, 1), False)
    assert serial_case(110, 1) == (BreakError, False)
    assert serial_case(0, 1) == (BreakError, True)
    assert serial_case(1, None) == (BreakError, False)
    got, dropped = serial_case(198, None)
    assert got[0] == "RuntimeError" and "Stata code 198" in got[1] and not dropped, (got, dropped)
    got, dropped = serial_case(0, 609)
    assert got == ("RuntimeError", binding._UNAUTHENTICATED) and dropped, (got, dropped)
    compare((0, size, 4))

    # Stata supplies the reader limit explicitly, including for parallel_read(off).
    capture((1, False), requested=1)
    compare((0, size, 1), requested=1)
    print("XHDFE_CAPTURE_NATIVE_FAULTS_PASS")


if __name__ == "__main__":
    main()
