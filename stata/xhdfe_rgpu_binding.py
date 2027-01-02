"""Bridge Stata SPI and pinned Python buffers for capture and sample binding."""

from contextlib import contextmanager
from importlib.machinery import ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import re
from secrets import token_bytes
import sys

from sfi import Data, SFIToolkit


_STATA_DIR = globals().get("_RGPU_STATA_DIR", Path(__file__).resolve().parent)
_BINARY = _STATA_DIR / "xhdfe_rgpu_binding_abi1.plugin"
_MODULE = "_xhdfe_rgpu_binding_native"
_CAPTURE_BINARY = _BINARY.with_name("xhdfe_rgpu_binding_abi2.plugin")
_CAPTURE_MODULE = "_xhdfe_rgpu_binding_native_v2"
_TEMPORARY = re.compile(r"__[A-Za-z0-9_]+")


class IncompatibleBinding(RuntimeError):
    """The binary loaded under a binding's module name declares another ABI."""


def _extension(path, module=_MODULE, abi=1):
    # Validated on every request, through sys.modules alone: a module whose ABI was refused stays there, and a cached
    # answer would skip the check (Astra rounds 03 and 04, 1dec2026).
    current = sys.modules.get(module)
    if current is not None:
        if Path(current.__file__).resolve() != path:
            raise RuntimeError("A different native sample binding is already loaded.")
        if getattr(current, "ABI", None) != abi:
            raise IncompatibleBinding("The experimental sample binding has an incompatible ABI.")
        return current
    loader = ExtensionFileLoader(module, str(path))
    spec = spec_from_file_location(module, path, loader=loader)
    extension = module_from_spec(spec)
    loader.exec_module(extension)
    if getattr(extension, "ABI", None) != abi:
        raise IncompatibleBinding("The experimental sample binding has an incompatible ABI.")
    sys.modules[module] = extension
    return extension


class NativeBinding:
    label = "native-fp64-v1"

    def __init__(self, path, program, *, module=_MODULE, abi=1):
        if not _TEMPORARY.fullmatch(program):
            raise RuntimeError("A native sample binding requires a Stata temporary handle.")
        if any(forbidden in str(path) for forbidden in ('"', "`", "\n", "\r", "$")):
            raise RuntimeError("The native sample binding path cannot be quoted in Stata.")
        self.path = path
        self.program = program
        if abi == 2:
            self.label = "native-fp64-v2"
        self.native = _extension(path, module, abi)

    @contextmanager
    def _attach(self):
        """Define the handle for one native call, and drop it only if this call defined it.

        Stata code 0 defines the handle here; 110 is a handle Stata retained (it keeps private subprograms until their
        parent is dropped, and recycles temporary names), which the SPI challenge verifies reaches this binary; 1 is a
        break. Any other code, or one that cannot be read, is an error, and the handle is not touched: only an
        observed 0 lets it be dropped, as 2.37.1 dropped it (Astra round 04, 1dec2026). Inside an ado a 0 can also be
        a private subprogram defined beside a global program of the same name, which the drop by the simple name then
        removes; 2.37.1 did the same on these handles (Astra round 05: flagged; the team's _c2 handle, new, is never
        dropped, see compare_frame).
        """
        status_local = SFIToolkit.getTempName()
        SFIToolkit.stata(f'capture quietly program define {self.program}, plugin using("{self.path}")')
        status = _stata_code(status_local)
        if status == 1:
            from sfi import BreakError

            raise BreakError("Native Stata binding interrupted.")
        if status not in (0, 110):
            raise RuntimeError(f"Could not attach the native Stata binding (Stata code {status}).")
        try:
            yield
        finally:
            if status == 0:
                SFIToolkit.stata(f"capture program drop {self.program}")

    def _call(self, operation, *arguments):
        """Run one native operation; Stata code 1 from a call the SPI challenge did not authenticate (also a break
        before Stata enters the plugin) is a break. The local that reads _rc is named before the call."""
        call_local = SFIToolkit.getTempName()
        try:
            return operation(*arguments)
        except RuntimeError as exc:
            if str(exc) == _UNAUTHENTICATED and _stata_code(call_local) == 1:
                from sfi import BreakError

                raise BreakError("Native Stata binding interrupted.") from None
            raise

    def compare(self, host, indices, names):
        with self._attach():
            return self._call(self.native.compare, host, indices, names, self.program)

    def write(self, mask, name):
        if not _TEMPORARY.fullmatch(name):
            raise RuntimeError("A native sample binding requires a Stata temporary marker.")
        # The target is the fresh tempvar created by the caller. Its bounded
        # guard lets the SPI reject a different variable in the same slot.
        guards = tuple((code & 127) - 127 for code in token_bytes(min(16, mask.size)))
        for row, guard in enumerate(guards):
            Data.storeAt(name, row, guard)
        with self._attach():
            return self._call(self.native.write, mask, name, self.program, guards)


_UNAUTHENTICATED = "The Stata binding plugin did not complete the authenticated operation."


def _stata_code(name):
    """The _rc Stata holds now, through the local `name` taken beforehand, or None when it is not an integer."""
    from sfi import Macro

    SFIToolkit.stata(f"local {name} = _rc")
    observed = (Macro.getLocal(name) or "").strip()
    return int(observed) if re.fullmatch(r"-?[0-9]+", observed) else None


def compare_frame(binding, host, indices, names, program, requested):
    """Compare the live frame with the snapshot and return (code, compared bytes, readers).

    With an admitted team (requested > 1) and a capture binary that offers
    COMPARE_PARALLEL_API, the comparison runs on that team; its verdict and
    code are those of the serial comparison (see compare_parallel_rows).
    Stata retains a plugin program defined inside an ado and recycles
    temporary names, so the team's handle carries a suffix of its own (_c2)
    and is never a name the sample binding (abi1) can be given.

    Only a failure confined to the optional team falls back to the serial
    comparison below, which authenticates and compares the whole sample
    (Astra rounds 01 to 03, 1dec2026):
    - the team's binary absent, not importable or of another ABI, also when
      a refused module is reused;
    - a Stata code other than 0, 110 and 1 when its handle is defined, or a
      code that cannot be read (the team's handle is never dropped);
    - a plugin call that the SPI challenge refuses (the handle reaches another
      binary) with a Stata code other than 1.
    Stata code 1, when the handle is defined or from the plugin call (also a
    break before Stata enters the plugin), is raised as a break. Any other
    error is raised.
    """
    if (requested > 1 and isinstance(program, str) and _TEMPORARY.fullmatch(program)
            and sys.implementation.name == "cpython" and sys.version_info >= (3, 11)
            and host.flags.c_contiguous and _CAPTURE_BINARY.is_file()):
        try:
            team = NativeBinding(_CAPTURE_BINARY.resolve(strict=True), program + "_c2", module=_CAPTURE_MODULE, abi=2)
        except (FileNotFoundError, ImportError, IncompatibleBinding):
            team = None
        parallel = getattr(team.native, "compare_parallel", None) if team is not None else None
        if (callable(parallel) and getattr(team.native, "COMPARE_PARALLEL_API", None) == 1
                and getattr(team.native, "RUNTIME_READER_API", None) == 1):
            # The locals that read _rc are named first, so nothing runs in Stata between a command and its code.
            define_local, call_local = SFIToolkit.getTempName(), SFIToolkit.getTempName()
            SFIToolkit.stata(f'capture quietly program define {team.program}, plugin using("{team.path}")')
            code = _stata_code(define_local)
            if code == 1:
                from sfi import BreakError

                raise BreakError("Native Stata frame comparison interrupted.")
            if code in (0, 110):
                try:
                    status, checked, readers, _ = parallel(host, indices, names, team.program, requested)
                    return status, checked, readers
                except RuntimeError as exc:
                    if str(exc) != _UNAUTHENTICATED:
                        raise
                    # The plugin call's own code, read before anything else runs in Stata.
                    call = _stata_code(call_local)
                    if call == 1:
                        from sfi import BreakError

                        raise BreakError("Native Stata frame comparison interrupted.") from None
                    if call is None:
                        raise
                # The team's handle is not dropped: inside the ado a code 0 can be a private subprogram defined beside
                # a global program of the same name, which a drop by the simple name would remove (Astra round 05,
                # 1dec2026). The private subprogram goes with the ado; a later call finds it (110), and the SPI
                # challenge verifies that it reaches this binary.
    status, checked = binding.compare(host, indices, names)
    return status, checked, 1


def native_binding(host, program):
    if sys.implementation.name != "cpython" or sys.version_info < (3, 11) or not host.flags.c_contiguous:
        return None
    if _BINARY.exists():
        return NativeBinding(_BINARY.resolve(strict=True), program)
    if not _CAPTURE_BINARY.is_file():
        return None
    # ABI-2 exports the serial comparison and marker writer as well as the
    # parallel reader. Keep its serial handle distinct from the team handle.
    try:
        binding = NativeBinding(_CAPTURE_BINARY.resolve(strict=True), program + "_s2",
                                module=_CAPTURE_MODULE, abi=2)
    except (FileNotFoundError, ImportError, IncompatibleBinding):
        return None
    if not all(callable(getattr(binding.native, name, None)) for name in ("compare", "write")):
        return None
    return binding


def capture_frame(names, host, program):
    """Fill a private writable FP64 buffer shaped (variables, observations).

    True confirms a complete capture. False allows the portable reader to
    run when native capture is unavailable. If capture raises, discard host.
    """
    workers, _ = _capture_frame(names, host, program, 1)
    return workers != 0


def capture_frame_parallel(names, host, program, requested):
    """Capture with an admitted team and return active workers and retry status."""
    return _capture_frame(names, host, program, requested)


def _capture_frame(names, host, program, requested):
    if sys.implementation.name != "cpython" or sys.version_info < (3, 11) or not _CAPTURE_BINARY.is_file():
        return 0, False
    n = Data.getObsTotal()
    if not 0 < n < 2**31 - 1:  # The SPI indexes observations with ST_int.
        return 0, False
    try:
        path = _CAPTURE_BINARY.resolve(strict=True)
        binding = NativeBinding(path, program, module=_CAPTURE_MODULE, abi=2)
    except (FileNotFoundError, ImportError):
        return 0, False

    if isinstance(names, str):
        raise ValueError("Capture requires an ordered sequence of variable names.")
    names = tuple(names)
    if not names or len(names) != len(set(names)):
        raise ValueError("Specify each capture variable once.")
    for name in names:
        index = Data.getVarIndex(name)
        if index < 0 or Data.getVarName(index) != name or Data.getVarType(index).startswith("str"):
            raise ValueError(f"{name} is absent or is not numeric in the current frame.")

    workers, retried = 1, False
    parallel = getattr(binding.native, "capture_parallel", None)
    with binding._attach():
        if (requested > 1 and getattr(binding.native, "CAPTURE_PARALLEL_API", None) == 1
                and getattr(binding.native, "RUNTIME_READER_API", None) == 1 and callable(parallel)):
            status, written, workers, retried = binding._call(parallel, host, names, program, requested)
        else:
            status, written = binding._call(binding.native.capture, host, names, program)
    if status == 1:
        from sfi import BreakError

        raise BreakError("Native Stata frame capture interrupted.")
    if status or written != n * len(names) * 8 or not 1 <= workers <= requested:
        raise RuntimeError(f"The native Stata frame capture did not complete (SPI code {status}).")
    return workers, bool(retried)
