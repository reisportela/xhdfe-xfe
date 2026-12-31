"""Private, transactional Stata frame snapshots for xhdfeupload."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from sfi import BreakError, Data, Macro

from xhdfe_rgpu_bridge import ModelError, Snapshot, _CHUNK, _frame_identity, _sibling


_ACTIVE = "XHDFE_UPLOAD_ACTIVE"


@dataclass(frozen=True)
class _Upload:
    snapshot: Snapshot
    frame: tuple
    device_name: str
    reader: str
    capture_threads: int
    capture_seconds: float
    transfer_seconds: float


_session = None
_candidate = None
# Keep the buffers and pool alive until the transfer stream confirms completion.
_pending_transfer = None


def current():
    """Return the owned snapshot for the active Stata interpreter."""
    return None if _session is None else _session.snapshot


def origin():
    """Return the name and Stata identifier of the capture frame."""
    return None if _session is None else _session.frame


def clear():
    """Drop the owned arrays, pool and geometry cache."""
    discard()
    _publish(None)


def discard():
    global _candidate
    _candidate = None


def publish():
    """Commit only after the Stata command has delivered the report and r()."""
    if _candidate is None:
        raise ModelError(498, "No certified CUDA preparation is available for publication.")
    _publish(_candidate)
    discard()


def _publish(upload):
    global _session
    Macro.setGlobal(_ACTIVE, "" if upload is None else "1")
    _session = upload


def _capture(cp, names, device_name, program, n):
    global _pending_transfer
    if _pending_transfer is not None:
        _pending_transfer[0].synchronize()
        _pending_transfer = None

    frame = _frame_identity()
    start = perf_counter()
    host = np.empty((len(names), n), dtype=np.float64)
    binding = _sibling("xhdfe_rgpu_binding")
    requested = int(Macro.getLocal("upload_parallel_threads") or "1")
    parallel = getattr(binding, "capture_frame_parallel", None)
    if requested > 1 and callable(parallel):
        workers, retried = parallel(names, host, program, requested)
        if retried:
            print("xhdfeupload | Native capture completed with a serial retry.")
    else:
        workers = int(binding.capture_frame(names, host, program))
    if workers:
        reader = "native"
    else:
        reader = "sfi"
        workers = 1
        for first in range(0, n, _CHUNK):
            stop = min(n, first + _CHUNK)
            values = Data.get(names, obs=range(first, stop), missingval=np.nan)
            host[:, first:stop] = np.asarray(values, dtype=np.float64).T
    host.setflags(write=False)
    capture_seconds = perf_counter() - start

    pool = cp.cuda.MemoryPool()
    start = perf_counter()
    with cp.cuda.using_allocator(pool.malloc):
        stream = cp.cuda.get_current_stream()
        resident = cp.empty(host.shape, dtype=host.dtype, order="C")
        _pending_transfer = (stream, host, resident, pool)
        try:
            resident.set(host, stream=stream)
            stream.synchronize()
        except BaseException:
            # Either call may be interrupted while DMA can still use the buffers.
            try:
                stream.synchronize()
            except BaseException:
                # Retain the attempt for the next capture and report the original error.
                pass
            else:
                _pending_transfer = None
            raise
        _pending_transfer = None
    transfer_seconds = perf_counter() - start
    if _frame_identity() != frame or Data.getObsTotal() != n:
        raise ModelError(459, "The active Stata frame changed during capture.")

    snapshot = Snapshot(names, host, resident, pool, {})
    return _Upload(snapshot, frame, device_name, reader, workers, capture_seconds, transfer_seconds)


def _unavailable(reason, message):
    Macro.setLocal("upload_reason", reason)
    print(f"xhdfeupload | {message}")
    return None


def _prepare(cp, upload, names):
    global _pending_transfer
    from xhdfe_rgpu_bridge import PreparedProjection, projection_signature

    absorption = _sibling("xhdfe_rgpu_absorb")
    snapshot = upload.snapshot
    values, pool = snapshot.values, snapshot.pool
    fes = tuple(Macro.getLocal("absorb").split())
    tolerance = float(Macro.getLocal("tolerance"))
    maxiter = int(Macro.getLocal("maxiter"))
    mode = int(len(fes) == 3 and Macro.getLocal("rt_rgpu_project_once") == "on")
    indices = tuple(snapshot.names.index(name) for name in names)
    first = indices[0]
    packed = values[first:first + len(indices)].T if indices == tuple(range(first, first + len(indices))) else None
    columns = tuple(values[j] for j in indices)
    effects = tuple(values[snapshot.names.index(name)] for name in fes)
    types = tuple(Data.getVarType(Data.getVarIndex(name)) for name in snapshot.names)
    start = perf_counter()
    with values.device, cp.cuda.using_allocator(pool.malloc):
        stream = cp.cuda.get_current_stream()
        _pending_transfer = (stream, upload, pool)
        try:
            prepared = absorption.prepare(
                columns[0], columns[1:], effects, keepsingletons=bool(Macro.getLocal("keepsingletons")),
                retain_complete=True, packed=packed)
            if prepared.n_obs < 2:
                raise ModelError(2001, "Insufficient observations for a resident CUDA projection.")
            solve_start = perf_counter()
            absorbed = absorption.absorb(prepared, tol=tolerance, maxiter=maxiter, project_mode=mode)
            if not (absorbed.converged and absorbed.certificate["precision_certified"]):
                raise ModelError(430, "Resident CUDA preparation failed its precision check.")
        except absorption.EmptySampleError as exc:
            raise ModelError(2000, str(exc)) from exc
        except absorption.ConvergenceError as exc:
            raise ModelError(430, str(exc)) from exc
        finally:
            stream.synchronize()
            _pending_transfer = None
        pool.free_all_blocks()
    stop = perf_counter()
    signature = projection_signature(values, fes, mode, tolerance, maxiter)
    copy_bytes = 0 if prepared._data is packed else prepared._data.nbytes
    anchor = PreparedProjection(names, types, signature, prepared, absorbed, copy_bytes,
                                stop - start, stop - solve_start)
    return replace(upload, snapshot=replace(snapshot, projection=anchor))


def _readiness():
    try:
        import cupy as cp
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return _unavailable("cupy-unavailable", f"CuPy could not be loaded ({exc}).")

    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            return _unavailable("cuda-device-unavailable", "CUDA reports no accessible devices.")
        device = cp.cuda.Device()
        # Exercise the runtime on the current device before allocating the snapshot.
        cp.cuda.runtime.memGetInfo()
        name = cp.cuda.runtime.getDeviceProperties(device.id)["name"]
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
        return _unavailable("cuda-device-unavailable", f"CUDA device initialisation failed ({exc}).")

    try:
        from cupy_backends.cuda.libs import nvrtc

        _sibling("xhdfe_rgpu_absorb").preload()
        _sibling("xhdfe_rgpu_inference")
        nvrtc.getVersion()
        cp.cuda.device.get_cublas_handle()
        cp.cuda.device.get_cusolver_handle()
    except (ModelError, ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
        return _unavailable("resident-cuda-unavailable", f"Resident CUDA initialisation failed ({exc}).")

    return cp, name.decode() if isinstance(name, bytes) else str(name)


def _return_ready(upload):
    snapshot = upload.snapshot
    anchor = getattr(snapshot, "projection", None)
    if anchor is not None:
        prepared, absorbed = anchor.prepared, anchor.absorbed
        for key, value in {
            "prepared": 1,
            "projection_cols": len(anchor.names),
            "projection_bytes": anchor.nbytes,
            "project_copy_bytes": anchor.copy_bytes,
            "project_N": prepared.n_obs,
            "project_N_full": prepared.n_obs + prepared.n_singletons,
            "project_singletons": prepared.n_singletons,
            "project_iterations": absorbed.iterations,
            "project_certified": int(absorbed.certificate["precision_certified"]),
            "project_rel": absorbed.certificate["abs_residual_rel"],
            "project_seconds": anchor.seconds,
            "project_absorb_s": anchor.absorb_seconds,
            "project_once_used": int(anchor.signature[-1] == 1 and absorbed.iterations > 0),
            "project_method": absorbed.method,
            "project_names": " ".join(anchor.names),
            "project_absorb": " ".join(anchor.signature[3]),
        }.items():
            Macro.setLocal("upload_" + key, str(value))
    for key, value in {
        "N": snapshot.host.shape[1],
        "columns": len(snapshot.names),
        "names": " ".join(snapshot.names),
        "frame": upload.frame[0],
        "device": upload.device_name,
        "host_bytes": snapshot.host.nbytes,
        "gpu_bytes": snapshot.values.nbytes,
        "gpu_ready": 1,
        "capture_threads": upload.capture_threads,
        "capture_seconds": upload.capture_seconds,
        "transfer_seconds": upload.transfer_seconds,
        "reader": upload.reader,
        "backend": "cuda",
        "status": "ready",
        "reason": "",
    }.items():
        Macro.setLocal("upload_" + key, str(value))


def manage():
    """Entry point for the r-class Stata command."""
    global _candidate
    names = tuple(Macro.getLocal("varlist").split())
    if not names:
        if Macro.getLocal("clear"):
            clear()
            Macro.setLocal("upload_status", "cleared")
            Macro.setLocal("upload_reason", "")
        elif _session is not None:
            _return_ready(_session)
        else:
            clear()
        return

    n = Data.getObsTotal()
    if n >= np.iinfo(np.int32).max:
        Macro.setLocal("upload_reason", "resident-row-limit")
        return
    runtime = _readiness()
    if runtime is None:
        return
    cp, device_name = runtime
    try:
        upload = _capture(cp, names, device_name, Macro.getLocal("upload_program"), n)
        project = tuple(Macro.getLocal("project").split())
        if project:
            upload = _prepare(cp, upload, project)
        _return_ready(upload)
        if project:
            _candidate = upload
        else:
            _publish(upload)
    except (BreakError, KeyboardInterrupt):
        Macro.setLocal("upload_rc", "1")
    except MemoryError as exc:
        print(f"xhdfeupload | {exc}")
        Macro.setLocal("upload_rc", "909")
    except ModelError as exc:
        print(f"xhdfeupload | {exc}")
        Macro.setLocal("upload_rc", str(exc.code))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"xhdfeupload | capture failed ({exc})")
        Macro.setLocal("upload_rc", "498")
