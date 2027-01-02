"""Stata session and posting for xhdfe's experimental resident CUDA estimator."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from time import perf_counter
from weakref import ref

import numpy as np
from sfi import BreakError, Data, Frame, Macro, Matrix, SFIToolkit


class ModelError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class RouteDeclined(Exception):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


class CudaUnavailable(ModelError):
    def __init__(self, detail):
        super().__init__(498, detail)


class FrameMismatch(ModelError):
    def __init__(self, reason, detail, provider):
        capture = "xhdfeupload" if provider == "upload" else "quram"
        super().__init__(459, f"Cannot post e(sample): {detail}. Recapture with {capture} or use rgpu nosample.")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class Snapshot:
    names: tuple
    host: np.ndarray
    values: object
    pool: object
    geometry_cache: dict | None = None
    projection: object | None = None


_standalone = None
_witness = None
_CHUNK = 131_072
_HERE = Path(__file__).resolve().parent
_STATA_DIR = globals().get("_RGPU_STATA_DIR", _HERE)
_VERSION = "2.48.0.20270102"


def _module(name, origin, stata_dir=None):
    origin = origin.resolve()
    loaded = sys.modules.get(name)
    if loaded is not None:
        current = Path(getattr(loaded, "__file__", "")).resolve()
        if (current != origin or stata_dir is not None
                and getattr(loaded, "_RGPU_STATA_DIR", current.parent) != stata_dir):
            raise ModelError(498, f"A different {name} is loaded. Start a fresh Stata session.")
        return loaded
    if not origin.is_file():
        raise ModelError(498, f"The resident package is missing {origin.name}.")
    spec = importlib.util.spec_from_file_location(name, origin)
    loaded = importlib.util.module_from_spec(spec)
    if stata_dir is not None:
        loaded._RGPU_STATA_DIR = stata_dir
    sys.modules[name] = loaded
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(loaded)
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        sys.dont_write_bytecode = old_bytecode
    return loaded


def _sibling(name):
    origin = (_HERE / (name + ".py")).resolve()
    if origin.parent != _HERE:
        raise ModelError(498, f"{name} is outside the selected Stata package.")
    return _module(name, origin, _STATA_DIR)


def _loaded_provider():
    provider = sys.modules.get("quregress_stata")
    if (provider is not None and hasattr(provider, "_resident")
            and callable(getattr(provider, "manage", None))
            and callable(getattr(provider, "device_values", None))):
        return provider
    return None


def _discover_provider():
    provider = _loaded_provider()
    if provider is not None:
        return provider
    ado = Macro.getLocal("rgpu_zoa_ado")
    if not ado:
        return None
    # findfile reports a provider in a tilde'd PLUS folder (the Unix default
    # ~/ado/plus) as ~/...: expand it first, as the ados do, only "~" or a
    # leading "~/" and only with a non-empty HOME (not ~user/..., nor ./~/...,
    # which pathlib would rewrite to ~/...). Anything else stays as given, and
    # a relative path is refused below.
    home = os.environ.get("HOME", "")
    if home and (ado == "~" or ado.startswith("~/")):
        ado = home + ado[1:]
    ado_path = Path(ado)
    if not ado_path.is_absolute():
        return None
    # Only resolve siblings of an explicitly located ado-path provider.
    # The implicit current-directory lookup returns a relative filename.
    folder = ado_path.resolve().parent
    bridge = folder / "quregress_stata.py"
    circuit = folder / "wage_ols_gpu.py"
    if any(not path.is_file() or path.resolve().parent != folder for path in (bridge, circuit)):
        return None
    _module("wage_ols_gpu", circuit)
    cpu = folder / "quregress_cpu.py"
    if cpu.is_file() and cpu.resolve().parent == folder:
        _module("quregress_cpu", cpu)
    _module("quregress_stata", bridge)
    provider = _loaded_provider()
    if provider is None:
        raise ModelError(498, "The quregress module on the ado-path lacks the quram snapshot interface.")
    return provider


def _current_snapshot():
    global _standalone, _witness
    provider = _loaded_provider()
    if provider is not None:
        # An active zoa provider exclusively owns its session snapshot. A
        # previous stand-alone capture must never reappear after zoa clears.
        _standalone = None
        source = provider._resident
        kind = "zoa"
    else:
        source = _standalone
        kind = "standalone"
    if _witness is not None and _witness[0]() is not source:
        _witness = None
    return source, kind


def _cuda():
    try:
        import cupy as cp
    except (ImportError, OSError, RuntimeError) as exc:
        raise CudaUnavailable(f"Resident CUDA requires CuPy ({exc}).") from exc
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except RuntimeError as exc:
        if isinstance(exc, cp.cuda.memory.OutOfMemoryError) or getattr(exc, "status", None) == 2:
            raise
        raise CudaUnavailable(f"Resident CUDA requires an accessible CUDA device ({exc}).") from exc
    if count == 0:
        raise CudaUnavailable("Resident CUDA requires an accessible CUDA device.")
    return cp


def _frame_identity():
    name = Frame.getCWF()
    return name, Frame.connect(name).id


def _capture(names, quantum, cp):
    n = Data.getObsTotal()
    host = np.empty((len(names), n), dtype=np.float64)
    start = perf_counter()
    for first in range(0, n, _CHUNK):
        stop = min(n, first + _CHUNK)
        values = Data.get(names, obs=range(first, stop), missingval=np.nan)
        host[:, first:stop] = np.asarray(values, dtype=np.float64).T
    host.setflags(write=False)
    print(f"quram | Stata snapshot in RAM {perf_counter() - start:.3f} s")
    if quantum == "cpu":
        return Snapshot(names, host, None, None)
    start = perf_counter()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        resident = cp.asarray(host, blocking=True)
    cp.cuda.get_current_stream().synchronize()
    print(f"quram | uploaded once to VRAM in {perf_counter() - start:.3f} s")
    return Snapshot(names, host, resident, pool, {})


def _device_name(cp, values):
    name = cp.cuda.runtime.getDeviceProperties(values.device.id)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def _status(source, kind, display):
    names, n, hbytes, gbytes = (), 0, 0, 0
    if source is not None:
        names = source.names
        host = source.host
        values = source.values
        n = (host if host is not None else values).shape[1]
        hbytes = host.nbytes if host is not None else 0
        gbytes = values.nbytes if values is not None else 0
        if display:
            locations = ["RAM"] if hbytes else []
            if gbytes:
                locations.append("VRAM on " + _device_name(_cuda(), values))
            print(f"quram | {n:,} observations | {max(hbytes, gbytes):,} bytes per copy | {' and '.join(locations)}")
            print("Resident columns  " + " ".join(names))
    elif display:
        print("quram | no resident columns")

    for name, value in {"N": n, "k": len(names), "gpu": int(bool(gbytes)),
                        "host_bytes": hbytes, "gpu_bytes": gbytes,
                        "names": " ".join(names), "provider": kind}.items():
        Macro.setLocal("rgpu_snapshot_" + name, str(value))


def _manage():
    global _standalone, _witness
    names = tuple(Macro.getLocal("varlist").split())
    clear = bool(Macro.getLocal("clear"))
    quantum = Macro.getLocal("quantum")
    if len(set(names)) != len(names):
        raise ModelError(198, "Specify each quram column once.")

    # Check CUDA and the packaged kernels before attempting to replace a capture.
    cp = _cuda() if names and quantum == "gpu" else None
    if cp is not None:
        _sibling("xhdfe_rgpu_absorb").preload()
    provider = _loaded_provider()
    if provider is None and (_standalone is None or names):
        provider = _discover_provider()

    if provider is not None:
        provider.manage()
        error = Macro.getLocal("qu_rc")
        if error:
            raise ModelError(int(error), Macro.getLocal("qu_error"))
    elif names:
        _standalone = _capture(names, quantum, cp)
    elif clear:
        _standalone = None
        print("quram | snapshot released")

    source, kind = _current_snapshot()
    if names and source is not None:
        _witness = (ref(source), _frame_identity())
    if clear:
        _witness = None
    _status(source, kind, display=provider is None and not clear)
    if (names or clear) and Macro.getGlobal("XHDFE_UPLOAD_ACTIVE") == "1":
        _sibling("xhdfe_rgpu_upload").clear()


def _get_snapshot(automatic):
    cp = None if automatic else _cuda()
    active = Macro.getGlobal("XHDFE_UPLOAD_ACTIVE") == "1"
    if active or automatic:
        upload = _sibling("xhdfe_rgpu_upload")
        source, kind = upload.current(), "upload"
        if source is None:
            upload.clear()
            if automatic:
                raise RouteDeclined("no-snapshot", "the resident snapshot is no longer available")
            raise ModelError(198, "Load the requested columns with xhdfeupload varlist.")
    else:
        source, kind = _current_snapshot()
    if source is None:
        raise ModelError(198, "Load the requested columns with xhdfeupload varlist.")
    if automatic:
        cp = _cuda()
    values = source.values
    names = tuple(source.names)
    if values is None:
        raise ModelError(498, "This quram snapshot has no VRAM copy. Capture it with quantum(gpu).")
    if (not isinstance(values, cp.ndarray) or values.ndim != 2 or values.dtype != cp.float64
            or values.shape[0] != len(names) or not values.flags.c_contiguous
            or len(set(names)) != len(names)):
        raise ModelError(498, "The current quram provider did not supply contiguous FP64 CUDA columns.")
    # Borrow the exact arrays selected for this invocation. Keeping this
    # view local avoids adopting, caching or freeing any provider data.
    if kind != "zoa":
        return cp, source, source, kind
    return cp, Snapshot(names, source.host, values, None), source, kind


def _check_device(cp, values):
    try:
        with values.device:
            cp.cuda.runtime.memGetInfo()
    except RuntimeError as exc:
        # CUDA's memory-allocation error is an estimation failure, including
        # during context initialisation. Availability failures may decline.
        if isinstance(exc, cp.cuda.memory.OutOfMemoryError) or getattr(exc, "status", None) == 2:
            raise
        raise CudaUnavailable(f"The resident CUDA device is unavailable ({exc}).") from exc


def _verify_sfi(host, names, indices, n, kind):
    for first in range(0, n, _CHUNK):
        stop = min(n, first + _CHUNK)
        live = Data.get(names, obs=range(first, stop), missingval=np.nan)
        bits = np.asarray(live, dtype=np.float64).view(np.uint64)
        for column, index in enumerate(indices):
            if not np.array_equal(bits[:, column], host[index, first:stop].view(np.uint64)):
                raise FrameMismatch("frame-values", "values or row order differ from the snapshot", kind)


def _verify_device(snapshot, indices, n):
    values = snapshot.values
    with values.device:
        values.device.synchronize()
        for first in range(0, n, _CHUNK):
            stop = min(n, first + _CHUNK)
            for index in indices:
                expected = snapshot.host[index, first:stop].view(np.uint64)
                actual = values[index, first:stop].get().view(np.uint64)
                if not np.array_equal(actual, expected):
                    raise FrameMismatch("device-values", "the provider's VRAM and RAM copies differ", "zoa")


def _verify_frame(snapshot, source, kind, names, indices):
    origin = None
    if kind == "upload":
        origin = _sibling("xhdfe_rgpu_upload").origin()
    elif _witness is not None and _witness[0]() is source:
        origin = _witness[1]
    if origin is not None and _frame_identity() != origin:
        raise FrameMismatch("frame-identity", "the current frame differs from the capture frame", kind)
    n = snapshot.values.shape[1]
    host = snapshot.host
    if not isinstance(host, np.ndarray) or host.dtype != np.float64 or host.shape != snapshot.values.shape:
        raise FrameMismatch("host-snapshot", "the provider has no comparable FP64 host copy", kind)
    if Data.getObsTotal() != n:
        raise FrameMismatch("frame-observations", "the current frame has a different number of observations", kind)
    for name, column in zip(names, indices):
        try:
            index = Data.getVarIndex(name)
        except ValueError as exc:
            raise FrameMismatch("frame-columns", f"{name} is absent from the current frame", kind) from exc
        if index < 0 or Data.getVarName(index) != name or Data.getVarType(index).startswith("str"):
            raise FrameMismatch("frame-columns", f"{name} is absent or is not numeric in the current frame", kind)
        if snapshot.projection is not None and Data.getVarType(index) != snapshot.projection.types[column]:
            raise FrameMismatch("frame-storage", f"the storage type of {name} has changed", kind)

    size = n * len(names) * np.dtype(np.float64).itemsize
    module = _sibling("xhdfe_rgpu_binding")
    binding = module.native_binding(host, Macro.getLocal("binding_prog"))
    readers = 1
    if binding is None:
        _verify_sfi(host, names, indices, n, kind)
    else:
        compare = getattr(module, "compare_frame", None)
        if callable(compare):
            rc, checked, readers = compare(binding, host, indices, names, Macro.getLocal("compare_prog"),
                                           _compare_readers(names))
        else:
            rc, checked = binding.compare(host, indices, names)
        if rc == 459:
            raise FrameMismatch("frame-values", "values or row order differ from the snapshot", kind)
        if rc or checked != size:
            raise ModelError(rc or 498, "The native Stata sample binding could not compare the whole snapshot.")
    if kind == "zoa":
        _verify_device(snapshot, indices, n)
    return size, size if kind == "zoa" else 0, binding, readers


def _compare_readers(names):
    # The ADO admits a team on the hosts qualified for parallel Stata reads, as
    # xhdfeupload does for its capture (rgpu_compare_threads); an alias
    # variable, which resolves through another frame, keeps the comparison
    # serial, as it keeps the capture serial.
    requested = int(Macro.getLocal("rgpu_compare_threads") or "1")
    if requested <= 1:
        return 1
    status = SFIToolkit.getTempName()
    alias = SFIToolkit.getTempName()
    for name in names:
        SFIToolkit.stata(f"capture local {alias} : isalias {name}")
        SFIToolkit.stata(f"local {status} = _rc")
        if Macro.getLocal(status) != "0" or Macro.getLocal(alias) != "0":
            return 1
    return requested


def _verify_position(host, indices, mask, kind):
    # If rows agree on every input, an undetectable permutation is harmless
    # precisely when the two rows also have the same sample membership.
    keys = [host[index] for index in indices]
    ordered = np.lexsort(keys)
    different = np.flatnonzero(mask[ordered[1:]] != mask[ordered[:-1]])
    left, right = ordered[different], ordered[different + 1]
    for key in keys:
        if not left.size:
            return
        a, b = key[left], key[right]
        match = (a == b) | (np.isnan(a) & np.isnan(b))
        left, right = left[match], right[match]
    if left.size:
        raise FrameMismatch("frame-position", "a positional qualifier splits indistinguishable observations", kind)


def _native_selection(qualifiers, n):
    name = Macro.getLocal("rgpu_selection")
    # The ADO has already parsed [if] [in]. Stata evaluates the complete
    # selection after the snapshot comparison, including its missing codes.
    SFIToolkit.stata(f"_xhdfe_rgpu_mark {name} {qualifiers}")
    rc = Macro.getLocal("rgpu_mark_rc")
    if rc != "0":
        raise ModelError(int(rc or 498), "Stata could not mark the resident estimation sample.")
    keep = np.empty(n, dtype=np.bool_)
    for first in range(0, n, _CHUNK):
        stop = min(n, first + _CHUNK)
        keep[first:stop] = np.asarray(Data.get(name, obs=range(first, stop)), dtype=np.bool_)[:, 0]
    return keep


_PROJECTION = "xhdfe_private_projection_v1"


@dataclass
class _Projection:
    key: tuple
    geometry: object
    data: object
    absorbed: object
    posted: bool = False


@dataclass(frozen=True)
class PreparedProjection:
    """One upload-owned, certified projection, independent of the last fitted model."""
    names: tuple
    types: tuple
    signature: tuple
    prepared: object
    absorbed: object
    copy_bytes: int
    seconds: float
    absorb_seconds: float

    @property
    def nbytes(self):
        return self.copy_bytes + self.absorbed.block.nbytes


def projection_signature(values, fes, project_mode, tolerance, maxiter):
    return (values.device.id, values.data.ptr, values.shape, fes, bool(Macro.getLocal("keepsingletons")),
            "reghdfe-comparable", tolerance, maxiter, project_mode)


def commit_projection():
    """Only the owning Stata command can commit after posting and display."""
    snapshot = _sibling("xhdfe_rgpu_upload").current()
    if snapshot is not None and snapshot.geometry_cache is not None:
        entry = snapshot.geometry_cache.get(_PROJECTION)
        if entry is not None:
            entry.posted = True


def _same_bits(cp, x, y):
    if x.shape != y.shape or x.dtype != y.dtype or x.device.id != y.device.id:
        return False
    # Bounded scratch, including for an array with hundreds of millions of rows.
    # Both matrices come from prepare(), which gathers in Fortran order.
    a = x.ravel(order="F").view(cp.uint64)
    b = y.ravel(order="F").view(cp.uint64)
    block = 1 << 23
    return all(bool(cp.array_equal(a[i:i+block], b[i:i+block])) for i in range(0, a.size, block))


def _gpu_fit(cp, source, names, fes, cluster, qualifiers, live_selection, absorption, inference,
             project_mode, previous=None, anchor=None):
    values = source.values
    qualified_columns = sorted(qualifiers.names) if qualifiers is not None else ()
    needed = dict.fromkeys((*names, *fes, *cluster, *qualified_columns))
    columns = {name: values[source.names.index(name)] for name in needed}
    y, *x = names
    if qualifiers is not None:
        selection = qualifiers.mask(cp, columns, values.shape[1])
    else:
        selection = cp.asarray(live_selection, blocking=True) if live_selection is not None else None
    tolerance = float(Macro.getLocal("tolerance"))
    maxiter = int(Macro.getLocal("maxiter"))
    if (anchor is not None and anchor.signature == projection_signature(values, fes, project_mode, tolerance, maxiter)
            and all(name in anchor.names for name in names)):
        positions = tuple(anchor.names.index(name) for name in names)
        cluster_effect = fes.index(cluster[0]) if cluster and cluster[0] in fes else None
        selected = absorption.select_projection(
            anchor.prepared, anchor.absorbed, positions,
            tuple(columns[name] for name in (*names, *fes, *cluster)), selection,
            columns[cluster[0]] if cluster else None, cluster_effect)
        if selected is not None:
            prepared, projected, borrowed = selected
            fit = inference.infer(prepared, projected, vce=Macro.getLocal("rgpu_vce"),
                                  intercept=not Macro.getLocal("noconstant"), tolerance=tolerance)
            return prepared, projected, fit, True, borrowed

    cache_key = (id(source), names, fes, cluster) if source.geometry_cache is not None else None
    try:
        prepared = absorption.prepare(columns[y], tuple(columns[name] for name in x),
                                      tuple(columns[name] for name in fes),
                                      columns[cluster[0]] if cluster else None,
                                      selection=selection, keepsingletons=bool(Macro.getLocal("keepsingletons")),
                                      geometry_cache=source.geometry_cache, cache_key=cache_key)
    except absorption.EmptySampleError as exc:
        raise ModelError(2000, str(exc)) from exc
    except ValueError as exc:
        raise ModelError(198, str(exc)) from exc
    if prepared.n_obs == 0:
        raise ModelError(2000, "There are no eligible observations in the resident snapshot.")
    if prepared.n_obs == 1:
        raise ModelError(2001, "Insufficient observations in the resident snapshot.")

    # A pointer match alone is insufficient. prepare() checked all FE and
    # cluster keys and both selection masks; check the gathered y/X words too.
    hit = (previous is not None and prepared.geometry_cache_hit
           and previous.geometry is prepared.geometry
           and _same_bits(cp, prepared._data, previous.data))
    try:
        if hit:
            projected = previous.absorbed
        else:
            projected = absorption.absorb(prepared, tol=tolerance, maxiter=maxiter,
                                          mode="reghdfe-comparable", project_mode=project_mode)
    except absorption.ConvergenceError as exc:
        raise ModelError(430, str(exc)) from exc
    except ValueError as exc:
        raise ModelError(198, str(exc)) from exc
    if not projected.converged:
        raise ModelError(430, "Resident CUDA absorption did not converge within maxiter().")
    fit = inference.infer(prepared, projected, vce=Macro.getLocal("rgpu_vce"),
                          intercept=not Macro.getLocal("noconstant"), tolerance=tolerance)
    return prepared, projected, fit, hit, None


def _store_sample(name, mask, binding):
    if mask is None:
        SFIToolkit.stata(f"quietly generate byte {name} = 1")
        return
    Data.addVarByte(name)
    if binding is not None:
        rc, written = binding.write(mask, name)
        if rc or written != mask.size:
            raise ModelError(rc or 498, "The native Stata sample binding could not write the whole marker.")
        return
    for first in range(0, len(mask), _CHUNK):
        stop = min(len(mask), first + _CHUNK)
        Data.store(name, range(first, stop), mask[first:stop].astype(np.int8).tolist())


def _format(value):
    if isinstance(value, (int, np.integer, bool)):
        return str(int(value))
    return format(value, ".17g") if value is not None and np.isfinite(value) else "."


def _matrix(local, values):
    values = np.asarray(values, dtype=np.float64)
    name = Macro.getLocal(local)
    Matrix.create(name, values.shape[0], values.shape[1], 0)
    Matrix.store(name, values.tolist())


def _post_aggregates(fit, prepared, projected, names, fes, cluster, extra, automatic):
    b, v = np.asarray(fit["b"]), np.asarray(fit["v"])
    reasons = np.asarray(fit["omit_reason"])
    retained = reasons == 0
    estimate_names = list(names[1:])
    if not Macro.getLocal("noconstant"):
        estimate_names.append("_cons")
    if not estimate_names or len(estimate_names) != b.size or v.shape != (b.size, b.size):
        raise ModelError(498, "The resident model returned an unsupported coefficient layout.")
    if not (np.isfinite(b).all() and np.isfinite(v).all()):
        raise ModelError(498, "The resident model did not return finite coefficient and covariance matrices.")
    coef_names = [name if keep else "o." + name for name, keep in zip(estimate_names, retained)]
    Macro.setLocal("rgpu_coef_names", " ".join(coef_names))
    _matrix("b", b.reshape(1, -1))
    _matrix("V", v)
    if automatic or reasons.any():
        _matrix("omit_reason", reasons.reshape(-1, 1))
        Macro.setLocal("rgpu_has_omissions", "1")

    if fes:
        counts = np.asarray(fit["df_a_j"], dtype=np.int64)
        redundant = np.asarray(fit["df_a_m"], dtype=np.int64)
        inexact = np.logical_not(fit["df_a_m_exact"])
        nested = fit["df_a_m_nested"]
        _matrix("dof_table", np.column_stack((counts, redundant, counts - redundant, inexact, nested)))
        Macro.setLocal("rgpu_has_dof_table", "1")

    # Only aggregate solver state crosses to Stata. The optional projection
    # remains on the device, attached to its owning upload.
    numeric = {key: fit[key] for key in (
        "df_m", "df_r", "df_r_unadj", "df_a", "df_a_exact", "df_a_redundant", "df_a_nested", "rank",
        "rss", "tss", "tss_within", "mss", "r2", "r2_a", "r2_within", "r2_a_within", "rmse",
        "sigma2", "vcv_psd_fixed", "normal_defect_rel",
    )}
    numeric.update(N=prepared.n_obs, N_full=prepared.n_obs + prepared.n_singletons,
                   num_singletons=prepared.n_singletons, sumweights=prepared.n_obs, N_hdfe=len(fes),
                   df_a_levels=fit["df_a_levels"], F=fit["f"], p=fit["p"], iterations=projected.iterations,
                   converged=projected.converged, rgpu_geometry_cache_hit=prepared.geometry_cache_hit,
                   **projected.certificate, **extra)
    if extra.get("rgpu_projection_cache_hit"):
        numeric["iterations"] = 0
    if extra.get("rgpu_prepared_hit"):
        numeric["refinements"] = 0
    if cluster:
        numeric.update(N_clust=fit["n_clusters"], cluster_scale=fit["cluster_scale"])
    Macro.setLocal("rgpu_stats", " ".join(numeric))
    Macro.setLocal("rgpu_values", " ".join(_format(value) for value in numeric.values()))
    Macro.setLocal("rgpu_N", str(prepared.n_obs))
    Macro.setLocal("rgpu_df_r", _format(fit["df_r"]))


def _estimate():
    automatic = Macro.getLocal("automatic") == "1"
    names = tuple(Macro.getLocal("rgpu_names").split())
    fes = tuple(Macro.getLocal("absorb").split())
    cluster = tuple(Macro.getLocal("rgpu_clusters").split())
    if len(set(names)) != len(names) or "_cons" in names:
        if automatic:
            raise RouteDeclined("model-columns", "the model requires conventional coefficient handling")
        raise ModelError(198, "Specify each model column once and reserve _cons for the intercept.")
    if len(set(fes)) != len(fes):
        if automatic:
            raise RouteDeclined("absorb-specification", "absorb() contains repeated fixed effects")
        raise ModelError(198, "Specify each fixed-effect column once.")

    selector = _sibling("xhdfe_rgpu_select")
    qualifier_text = Macro.getLocal("rgpu_qualifiers").strip()
    try:
        qualifiers = selector.Qualifiers(qualifier_text)
    except (selector.QualifierError, RecursionError) as exc:
        if automatic:
            raise RouteDeclined("qualifier-syntax", "the if or in qualifier cannot be bound to the resident snapshot") from exc
        raise ModelError(198, f"xhdfe, rgpu: {exc}") from exc
    try:
        cp, snapshot, source, kind = _get_snapshot(automatic)
        if automatic:
            _check_device(cp, snapshot.values)
    except CudaUnavailable as exc:
        if automatic:
            raise RouteDeclined("cuda-unavailable", "the resident CUDA device is unavailable") from exc
        raise
    store = snapshot.geometry_cache if kind == "upload" else None
    previous = store.pop(_PROJECTION, None) if store is not None else None
    requested = Macro.getLocal("rt_rgpu_projection_cache")
    once = Macro.getLocal("rt_rgpu_project_once")
    project_mode = ({"on": 1, "verify": 2}.get(once, 0)
                    if kind == "upload" and not automatic and len(fes) == 3 else 0)
    enabled = (requested == "1" and project_mode != 2 and store is not None and not automatic
               and not Macro.getLocal("nosample") and bool(fes))
    anchor = snapshot.projection if enabled else None
    key = None
    if enabled:
        key = (id(snapshot), snapshot.values.device.id, names, fes, cluster, qualifier_text,
               bool(Macro.getLocal("keepsingletons")), "reghdfe-comparable",
               float(Macro.getLocal("tolerance")), int(Macro.getLocal("maxiter")),
               Macro.getLocal("rgpu_vce"), bool(Macro.getLocal("noconstant")), project_mode)
    if previous is not None and (not previous.posted or previous.key != key):
        previous = None
        snapshot.pool.free_all_blocks()
    inputs = tuple(dict.fromkeys((*names, *fes, *cluster, *sorted(qualifiers.names))))
    absent = set(inputs).difference(snapshot.names)
    if absent:
        listed = " ".join(sorted(absent))
        if automatic:
            raise RouteDeclined("snapshot-columns", f"snapshot columns missing: {listed}")
        capture = "xhdfeupload" if kind == "upload" else "quram"
        raise ModelError(111, f"Columns absent from the {capture} snapshot: {listed}")

    nosample = bool(Macro.getLocal("nosample"))
    compare_seconds = mask_seconds = write_seconds = 0.0
    compare_readers = 0
    qualifier_seconds = 0.0
    bytes_read = bytes_verified = bytes_mask = bytes_stored = guard_bytes = 0
    binding = None
    indices = tuple(snapshot.names.index(name) for name in inputs)
    if automatic or not nosample:
        start = perf_counter()
        try:
            bytes_read, bytes_verified, binding, compare_readers = _verify_frame(snapshot, source, kind, inputs,
                                                                                 indices)
        except FrameMismatch as exc:
            if automatic:
                raise RouteDeclined(exc.reason, exc.detail) from exc
            raise
        compare_seconds = perf_counter() - start
    live_selection = None
    if automatic and qualifier_text:
        start = perf_counter()
        live_selection = _native_selection(qualifier_text, snapshot.host.shape[1])
        qualifier_seconds = perf_counter() - start

    fit_start = perf_counter()
    absorption = _sibling("xhdfe_rgpu_absorb")
    inference = _sibling("xhdfe_rgpu_inference")
    values = snapshot.values
    pool = snapshot.pool if snapshot.pool is not None else cp.cuda.MemoryPool()
    with values.device, cp.cuda.using_allocator(pool.malloc):
        stream = cp.cuda.get_current_stream()
        if kind == "zoa" and nosample:
            values.device.synchronize()
        else:
            stream.synchronize()
        try:
            args = (cp, snapshot, names, fes, cluster, None if automatic else qualifiers,
                    live_selection, absorption, inference, project_mode)
            retry = False
            try:
                prepared, projected, fit, hit, borrowed = _gpu_fit(*args, previous=previous, anchor=anchor)
            except cp.cuda.memory.OutOfMemoryError:
                if previous is None:
                    raise
                retry = True
            # Leave the exception scope before releasing the old references.
            previous = None
            if retry:
                stream.synchronize()
                pool.free_all_blocks()
                prepared, projected, fit, hit, borrowed = _gpu_fit(*args, anchor=anchor)
            stream.synchronize()
            fit_seconds = perf_counter() - fit_start

            if not nosample:
                mask = None
                if prepared.n_obs != values.shape[1]:
                    start = perf_counter()
                    mask = prepared.keep.get()
                    mask_seconds = perf_counter() - start
                    bytes_mask = mask.nbytes
                    if not automatic and qualifiers.positional:
                        start = perf_counter()
                        _verify_position(snapshot.host, indices, mask, kind)
                        compare_seconds += perf_counter() - start
                start = perf_counter()
                _store_sample(Macro.getLocal("sample"), mask, binding)
                write_seconds = perf_counter() - start
                bytes_stored = values.shape[1]
                if mask is not None and binding is not None:
                    guard_bytes = min(16, bytes_stored)

            extra = dict(rgpu_fit_seconds=fit_seconds,
                         rgpu_geometry_configured=snapshot.geometry_cache is not None,
                         rgpu_tolerance=float(Macro.getLocal("tolerance")),
                         rgpu_max_iter=int(Macro.getLocal("maxiter")),
                         rgpu_sample_compare_limit=int(Macro.getLocal("rgpu_compare_threads")),
                         rgpu_sample_seconds=compare_seconds + qualifier_seconds + mask_seconds + write_seconds,
                         rgpu_sample_compare_seconds=compare_seconds, rgpu_sample_compare_readers=compare_readers,
                         rgpu_sample_mask_seconds=mask_seconds,
                         rgpu_sample_write_seconds=write_seconds, rgpu_sample_store_bytes=bytes_stored,
                         rgpu_sample_guard_bytes=guard_bytes,
                         rgpu_sample_read_bytes=bytes_read, rgpu_sample_check_d2h_bytes=bytes_verified,
                         rgpu_sample_mask_bytes=bytes_mask,
                         rgpu_input_upload_bytes=0, rgpu_device_id=values.device.id)
            prepared_hit = borrowed is not None
            retain = (enabled and not prepared_hit and not retry and projected.converged
                      and projected.certificate["precision_certified"])
            if snapshot.projection is not None or requested:
                extra.update(rgpu_prepared_hit=prepared_hit, rgpu_borrowed=bool(borrowed),
                             rgpu_origin_iterations=projected.iterations if prepared_hit else 0,
                             rgpu_origin_refinements=projected.certificate["refinements"] if prepared_hit else 0,
                             rgpu_origin_once=prepared_hit and project_mode == 1 and projected.iterations > 0)
            if once:
                used = project_mode if not hit and projected.iterations else 0
                extra.update(rgpu_project_once_used=bool(used), rgpu_product_check=used == 2)
            if requested:
                projection_bytes = anchor.nbytes if prepared_hit else (2 * prepared._data.nbytes if retain else 0)
                extra.update(rgpu_projection_enabled=enabled, rgpu_projection_cache_hit=hit,
                             rgpu_projection_retry=retry, rgpu_projection_source_iters=projected.iterations,
                             rgpu_projection_bytes=projection_bytes)
            if automatic:
                extra.update(rgpu_qualifier_seconds=qualifier_seconds,
                             rgpu_qualifier_upload_bytes=0 if live_selection is None else live_selection.nbytes)
            _post_aggregates(fit, prepared, projected, names, fes, cluster, extra, automatic)
            Macro.setLocal("rgpu_device", _device_name(cp, values))
            Macro.setLocal("rgpu_provider", kind)
            abi = absorption._library().xhdfe_rgpu_abs_abi()
            Macro.setLocal("rgpu_version", f"{_VERSION}+abi{abi}")
            Macro.setLocal("rgpu_absorption_method", str(projected.method))
            binding_label = "none" if nosample and not automatic else ("sfi-fp64" if binding is None else binding.label)
            Macro.setLocal("rgpu_sample_binding", binding_label)
            if retain:
                stream.synchronize()
                store[_PROJECTION] = _Projection(key, prepared.geometry, prepared._data, projected)
        except (selector.QualifierError, RecursionError) as exc:
            raise ModelError(198, f"xhdfe, rgpu: {exc}") from exc
        finally:
            stream.synchronize()
            previous = prepared = projected = fit = None
            pool.free_all_blocks()


def _report(operation):
    try:
        operation()
    except (BreakError, KeyboardInterrupt):
        # A break, as xhdfeupload reports it; it used to reach the do-file as Python's r(7102) (Astra round 05).
        Macro.setLocal("rgpu_rc", "1")
    except RouteDeclined as exc:
        Macro.setLocal("rgpu_fallback", exc.reason)
        Macro.setLocal("rgpu_fallback_detail", str(exc))
    except ModelError as exc:
        print(str(exc))
        Macro.setLocal("rgpu_rc", str(exc.code))
    except (ImportError, OSError, MemoryError, RuntimeError) as exc:
        print(f"Resident CUDA failed: {exc}")
        Macro.setLocal("rgpu_rc", "498")


def manage():
    _report(_manage)


def estimate():
    _report(_estimate)
