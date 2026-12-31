"""Device preparation and absorption for the experimental Stata rgpu route.

The snapshot owns its numeric vectors. The CUDA library uses the current
CuPy stream and reads those vectors in place. Its only downloads are scalar
work sizes, completion decisions and the final absorption diagnostics.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import ctypes as ct
import math
from pathlib import Path

import cupy as cp


_STATA_DIR = globals().get("_RGPU_STATA_DIR", Path(__file__).resolve().parent)
_INT_MAX = (1 << 31) - 1
_CACHE_SLOT = "xhdfe_rgpu_geometry_v2"
_PTR = ct.c_void_p
_INT = ct.c_int
_DOUBLE = ct.c_double


class AbsorptionError(RuntimeError):
    """The requested resident calculation could not be completed."""


class EmptySampleError(AbsorptionError):
    """No observations survived model selection or singleton removal."""


class ConvergenceError(AbsorptionError):
    """The solve exhausted the budget or failed the independent moment check."""


class _Groups(ct.Structure):
    _fields_ = [
        ("codes", _PTR), ("indices", _PTR), ("indptr", _PTR),
        ("tile_ptr", _PTR), ("tiles", _PTR), ("levels", _INT), ("tile_count", _INT),
    ]


class _Absorption(ct.Structure):
    _fields_ = [
        ("abs_residual_rel", _DOUBLE), ("fe_moments_rel", _DOUBLE),
        ("schur_residual_rel", _DOUBLE), ("iterations", _INT),
        ("refinements", _INT), ("certified", _INT),
        ("fe_moments_within_rel", _DOUBLE), ("input_range_lost", _INT),
    ]


@lru_cache(maxsize=1)
def _library():
    path = _STATA_DIR / "xhdfe_rgpu_absorb_sm90_v2.so"
    try:
        library = ct.CDLL(str(path))
    except OSError as error:
        raise AbsorptionError(f"rgpu requires the prebuilt CUDA absorption library: {error}") from error
    library.xhdfe_rgpu_abs_abi.argtypes = []
    library.xhdfe_rgpu_abs_abi.restype = _INT
    if library.xhdfe_rgpu_abs_abi() != 2:
        raise AbsorptionError("rgpu CUDA absorption library ABI differs from its Python module")
    library.xhdfe_rgpu_error.argtypes = [_INT]
    library.xhdfe_rgpu_error.restype = ct.c_char_p
    signatures = {
        "start_keep": (_PTR, _PTR, _INT),
        "keep_finite": (_PTR, _PTR, _INT),
        "select_rows": (_PTR, _INT, _PTR, _PTR),
        "equal_selection": (_PTR, _PTR, _INT, _PTR),
        "equal_keys": (_PTR, _PTR, _PTR, _INT, _PTR),
        "gather": (_PTR, _PTR, _PTR, _INT),
        "encode": (_PTR, _PTR, _INT, _PTR, _PTR, _PTR),
        "make_ptr": (_PTR, _PTR, _INT, _INT, _PTR),
        "peel": (_PTR, _INT, _PTR, _INT, _PTR, _PTR, _PTR, _PTR),
        "compact_rows": (_PTR, _PTR, _INT, _PTR),
        "compact_codes": (_PTR, _PTR, _PTR, _INT, _INT, _PTR, _PTR, _PTR),
        "tile_prefix": (_PTR, _INT, _PTR, _PTR),
        "make_tiles": (_PTR, _PTR, _INT, _INT, _PTR),
        "make_diagonal": (_PTR, _INT, _INT, _INT, _PTR),
        "solve": (_PTR, _PTR, _INT, _INT, _PTR, _INT, _INT, _PTR, _DOUBLE, _INT, _PTR),
    }
    signatures["solve_project"] = (*signatures["solve"], _INT)
    for name, parameters in signatures.items():
        function = getattr(library, "xhdfe_rgpu_" + name)
        function.argtypes = [*parameters, _PTR]
        function.restype = _INT
    return library


def preload():
    """Load the existing SM90 library and initialise the active CUDA device."""
    device = cp.cuda.Device()
    if device.compute_capability != "90":
        raise AbsorptionError("rgpu absorption requires an SM90 CUDA device")
    _library()


def _ptr(array):
    return None if array is None else array.data.ptr


def _call(name, *args):
    library = _library()
    arguments = [_ptr(value) if isinstance(value, cp.ndarray) else value for value in args]
    code = getattr(library, "xhdfe_rgpu_" + name)(*arguments, cp.cuda.get_current_stream().ptr)
    if code:
        message = library.xhdfe_rgpu_error(code).decode("utf-8", errors="replace")
        raise AbsorptionError(f"rgpu CUDA {name} failed ({code}): {message}")


@dataclass(frozen=True)
class GroupCsr:
    codes: cp.ndarray
    indices: cp.ndarray
    indptr: cp.ndarray
    tile_ptr: cp.ndarray | None = None
    tiles: cp.ndarray | None = None

    @property
    def levels(self):
        return self.indptr.size - 1

    @property
    def tile_count(self):
        return self.levels if self.tiles is None else self.tiles.shape[0]

    def _native(self):
        return _Groups(
            _ptr(self.codes), _ptr(self.indices), _ptr(self.indptr),
            _ptr(self.tile_ptr), _ptr(self.tiles), self.levels, self.tile_count,
        )


@dataclass(frozen=True)
class Geometry:
    keep: cp.ndarray
    rows: cp.ndarray
    effects: tuple[GroupCsr, ...]
    cluster: GroupCsr | None
    schur_diagonal: cp.ndarray | None
    eliminated: int
    n_singletons: int
    singleton_waves: int


@dataclass(frozen=True)
class _CacheEntry:
    signature: tuple
    selection: cp.ndarray | None
    complete: cp.ndarray
    complete_rows: cp.ndarray
    keys: tuple[cp.ndarray, ...]
    geometry: Geometry


class _Sample:
    @property
    def keep(self):
        return self.geometry.keep

    @property
    def rows(self):
        return self.geometry.rows

    @property
    def fe_codes(self):
        return tuple(effect.codes for effect in self.geometry.effects)

    @property
    def fe_levels(self):
        return tuple(effect.levels for effect in self.geometry.effects)

    @property
    def cluster_codes(self):
        group = self.geometry.cluster
        return None if group is None else group.codes

    @property
    def cluster_levels(self):
        group = self.geometry.cluster
        return 0 if group is None else group.levels

    @property
    def n_singletons(self):
        return self.geometry.n_singletons

    @property
    def n_obs(self):
        return self.rows.size


@dataclass(frozen=True)
class Prepared(_Sample):
    _data: cp.ndarray
    geometry: Geometry
    geometry_cache_hit: bool
    complete: cp.ndarray | None = None

    @property
    def y(self):
        return self._data[:, 0]

    @property
    def X(self):
        return self._data[:, 1:]


@dataclass(frozen=True)
class _ModelView(_Sample):
    """Inference inputs with an independently selected response."""
    y: cp.ndarray
    X: cp.ndarray
    geometry: Geometry
    geometry_cache_hit: bool = True


@dataclass(frozen=True)
class Absorbed:
    within_y: cp.ndarray
    within_X: cp.ndarray
    iterations: int
    converged: bool
    certificate: dict
    method: str
    block: cp.ndarray | None = None


def _input(column, dtype, n, device):
    if (not isinstance(column, cp.ndarray) or column.shape != (n,)
            or column.dtype != dtype or column.device.id != device or not column.flags.c_contiguous):
        raise ValueError(f"rgpu inputs must be contiguous resident {dtype} vectors on one device")


def _to_native(groups):
    return (_Groups * len(groups))(*(group._native() for group in groups))


def _same_selection(current, cached, n):
    if current is None or cached is None:
        return current is None and cached is None
    different = _INT()
    _call("equal_selection", current, cached, n, ct.byref(different))
    return different.value == 0


def _same_keys(columns, entry):
    for column, captured in zip(columns, entry.keys):
        different = _INT()
        _call("equal_keys", column, entry.complete_rows, captured, captured.size, ct.byref(different))
        if different.value:
            return False
    return True


def _unique(columns):
    return tuple({_ptr(column): column for column in columns}.values())


def _gather(column, rows):
    data = cp.empty(rows.size, dtype=cp.float64)
    _call("gather", column, rows, data, data.size)
    return data


def _with_ptr(codes, indices, levels):
    indptr = cp.empty(levels + 1, dtype=cp.int32)
    _call("make_ptr", codes, indices, codes.size, levels, indptr)
    return GroupCsr(codes, indices, indptr)


def _encode(column, rows):
    n = rows.size
    codes = cp.empty(n, dtype=cp.int32)
    indices = cp.empty(n, dtype=cp.int32)
    levels = _INT()
    _call("encode", column, rows, n, codes, indices, ct.byref(levels))
    return _with_ptr(codes, indices, levels.value)


def _compact(effect, positions, n):
    codes = cp.empty(n, dtype=cp.int32)
    indices = cp.empty(n, dtype=cp.int32)
    levels = _INT()
    _call("compact_codes", effect.codes, effect.indices, positions, positions.size, n,
          codes, indices, ct.byref(levels))
    return _with_ptr(codes, indices, levels.value)


def _tile(effect):
    prefix = cp.empty(effect.levels + 1, dtype=cp.int32)
    count = _INT()
    _call("tile_prefix", effect.indptr, effect.levels, prefix, ct.byref(count))
    if count.value == effect.levels:
        return effect
    tiles = cp.empty((count.value, 2), dtype=cp.int32)
    _call("make_tiles", effect.indptr, prefix, effect.levels, count.value, tiles)
    return GroupCsr(effect.codes, effect.indices, effect.indptr, prefix, tiles)


def _complete_cases(required, selection, n):
    keep = cp.empty(n, dtype=cp.bool_)
    _call("start_keep", keep, selection, n)
    for column in _unique(required):
        _call("keep_finite", keep, column, n)
    return keep


def _complete_rows(keep):
    rows = cp.empty(keep.size, dtype=cp.int32)
    complete_cases = _INT()
    _call("select_rows", keep, keep.size, rows, ct.byref(complete_cases))
    if not complete_cases.value:
        raise EmptySampleError("rgpu estimation sample has no complete observations")
    return rows[:complete_cases.value]


def _make_geometry(keep, rows, fe_columns, cluster, keepsingletons):
    effects = tuple(_encode(column, rows) for column in fe_columns)
    n_singletons = 0
    waves = _INT()
    if effects and not keepsingletons:
        native = _to_native(effects)
        positions = cp.empty(rows.size, dtype=cp.int32)
        retained = _INT()
        _call("peel", native, len(effects), rows, rows.size, keep, positions,
              ct.byref(retained), ct.byref(waves))
        if not retained.value:
            raise EmptySampleError("rgpu estimation sample is empty after removing singletons")
        n_singletons = rows.size - retained.value
        if n_singletons:
            compact_rows = cp.empty(retained.value, dtype=cp.int32)
            _call("compact_rows", rows, positions, rows.size, compact_rows)
            rows = compact_rows
            effects = tuple(_compact(effect, positions, rows.size) for effect in effects)
        del positions
    effects = tuple(_tile(effect) for effect in effects)
    cluster_group = None
    if cluster is not None:
        cluster_group = next((effect for raw, effect in zip(fe_columns, effects)
                              if _ptr(raw) == _ptr(cluster)), None)
        if cluster_group is None:
            cluster_group = _encode(cluster, rows)
    eliminated = -1
    diagonal = None
    if effects:
        eliminated = max(range(len(effects)), key=lambda index: effects[index].levels)
    if len(effects) > 1:
        reduced_levels = sum(effect.levels for effect in effects) - effects[eliminated].levels
        if reduced_levels >= _INT_MAX:
            raise ValueError("rgpu reduced fixed-effect dimension exceeds the CUDA index range")
        diagonal = cp.empty(reduced_levels, dtype=cp.float64)
        _call("make_diagonal", _to_native(effects), len(effects), eliminated, rows.size, diagonal)
    return Geometry(keep, rows, effects, cluster_group, diagonal, eliminated, n_singletons, waves.value)


def prepare(y, x_columns, fe_columns, cluster=None, *, selection=None,
            keepsingletons=False, geometry_cache=None, cache_key=None, weights=None,
            retain_complete=False, packed=None):
    """Build the complete-case sample and compact FE/cluster CSR on the GPU.

    The cache key binds a snapshot generation and the ordered model
    specification. A hit also requires exact equality of the current
    selection, complete cases and categorical keys on those cases. The
    cache holds one geometry; consumers must treat it as read-only.
    """
    if weights is not None:
        raise ValueError("rgpu preparation supports unweighted estimation only")
    preload()
    if not isinstance(y, cp.ndarray) or y.ndim != 1:
        raise ValueError("rgpu response must be a one-dimensional resident CuPy vector")
    n = y.size
    if n == 0:
        raise EmptySampleError("rgpu estimation snapshot has no observations")
    if n >= _INT_MAX:
        raise ValueError("rgpu snapshot exceeds the CUDA row index range")
    x_columns = tuple(x_columns)
    fe_columns = tuple(fe_columns)
    device = cp.cuda.runtime.getDevice()
    data_columns = (y, *x_columns)
    required = (*data_columns, *fe_columns) if cluster is None else (*data_columns, *fe_columns, cluster)
    for column in required:
        _input(column, cp.float64, n, device)
    if selection is not None:
        _input(selection, cp.bool_, n, device)

    keep = _complete_cases(required, selection, n)
    original_cases = keep.copy() if retain_complete and not keepsingletons else None
    geometry = None
    cache_enabled = geometry_cache is not None and cache_key is not None
    if cache_enabled:
        keys = _unique(fe_columns if cluster is None else (*fe_columns, cluster))
        signature = (cache_key, device, n, keepsingletons, tuple(map(_ptr, data_columns)),
                     tuple(map(_ptr, fe_columns)), _ptr(cluster))
        cached = geometry_cache.get(_CACHE_SLOT)
        if (cached is not None and cached.signature == signature
                and _same_selection(selection, cached.selection, n)
                and _same_selection(keep, cached.complete, n)
                and _same_keys(keys, cached)):
            geometry = cached.geometry
    hit = geometry is not None
    if not hit:
        complete_rows = _complete_rows(keep)
        if cache_enabled:
            complete = keep.copy()
            selected = None if selection is None else selection.copy()
            captured = tuple(_gather(column, complete_rows) for column in keys)
        geometry = _make_geometry(keep, complete_rows, fe_columns, cluster, keepsingletons)
    if retain_complete and (keepsingletons or not geometry.n_singletons):
        original_cases = geometry.keep
    if (packed is not None and geometry.rows.size == n and packed.flags.f_contiguous
            and packed.shape == (n, len(data_columns))
            and all(_ptr(packed[:, j]) == _ptr(col) for j, col in enumerate(data_columns))):
        data = packed
    else:
        data = cp.empty((geometry.rows.size, len(data_columns)), dtype=cp.float64, order="F")
        for j, column in enumerate(data_columns):
            _call("gather", column, geometry.rows, data[:, j], data.shape[0])
    cp.cuda.get_current_stream().synchronize()
    if cache_enabled and not hit:
        geometry_cache[_CACHE_SLOT] = _CacheEntry(signature, selected, complete, complete_rows, captured, geometry)
    return Prepared(data, geometry, hit, original_cases)


def _slopes(data, positions):
    """A contiguous run can be borrowed even when the response moves."""
    if not positions:
        return data[:, :0], True
    first = positions[0]
    if positions == tuple(range(first, first + len(positions))):
        return data[:, first:first + len(positions)], True
    selected = cp.empty((data.shape[0], len(positions)), dtype=cp.float64, order="F")
    for j, index in enumerate(positions):
        selected[:, j] = data[:, index]
    return selected, False


def select_projection(prepared, absorbed, positions, required, selection, cluster, cluster_effect):
    """Apply a certified block only to exactly the same pre-peeling sample."""
    n = prepared.complete.size
    cases = _complete_cases(required, selection, n)
    if not _same_selection(cases, prepared.complete, n):
        return None

    geometry = prepared.geometry
    if cluster is not None:
        group = (geometry.effects[cluster_effect] if cluster_effect is not None
                 else _encode(cluster, geometry.rows))
        geometry = replace(geometry, cluster=group)

    y, *slopes = positions
    raw, within = prepared._data, absorbed.block
    x, borrowed = _slopes(raw, tuple(slopes))
    xw, _ = _slopes(within, tuple(slopes))
    selected = _ModelView(raw[:, y], x, geometry)
    return selected, replace(absorbed, within_y=within[:, y], within_X=xw), borrowed


def absorb(prepared, *, tol=1e-8, maxiter=16000, mode="reghdfe-comparable", project_mode=0):
    """Project the response and regressors, then certify the returned values."""
    if mode != "reghdfe-comparable":
        raise ValueError("rgpu absorption supports the reghdfe-comparable tolerance mode only")
    if not math.isfinite(tol) or tol <= 0 or not isinstance(maxiter, int) or not 1 <= maxiter < _INT_MAX:
        raise ValueError("rgpu requires positive finite tol() and a positive supported iterate() limit")
    if prepared._data.device.id != cp.cuda.runtime.getDevice():
        raise AbsorptionError("rgpu absorption requires the prepared sample's current CUDA device")
    geometry = prepared.geometry
    effects = geometry.effects
    result = _Absorption()
    if effects:
        within = cp.empty_like(prepared._data)
        args = (prepared._data, within, *within.shape, _to_native(effects), len(effects),
                geometry.eliminated, geometry.schur_diagonal, tol, maxiter, ct.byref(result))
        if project_mode:
            _call("solve_project", *args, project_mode)
        else:
            _call("solve", *args)
        method = "rgpu-group-projection" if len(effects) == 1 else "rgpu-schur-pcg"
        if result.input_range_lost:
            raise AbsorptionError("rgpu FP64 scaling lost represented signal in an input column")
        if not result.certified:
            raise ConvergenceError(
                f"rgpu absorption did not certify after {result.iterations} iterations "
                f"(Schur residual {result.schur_residual_rel:.3g}, "
                f"absorption residual {result.abs_residual_rel:.3g}, FE moments {result.fe_moments_rel:.3g})"
            )
    else:
        within = prepared._data
        method = "rgpu-identity"
    certificate = {
        "abs_residual_rel": result.abs_residual_rel,
        "fe_moments_rel": result.fe_moments_rel,
        "fe_moments_within_rel": result.fe_moments_within_rel,
        "schur_residual_rel": result.schur_residual_rel,
        "refinements": result.refinements,
        "precision_certified": True,
    }
    return Absorbed(within[:, 0], within[:, 1:], result.iterations, True, certificate, method, within)
