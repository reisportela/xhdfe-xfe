"""Ordinary OLS inference on the CUDA estimation sample used by xhdfe, rgpu."""

import math
from functools import lru_cache
from pathlib import Path

import cupy as cp
import cupyx
import numpy as np
from cupyx.scipy.special import betainc


_STATA_DIR = globals().get("_RGPU_STATA_DIR", Path(__file__).resolve().parent)
_THREADS = 256
_MOMENT_TILE = 4096
_SCORE_LANES = 8
_SCORE_BYTES = 64 * 1024**2
_EPS = np.finfo(np.float64).eps
_MIN_NORMAL = np.finfo(np.float64).tiny
_FE_COLLINEAR_SS = 1.0e-9
# The OLS origin-shift band is 1 - corr(x, 1)**2 <= 2**-13. The ratio of
# the centred to original sums of squares is the same quantity without the
# subtraction of nearly equal numbers. This selects arithmetic, not rank.
_OLS_ORIGIN_SHIFT_BAND = 2.0**-13


class InferenceError(RuntimeError):
    def __init__(self, stage, message, diagnostics=None):
        super().__init__(f"rgpu {stage}: {message}")
        self.stage = stage
        self.diagnostics = {} if diagnostics is None else diagnostics


@lru_cache(maxsize=1)
def _kernels():
    source = (_STATA_DIR / "xhdfe_rgpu_inference.cu").read_text(encoding="utf-8")
    return cp.RawModule(code=source, options=("--std=c++11", "--fmad=false"))


@lru_cache(maxsize=1)
def _offset_kernels():
    # Compile only for displaced ordinary OLS. The FE kernels retain their
    # source and cache key.
    return cp.RawModule(options=("--std=c++11", "--fmad=false"), code=r"""
        struct Wide { double hi, lo; };

        __device__ Wide two_sum(double a, double b) {
            const double sum = a + b;
            const double right = sum - a;
            return {sum, (a - (sum - right)) + (b - right)};
        }

        __device__ Wide add(Wide a, Wide b) {
            const Wide high = two_sum(a.hi, b.hi);
            return two_sum(high.hi, high.lo + (a.lo + b.lo));
        }

        __device__ Wide multiply(Wide a, Wide b) {
            const double high = a.hi * b.hi;
            const double low = __fma_rn(a.hi, b.hi, -high) + (a.hi * b.lo + a.lo * b.hi);
            return two_sum(high, low);
        }

        __device__ Wide centred(double value, double origin, double offset) {
            return add(two_sum(value, -origin), {-offset, 0.0});
        }

        __device__ Wide warp_sum(Wide value) {
            for (int step = 16; step > 0; step /= 2) {
                const Wide other = {__shfl_down_sync(0xffffffffu, value.hi, step),
                                    __shfl_down_sync(0xffffffffu, value.lo, step)};
                value = add(value, other);
            }
            return value;
        }

        __device__ Wide block_sum(Wide value, Wide* scratch) {
            const int lane = threadIdx.x % 32;
            const int warp = threadIdx.x / 32;
            value = warp_sum(value);
            if (!lane) scratch[warp] = value;
            __syncthreads();
            if (!warp) value = warp_sum(lane < 8 ? scratch[lane] : Wide{0.0, 0.0});
            __syncthreads();
            return value;
        }

        extern "C" __global__ void offset_residual(
            const double* y, const double* x, const double* origins, const double* offsets,
            const int* kept, const double* beta, int k, long long n, Wide* residual) {
            const long long row = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= n) return;
            Wide u = centred(y[row], origins[0], offsets[0]);
            for (int j = 0; j < k; ++j) {
                const int column = kept[j];
                const Wide z = centred(x[column * n + row], origins[column + 1], offsets[column + 1]);
                u = add(u, multiply(z, {-beta[j], 0.0}));
            }
            residual[row] = u;
        }

        extern "C" __global__ void offset_scores(
            const double* x, const double* origins, const double* offsets, const int* kept,
            int k, long long n, int tile, const Wide* residual, Wide* partials) {
            __shared__ Wide scratch[8];
            const int j = blockIdx.y;
            const long long first = static_cast<long long>(blockIdx.x) * tile;
            const long long end = min(first + tile, n);
            Wide score{0.0, 0.0}, sum_x{0.0, 0.0};
            if (j < k) {
                const int column = kept[j];
                for (long long row = first + threadIdx.x; row < end; row += blockDim.x) {
                    const Wide z = centred(x[column * n + row], origins[column + 1], offsets[column + 1]);
                    score = add(score, multiply(z, residual[row]));
                    sum_x = add(sum_x, z);
                }
            } else {
                for (long long row = first + threadIdx.x; row < end; row += blockDim.x)
                    score = add(score, residual[row]);
            }
            score = block_sum(score, scratch);
            sum_x = block_sum(sum_x, scratch);
            if (!threadIdx.x) {
                partials[2LL * j * gridDim.x + blockIdx.x] = score;
                partials[(2LL * j + 1) * gridDim.x + blockIdx.x] = sum_x;
            }
        }

        extern "C" __global__ void offset_totals(const Wide* partials, int chunks, double* totals) {
            __shared__ Wide scratch[8];
            Wide score{0.0, 0.0};
            const Wide* column = partials + static_cast<long long>(blockIdx.x) * chunks;
            for (int i = threadIdx.x; i < chunks; i += blockDim.x) score = add(score, column[i]);
            score = block_sum(score, scratch);
            if (!threadIdx.x) totals[blockIdx.x] = score.hi + score.lo;
        }
    """)


def _ceil_div(count, width):
    return (count + width - 1) // width


def _gamma(operations):
    product = operations * (_EPS / 2.0)
    return product / (1.0 - product)


def _effect_function(coarse, fine):
    if coarse is fine:
        return True
    if fine.levels < coarse.levels:
        return False
    bad = cp.zeros((), dtype=cp.int32)
    _kernels().get_function("functional_mapping")(
        (_ceil_div(fine.codes.size, _THREADS),), (_THREADS,),
        (fine.codes, coarse.codes, fine.indptr, fine.indices,
         np.int64(fine.codes.size), bad),
    )
    return not bool(bad.item())


def _pair_components(a, b):
    small, big = (a, b) if a.levels <= b.levels else (b, a)
    initial = cp.arange(small.levels, dtype=cp.int32)
    parent = initial.copy()
    pair_union = _kernels().get_function("union_bipartite")
    n = small.codes.size
    prefix = 0
    if small.levels == 1:
        return cp.ones((), dtype=cp.int64)
    if small.levels <= 64 and n > _MOMENT_TILE:
        # An initial spanning component proves the full graph is connected.
        # Otherwise retain the unions and inspect every remaining row.
        prefix = _MOMENT_TILE
        pair_union(
            (_ceil_div(prefix, _THREADS),), (_THREADS,),
            (small.codes, big.codes, big.indptr, big.indices,
             np.int64(0), np.int64(prefix), parent),
        )
        roots = cp.sum(parent == initial, dtype=cp.int64)
        if bool((roots == 1).item()):
            return roots
    pair_union(
        (_ceil_div(n - prefix, _THREADS),), (_THREADS,),
        (small.codes, big.codes, big.indptr, big.indices, np.int64(prefix), np.int64(n), parent),
    )
    return cp.sum(parent == initial, dtype=cp.int64)


def _dof_options(option):
    aliases = {
        "all": "all", "none": "none", "exact": "exact", "first": "firstpair",
        "firstpair": "firstpair", "pair": "pairwise", "pairwise": "pairwise",
        "cluster": "clusters", "clusters": "clusters", "cont": "continuous",
        "continuous": "continuous",
    }
    if option is None or not option.replace(",", " ").strip():
        return "pairwise", True
    try:
        tokens = {aliases[term] for term in option.lower().replace(",", " ").split()}
    except KeyError as exc:
        raise InferenceError("degrees of freedom", f"unknown adjustment {exc.args[0]}") from exc
    if "exact" in tokens:
        raise InferenceError("degrees of freedom", "dofadjustments(exact) is unavailable")
    if (tokens.intersection({"all", "none"}) and len(tokens) > 1
            or {"firstpair", "pairwise"}.issubset(tokens)):
        raise InferenceError("degrees of freedom", "incompatible adjustments")
    if tokens == {"all"}:
        return "pairwise", True
    method = next(iter(tokens.intersection({"firstpair", "pairwise"})), "none")
    return method, "clusters" in tokens


def _dof(effects, cluster, intercept, method, adjust_clusters):
    if not effects:
        levels = cp.empty(0, dtype=cp.int64)
        intercept_dof = cp.asarray(int(intercept), dtype=cp.int64)
        return intercept_dof, intercept_dof, cp.zeros_like(intercept_dof), levels, levels, (), False

    levels = cp.asarray([effect.levels for effect in effects], dtype=cp.int64)
    structural = tuple(cluster is not None and _effect_function(cluster, e) for e in effects)
    nested_flags = tuple(adjust_clusters and flag for flag in structural)
    nested = cp.asarray(nested_flags, dtype=cp.bool_)
    redundant = cp.where(nested, levels, 0)
    inexact = cp.zeros(len(effects), dtype=cp.int32)
    active = [index for index, flag in enumerate(nested_flags) if not flag]

    if method != "none":
        # A coarsened effect adds no independent indicator columns.
        coarsened = [
            d for d in active
            if any(effects[e].levels > effects[d].levels
                   and _effect_function(effects[d], effects[e]) for e in active)
        ]
        for d in coarsened:
            redundant[d] = levels[d]
        effective = [d for d in active if d not in coarsened]
        if len(effective) > 1 and method == "firstpair":
            a, b = effective[:2]
            redundant[b] = _pair_components(effects[a], effects[b])
        elif method == "pairwise":
            for pos, b in enumerate(effective[1:], 1):
                for a in effective[:pos]:
                    redundant[b] = cp.maximum(redundant[b], _pair_components(effects[a], effects[b]))

    # The constant direction is common to all level effects. Nested effects
    # already book it, so even the first remaining effect has a redundancy.
    first_available = not any(nested_flags)
    for pos, d in enumerate(active):
        if first_available and bool((redundant[d] < levels[d]).item()):
            first_available = False
        else:
            redundant[d] = cp.maximum(redundant[d], 1)
        inexact[d] = int(pos >= (1 if method == "none" else 2))

    total = levels.sum()
    used = (levels - redundant).sum()
    nested_count = cp.where(nested, levels, 0).sum()
    return total, used, nested_count, redundant, inexact, nested_flags, any(structural)


def _origin_offset(values):
    origin = values[0]
    return origin, (values - origin).sum() / values.size


def _centred(values, origin, offset):
    return (values - origin) - offset


def _finite(values, stage):
    if not bool(cp.all(cp.isfinite(values)).item()):
        raise InferenceError(stage, "the FP64 arithmetic range was exceeded")


def _square_range(squared, values, stage):
    if bool((squared < _MIN_NORMAL).item()) and bool(cp.any(values != 0.0).item()):
        raise InferenceError(stage, "a nonzero squared scale underflowed")


def _normalised_columns(x, columns, scales, centres=None):
    if x.shape[0] < len(columns):
        raise InferenceError("rank", "the selected design has too few rows")
    work = cp.empty((x.shape[0], len(columns)), dtype=cp.float64, order="F")
    for pos, column in enumerate(columns):
        values = x[:, column]
        if centres is None:
            work[:, pos] = values / scales[column]
        else:
            work[:, pos] = (values - centres[column]) / scales[column]
    return work


def _rank_columns(x, gram, raw, candidate, centred_rank, tolerance):
    if not candidate:
        return [], False
    diag_orig = cp.diag(gram).copy()
    centres = x.mean(axis=0) if centred_rank else None
    if centres is not None:
        gram = gram - x.shape[0] * cp.outer(centres, centres)
    diag = cp.diag(gram).copy()

    # The subtraction can lose all variation of a nearly constant column.
    # Measure that column on the actual centred values before deciding.
    if centres is not None:
        for col in candidate:
            if bool((diag[col] <= 128.0 * _EPS * diag_orig[col]).item()):
                origin, offset = _origin_offset(raw[:, col])
                v = _centred(raw[:, col], origin, offset)
                var = cp.dot(v, v)
                if not bool((var > 0).item()):
                    diag[col] = 0.0
                else:
                    raise InferenceError("rank", f"centred variance is ambiguous for slope {col + 1}")
    scales = cp.sqrt(cp.maximum(diag, 0.0))
    nonzero = cp.where(scales > 0.0, scales, 1.0)
    normal = (gram / nonzero[:, None]) / nonzero[None, :]
    uncentred = cp.sqrt(cp.maximum(diag_orig, 0.0)) / nonzero
    kept = []
    used_qr = False

    for col in candidate:
        if not bool((scales[col] > 0.0).item()):
            continue
        if not kept:
            kept.append(col)
            continue
        selected = cp.asarray(kept, dtype=cp.int32)
        cross = normal[selected, col]
        with cupyx.errstate(linalg="raise"):
            coefficients = cp.linalg.solve(normal[cp.ix_(selected, selected)], cross)
        residual_ss = normal[col, col] - cp.dot(cross, coefficients)
        error = 64.0 * _EPS * (uncentred[col] + cp.abs(coefficients) @ uncentred[selected])**2
        if bool((residual_ss - error >= (100.0 * tolerance)**2).item()):
            kept.append(col)
            continue

        # Direct, ordered Householder projection resolves dependence without
        # subtracting two nearly equal Gram entries. Refuse inseparable pivots.
        used_qr = True
        with cupyx.errstate(linalg="raise"):
            r = cp.linalg.qr(_normalised_columns(x, kept + [col], scales, centres), mode="r")
            alpha = cp.linalg.solve(r[:-1, :-1], r[:-1, -1])
        norm = cp.abs(r[-1, -1])
        band = cp.maximum(tolerance * 1.0e-3, 128.0 * _EPS * len(r) * (1 + cp.abs(alpha).sum()))
        if not bool((cp.isfinite(norm) & cp.isfinite(band) & (cp.abs(norm - tolerance) > band)).item()):
            raise InferenceError("rank", f"the rank decision is ambiguous for slope {col + 1}")
        if bool((norm > tolerance).item()):
            kept.append(col)
    return kept, used_qr


def _solve(x, y, gram, cross, kept, tolerance):
    index = cp.asarray(kept, dtype=cp.int32)
    if not kept:
        return index, cp.empty(0), cp.empty((0, 0)), cp.empty(0), None, "empty", 0.0
    norm_all = cp.sqrt(cp.maximum(cp.diag(gram), 0.0))
    scales = norm_all[index]
    g = (gram[cp.ix_(index, index)] / scales[:, None]) / scales[None, :]
    g = (g + g.T) * 0.5
    rhs = cross[index] / scales
    eye = cp.eye(index.size, dtype=cp.float64)
    orthogonal = None
    with cupyx.errstate(linalg="raise"):
        eig = cp.linalg.eigvalsh(g)
        if bool((eig[0] >= eig[-1] * 1.0e-4).item()):
            solved = cp.linalg.solve(g, cp.column_stack((rhs, eye)))
            coefficients, inverse = solved[:, 0], solved[:, 1:]
            method = "normalised_gram_fp64"
        else:
            q, r = cp.linalg.qr(_normalised_columns(x, kept, norm_all), mode="reduced")
            inverse_r = cp.linalg.solve(r, eye)
            coefficients = inverse_r @ (q.T @ y)
            inverse = inverse_r @ inverse_r.T
            orthogonal = (cp.asfortranarray(q), inverse_r)
            method = "householder_qr_fp64"
    _finite(inverse, "solve")
    _finite(coefficients, "solve")
    gram_scale = cp.linalg.norm(g) * cp.linalg.norm(coefficients)
    rhs_scale = cp.linalg.norm(rhs)
    scale = cp.maximum(rhs_scale, gram_scale)
    defect = cp.linalg.norm(rhs - g @ coefficients)
    bound = min(tolerance, 1.0e-9) * scale + 64 * _EPS * len(kept) * (rhs_scale + gram_scale)
    if not bool((cp.isfinite(defect) & cp.isfinite(bound) & (defect <= bound)).item()):
        raise InferenceError("solve", "the transformed normal equation exceeded its limit")
    relative = float((defect / cp.where(scale > 0.0, scale, 1.0)).item())
    return index, coefficients / scales, inverse, scales, orthogonal, method, relative


def _refine_offset(y, x, origins, offsets, index, beta, inverse, scales):
    """One defect correction on represented inputs with an explicit intercept."""
    n, k = y.size, index.size
    chunks = _ceil_div(n, _MOMENT_TILE)
    kernels = _offset_kernels()
    residual = cp.empty((n, 2), dtype=cp.float64)
    partials = cp.empty((k + 1, 2, chunks, 2), dtype=cp.float64)
    totals = cp.empty((k + 1, 2), dtype=cp.float64)
    kernels.get_function("offset_residual")(
        (_ceil_div(n, _THREADS),), (_THREADS,),
        (y, x, origins, offsets, index, beta, np.int32(k), np.int64(n), residual),
    )
    kernels.get_function("offset_scores")(
        (chunks, k + 1), (_THREADS,),
        (x, origins, offsets, index, np.int32(k), np.int64(n), np.int32(_MOMENT_TILE), residual, partials),
    )
    kernels.get_function("offset_totals")((2 * (k + 1),), (_THREADS,), (partials, np.int32(chunks), totals))
    # The columns were centred with FP64 means. Subtract their remaining
    # means when eliminating the intercept from the correction equations.
    sum_x = totals[:k, 1]
    mean_residual = totals[k, 0] / n
    score = totals[:k, 0] - sum_x * mean_residual
    slopes = (inverse @ (score / scales)) / scales
    centre = mean_residual - (sum_x @ slopes) / n
    _finite(slopes, "origin correction")
    _finite(centre, "origin correction")
    return slopes, centre


def _original_certificate(y, x, kept, residual, formation, tolerance):
    target = max(8 * min(tolerance, 1.0e-9), 64 * _EPS)
    n, k = x.shape[0], kept.size
    if not k:
        return {"passed": True, "relative": 0.0, "target": target, "arithmetic": 0.0,
                "collection_bound": 0.0}
    chunks = _ceil_div(n, _MOMENT_TILE)
    partials = cp.empty((k + 1, 4, chunks), dtype=cp.float64)
    totals = cp.zeros((k + 1, 4), dtype=cp.float64)
    _kernels().get_function("original_moments")(
        (chunks, k + 1), (_THREADS,),
        (y, x, kept, np.int32(k), np.int64(n), residual, formation, partials),
    )
    _kernels().get_function("combine_moments")(
        (k + 1, 4), (_THREADS,), (partials, np.int32(k), np.int32(chunks), totals),
    )
    _finite(totals, "original moments")
    defect = cp.abs(totals[:k, 0])
    xss = totals[:k, 1]
    absolute_sum = totals[:k, 2]
    envelope = totals[:k, 3]
    yss = totals[k, 0]
    _square_range(yss, y, "original moments")

    # A term traverses at most 16 lane additions and two warp trees per
    # tile, then a lane sum of at most ceil(chunks/256) and two warp trees.
    # Count ten operations for each local compensated product and sum and
    # allow the formation envelope's k products and additions. The positive
    # sums give upper/lower enclosures before applying the native allowance.
    collect = _gamma(10 * (_MOMENT_TILE // _THREADS) + 20
                     + _ceil_div(chunks, _THREADS) + 2 * k + 8)
    lower = 1.0 / (1.0 + collect)
    scale = cp.sqrt(xss) * cp.sqrt(yss)
    scale_lower = scale * lower
    native = _gamma(_MOMENT_TILE + chunks + 4)
    formation_error = _gamma(2 * k + 2)
    allowance_lower = native * (absolute_sum * lower + target * scale_lower)
    allowance_lower += formation_error * envelope * lower
    collection_error = collect * absolute_sum / (1.0 - collect)
    # Absolute allowance for gradual underflow in the sums/products. The
    # estimate uses the normal minimum and overcounts errors by many orders.
    collection_error += _MIN_NORMAL * n * (2 * k + 8)
    guard = _gamma(16)
    left = (defect + collection_error) * (1.0 + guard)
    right = (target * scale_lower + allowance_lower) * (1.0 - guard)
    # A zero response has exactly zero published scores and requires no
    # artificial positive error floor to test stationarity.
    passed = cp.where(
        (scale == 0.0) & (absolute_sum == 0.0) & (envelope == 0.0),
        defect == 0.0, cp.isfinite(left) & cp.isfinite(right) & (left <= right),
    )
    scale_comparable = cp.where(scale > 0.0, scale, 1.0)
    diagnostics = {
        "passed": bool(cp.all(passed).item()),
        "relative": float(cp.max(defect / scale_comparable).item()),
        "target": target,
        "arithmetic": float(cp.max(allowance_lower / scale_comparable).item()),
        "collection_bound": float(cp.max(collection_error / scale_comparable).item()),
    }
    if not diagnostics["passed"]:
        bad = int(cp.argmax(cp.logical_not(passed)).item())
        diagnostics["column"] = int(kept[bad].item()) + 1
        raise InferenceError("original moments", "the original-design normal equation exceeded "
                             "its limit or could not be separated from it", diagnostics)
    return diagnostics


def _df_and_scales(n, k, implicit_intercept, df_a, nested, vce, g,
                   ssc_k_adj, ssc_g_adj, ssc_t_df):
    n = cp.asarray(n, dtype=cp.float64)
    df_raw = n - k - df_a
    if not bool((df_raw > 0).item()):
        raise InferenceError("degrees of freedom", "the model is saturated")
    used_df = df_raw - nested
    df = df_raw.copy()
    multiplier = cp.ones_like(n)
    cluster_scale = cp.ones_like(n)
    if vce == "robust" and ssc_k_adj:
        multiplier = n / df_raw
    if vce == "cluster":
        g = cp.asarray(g, dtype=cp.float64)
        if not bool((g > 1).item()):
            raise InferenceError("degrees of freedom", "cluster inference requires at least two clusters")
        denominator = df_raw - (nested > 0) if ssc_k_adj else cp.maximum(1.0, n - 1)
        if not bool((denominator > 0).item()):
            raise InferenceError("degrees of freedom", "the cluster correction divisor is non-positive")
        g_adj = g / (g - 1) if ssc_g_adj else cp.ones_like(n)
        multiplier = g_adj * (n - 1) / denominator
        cluster_scale = ((n - k - int(implicit_intercept)) / denominator
                         * (1.0 if ssc_g_adj else (g - 1) / g))
        df = cp.minimum(df_raw, g - 1)
        if ssc_t_df == "min":
            df = g - 1
    if ssc_t_df == "conventional":
        df = df_raw.copy()
    if isinstance(ssc_t_df, (int, float)) and ssc_t_df > 0.0:
        df = cp.asarray(ssc_t_df, dtype=cp.float64)
    return df, df_raw, used_df, multiplier, cluster_scale


def _covariance(x, residual, index, inverse, scales, means, sigma2, intercept, vce,
                cluster, cluster_constant, multiplier, orthogonal):
    n, k = x.shape[0], index.size
    width = k + int(intercept)
    if not width:
        return cp.empty((0, 0))
    # This map converts normalised slope scores and the residual sum into the
    # public slope and constant influences. Squaring the actual influences
    # avoids cancellation in the three-term expression for var(_cons).
    transform = cp.zeros((width, width), dtype=cp.float64)
    n_real = cp.asarray(n, dtype=cp.float64)
    if orthogonal is None:
        transform[:k, :k] = inverse / scales[:, None]
        score_scales = scales
    else:
        # Scoring on Q avoids amplifying cancellation by cond(X)**2 when
        # the retained slopes require the QR solve.
        x, inverse_r = orthogonal
        transform[:k, :k] = inverse_r / scales[:, None]
        index = cp.arange(k, dtype=cp.int32)
        score_scales = cp.ones_like(scales)
    if intercept:
        transform[k, :k] = -means @ transform[:k, :k]
        transform[k, k] = 0.0 if cluster_constant else cp.reciprocal(n_real)
    if vce == "unadjusted":
        bread = cp.zeros((width, width), dtype=cp.float64)
        bread[:k, :k] = inverse
        if intercept:
            bread[k, k] = n_real
        map_mean = cp.zeros_like(transform)
        map_mean[:k, :k] = cp.diag(1.0 / scales)
        if intercept:
            map_mean[k, :k] = -means / scales
            map_mean[k, k] = cp.reciprocal(n_real)
        value = sigma2 * (map_mean @ bread @ map_mean.T)
    else:
        value = cp.zeros((width, width), dtype=cp.float64)
        count = cluster.levels if vce == "cluster" else n
        batch_limit = max(1, _SCORE_BYTES // (8 * width))
        for first in range(0, count, batch_limit):
            batch = min(count - first, batch_limit)
            scores = cp.empty((batch, width), dtype=cp.float64, order="F")
            if vce == "cluster":
                _kernels().get_function("cluster_scores")(
                    (_ceil_div(batch * _SCORE_LANES, _THREADS), width), (_THREADS,),
                    (x, residual, score_scales, index, cluster.indptr, cluster.indices, np.int64(n),
                     np.int32(k), np.int64(first), np.int32(batch), np.int32(not cluster_constant),
                     scores),
                )
            else:
                _kernels().get_function("row_scores")(
                    (_ceil_div(batch, _THREADS), width), (_THREADS,),
                    (x, residual, score_scales, index, np.int64(n), np.int32(k), np.int64(first),
                     np.int32(batch), scores),
                )
            influence = scores @ transform.T
            value += influence.T @ influence
        value *= multiplier
    return 0.5 * (value + value.T)


def _wald(beta, covariance, df, used_df):
    missing = cp.asarray(float("nan"), dtype=cp.float64)
    if not beta.size or not bool((used_df > 0.0).item()):
        return missing, missing
    active = covariance[:beta.size, :beta.size]
    scale = cp.sqrt(cp.maximum(cp.diag(active), 0.0))
    if not bool(cp.all(scale > 0.0).item()):
        return missing, missing
    corr = (active / scale[:, None]) / scale[None, :]
    with cupyx.errstate(linalg="raise"):
        eig = cp.linalg.eigvalsh(corr)
        if not bool((eig[0] > 64.0 * _EPS * beta.size * eig[-1]).item()):
            return missing, missing
        scaled = beta / scale
        f = cp.maximum(0.0, cp.dot(scaled, cp.linalg.solve(corr, scaled)) / beta.size)
    prob = betainc(df * 0.5, beta.size * 0.5, df / (df + beta.size * f))
    return f, prob


def _inputs(prepared, absorbed):
    y, x = prepared.y, prepared.X
    within_y, within_x = absorbed.within_y, absorbed.within_X
    if not absorbed.converged:
        raise InferenceError("input", "absorption has not passed its convergence check")
    if not all(isinstance(value, cp.ndarray) and value.dtype == cp.float64
               for value in (y, x, within_y, within_x)):
        raise InferenceError("input", "original and transformed columns must be CUDA FP64 arrays")
    if (y.ndim != 1 or x.ndim != 2 or not y.size or x.shape[0] != y.size
            or within_y.shape != y.shape or within_x.shape != x.shape
            or not x.flags.f_contiguous or not within_x.flags.f_contiguous
            or not y.flags.c_contiguous or not within_y.flags.c_contiguous):
        raise InferenceError("input", "original and transformed sample layouts disagree")
    if not all(value.device.id == cp.cuda.runtime.getDevice()
               for value in (y, x, within_y, within_x)):
        raise InferenceError("input", "original and transformed columns must be on the active CUDA device")
    return y, x, within_y, within_x


def infer(prepared, absorbed, *, vce, intercept=True, tolerance=1.0e-8, dof_adjustments="all",
          ssc_k_adj=True, ssc_g_adj=True, ssc_t_df=None):
    """Return Stata summaries and coefficient/covariance arrays in public order."""
    if vce not in {"unadjusted", "robust", "cluster"}:
        raise InferenceError("input", "unsupported variance estimator")
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise InferenceError("input", "the tolerance must be finite and positive")
    method, adjust_clusters = _dof_options(dof_adjustments)
    y, x, yw, xw = _inputs(prepared, absorbed)
    n, p = x.shape
    effects = prepared.geometry.effects
    cluster = prepared.geometry.cluster if vce == "cluster" else None
    if vce == "cluster" and cluster is None:
        raise InferenceError("input", "cluster codes are required")
    model_has_constant = intercept or bool(effects)
    actual_intercept = intercept and not effects

    original_y_origin, original_y_offset = _origin_offset(y)
    if model_has_constant:
        yc = _centred(y, original_y_origin, original_y_offset)
        tss = cp.dot(yc, yc)
        _square_range(tss, yc, "response")
    else:
        tss = cp.dot(y, y)
        _square_range(tss, y, "response")
    if actual_intercept:
        # With no absorption the OLS projection includes explicit centring.
        yw = yc
        xw = cp.empty_like(x, order="F")
    origins = cp.empty(p + 1, dtype=cp.float64)
    offsets = cp.empty_like(origins)
    origins[0] = original_y_origin
    offsets[0] = original_y_offset
    for j in range(p):
        if intercept:
            origins[j + 1], offsets[j + 1] = _origin_offset(x[:, j])
        if actual_intercept:
            xw[:, j] = _centred(x[:, j], origins[j + 1], offsets[j + 1])
    if model_has_constant and not actual_intercept:
        del yc
    tss_within = cp.dot(yw, yw) if effects else tss
    if effects:
        _square_range(tss_within, yw, "within response")
    gram = xw.T @ xw
    _finite(gram, "cross-products")
    _finite(cp.stack((tss, tss_within)), "sums of squares")
    raw_ss = cp.stack([cp.dot(x[:, j], x[:, j]) for j in range(p)]) if p else cp.empty(0)
    _finite(raw_ss, "cross-products")
    diag = cp.diag(gram)
    fe_omission = cp.where(raw_ss > 0.0, diag <= _FE_COLLINEAR_SS * raw_ss,
                          diag <= _FE_COLLINEAR_SS)
    omissions = [0] * p
    for j in range(p):
        _square_range(raw_ss[j], x[:, j], f"slope {j + 1}")
        if not effects:
            continue
        fe_omitted = bool(fe_omission[j].item())
        if fe_omitted and bool(((raw_ss[j] > 0.0) & (diag[j] > 0.0)).item()):
            origin, offset = _origin_offset(x[:, j])
            centred = _centred(x[:, j], origin, offset)
            centred_ss = cp.dot(centred, centred)
            fe_omitted = bool(((centred_ss <= 0.0)
                               | (diag[j] <= _FE_COLLINEAR_SS * centred_ss)
                               | (diag[j] <= 16.0 * _EPS**2 * raw_ss[j])).item())
        if fe_omitted:
            omissions[j] = 1
    candidate = [j for j, omitted in enumerate(omissions) if not omitted]
    centre_rank = bool(effects and intercept and vce != "cluster")
    kept, rank_qr = _rank_columns(xw, gram, x, candidate, centre_rank,
                                    max(1.0e-6, 10.0 * tolerance))
    for j in candidate:
        if j not in kept:
            omissions[j] = 2
    k = len(kept)
    index, beta, inverse, scales, orthogonal, solve_method, reduced_defect = _solve(
        xw, yw, gram, xw.T @ yw, kept, tolerance)
    unrefined_beta = beta
    slope_correction = centre_correction = None
    if actual_intercept and k and bool(cp.any(diag[index] <= _OLS_ORIGIN_SHIFT_BAND * raw_ss[index]).item()):
        slope_correction, centre_correction = _refine_offset(y, x, origins, offsets, index, beta, inverse, scales)
        beta = beta + slope_correction
        solve_method += "+origin_refinement"

    df_a_initial, df_a, nested, redundant, inexact, nested_flags, structural = _dof(
        effects, cluster, intercept, method, adjust_clusters)
    g = cluster.levels if cluster is not None else None
    df, df_raw, df_r_stats, multiplier, cluster_scale = _df_and_scales(
        n, k, actual_intercept, df_a, nested, vce, g, ssc_k_adj, ssc_g_adj, ssc_t_df)

    residual = cp.empty_like(y)
    formation = cp.empty_like(y)
    _kernels().get_function("form_residual")(
        (_ceil_div(n, _THREADS),), (_THREADS,),
        (yw, xw, index, beta, np.int32(k), np.int64(n), residual, formation),
    )
    if centre_correction is not None:
        residual -= centre_correction
        formation += cp.abs(centre_correction)
    original_moments = _original_certificate(y, x, index, residual, formation, tolerance)
    del formation
    rss = cp.dot(residual, residual)
    _finite(rss, "residual sum of squares")
    _square_range(rss, residual, "residual sum of squares")
    missing = cp.asarray(float("nan"), dtype=cp.float64)
    sigma2 = cp.where(df_r_stats > 0.0, rss / cp.maximum(df_r_stats, 1.0),
                      cp.where(df_r_stats == 0.0, rss, missing))
    xbar = origins[index + 1] + offsets[index + 1] if intercept else cp.empty(0)
    value = _covariance(xw, residual, index, inverse, scales, xbar, sigma2,
                        intercept, vce, cluster, structural, multiplier, orthogonal)
    _finite(value, "covariance")

    b = cp.zeros(p + int(intercept), dtype=cp.float64)
    v = cp.zeros((b.size, b.size), dtype=cp.float64)
    public_index = index
    if intercept:
        cons = cp.empty((), dtype=cp.float64)
        _kernels().get_function("recovered_constant")(
            (1,), (1,), (origins, offsets, index, unrefined_beta, np.int32(k), cons))
        if slope_correction is not None:
            # Contract the correction before rounding the public slope vector.
            cons += centre_correction - origins[index + 1] @ slope_correction - offsets[index + 1] @ slope_correction
        public_index = cp.append(index, np.int32(p))
        b[-1] = cons
        omissions.append(0)
    b[index] = beta
    v[cp.ix_(public_index, public_index)] = value
    _finite(b, "coefficients")

    f, prob = _wald(beta, value, df, df_r_stats)
    r2 = cp.where(tss > 0.0, 1.0 - rss / cp.where(tss > 0.0, tss, 1.0), missing)
    r2_within = cp.where(tss_within > 0.0,
                         1.0 - rss / cp.where(tss_within > 0.0, tss_within, 1.0), missing)
    r2_a = cp.where((tss > 0.0) & (df_r_stats > 0.0),
                    1.0 - sigma2 * (n - int(model_has_constant)) / cp.where(tss > 0.0, tss, 1.0),
                    missing)
    r2_a_within = cp.where((tss > 0.0) & (tss_within > 0.0) & (df_r_stats > 0.0),
                           1.0 - sigma2 * (df_r_stats + k) /
                           cp.where(tss_within > 0.0, tss_within, 1.0), missing)
    scalars = {
        "df_a": df_a, "df_a_initial": df_a_initial, "df_a_levels": df_a_initial,
        "df_a_exact": df_a, "df_a_redundant": df_a_initial - df_a, "df_a_nested": nested,
        "df_r": df, "df_r_unadj": df_raw, "df_r_stats": df_r_stats, "rss": rss,
        "tss": tss, "tss_within": tss_within, "mss": tss - rss, "r2": r2,
        "r2_within": r2_within, "r2_a": r2_a, "r2_a_within": r2_a_within,
        "sigma2": sigma2, "rmse": cp.sqrt(sigma2), "f": f, "p": prob,
        "cluster_scale": cluster_scale, "covariance_multiplier": multiplier,
        "rank": cp.where(tss == 0.0, 0, k),
    }
    host_scalars = dict(zip(scalars, cp.stack(tuple(scalars.values())).get().tolist()))
    return {
        **host_scalars,
        "b": b.get(), "v": v.get(), "coef_mask": np.asarray(omissions) == 0,
        "omit_reason": tuple(omissions), "n_obs": n, "df_m": k, "rank_full": k + int(intercept),
        "df_a_j": tuple(e.levels for e in effects), "df_a_m": tuple(redundant.get().tolist()),
        "df_a_m_exact": tuple((inexact == 0).get().tolist()), "df_a_m_nested": nested_flags,
        "n_clusters": g, "n_clusters_by_dimension": (g,) if g is not None else (),
        "vcv_psd_fixed": 0, "cluster_constant_structural": structural,
        "solve_method": solve_method, "rank_qr": rank_qr,
        "normal_defect_rel": reduced_defect, "original_moments": original_moments,
        "gpu_inference": True, "gpu_device": y.device.id,
    }
