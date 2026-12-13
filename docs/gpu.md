# Using the GPU (CUDA)

xhdfe can offload the fixed-effect absorber to an NVIDIA GPU in **every version
of the package — Stata, Python, and R**. This guide is self-contained: it takes
you from a bare machine to a verified GPU run in whichever language you use.

Key facts, true for all three versions:

- The GPU is **optional and opt-in per call**. CPU is the numerical reference.
  GPU-use diagnostics prove execution, but do not by themselves prove numerical
  equivalence on every graph.
- The online Stata net-install and ordinary Python/R installations are
  CPU-only. Certified releases may publish separate Linux CUDA fatbin plugins,
  but a machine-specific CUDA build still requires the source and NVIDIA
  toolkit. There is no way to turn an installed CPU binary into a CUDA binary
  without replacing or rebuilding it.
- The three steps are the same everywhere: **(1)** install/build with CUDA for
  your GPU, **(2)** request the GPU on a call, **(3)** verify it was actually
  used.

## Version 2.28.0 validation scope

The current core matrix covers 24 specifications, two tolerance modes,
CPU/CUDA and C++/Stata. Of its 192 cells, 188 converged; every CPU and Fast
cell converged. The remaining four are the C++ and Stata CUDA Comparable
cells for the directors and difficult 10-million-row three-FE specifications.
They refuse estimation; use CPU for those specifications.

Separate extreme-offset and group/individual CUDA tests retain known refusals.
Successful matrix coverage does not imply that every graph or post-estimation
surface is certified. Fixed-effect recovery has a separate 19-pair validation.
The [validation record](releases/VALIDATION_2.28.0.20260924.md) gives the
numerical, sample and performance evidence. Fast keeps its approximate
contract; its difference from Comparable is not by itself an estimator error.

## Requirements

- An NVIDIA GPU of **compute capability 7.5 or newer** (T4, RTX 20xx, or later).
- **Linux x86-64** (CUDA builds are Linux + NVIDIA only).
- The **CUDA toolkit** (`nvcc`) and a working driver. Check with
  `nvcc --version` and `nvidia-smi`.
- Since 2.34, the toolkit's **cuBLAS and cuSPARSE development files** (the
  headers `cublas_v2.h` and `cusparse.h`). A full toolkit installation has
  them; a compiler-only installation does not.

## Step 1 — let the installer detect your GPU

The CUDA build must target your card. The recommended commands below use
`auto` mode, which calls `nvidia-smi` and selects the local compute capability.
If you need to set the target manually, read it with:

```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
# e.g. 9.0 (H100), 8.9 (L40 / RTX 4090), 8.6 (A10 / RTX 30xx), 8.0 (A100), 7.5 (T4)
```

Drop the dot to get the **arch value** used below: `9.0 → 90`, `8.6 → 86`,
`7.5 → 75`. The minimum supported is `75`.

## Step 2 — install/build with CUDA

Use `auto` unless you are cross-compiling or building a multi-architecture
binary.

### Stata

The net-install site ships the portable CPU plugins. Install the package and
then choose the hybrid CPU/CUDA build on a Linux host with the NVIDIA toolkit.

```stata
net install xhdfe, from("https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata") replace
xhdfegpu
```

The default CPU path is portable in a clean environment. Select the native
CPU path explicitly on the machine that will use it.

```stata
xhdfegpu, cputarget(native) arch(90)
```

Use a portable CPU path for a `PLUS` shared across nodes with different CPUs,
or give the native build a separate `PLUS`. The `arch()` option selects CUDA
compute capability independently of CPU tuning. The installer detects that
capability when `arch()` is omitted.

An explicit `cputarget()` overrides the process environment. With the option
omitted, native requires `XHDFE_ENABLE_MARCH_NATIVE=on` and one of `1`,
`ON`, `on`, `true` or `yes` for `XHDFE_FORCE_MARCH_NATIVE_WITH_CUDA`.
For an offline build, use the matching local source archive.

```stata
xhdfegpu, zip("/path with spaces/xhdfe-src.zip") cputarget(portable)
```

The installer runs smoke tests on the staged plugins before replacing the
aliases. Open a new Stata session, run `xhdfegpu, status` and use
`gpubackend(cuda)` (Step 3). The status report gives the paths, CPU target,
CUDA capability, architecture and OpenMP support for the available build
metadata. Legacy metadata may be `unrecorded`. Check a fit for real CUDA use.

To build the plugin by hand instead, from a clone:

```bash
git clone https://github.com/reisportela/xhdfe-xfe.git && cd xhdfe-xfe
bash stata/tools/build-plugin.sh     --linux --openmp --cuda auto
bash stata/tools/build-xfepout-plugin.sh --linux --openmp --cuda auto
```

Then add the folder to your adopath (this writes nothing outside it):

```stata
adopath ++ "/path/to/xhdfe-xfe/stata"
```

For an explicit target, use `--cuda 90`. For a single binary that runs on
several GPU generations, use `--cuda-archs "75,80,86,89,90"`.

### Python

Always builds from source; `XHDFE_ENABLE_CUDA=auto` detects the local GPU
architecture. The build also needs Python development headers for the active
Python interpreter (`Python.h`). Install `python3-dev` on Debian/Ubuntu or
`python3-devel` on Fedora/RHEL/Rocky; on clusters without sudo, use a
conda/mamba environment or a Python module that includes headers.

```bash
# from a clone:
XHDFE_ENABLE_CUDA=auto python -m pip install .
# or straight from GitHub:
XHDFE_ENABLE_CUDA=auto python -m pip install "git+https://github.com/reisportela/xhdfe-xfe.git"
```

For an explicit target, set `XHDFE_CUDA_ARCH=90` or
`CMAKE_CUDA_ARCHITECTURES=90`.

### R

Set the build variable in R, then install from GitHub:

```r
Sys.setenv(XHDFE_ENABLE_CUDA = "auto")
remotes::install_github("reisportela/xhdfe-xfe", subdir = "r/xhdfe")
```

or, from a clone: `XHDFE_ENABLE_CUDA=auto R CMD INSTALL r/xhdfe`.
For an explicit target, set `XHDFE_CUDA_ARCH=90`.

## Step 3 — request the GPU on a call

| Version | How to request the GPU |
|---------|------------------------|
| Stata   | add the option `gpubackend(cuda)` to the `xhdfe` / `xfepout` command |
| Python  | set `os.environ["XHDFE_GPU_BACKEND"] = "cuda"` before `.fit()` |
| R       | pass `backend = "cuda"` to `xhdfe(...)` |

## Step 4 — verify the GPU was actually used

CPU and GPU may be extremely close on supported surfaces, so a silent CPU run
is easy to miss. **Always confirm execution** with the status fields, and apply
the certification boundary above separately.

Stata:

```stata
xhdfe y x1 x2, absorb(id year) gpubackend(cuda)
di e(gpu_used)          // 1
di "`e(gpu_backend)'"   // cuda
```

Python:

```python
import os
os.environ["XHDFE_GPU_BACKEND"] = "cuda"
reg = xhdfe.HdfeRegressor()
reg.fit(y, X, fes=[id, year])
assert reg.gpu_used_ == 1          # 1 = GPU was used
assert reg.gpu_status_code_ == 1
```

R:

```r
m <- xhdfe(y ~ x1 + x2 | id + year, data = d, backend = "cuda")
stopifnot(m$gpu_used == 1, m$gpu_status == "used")
```

## What happens when the GPU cannot be used

An explicit CUDA request stops with an error if the requested backend is
unavailable or the fit fails its checks. The solver can return a certified
CPU restart or the explicitly requested weighted CPU route. Both report
their own status. Check `gpu_used_`, `e(gpu_used)` or `gpu_used` to confirm
device work contributed to the fitted projection.

`gpu_status_code` values (Stata `e(gpu_status_code)`, Python
`reg.gpu_status_code_`): `0` not requested, `1` used, `2` unavailable,
`3` did not converge on GPU, `4` failed, `5` CPU cache/profile result,
`7` weighted CPU route, `9` `cpu_restart_after_cuda`.

In eligible unweighted three-effect Comparable fits, `host-mlsmr` identifies
CPU completion from the CUDA-transformed columns. A restart completed entirely
on CPU from the original data reports `host-mlsmr-restart`, `gpu_attempted=1`,
`gpu_used=0`, and status `cpu_restart_after_cuda`. The GPU and host stages
share one iteration budget. The GPU iteration count identifies the CUDA work
alone when CPU MLSMR completed the projection.

## Confirm a build actually has CUDA

- **Python / R**: call `xhdfe_info()` — its CUDA-arch field reports e.g. `sm_90`
  for a CUDA build and is empty for a CPU build.
- **Stata**: use `xhdfegpu, status` to inspect each plugin's build metadata.
  `r(xhdfe_build_source)` records how the metadata was queried, including
  `memory` for a loaded module and `by_path` for a fresh path query. Restart
  Stata after replacement to associate the query with the file currently
  on disk. Run a fit with `gpubackend(cuda)` and
  check `e(gpu_used) == 1` and `e(gpu_status) == "used"`.

## Troubleshooting

- **"backend cuda was requested but the GPU was not used"** (R / Stata error) —
  you installed a CPU build or no device is available. Rebuild with
  `--cuda auto` for Stata or `XHDFE_ENABLE_CUDA=auto` for Python/R.
- **Wrong architecture / no kernels run** — the build arch must match your card;
  below `sm_75` is unsupported. Re-check Step 1 and rebuild.
- **Stata still uses an old build** — restart Stata and confirm `which xhdfe`
  points to the intended `stata/` folder. `discard` takes no command-name
  argument; a fresh process avoids retaining an old native library.
- **`nvcc: command not found`** — install the CUDA toolkit and put `nvcc` on
  `PATH` (or set `CUDA_HOME`).
- **`CUDA Schur could not load its math libraries`** (Stata `r(498)`) — make
  the matching cuBLAS and cuSPARSE runtime libraries and their dependencies
  visible to the Linux system loader, for example through `LD_LIBRARY_PATH`
  set before launch. The solver resolves them on first use and remembers the
  outcome for the lifetime of the process. Restart Stata, Python or R after
  making the change. The conventional fit can run with `slopesolver(off)`
  in Stata or `slope_solver="off"` in Python and R.
- **`fatal error: cublas_v2.h: No such file or directory`** (or `cusparse.h`)
  — the toolkit lacks the cuBLAS and cuSPARSE development files. Install the
  full toolkit or those two components (packages `libcublas-devel` and
  `libcusparse-devel` in NVIDIA's RPM repositories, `libcublas-dev` and
  `libcusparse-dev` in its Debian and Ubuntu ones, each with the toolkit
  version suffix).

For the detailed Stata build and verification checklist, see
[`../stata/BUILD_CUDA.md`](../stata/BUILD_CUDA.md).
