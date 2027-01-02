# xhdfe

**Linear regression with high-dimensional fixed effects in Stata, Python and R on one C++ core.**

`Version 2.48.0` · `License: MIT` · `Stata + Python + R` · `Optional CUDA GPU`

**2 January 2027.** Stata now resolves the default Unix PLUS path for RAM
preparation. On Linux with an SM90 GPU, `xhdfegpu, resident` builds and tests
the VRAM library and native reader in a separate step. See the [Stata help](stata/xhdfeupload.sthlp)
and the [build instructions](stata/README.md).

[Installation and examples](#choose-your-language) ·
[Performance tuning](#performance-tuning) ·
[Benchmarks](#benchmarks) ·
[Stata runtime settings](#stata-runtime-settings) ·
[Working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7271338) ·
[Release notes](docs/releases/RELEASE_NOTES_2.48.0.20270102.md) ·
[2.48.0 validation](docs/releases/VALIDATION_2.48.0.20270102.md) ·
[2.43.0 release notes](docs/releases/RELEASE_NOTES_2.43.0.20261217.md) ·
[2.43.0 validation](docs/releases/VALIDATION_2.43.0.20261217.md)

The installation commands below point to the public distribution. Check the
installed version with `xhdfe, version` in Stata, `python -m xhdfe --version`
in Python, or `packageVersion("xhdfe")` in R.
[Stata runtime settings](#stata-runtime-settings)

## When to use xhdfe

- **Fit the same linear specification in Stata, Python or R.** The three
  interfaces share a C++ estimator for OLS and 2SLS, with absorbed interactions
  and heterogeneous slopes, weights and multiway clustering. Stata follows
  `reghdfe` conventions. `numthreads(#)` requests OpenMP in the same Stata
  process and `parallel()` is accepted for compatibility. CPU is the reference
  backend and supported models can use NVIDIA CUDA.
  [Syntax comparison](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/docs/comparison.md) · [GPU guide](docs/gpu.md)
- **Work with group-level outcomes and individual fixed effects.** For example,
  use `group(patent_id) individual(inventor_id)` to fit patent-level outcomes
  with inventor effects. `reghdfe` also supports this group-outcome/individual-FE
  design. The Stata help of Liu's `fixreg` 0.5.1 and the tagged help of
  `reghdfejl` list it as unsupported. In Stata `xhdfe`, `savefe` and `savefes()`
  are unavailable when `group()` and `individual()` are specified together.
  [xhdfe help](stata/xhdfe.sthlp) · [reghdfe help](https://scorreia.com/help/reghdfe.html#opt_group_fes) · [fixreg 0.5.1 help](https://github.com/leoliu0/fixreg/blob/0a69299fbd14381980a8d64889798312fda2f7e0/stata/fixreg.sthlp) · [reghdfejl 1.1.9 help](https://github.com/droodman/reghdfejl/blob/v1.1.9/reghdfejl.sthlp)
- **Prepare a worker–firm sample and compute leave-out variance components.**
  In Stata, use `xhdfeconnected` to construct the leave-one-out sample, then
  `xhdfeakm` for AKM plug-in, AGSU and KSS decompositions and inference for
  supported components. KSS variance decomposition extends beyond the
  estimation and FE recovery documented for Schmieder's `fereg` and Liu's `fixreg`.
  Saggio's `LeaveOutTwoWay` also implements the KSS estimator.
  [AKM and KSS walkthrough](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/docs/akm-kss.md) · [Inference scope](docs/akm-projection-inference.md) · [LeaveOutTwoWay](https://github.com/rsaggio87/LeaveOutTwoWay)
- **Explain several coefficient movements in one Gelbach decomposition.** For
  example, decompose changes in the education and experience coefficients when
  adding covariate blocks and firm effects to a model with common year effects.
  `xhdfe` reports the joint covariance for contrasts across contributions and
  supports a separately declared FE-absorbed target. PyFixest's `decompose()`
  also implements Gelbach, with one focal coefficient per call.
  [xhdfe Gelbach help](stata/xhdfegelbach.sthlp) · [PyFixest decomposition](https://pyfixest.org/reference/estimation.models.feols_.Feols.decompose.html)

## What other packages offer

`xhdfe` focuses on linear OLS and 2SLS. These packages provide options for
other estimators, inference or execution workflows.

| Package | Capabilities outside xhdfe 2.48.0 | Documentation |
| --- | --- | --- |
| `reghdfe` 6.14.1 and the Stata ecosystem | `reghdfe, parallel(#)` runs separate Stata processes using `parallel`. `ivreghdfe` 1.1.4 provides LIML and two-step GMM with absorbed effects. `ppmlhdfe` provides Poisson PML with separation checks. | [reghdfe help](https://scorreia.com/help/reghdfe.html) · [ivreghdfe](https://github.com/sergiocorreia/ivreghdfe#comparison-with-other-commands) · [ppmlhdfe help](https://scorreia.com/help/ppmlhdfe.html) |
| Johannes F. Schmieder's `fereg` 0.6.8 (Stata) | `feppml` for Poisson PML, `memory(low)` and `poolsize(#)` for low-memory work blocks, and explicit combinatorial multigrid (CMG) preconditioning. `solver(cg, reduce(eliminate) precondition(cmg))` is an experimental route for two categorical intercept effects. | [Tagged README](https://github.com/johannes-schmieder/fereg/blob/v0.6.8/README.md) |
| Leo Liu's `fixreg` 0.5.1 (Stata, Python and R; named `fereg` until 4 December 2026) | One Rust core with Poisson PML and fixed-effects logit. The Stata `fixlogit` provides incidental-parameter bias corrections and average partial effects. The linear estimator offers Conley spatial standard errors. | [README at the tested commit](https://github.com/leoliu0/fixreg/blob/0a69299fbd14381980a8d64889798312fda2f7e0/README.md) |
| `fixest` 0.14.2 (R) | Fixed-effects GLMs via `feglm()`, cohort-specific staggered DiD with `sunab()` and spatial inference with Conley covariance. | [GLMs](https://lrberge.github.io/fixest/reference/feglm.html) · [Staggered DiD](https://lrberge.github.io/fixest/reference/sunab.html) · [Conley covariance](https://lrberge.github.io/fixest/reference/vcov_conley.html) |
| PyFixest 0.70.0 (Python) | Dedicated difference-in-differences estimators such as `did2s()`, fixed-effects GLMs and wild cluster bootstrap tests for eligible OLS fits. | [0.70.0 documentation](https://pyfixest.org/changelog.html) · [Estimation methods](https://pyfixest.org/reference/) |
| `FixedEffectModels.jl` 2.2.1 (Julia) and `reghdfejl` 1.1.9 (Stata) | Julia-native model fitting and experimental Apple Metal demeaning in single precision. The Stata wrapper calls Julia and offers parallel pairs-bootstrap standard errors through `vce(bootstrap, ...)`. | [GPU methods in 2.2.1](https://github.com/FixedEffects/FixedEffectModels.jl/blob/v2.2.1/README.md#gpus) · [reghdfejl 1.1.9 help](https://github.com/droodman/reghdfejl/blob/v1.1.9/reghdfejl.sthlp) |

PyFixest and `FixedEffectModels.jl` also offer CUDA demeaning for supported
models. [PyFixest backends](https://pyfixest.org/changelog.html) · [Julia GPU methods](https://github.com/FixedEffects/FixedEffectModels.jl/blob/v2.2.1/README.md#gpus)

## Features

- **Multiway HDFE** — any number of absorbed fixed-effect dimensions, plus categorical interactions with two or more components (`a#b#c`).
- **Dual Python API** — low-overhead arrays or an optional R-style formula frontend with categories and interactions.
- **Publication tables** — fitted Python results plug directly into `maketables.ETable` without an adapter or runtime dependency.
- **Heterogeneous (group-specific) slopes** — `fe#c.x` and `fe##c.x` designs.
- **IV / 2SLS** with absorbed fixed effects.
- **Weights** — analytic, frequency, probability, and importance weights.
- **Robust and multiway-cluster** standard errors.
- **DoF adjustments** — reghdfe-style singleton dropping and degrees-of-freedom logic, plus fixest-style small-sample corrections (`ssc`).
- **Fixed-effect recovery** — `savefe` / `savefes` (Stata), `fixef()` (R), `retain_fes` (Python).
- **Group-level outcomes with individual fixed effects** — the `group()` / `individual()` machinery.
- **Mobility groups** and connected-component diagnostics.
- **Optional GPU** — Request CUDA in Stata, Python or R. Check `e(gpu_used)`,
  `gpu_used_` or `gpu_used` for actual device use. Stata reports its documented
  CPU routes with separate status codes. [GPU guide](docs/gpu.md)
- **Repeated regressions on one captured frame** — the experimental
  `xhdfeupload` command in Stata supports RAM on the CPU and VRAM on
  Linux with an `sm_90` device. Build the resident CUDA library from source. See
  [the Stata section](#optional-frame-upload-for-repeated-cuda-regressions).
- **AKM / worker-firm post-estimation** — plug-in, AGSU, and KSS leave-out
  variance decompositions; exact or Johnson-Lindenstrauss leverages; component
  inference; and leave-one-out connected-set preparation. See
  [the AKM and KSS walkthrough](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/docs/akm-kss.md).
- **Gelbach decomposition** — `xhdfegelbach` / `xhdfe.gelbach` /
  `xhdfe_gelbach()`, with multiple focal coefficients and covariate blocks,
  common and added HDFEs, explicitly declared absorbed targets,
  joint-covariance inference, bootstrap, tables, and plots. See the
  [companion documentation](#worker-firm-akm-and-gelbach-post-estimation).

---

## Choose your language

The three frontends call the same C++ estimator and are tested for agreement on
shared specifications. Pick your language below. For CUDA installation,
selection, and verification, see the [GPU guide](docs/gpu.md).

### Stata

The public Stata site installs the estimator, the portable CPU plugin for the
current OS and the companion commands listed below. CUDA requires a matching
build and runtime libraries.

```stata
net install xhdfe, from("https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata") replace
```

Restart Stata before testing an updated native plugin. The Windows plugins
include their GNU/OpenMP runtimes, so no MinGW installation or DLL search-path
workaround is needed. macOS plugins include the matching OpenMP runtime.

The installed commands are:

| Command | What it does |
| --- | --- |
| `xhdfe` | HDFE linear regression — the estimator (`help xhdfe`). |
| `xfepout` | Partials out / residualises variables against the fixed effects, no regression (`help xfepout`). |
| `xhdfeakm` | Worker-firm (AKM) leave-out (KSS) variance decomposition (`help xhdfeakm`). |
| `xhdfeconnected` | Largest leave-one-out connected set — KSS sample prep (`help xhdfeconnected`). |
| `xhdfegelbach` | Gelbach (2016) decomposition of coefficient movements (`help xhdfegelbach`). |
| `xhdfegelbachbootstrap` | Full-refit iid- or cluster-pairs bootstrap for Gelbach results (`help xhdfegelbachbootstrap`). |
| `xhdfegelbachetable` | Publication-oriented Gelbach tables (`help xhdfegelbachetable`). |
| `xhdfegelbachcoefplot` | Identity-preserving Gelbach waterfall plot (`help xhdfegelbachcoefplot`). |
| `xhdfegpu` | Builds conventional CPU/CUDA plugins on Linux and reports their build targets (`help xhdfegpu`). |
| `xhdfeupload` | Captures columns of the current frame in RAM or CUDA VRAM and can prepare their projection for repeated regressions. Experimental (`help xhdfeupload`). |

To install only the standalone partial-out tool:

```stata
net install xfepout, from("https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata") replace
```

> **Stata command rename.** `xfepout` replaces the former `xfe` command. The
> numerical implementation and syntax are otherwise unchanged, and no Python
> or R API was renamed. If a previous standalone installation still provides
> `xfe`, run `ado uninstall xfe` before installing `xfepout`; the new package
> deliberately does not ship a permanent `xfe` alias.

#### Minimal example

The first fit uses Stata's bundled automobile data. The second loads Stata's
public worker panel over the network.

```stata
sysuse auto, clear
xhdfe price weight length, absorb(rep78) vce(cluster rep78)

webuse nlswork, clear
xhdfe ln_wage grade age ttl_exp tenure not_smsa south, absorb(idcode year occ_code)
```

#### Stata runtime settings

From 2.42.0, a matching Stata ado and plugin provide `optsettings()`, the
versioned `e(opt_diagnostics)` snapshot and the optional hybrid CUDA route
described below. `xhdfe, listoptsettings` lists the supported settings.
Use `which xhdfe` to locate the ado and `xhdfegpu, status` to check the native
build. For a 2.41.0 installation, follow the
[2.41.0 tuning example](#compare-two-requests-in-stata-2410).

Dedicated options take precedence over per-fit `optsettings()`, followed by
the Stata session list `XHDFE_OPTSETTINGS`, the documented individual Stata
globals and built-in defaults. `optsettings(compatibility(environment))` can import
recognised legacy environment settings at lower priority. Use
`xhdfe, resetoptsettings` to clear the session list when needed. Settings take
effect in the running session.

This offline example requests the hybrid path on a CPU model so that the
diagnostic records the request and its disposition. It leaves the session
list intact and uses the built-in automobile data.

```stata
xhdfe, listoptsettings
xhdfe, optsettings
sysuse auto, clear
xhdfe price weight length, absorb(rep78) gpubackend(cpu) ///
    optsettings(session(ignore) reduced_pcg_joint_cuda(on))

matrix decisions = e(opt_diagnostics)
local row = rownumb(decisions, "reduced_pcg_joint_cuda")
foreach field in request source eligible attempts rejected used reason fallback {
    display "`field': " decisions[`row', colnumb(decisions, "`field'")]
}
```

The catalogue defines 194 runtime settings. Schema 3 (`e(opt_diag_version)`
equal to 3) publishes 94 named rows and distinguishes an ineligible path
from a rejected attempt. Consult `e(opt_used)` for paths that contributed and
`e(opt_outcomes)` for the compact decisions. The matrix and macros are
available with traces off. [Stata help](stata/xhdfe.sthlp)

A fit on CUDA can use a joint factor computed on the CPU inside the
conventional CUDA reduced-system tier. It applies to eligible unweighted OLS
in `reghdfe-comparable` mode with two to four absorbed effects, at least one
regressor, and no saved effects or heterogeneous slopes. The joint factor and
the confirmed residual stopping rule must be enabled. Without a setting, the
factor waits for a stall: the tier starts again with it only if the first
attempt, with the diagonal, stalls, and this costs nothing to `maxiter()`.
`optsettings(reduced_pcg_joint_cuda(off))` switches the factor off on CUDA.
With `on`, the probe of the iterations decides in the first attempt, as on the
CPU, and a failed attempt leaves the remaining iteration budget to the
fallback; three effects with four to six regressors are not eligible for it.
Admission and the precision certificate apply in both cases.
Read `e(reduced_pcg_joint_cpu_used)` to verify a contribution to the accepted
projection. On supporting plugins the iterations of that tier stay on the
device in fits with three absorbed effects and four to six regressors, with the same
results; `reducedpcgdevice(off)` runs them from the host. Frame upload and
`rgpu` use a separate resident estimator.

#### Optional frame upload for repeated CUDA regressions

For eligible unweighted OLS models with additive effects, `xhdfeupload` can
prepare the columns listed in `project()` against `absorb()` before the first
fit. In RAM use `ram` at capture and `rcpu optsettings(rcpu_subsets(on))`
at estimation. In VRAM use `vram` at capture and
`rgpu gpubackend(cuda) optsettings(rgpu_projection_cache(on))` with sample
posting at estimation. Match the ordered effects, sample and solver settings.
Check `e(rcpu_prepared_hit)` or `e(rgpu_prepared_hit)` for reuse. The
[upload help](stata/xhdfeupload.sthlp) gives examples for both routes.

After preparing the active frame, pass its model, fixed-effect and cluster
columns to `xhdfeupload` and run `xhdfe` as usual. Eligible unweighted OLS
fits reuse the FP64 copy in CUDA VRAM. Automatic dispatch checks the active
frame and posts `e(sample)` by default. An ineligible specification returns
to conventional estimation with `e(upload_route)` and `e(upload_reason)`.
Use `rgpu` to request the resident route explicitly.

This experimental route requires Linux x86-64, a CUDA `sm_90` device and
Stata's Python integration with NumPy, CuPy and matching CUDA libraries.
In Stata/MP, run `xhdfegpu, resident` to build and validate the SM90
absorption library and ABI-2 reader from the matching source archive.
Start a fresh session before using `xhdfeupload`.
The source archive supplies the library source. The online installer omits
this library and the optional ABI-1 and ABI-2 bindings. If the resident
environment is unavailable, the upload reports the reason and continues
with CPU estimation.

The ABI-2 binding provides native frame comparison and marker writing.
It supports parallel capture and comparison on a qualified host. ABI-1
remains supported. Without a compatible binding, Stata's Python interface
performs the same exact check and writes the marker. The separate build
script `stata/tools/build-rgpu-binding.sh` produces the ABI-2 binary.
Read `e(rgpu_sample_compare_readers)` to see how many readers compared
the active frame. Automatic `nosample` still validates that frame.
Explicit `rgpu nosample` can fit the frozen snapshot without validating it.

The public release's `net get` copies all three standalone do-files to
the working directory. To try the upload example, run:

```stata
net get xhdfe, from("https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata")
do xhdfe_example_upload.do
```

From a clone with the plugins built, add its `stata/` folder to the ado-path
and run `do stata/xhdfe_example_upload.do` from the root of the clone.

[Example](stata/xhdfe_example_upload.do) · [Help](stata/xhdfeupload.sthlp) ·
[Resident route and its diagnostics](stata/xhdfe_rgpu.sthlp) · [Build instructions](stata/README.md)

#### Optional CUDA build

On Linux with a supported NVIDIA GPU, a working driver and the CUDA toolkit
including cuBLAS and cuSPARSE development files, run this after `net install`:

```stata
xhdfegpu
```

To optimise the CPU path for this host and target an H100 explicitly, use
this command in place of the default.

```stata
xhdfegpu, cputarget(native) arch(90)
```

By default, `xhdfegpu` builds a combined CPU/CUDA plugin with a portable CPU
target and a clean environment.
`cputarget(native)` optimises for the build host. Keep portable builds in a
`PLUS` shared across nodes with
different CPUs. The optional `arch()` selects the CUDA device target
independently. The installer verifies the staged plugins before replacement.

Open a new Stata session and check the installed build and GPU execution.

```stata
xhdfegpu, status
sysuse auto, clear
xhdfe price weight length, absorb(rep78) gpubackend(cuda)
display e(gpu_used)          // 1
display "`e(gpu_status)'"     // used
```

Status shows the resolved path on disk and reports separately when metadata
comes from a module bound in the current session. Legacy plugins may report
build fields as `unrecorded`.

In conventional estimation, Stata status 7 (`weighted_cpu_route`) records
an eligible weighted fit routed to CPU by `weightedcpuroute(on)`. From 2.42.0,
a matching Stata ado and plugin report a certified restart from the original
inputs as status 9 (`cpu_restart_after_cuda`), with `e(gpu_attempted)` equal to 1 and
`e(gpu_used)` equal to 0. A host MLSMR continuation from
CUDA-transformed columns retains the device contribution. Other failures
to fulfil an explicit CUDA request return an estimation error.
[Backend selection and status codes](stata/xhdfe.sthlp)

For an offline machine, copy the release's self-contained `xhdfe-src.zip` and
pass it directly to the builder:

```stata
xhdfegpu, zip("/path/to/xhdfe-src.zip")
```

The command requires `nvcc` and a C++ compiler. See `help xhdfegpu` and the
[GPU guide](docs/gpu.md).

#### Install from a release ZIP (offline, no GitHub)

Download and unzip a distribution from
[Releases](https://github.com/reisportela/xhdfe-xfe/releases), then point Stata
at the folder containing `xhdfe.pkg` and `stata.toc`:

```stata
net install xhdfe, from("/path/to/unzipped/xhdfe/stata") replace
```

#### Build the plugin by hand (advanced)

For a manual build, clone the repository or unpack `xhdfe-src.zip`:

```bash
git clone https://github.com/reisportela/xhdfe-xfe.git
cd xhdfe-xfe
# CPU/OpenMP
bash stata/tools/build-plugin.sh --linux --openmp
bash stata/tools/build-xfepout-plugin.sh --linux --openmp
# CUDA, with architecture auto-detection
bash stata/tools/build-plugin.sh --linux --openmp --cuda auto
bash stata/tools/build-xfepout-plugin.sh --linux --openmp --cuda auto
```

Use `--cuda 90` for an explicit target or
`--cuda-archs "75,80,86,89,90"` for a multi-GPU build. Then add the `stata/`
folder to `adopath`. See the [Stata build guide](stata/README.md).

### Python

Python builds from source and requires CMake, a C++17 compiler and matching
Python development headers (`python3-dev` on Debian/Ubuntu or `python3-devel`
on Fedora/RHEL/Rocky):

```bash
python -m pip install "git+https://github.com/reisportela/xhdfe-xfe.git"
# or, from a clone:
git clone https://github.com/reisportela/xhdfe-xfe.git && cd xhdfe-xfe && python -m pip install .
```

Contributor setup and the complete test suite are documented in
[the public contributor guide](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/CONTRIBUTING.md).

#### Minimal example

```python
import numpy as np
import xhdfe

n = 2000
rng = np.random.default_rng(0)
y = rng.normal(size=n)
X = rng.normal(size=(n, 3))
firm_id = rng.integers(0, 200, size=n)
year_id = rng.integers(0, 20, size=n)

reg = xhdfe.HdfeRegressor(se_type="robust", tol=1e-8)
reg.fit(y, X, fes=[firm_id, year_id])

print(reg.coef_)
print(reg.summary())
```

OpenMP is required by production builds on every platform. On macOS,
AppleClang needs a separately configured OpenMP runtime. One source-build
option is Homebrew GCC; use its
versioned C++ compiler (replace `15` below if Homebrew reports a different
major version):

```bash
brew install gcc
CXX=g++-15 python -m pip install .
```

For CUDA on Linux, install from source with the NVIDIA toolkit available. An
explicit request fails rather than silently producing a CPU-only build:

```bash
XHDFE_ENABLE_CUDA=auto python -m pip install .
```

For an explicit target, set `XHDFE_CUDA_ARCH=90` or
`CMAKE_CUDA_ARCHITECTURES=90`. At runtime set
`XHDFE_GPU_BACKEND=cuda` and confirm `reg.gpu_used_ == 1`; see the
[GPU guide](docs/gpu.md).

The optional R-style formula frontend uses the same native estimator while
adding named dataframe designs. Install the extra from a source checkout:

```bash
python -m pip install '.[formula]'
```

```python
import numpy as np
import pandas as pd
import xhdfe

rng = np.random.default_rng(42)
n = 1200
d = pd.DataFrame(rng.normal(size=(n, 4)), columns=["x1", "x2", "z1", "z2"])
d["industry"] = rng.choice(["A", "B", "C"], size=n)
d["firm"] = rng.integers(0, 40, size=n)
d["year"] = rng.integers(0, 10, size=n)
u = rng.normal(size=n)
d["endo"] = d["z1"] + 0.5 * d["z2"] + u
d["y"] = d["x1"] - 0.25 * d["x2"] + 0.5 * d["endo"] + u

model_a = xhdfe.feols("y ~ x1 + x2 | firm + year", data=d,
                     se_type="cluster", clusters="firm")
model_b = xhdfe.feols(
    "y ~ x1 + x2 + C(industry) | firm + year",
    data=d,
    se_type="cluster",
    clusters="firm",
)
print(model_b.tidy())
```

`C(g)` corresponds to Stata's `i.g`; fixed effects after `|` remain identifier
columns rather than dummy variables. A third formula part requests 2SLS:

```python
iv_model = xhdfe.feols("y ~ x1 + x2 | firm + year | endo ~ z1 + z2", data=d)
```

The array API remains the lowest-overhead route for repeated small regressions.
See the [Python formula interface](xhdfe/help/xhdfe.md#optional-formula-interface)
for formula syntax, categorical terms, interactions, and IV/2SLS.

Fitted results implement the duck-typed plug-in format of
[maketables](https://github.com/py-econometrics/maketables), so publication
tables need no adapter or registration step:

```python
import maketables as mt

print(mt.ETable([model_a, model_b], drop="Intercept").make(type="tex"))
```

`maketables` is not an `xhdfe` runtime dependency; install it separately if you
want this integration. The packaged Python help lists the available
coefficient and model statistics.

### R

Install from GitHub (the package lives in the `r/xhdfe` subdirectory).
The default build targets the CPU.

```r
# install.packages("remotes")
remotes::install_github("reisportela/xhdfe-xfe", subdir = "r/xhdfe")
```

#### Minimal example

This example uses a small simulated worker–firm panel:

```r
library(xhdfe)

set.seed(2026)
n <- 600
d <- data.frame(
  worker = sample(80, n, replace = TRUE),
  firm   = sample(30, n, replace = TRUE),
  x1     = rnorm(n),
  x2     = rnorm(n)
)
d$y <- 0.5 * d$x1 - 0.2 * d$x2 + 0.05 * d$worker + 0.03 * d$firm + rnorm(n)

# Two-way fixed effects (worker + firm), clustered by firm
m <- xhdfe(y ~ x1 + x2 | worker + firm, data = d, cluster = ~ firm)
summary(m)
```

For CUDA on Linux, set `XHDFE_ENABLE_CUDA=auto` before installation. The build
requires the NVIDIA toolkit and fails if the requested GPU path is unavailable:

```r
Sys.setenv(XHDFE_ENABLE_CUDA = "auto")
remotes::install_github("reisportela/xhdfe-xfe", subdir = "r/xhdfe")
```

From a clone, use `XHDFE_ENABLE_CUDA=auto R CMD INSTALL r/xhdfe`; set
`XHDFE_CUDA_ARCH=90` for an explicit target. Select CUDA per call with
`backend = "cuda"`. Check the build with `xhdfe_info()` and a fitted model
with `m$gpu_used` and `m$gpu_status`.

For a network-disabled installation from `xhdfe-src.zip` or the autonomous
offline bundle, install the pinned Rcpp source into a local library first:

```bash
mkdir -p r/Rlib
R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null \
  R_LIBS_USER="$PWD/r/Rlib" \
  R CMD INSTALL --library="$PWD/r/Rlib" third_party/Rcpp_1.1.2.tar.gz
R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null \
  R_LIBS_USER="$PWD/r/Rlib" XHDFE_ENABLE_CUDA=OFF \
  R CMD INSTALL --library="$PWD/r/Rlib" r/xhdfe
```

The R formula grammar is fixest-style: `y ~ x | fe1 + fe2` for absorbed FEs,
`fe[slope]` / `fe[[slope]]` for heterogeneous slopes, `f1^f2` for a combined
interaction FE, and `| endo ~ inst` for IV. See the [R CUDA build guide](docs/gpu.md#r)
and [the R estimator help](r/xhdfe/man/xhdfe.Rd) (`?xhdfe`).

---

## Worker-firm (AKM) and Gelbach post-estimation

Beyond general-purpose HDFE regression, `xhdfe` ships a worker-firm layer that
follows the Kline-Saggio-Sølvsten (2020) leave-out methodology (validated
against Saggio's LeaveOutTwoWay and `pytwoway`) and a Gelbach (2016)
decomposition — all on the same compiled backend, in Stata, Python and R.
Installation is the same as the core (they are part of the one package).

The examples assume `y`, `worker`, `firm`, `educ` and `ability` are
available as columns in Stata or as vectors in Python and R.

Stata:

```stata
* leave-one-out connected set, then the AKM/KSS variance decomposition
xhdfeconnected worker firm if !missing(y), generate(insample)
xhdfeakm y if insample == 1, worker(worker) firm(firm) noprune ci
xhdfegelbach y, x1(educ) x2groups("skill = ability") fes(firm)
```

Python:

```python
from xhdfe import akm, gelbach
r = akm.akm_kss(y, worker, firm, compute_se=True, eigen_diagnostics=True)
print(r["kss"], r["component_se"], r["weak_id"])
g = gelbach.decompose(y, educ, x2_groups={"skill": ability}, fes={"firm": firm})
```

R:

```r
library(xhdfe)

fit <- xhdfe_akm_kss(y, worker, firm, compute_se = TRUE, eigen_diagnostics = TRUE)
g   <- xhdfe_gelbach(y, x1 = educ, x2_groups = list(skill = ability),
                     fes = list(firm = firm))
```

The AKM layer reports plug-in, AGSU, and KSS leave-out components for worker and
firm effects, their covariance, and sorting. Exact and
Johnson-Lindenstrauss leverages, frequency weights, component inference,
weak-identification confidence intervals, and an optional CUDA solver are
available. It is validated against Saggio's `LeaveOutTwoWay` and `pytwoway`.

Gelbach's standard mode decomposes the movement from a base model to a full
model. Its separate absorbed-target mode covers a declared focal variable that
belongs to an added FE span, with inference clustered at that FE dimension.
The current interfaces support multiple focal coefficients and covariate
blocks, common and added HDFEs, joint-covariance inference, retained-sample and
regularity diagnostics, full-refit pairs bootstrap, tables, and plots. The
decomposition is specification accounting, not evidence of causal mediation.

See the [Stata examples](stata/xhdfe_examples.sthlp), the
[Python AKM guide](xhdfe/help/akm.md) and [Gelbach help](xhdfe/help/gelbach.md),
and the R help for [AKM](r/xhdfe/man/xhdfe_akm_kss.Rd) and
[Gelbach](r/xhdfe/man/xhdfe_gelbach.Rd).

---

## Documentation

- **Quickstart & overview:** [Quickstart](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/docs/quickstart.md) · [Overview](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/docs/overview.md).
- **GPU (CUDA):** [`docs/gpu.md`](docs/gpu.md) — install-with-GPU, request, and verify in Stata/Python/R.
- **AKM + leave-out (KSS) & Gelbach:** [AKM and KSS walkthrough](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/docs/akm-kss.md) ·
  `help xhdfeakm`, `help xhdfeconnected`, `help xhdfegelbach`,
  `help xhdfegelbachbootstrap`, `help xhdfegelbachetable`,
  `help xhdfegelbachcoefplot`,
  `python -m xhdfe gelbach`, and `?xhdfe_gelbach`.
- **Release workflow:** [`docs/release-workflow.md`](docs/release-workflow.md).
- **Release history and certification:** [`docs/releases/`](docs/releases/),
  [`docs/certification/`](docs/certification/).
- **Stata:** `help xhdfe`, `help xfepout`, `help xhdfegpu`, `help xhdfeupload`.
- **R:** `?xhdfe`, `?fixef.xhdfe`, `?predict.xhdfe`, and [public examples](r/xhdfe/man/xhdfe_examples.Rd).
- **Python:** `python -m xhdfe` or `xhdfe-help` at the shell, or `xhdfe.help_text()` inside Python.

## Performance tuning

For ordinary OLS, start with `absorptionmethod(auto)` in `reghdfe-comparable`
mode. Classify the **estimation sample** after exclusions and singleton removal.
Record FE dimensions and cardinalities, group sizes, mobility and connected
components, and whether the fit needs slopes, weights, IV or saved effects.
These features determine which requests are candidates. A timing comparison
needs the same model, sample, covariance estimator and precision target.

### Worker–firm panels with low mobility

For a long panel with many stayers, try the CPU solver on the same estimation
sample. The example assumes numeric worker, firm and period identifiers.

```stata
xhdfe y x1 x2, absorb(worker firm year) vce(cluster worker) ///
    gpubackend(cpu) tolerancemode(reghdfe-comparable) reducedpcgssor(on)
display e(reduced_pcg_ssor_used)
display "`e(reduced_pcg_ssor_status)'"
display e(checked_read)
```

`reducedpcgssor(on)` is a request for this fit. The solver uses graph
colouring, a positive diagonal incomplete factor and the Eisenstat trick.
It checks convergence against the original reduced system. If the
graph is unsuitable, the ordinary solver remains available. Without the
option, Stata and Python consider this solver for large panels with few
movers, also with weights, more than three effects or saved effects.
`reducedpcgssor(off)` disables it. R uses the ordinary solver.

`checkedread(auto)` lets the Stata plugin check for missing input values
while reading eligible numeric models, also with weights, instruments or
saved results. This optimisation is independent of SSOR. Use `checkedread(on)` to allow a native `if` or `in` restriction,
or `checkedread(off)` to use the usual sample marking throughout.
For timing comparisons, alternate the order of the commands. A preceding
GPU fit, worker placement and other activity on a shared machine can
change the result.

### Compare two requests in Stata 2.41.0

The public Grunfeld data illustrate how to change only the joint-factor request.
Both fits use one native thread and disable absorption cache reuse.
`e(reduced_pcg_status)` is `0` when the tier is off, ineligible or bypassed,
`1` when it supplied the accepted projection, and `2` when it declined and
the fit continued from the original inputs. `e(reduced_pcg_reason)` gives
the reason and is `none` on acceptance. Code `1` confirms tier acceptance
only. From 2.42.0, check the `reduced_pcg_joint` row of
`e(opt_diagnostics)` for joint-factor use.

```stata
use "https://www.stata-press.com/data/r19/grunfeld.dta", clear

xhdfe invest mvalue kstock, absorb(company year) vce(cluster company) ///
    gpubackend(cpu) tolerancemode(reghdfe-comparable) absorptionmethod(auto) ///
    absorptioncachemode(off) reducedpcg(on) reducedpcgjoint(on) numthreads(1)
display e(reduced_pcg_status)
display "`e(reduced_pcg_reason)'"

xhdfe invest mvalue kstock, absorb(company year) vce(cluster company) ///
    gpubackend(cpu) tolerancemode(reghdfe-comparable) absorptionmethod(auto) ///
    absorptioncachemode(off) reducedpcg(on) reducedpcgjoint(off) numthreads(1)
display e(reduced_pcg_status)
display "`e(reduced_pcg_reason)'"
```

On a small panel, both requests can follow the same route. For timing, use a
representative sample, interleave at least three repeats with a reference fit
and report individual times and medians. Keep loading outside the timer if
the target is estimation time. Record first-fit costs, host load, the loaded
package and observed threads. Verify sample, convergence, degrees of freedom,
coefficients, covariance and required post-estimation outputs.

For a pilot on a large panel, draw complete units with a fixed seed and compare
options on the same draw. Recheck mover shares, component sizes and which FE
has the most levels in the draw. Confirm finalists on the intended input. An
intact worker history can still sit in a different mobility graph after sampling.

<details>
<summary>Pilot a large panel with xsamplefe</summary>

Run this in a separate Stata/MP working session with `xsamplefe` installed,
ten processors available and the panel variables loaded. The draw applies
to workers. The share of retained rows depends on their observed histories.
`mobstrata` stratifies by the number of firms per worker, and `connectivity`
reports components in the frame and draw without imposing connectivity.

```stata
* Draw 5% of workers. Unsampled rows are removed from memory.
set processors 10
xsamplefe 5, unit(worker) mobility(firm) mobstrata connectivity ///
    seed(20261212) numthreads(10)

* Begin estimation timing after sampling. Reuse this draw across requests.
xhdfe y x1 x2, absorb(worker firm year) vce(cluster worker) ///
    gpubackend(cpu) tolerancemode(reghdfe-comparable) tolerance(1e-8) ///
    absorptionmethod(auto) absorptioncachemode(off) numthreads(10)
```

</details>

### Match options to the model

Each row gives conditions for an option to be a useful comparison. The starting
requests keep the required model and output fixed. See the [Stata help](stata/xhdfe.sthlp).

| Rule and conditions | Starting request or comparison |
| --- | --- |
| **R0.** Ordinary CPU OLS or IV, with or without weights, with two or more categorical FEs and no slopes or grouping | Start with `absorptionmethod(auto) reducedpcg(on) reducedpcgjoint(on) reducedpcgfine(auto)` in Comparable mode with automatic convergence. The reduced tier eliminates the FE with the most levels. Check the rules for saved effects, cache use and mobility profiles if the fit requires them. |
| **R1.** R0 with slow reduced iterations and an affordable joint factor | Keep `reducedpcgjoint(on)` as the reference and compare `off`. Long chains or sparse links can slow iteration. Factor dimension, fill, work and memory determine whether the joint factor pays. |
| **R2.** R0 without weights, with three FEs, one transposed remaining effect and one of 2–64 levels after elimination | Compare `reducedpcgsplit(on)` with `off` at a fixed joint setting. Split can run with the joint factor disabled or after a definitive refusal without a factor. It requires the confirmed residual stopping rule and must pass cost and memory checks. |
| **R2a.** R0 without weights, with three FEs, one remaining effect of 65–256 levels after elimination (months, for example), another above 256, and units that stay at least eight consecutive periods in one of its levels on average | `reducedpcgruns(on)` is the default. Compare `off`, which restores the earlier order of the sums and its last digits: the rule that admits the runs measures no time. It asks for a joint factor refused for its work and many iterations ahead. `reduced_pcg_runs` in `e(opt_outcomes)` shows whether the runs acted. |
| **R3.** R0 with a large segment pass and enough memory for finer blocks | Start at `reducedpcgfine(auto)`. Compare factors such as `1`, `4` and `8` where the effective partitions differ. |
| **R4.** Parallel Stata reading is a material part of command time | Compare `readpretouch(off)` and `on` for the same thread team. It changes which threads first touch the read buffers. |
| **R5.** The original normal-equation check runs for unweighted CUDA OLS in Comparable mode, without slopes or retained effects | `tilednormal(on)` is the default on a build that supports x87 tiling. Compare `off`, which gives the same results. |
| **R6.** Unweighted OLS with heterogeneous slopes and a supported FE shape | With two ordinary FEs and one slope with its intercept, compare CPU `slopesolver(auto)`, `schur` and `direct`. With two slope dimensions on the same identifiers and at least one intercept, compare `schur` and, on CPU, `network` and `direct`. Check slope rank and use the reduced tier with automatic absorption and convergence in Comparable mode. Exclude instruments, saved effects, a saved group variable, caches and mobility profiles. CUDA Schur requires the CUDA reduced tier. |
| **R7.** Long-format `group()` and `individual()` designs | Use `absorptionmethod(auto)` on CPU and compare explicit `lsmr` where appropriate. This model has a dedicated membership operator. Measure CUDA on its own route. |
| **R8.** Repeated fits on the same transformed inputs and sample with the same solver contract | Compare a named `absorptioncache()` with `absorptioncachemode(auto)`. Measure the initial write and later hits. A change to the outcome or regressors can invalidate a hit. |
| **R9.** Repeated fits with the same FE structure and sample but different outcome or regressors | Compare a named `fescache()` with `fecachemode(auto)`. Reuse covers the FE structure and singleton filter. Check eligibility for slopes and grouped fits. |
| **R10.** Enough independent work and memory bandwidth for multiple threads | Compare explicit `numthreads()` settings. Record Stata's processor setting and the native team's observed size separately. |
| **R11.** FE recovery is required | Preserve `savefe` or `savefes()` when measuring. Recovery changes the workload and can change solver eligibility. |
| **R12.** Eligible CUDA model with enough work and device memory | Compare `gpubackend(cuda)` with CPU and test `reducedpcgcuda(on)` on eligible conventional CUDA fits. `reducedpcgdevice(on)` is the default on a plugin built with the device-controller API, for three FEs and four to six regressors; compare `off`. Measure repeated resident `xhdfeupload` fits with their own transfer and timing boundary. |

A short time effect is only one part of R2. Count its observed levels **after**
estimation-sample exclusions and check which dimension the tier eliminates.
In the screening below, a 26-year panel met the 2–64-level bound and a 180-month
panel exceeded it. A different design with ten years met the size bound and
used the joint factor, which kept split out.

### Check what ran

Read `e(reduced_pcg_fine_used)` and `e(reduced_pcg_fine_parts)` for the
selected factor and partition. A positive `e(reduced_pcg_hinted_applies)`
counts applications of the finer kernel. `e(threads_used)` and
`e(parallel_workers_active)` describe observed native work. For a CUDA timing,
check `e(gpu_used)==1`, `e(gpu_backend)=="cuda"` and `e(gpu_status)=="used"`.

<details>
<summary>Inspect requests and observed use from Stata xhdfe 2.42.0</summary>

Use `which xhdfe` to locate the ado. From 2.42.0, a matching Stata ado and
plugin provide the runtime settings catalogue and the optimisation snapshot. Run
`xhdfe, listoptsettings` to inspect its supported settings. After a successful
fit with optimisation diagnostics, inspect the row for the option you changed.
[Stata runtime settings](#stata-runtime-settings)

```stata
matrix decisions = e(opt_diagnostics)
matrix list decisions
display `"`e(opt_used)'"'
display `"`e(opt_outcomes)'"'
display decisions[rownumb(decisions,"reduced_pcg_split"),colnumb(decisions,"used")]
```

`e(opt_settings)` records configured values. `request` and `source` describe
the resolved setting for the fit. Read `eligible`,
`attempts`, `rejected`, `reason` and `fallback` to see how far the path went.
`used=1` means the path contributed to the accepted result or its acceptance
check. `used=0` records no contribution and `used=-1` records unverified use.
`effective` can describe a selected setting, so check the observed-use fields
alongside it. `e(opt_used)` lists contributing paths and `e(opt_outcomes)`
summarises eligibility, use, reason and fallback by path.

</details>

### December 2026 CPU screening

The 12 December 2026 `core25s1_small` experiments used an earlier development
build and requested **ten native threads**, with three interleaved rounds per
configuration. The same-session clocks included first-fit initialisation and
excluded input loading and profiling. The xhdfe 2.41.0 benchmarks below used
a separate protocol with 24 native threads configured. [Benchmarks](#benchmarks)

Switching the joint factor off lowered the median in none of the 42 matched
pairs where the factor contributed to the accepted projection. After a declined
factor attempt that returned to the full operator, it did so in 160 of 168 pairs.

<details>
<summary>Initial screen and full-input checks</summary>

The first screen covered 25 designs, including a 40.3-million-row synthetic
monthly panel. Three large panels used smaller whole-worker draws. Of 564
attempts, 561 passed the study's checks and three were unsupported `fixreg`
calls for the group/individual design. Within xhdfe the checks covered the
sample mask, posted coefficients and covariance where applicable. The
saturated synthetic zigzag design was checked on coefficients only. The
external comparisons used the prespecified identified coefficients. The
second-stage AKM intercept variance was tracked separately.

| Pattern | Median CPU time (s) | What the comparison supports |
| --- | --- | --- |
| Four categorical FEs with an exercised joint factor | Joint on 0.398, off 1.633 | Keep the factor for this pattern. |
| Difficult 10-million-row three-FE design with an exercised joint factor | Reference 2.660, joint off 8.327 | The 2.510 s request with split had an ineligible split path. Keep the factor as the starting request. |
| Second-stage AKM with two slopes on employer identifiers | Schur 1.336, network 2.499, direct 5.514 | Start with Schur for this specification. |
| Synthetic monthly panel with 180 time levels | Reference 13.114, tiled request 12.721 | The tiling path was ineligible. |

Whole-worker sampling changed the largest component's share from 100% to
86.8% on one wage panel and from 99.1% to 88.7% on another. On the simulated
panel, the FE with the most levels changed from workers to firms. These changes
affect the absorption problem whose performance the pilot measures.

The initial finalists were then compared on the three full inputs. All 27
fits passed the stated numerical checks. The references requested joint on
and split off with automatic finer blocks.

| Full estimation sample | Reference xhdfe (s) | xhdfe finalist (s) | `fixreg` (s) | Result |
| --- | ---: | ---: | ---: | --- |
| 46.2-million-row worker–firm wage panel | 16.311 | 11.439 | 15.906 | Joint off with split on won all three rounds. Split ran in all three. The comparison changed both options together. |
| 173.2-million-row simulated worker–firm panel | 17.587 | 17.370 | 16.088 | Joint off won two rounds. The difference is too small to establish a gain. |
| 55.9-million-row first-stage AKM panel | 18.447 | 18.719 | 22.101 | Joint off lost all three rounds. |

</details>

<details>
<summary>Follow-up grid on the screening inputs</summary>

The follow-up covered 992 configurations with three attempts each and 210
interleaved reference controls, for 3,186 attempts. A total of 2,849 attempts
passed, 108 were precision refusals, 102 required numerical review, 124 were
censored by time and three comparator calls were unsupported. There were
879 configurations with three qualifying fits, including comparator and
tiling controls. The grid used the screening inputs and fixed sample, model,
precision, backend and thread count. Full inputs, CUDA, recovery, cache hits
and thread scaling were outside this follow-up.

The recorded coefficients and covariances agreed by round in all 168 matched
pairs where the factor attempt declined and execution returned to the full
operator. Pairs share data and machine conditions. The factor outcome is
observed after fitting.

- **Split.** All 552 split-on attempts in six screened designs were ineligible
  for split. Among 184 pairs differing only in the split request, seven still
  showed an apparent gain of at least 10% and five an apparent loss of that
  size. The median time ratio was 0.998 and the recorded estimates agreed in
  every pair. The lowest sampled wage-panel median was 1.325 s with split
  requested and inactive. Joint off alone was 1.429 s versus 2.226 s for the
  reference.
- **Finer blocks and tiling.** Two synthetic designs exercised factors 4 and
  5 with joint off, with medians of 0.155 and 0.217 s. Another design's lowest
  clock requested `reducedpcgfine(3)` without using the finer kernel. All 75 CPU tiling
  controls were ineligible. These observations concern the measured build.
- **Timing variation.** The monthly panel's lowest median was 10.928 s versus
  a 13.073 s reference median. Its median ratio to within-round reference
  controls was 0.969. The screening rule required a faster fit in all three
  rounds and a median ratio of at most 0.90.

</details>

## Benchmarks

### Comparação de desempenho — Ready

**30 de dezembro de 2026**

**Base de dados:** `main_95_21_ready.parquet`<br>
**Observações:** 46 156 187<br>
**Efeitos fixos:** 5 074 679 trabalhadores, 610 089 empresas e 26 anos<br>
**Erros-padrão:** agrupados por trabalhador<br>
**Hardware:** 24 threads nativas e NVIDIA H100 NVL

| Estimador | Versão | Ambiente | Processamento | Optimização | Tempo (s) |
| --- | --- | --- | --- | --- | ---: |
| reghdfe | 6.14.1 | Stata | CPU | — | 1 068,24 |
| fixest | 0.14.2 | R | CPU | — | 340,34 |
| FixedEffectModels.jl | 2.2.1 | Julia | CPU | — | 241,22 |
| PyFixest | 0.70.0 | Python | CPU | — | 59,18 |
| fereg (Schmieder) | 0.6.8 | Stata | CPU | — | 22,59 |
| fixreg (Liu) | 0.6.4 | Stata | CPU | — | 3,99 |
| xhdfe | 2.46.0 RAM4 b2 | Stata | CPU | Sem RAM | 3,06 |
| **xhdfe** | **2.46.0 RAM4 b2** | **Stata** | **CPU** | **Com RAM** | **1,75** |
| PyFixest | 0.70.0 | Python | GPU | CUDA FP64 | 39,44 |
| FixedEffectModels.jl | 2.2.1 | Julia | GPU | CUDA FP64 | 24,41 |
| xhdfe | 2.46.0 RAM4 b2 | Stata | GPU | Sem VRAM | 2,73 |
| **xhdfe** | **2.46.0 RAM4 b2** | **Stata** | **GPU** | **Com VRAM** | **1,25** |

The 30 December comparison used a private experimental build of xhdfe 2.46.0
RAM4 b2 compiled for the native Linux host, and fixreg 0.6.4. The portable
release binaries were not timed in this comparison. The Stata `rmsg` clock
covered each fit. The bold rows time the first fit of this specification
after preparing eight columns. Preparation took an additional 3.006 s in RAM
or 5.114 s in VRAM, once per block. Adding preparation to one fit gives
approximately 4.76 s in RAM and 6.36 s in VRAM using the displayed times.
These sums exclude the intervening models. Initial data loading was outside
the clock. The other estimators show the fastest validated times from
separate November runs. Native `reghdfe` used the 16 processors licensed
for Stata/MP. See the [VRAM build instructions](stata/README.md#optional-resident-upload)
and the [validation scope](docs/releases/VALIDATION_2.47.0.20261231.md).

### Three-run benchmark protocol

These results combine two measurement blocks on the same host, with the same
inputs and timing boundary. The 10 December 2026 block measured xhdfe 2.41.0 on
the CPU and on the H100, and Leo Liu's `fixreg` 0.5.1. The 25 November 2026
block, which includes earlier sealed runs with the same inputs, settings and
timing boundary, measured every other engine, at the versions shown. The xhdfe
timings use a Linux build of the 2.41.0 source with OpenMP, host-native CPU
optimisation and CUDA for the H100. Each series uses three fresh processes. The
host had an NVIDIA H100 NVL and a 16-processor Stata/MP licence. xhdfe, Liu's
`fixreg`, Schmieder's `fereg`, PyFixest, `fixest` and the Julia engines were
configured for 24 native threads where supported. Stata's native `reghdfe` used
its 16 licensed processors. Direct Julia CPU used 24 Julia threads and 24 BLAS
threads. The observer recorded CPU work on up to 48 tasks within a sampling
interval across the two pools. The xhdfe runs used `reghdfe-comparable` mode.

In the 10 December block, every xhdfe fit requested
`tolerancemode(reghdfe-comparable)`, `absorptionmethod(auto)`,
`absorptioncachemode(off)`, `numthreads(24)` and `maxiter(100000)`, with
`tolerance(1e-8)`, or `tolerance(1e-12)` on `marta_group_individual_3m`. The CPU
fits also requested `tilednormal(on)` on every design, `reducedpcgsplit(on)` on
`main_95_21_ready`, `simulated_panel`, `akm_v02_firstreg` and
`marta_group_individual_3m`, and `slopesolver(schur)` on
`akm_v02_secondreg_small`. The H100 fits requested
`reducedpcgdevice(on) tilednormal(on)` on every design, and `slopesolver(schur)`
on `akm_v02_secondreg_small`. These are the requested options. Liu's `fixreg`
0.5.1 was built from commit `0a69299f` of 4 December 2026, the commit that
renamed `fereg` to `fixreg`, and was called with `threads(24) iterate(100000)`
and the tolerance of each design.

Times are in seconds. The clock starts with the input in memory and after any
instrumented start-up or synthetic warm-up. It covers the estimation command
or estimator-specific preparation, fit and table formatting where applicable.
The Stata `reghdfejl` clock includes the Stata–Julia interface. PyFixest H100 uses
Torch CUDA in FP64 with compilation disabled during the measurement. Direct
`FixedEffectModels.jl` H100 uses CUDA FP64 and warms the kernels on synthetic
data at the size of the estimation sample. Round numbers identify repetitions
within each series. Comparisons across separate measurement blocks are unpaired.

**Bold medians** have three completed fits and passed the benchmark's full
numerical checks. The xhdfe 2.41.0 CPU fit supplies the reference for sample, FE
cardinalities, identified slopes, standard errors, covariance and relevant
degrees of freedom. The stored estimates of the 25 November block were checked
against it again. The comparison limits are `1e-8` for scaled coefficients and
`1e-7` for relative standard errors and scaled covariance. The covariance error
for entry `j,k` is `abs(V[j,k] - Vref[j,k]) / sqrt(Vref[j,j] * Vref[k,k])` when
the reference diagonal scale is positive.
**†** marks completed raw timings with a numerical difference. The saturated
design marked **§** uses a separate check of the identified slopes.

### Ready worker–firm panel

The full source has **47,569,720** rows. The estimation sample has **46,156,187**
observations and **5,074,679** worker, **610,089** firm and **26** year FE levels.

| Estimator | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| `xhdfe` 2.41.0 (Stata, CPU) | 6.538 | 6.640 | 6.571 | **6.571** |
| `xhdfe` 2.41.0 (Stata, H100) | 4.749 | 4.564 | 4.494 | **4.564** |
| Liu `fixreg` 0.5.1 (Stata, CPU) | 8.782 | 8.555 | 8.658 | **8.658** |
| Schmieder `fereg` 0.6.8 (Stata, CPU) | 22.727 | 22.782 | 22.588 | **22.727** |
| `reghdfe` 6.14.1 (Stata, CPU) | 1,082.798 | 1,068.244 | 1,082.791 | **1,082.791** |
| PyFixest 0.70.0 (Python, CPU) | 61.735 | 60.333 | 62.405 | **61.735** |
| PyFixest 0.70.0 (Python, H100) | 39.716 | 40.134 | 39.439 | **39.716** |
| `fixest` 0.14.2 (R, CPU) | 345.985 | 348.110 | 340.338 | **345.985** |
| `fixest` 0.14.2 (R, H100) | — | — | — | No GPU backend |
| `FixedEffectModels.jl` 2.2.1 (Julia, CPU) | 241.222 | 248.194 | 243.924 | **243.924** |
| `FixedEffectModels.jl` 2.2.1 (Julia, H100 FP64) | 25.272 | 24.705 | 24.414 | **24.705** |
| `reghdfejl` 1.1.9 (Stata–Julia, CPU) | 445.668 | 446.542 | 447.348 | **446.542** |
| `reghdfejl` 1.1.9 (Stata–Julia, H100 FP32) | 108.728 † | 112.926 † | 114.527 † | 112.926 † |

The `reghdfejl` H100 row reports three raw clocks for its public FP32 absorption
path. Its largest relative standard-error difference is **5.07%**, and its
largest scaled covariance difference is **9.88%**, against the xhdfe 2.41.0 CPU
fit. It has zero qualifying FP64 runs for a comparable median. The documented
`fixest` 0.14.2 `feols()` interface provides a CPU estimator. [fixest API](https://lrberge.github.io/fixest/reference/feols.html)

### The 24 core24s1 designs

Each row shows source rows → reference-sample observations, followed by the
number of unique levels in each absorbed dimension in that estimation sample.
For the Marta design, the source and retained data are long-format rows and the
estimation units are groups. The second AKM regression uses the designated 1%
extract. Its employer intercept and heterogeneous slopes share the `NPC_FIC`
dimension, which is counted once. The columns use xhdfe 2.41.0 and Liu `fixreg`
0.5.1 from the 10 December block, and Schmieder `fereg` 0.6.8, `reghdfe` 6.14.1
and PyFixest 0.70.0 from the 25 November block, with the devices shown.

| Design and estimation sample | xhdfe CPU | xhdfe H100 | Liu | Schmieder | reghdfe | PyFixest CPU | PyFixest H100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **credit**<br>516,810 → 516,154<br>`id1` 13,290 · `id2` 140 | **0.254** | **0.516** | **0.253** | **0.401** | **0.950** | **1.310** | **0.321** |
| **credit2**<br>19,094 → 19,075<br>`id1` 582 · `id2` 140 | **0.203** | **0.510** | **0.213** | **0.208** | **0.384** | **0.802** | **0.086** |
| **directors**<br>525,012 → 31,230<br>`id1` 12,926 · `id2` 12,085 | **0.284** | **0.795** | **0.358** | **0.823** | **1.158** | **1.226** | 0.966 † |
| **enron**<br>367,662 → 346,494<br>`id1` 25,286 · `id2` 25,286 | **0.302** | **0.578** | **5.636** | **0.568** | **2.185** | **1.760** | **0.470** |
| **github**<br>548,843 → 540,674<br>`id1` 21,531 · `id2` 21,348 · `id3` 1,847 | **0.410** | **0.714** | **0.553** | **1.710** | **14.797** | 2.741 † | 1.422 † |
| **patents**<br>500,008 → 176,115<br>`id1` 49,348 · `id2` 67,524 | **0.569** | **0.678** | **1.252** | **1.241** | **2.883** | **2.136** | 0.978 † |
| **schools**<br>413,444 → 413,248<br>`id1` 206,624 · `id2` 11,861 · `id3` 4 | **0.631** | **0.644** | **0.505** | **0.898** | **5.924** | **2.172** | **0.832** |
| **soccer**<br>73,487 → 73,487<br>`id1` 528 · `id2` 521 | **0.199** | **0.481** | **0.225** | **0.213** | **0.367** | **1.120** | **0.097** |
| **synthetic-assortative**<br>499,155 → 465,221<br>`id1` 99,503 · `id2` 78,875 · `year` 10 | **0.764** | **0.668** | **0.824** | **1.036** | **11.714** | **2.860** | 0.980 † |
| **synthetic-complete**<br>500,000 → 500,000<br>`id1` 1,000 · `id2` 500 | **0.229** | **0.416** | **0.230** | **0.258** | **0.689** | **1.216** | **0.274** |
| **synthetic-uniform-easy**<br>500,000 → 432,350<br>`id1` 148,357 · `id2` 20 | **0.260** | **0.435** | **0.256** | **0.453** | **0.933** | **1.423** | **0.419** |
| **synthetic-uniform-hard**<br>500,000 → 480,287<br>`id1` 112,743 · `id2` 112,708 | **0.322** | **0.583** | **0.413** | **0.691** | **1.718** | **1.623** | **0.454** |
| **synthetic-uniform-harder**<br>500,000 → 317,745<br>`id1` 118,120 · `id2` 118,466 | **0.679** | **0.564** | **0.626** | **0.864** | **2.330** | **2.568** | **0.550** |
| **synthetic-zigzag** §<br>10,002 → 10,002<br>`id1` 5,000 · `id2` 5,001 | 0.246 § | 0.398 § | 0.207 § | Refused | 3.875 † | Failed | Failed |
| **workers**<br>504,315 → 451,626<br>`id1` 20,400 · `id2` 169,111 · `id3` 3,814 · `id4` 3 | **0.589** | **0.956** | **1.453** | **1.794** | **32.246** | 5.007 † | 1.557 † |
| **main_95_21_ready**<br>47,569,720 → 46,156,187<br>`w_id` 5,074,679 · `f_id` 610,089 · `year` 26 | **6.571** | **4.564** | **8.658** | **22.727** | **1,082.791** | **61.735** | **39.716** |
| **simulated_panel**<br>173,163,263 → 173,163,263<br>`worker_id` 20,000,000 · `firm_id` 1,000,000 · `occupation_id` 500 · `year` 15 | **11.180** | **10.733** | **8.588** | **29.916** | Censored &gt;420 s | **108.622** | GPU OOM |
| **akm_v02_firstreg**<br>57,821,050 → 55,947,171<br>`idtrab` 5,948,793 · `ano` 36 · `NPC_FIC` 799,265 | **10.526** | **8.028** | **13.245** | **47.108** | Censored &gt;420 s | **94.394** | **54.690** |
| **pf_difficult_10m_3fe**<br>10,000,000 → 10,000,000<br>`indiv_id` 1,000,000 · `firm_id` 43,478 · `year` 10 | **2.403** | **11.366** | **1.520** | **36.396** | Censored &gt;420 s | 13.175 † | 30.295 † |
| **pf_simple_10m_2fe**<br>10,000,000 → 10,000,000<br>`indiv_id` 1,000,000 · `year` 10 | **1.238** | **1.496** | **0.634** | **2.436** | **26.448** | **5.851** | **5.101** |
| **pf_simple_10m_3fe**<br>10,000,000 → 10,000,000<br>`indiv_id` 1,000,000 · `firm_id` 43,478 · `year` 10 | **1.593** | **1.700** | **1.244** | **3.242** | **68.592** | **8.142** | **5.674** |
| **pf_difficult_10m_2fe**<br>10,000,000 → 10,000,000<br>`indiv_id` 1,000,000 · `year` 10 | **1.265** | **1.511** | **0.616** | **2.488** | **24.731** | **6.341** | **5.883** |
| **akm_v02_secondreg_small** (1% sample)<br>580,643 → 539,327<br>`idtrab` 57,466 · `ano` 36 · `NPC_FIC` 52,732 | **1.223** | **1.149** ‡ | **27.080** | Censored &gt;420 s | 177.782 † | 13.628 † | No support |
| **marta_group_individual_3m**<br>3,000,000 rows → 1,104,000 groups (2,760,000 retained rows)<br>`p_ntrab` 345,000 · `ntrab` 24,576 | **5.540** | **1.665** | Refused | Refused | **87.637** | No support | No support |

**§** `synthetic-zigzag` is saturated, with zero mathematical residual degrees
of freedom. Its rational oracle checks the two identified slopes only. The
default `reghdfe` fits return different slopes from that oracle and their
completed clocks are marked †. PyFixest fails while computing adjusted R².

**‡** On `akm_v02_secondreg_small`, the H100 fit uses the Schur slope solver on
the device, which loads cuBLAS and cuSPARSE at run time, and it was measured
with the CUDA math libraries on the library path; every other fit of the
10 December block ran without a library path.

**Censored** means the estimation clock reached the recorded 420 s limit.
**GPU OOM** records the first out-of-memory attempt on the full simulated panel
and two subsequent repetitions omitted after the failure. **No support** marks
an unsupported specification or backend. **Refused** marks an explicit
estimator rejection, and **Failed** marks an unsuccessful fit. Each displayed
median uses three completed clocks.

[xhdfe 2.41.0 release validation](docs/releases/VALIDATION_2.41.0.20261208.md) ·
[xhdfe 2.35.0 release validation (25 November block)](docs/releases/VALIDATION_2.35.0.20261125.md)

## Validation, development provenance, and contributions

### Validation and accuracy

The [2.47.0 validation note](docs/releases/VALIDATION_2.47.0.20261231.md)
distinguishes local Linux measurements from the checks on portable artefacts.
The [2.43.0 validation note](docs/releases/VALIDATION_2.43.0.20261217.md)
covers the preceding public release.

The default `reghdfe-comparable` mode is evaluated against independent
finite-sample oracles and `reghdfe` on the designs covered by the validation
suite. The validation of 2.41.0 (December 2026) covers the single rank
decision per level for slopes with an intercept and the priced gate of the
joint factor, and records the checks on the distributed binaries.
[2.41.0 validation](docs/releases/VALIDATION_2.41.0.20261208.md)

The 25 November 2026 validation covers the new slope solver, savefe cache and CPU block controls and records an inherited CUDA covariance limit.
[2.35.0 validation](docs/releases/VALIDATION_2.35.0.20261125.md)

The 22 November 2026 validation documents the earlier 2.34.2 and 2.34.1
comparison. The [three-run benchmarks](#three-run-benchmark-protocol)
above measure xhdfe 2.41.0.
[2.34.2 validation](docs/releases/VALIDATION_2.34.2.20261122.md) ·
[Certification scope](docs/certification/) · [Disclaimer](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/DISCLAIMER.md)

Earlier release records document the CPU reduced-system route and recovery
changes in 2.34.1, the scope of worker projection inference in 2.31.1, and
Windows inference and residual storage fixes in 2.31.0.
[2.34.1 release notes](docs/releases/RELEASE_NOTES_2.34.1.20261121.md) ·
[2.34.1 validation](docs/releases/VALIDATION_2.34.1.20261121.md) ·
[2.31.1 validation](docs/releases/VALIDATION_2.31.1.20261112.md) ·
[2.31.0 release notes](docs/releases/RELEASE_NOTES_2.31.0.20261111.md) ·
[2.31.0 validation](docs/releases/VALIDATION_2.31.0.20261111.md)

The earlier worker–firm timings remain in the README archive.
[Archived 2026 benchmark](https://github.com/reisportela/xhdfe-xfe/blob/1842265accd347ee5c462c07f73f80d3a0631376/README.md#L48-L72)

### Algorithmic and software provenance

`xhdfe` was developed within an existing ecosystem of HDFE algorithms and
software. The roles of the principal packages were distinct:

| Project | Role in the development of `xhdfe` |
| --- | --- |
| [`reghdfe`](https://github.com/sergiocorreia/reghdfe), by Sergio Correia | Canonical econometric and Stata-behaviour reference for the estimator, defaults, reporting, and validation. |
| [`fixest`](https://github.com/lrberge/fixest), by Laurent Bergé and contributors | Algorithmic and performance reference for accelerated MAP, including the Irons-Tuck route used by the historical `xhdfe` GPU benchmarks. |
| [`pyfixest`](https://github.com/py-econometrics/pyfixest) ([pyfixest.org](https://pyfixest.org/)), by Alexander Fischer and contributors | Public code and documentation studied during development, plus interface, DGP, numerical, and cross-language benchmark references. |
| [`FixedEffectModels.jl`](https://github.com/FixedEffects/FixedEffectModels.jl), by Matthieu Gomez and contributors | Reference for diagonally preconditioned LSMR and for cross-language numerical and performance comparisons. |
| [`within`](https://github.com/py-econometrics/within), by Alexander Fischer and Kristof Schröder | Direct algorithmic starting point for `xhdfe`'s graph-preconditioned MLSMR/additive-Schwarz route. |
| [`fereg`](https://github.com/johannes-schmieder/fereg), by Johannes F. Schmieder | Design followed by the reduced-system route (`reduced-pcg`) of version 2.32, as implemented in `fereg` 0.6.0 and described in Schmieder (2026) ([author's copy](https://johannes-schmieder.com/papers/fereg.pdf), [CEPR DP22170](https://cepr.org/publications/dp22170)); benchmark that led to two changes of version 2.31.0 and reference of the performance work of November 2026. |
| [`fixreg`](https://github.com/leoliu0/fixreg), by Leo Liu | A different package, for Stata, Python and R on one Rust core, named `fereg` until 4 December 2026. The November 2026 comparison informed the CPU operator and parallel fit changes in xhdfe 2.34.2. The joint factor of the reduced-system tier follows its idea of a factor decided by an early probe, with the probe's iterations and its hard budgets. |
| [`reghdfejl`](https://github.com/droodman/reghdfejl), by David Roodman | Stata front end to `FixedEffectModels.jl` through his [`julia`](https://github.com/droodman/julia.ado) package; comparison engine in the Stata benchmarks. `julia` is the precedent that `fereg` credits for copying Stata data in parallel, which `xhdfe` adopted in version 2.31.0. |

The November 2026 Stata comparisons used `reghdfejl` 1.1.9. The local
22 November comparison used the Stata distributions of Schmieder's `fereg`
0.6.8 and Liu's `fereg` 0.5.0. The December 2026 comparisons used Schmieder's
`fereg` 0.6.8 and Liu's package under its new name, `fixreg` 0.5.1, built from
its commit of 4 December 2026.

Fischer and Schröder's public `within` materials and their 2026 mimeo,
*Graph Preconditioning for High-Dimensional Fixed Effects Regression*, were the
direct starting point for `xhdfe`'s graph-preconditioned
MLSMR/additive-Schwarz route. The factor-pair graph decomposition,
bipartite-Laplacian representation, approximate-Cholesky local solves, and
additive-Schwarz preconditioner inside modified LSMR are their underlying
algorithmic contribution and should be cited as such.

The historical GPU benchmarks used Irons-Tuck-accelerated MAP, as in `fixest`.
The Fischer–Schröder graph preconditioner runs on CPU. `xhdfe` integrates these
methods into its C++/OpenMP and CUDA implementation, with Stata, Python and R
frontends, worker–firm and Gelbach workflows, and its own batching, routing,
fallbacks, diagnostics and cross-platform validation.

The reduced-system route of version 2.32 (`reduced-pcg`) follows the design
implemented in `fereg` 0.6.0 and described in Schmieder (2026), *fereg: Fast
high-dimensional fixed-effects regressions in Stata* (CEPR Discussion Paper No.
22170), and cites it as such: with two to five fixed effects, it eliminates
exactly the effect with the most levels and solves the remaining system by
Jacobi-preconditioned conjugate gradients. Which effect is eliminated, the
range of two to five effects, the joint treatment of up to eight columns per
pass, the limit of 1,500 iterations for that stage and the form of its stall
test (the residual must halve within each window of iterations) follow `fereg`.
Since 2.44.0 xhdfe also applies it on the CPU to more than five effects and to
weighted fits.
As Schmieder (2026) notes, the elimination is the block reduction of Somaini and
Wolak (2016), and iterative solutions have precedents in Abowd, Creecy and
Kramarz (2002) and in Mittag (2019). `xhdfe` does not implement what Schmieder
(2026) presents as `fereg`'s distinguishing contribution in this step, the
escalation to stronger preconditioners, including combinatorial multigrid, on
poorly connected data: where the Jacobi-preconditioned iteration stalls, `xhdfe`
hands the fit to its previous routes. `xhdfe`'s part is an independent C++
implementation inside its own routing, acceptance certificate, fallbacks,
diagnostics and three language front ends. `xhdfe` contains no `fereg` source
code; its C++ implementation was written after studying the paper and
`fereg`'s public source.

Two changes of version 2.31.0 followed benchmarks against `fereg`: reading the
Stata data in parallel on qualified hosts, as `fereg` does, and larger automatic
thread teams (one thread per 25,000 rows instead of 500,000), where `fereg` by
default uses all logical processors and sizes the parallel work of each stage
by its amount of work. `fereg` credits the precedent of parallel copying from
Stata to David Roodman's `julia` package (Roodman 2025).

The performance work of November 2026 (versions 2.32 to 2.34) was measured
against successive releases of Schmieder's `fereg`, from 0.6.0 to 0.6.7, on
public benchmark datasets and on large linked panels. In the same month we
studied Leo Liu's package, then named `fereg` and now
[`fixreg`](https://github.com/leoliu0/fixreg), whose solver, in
its author's words, "eliminates the largest fixed effect exactly and solves the
remaining system with a preconditioned conjugate-gradient method on
cell-compressed sufficient statistics". We compared it with `xhdfe`'s
reduced-system route on a large panel. The comparison informed the CPU
operator prefetch and the work on Stata input, fit statistics and sample
marking in version 2.34.2. These changes were implemented in xhdfe. The joint
factor that the reduced-system tier builds on slow iterations, in the versions
after 2.35.1, follows the same package in the idea of a factor decided by an
early probe, in the probe's iterations and in its hard budgets.

For the experimental CPU revision of 17 December 2026, we drew on
[Leo Liu's implementation in `fixreg` 0.6.2](https://github.com/leoliu0/fixreg/blob/3c429415155b6a096435ac785b69ffcddca581f0/crates/fixreg-core/src/precond/eisenstat.rs).
His use of graph colouring to parallelise SSOR sweeps and the Eisenstat trick
to combine them with the matrix product guided our design for the reduced
firm–year system. We implemented these ideas in C++ using `xhdfe`'s existing
split operator and retained its stopping rule and final accuracy checks.

The numerical methods that `xhdfe` exposes are established ones and are cited
as such in the [References](#references): partialling out by the
Frisch–Waugh–Lovell theorem, alternating projections as applied to fixed
effects by Guimarães and Portugal (2010) and Gaure (2013) and as implemented in
`reghdfe` (Correia 2017), conjugate gradients (Hestenes and Stiefel 1952), LSMR
(Fong and Saunders 2011) and the Irons–Tuck acceleration (Irons and Tuck 1969).
The approximate-Cholesky local solves of the graph-preconditioned route are
those that Fischer and Schröder take from the Laplacian-solver literature
(Spielman and Teng 2014; Gao, Kyng and Spielman 2026). Multiway clustering
follows Cameron, Gelbach and Miller (2011), and the Driscoll–Kraay covariance
follows Driscoll and Kraay (1998).

### AI-assisted development record

AI-assisted work used public software and documentation in the development
environment, with source inspection, documentation study, and black-box
benchmarking recorded as distinct forms of evidence. The authors retain
authorship and responsibility for `xhdfe` and its documentation.

## Citation

If you use `xhdfe` in academic work, please cite it (see
[`CITATION.cff`](CITATION.cff)):

> Portela, Miguel, and Tiago Tavares. 2026. *xhdfe: High-dimensional fixed
> effects regression via a C++ backend.* Version 2.48.0.
> https://github.com/reisportela/xhdfe-xfe

> Portela, Miguel, and Tiago Tavares. *xhdfe: Fast High-Dimensional
> Fixed-Effects Estimation in Stata* (August 11, 2026).
> [SSRN 7271338](https://ssrn.com/abstract=7271338) ·
> [DOI 10.2139/ssrn.7271338](https://doi.org/10.2139/ssrn.7271338).

## License

MIT — see [`LICENSE`](LICENSE). `xhdfe` bundles the Eigen 3.4.0 headers
(primarily MPL-2.0, with parts under BSD-3-Clause and Apache-2.0); see
[`NOTICE`](NOTICE). Autonomous release media also carry the unmodified official
Rcpp 1.1.2 source archive under its upstream GPL (>= 2) license solely as the
R package's offline build dependency; see
[`third_party/RCPP_SOURCE_PROVENANCE.md`](third_party/RCPP_SOURCE_PROVENANCE.md).

## Authors

- **Miguel Portela** — NIPE / Universidade do Minho and BPLIM / Banco de Portugal.
  [Website](https://reisportela.github.io/) ·
  [miguel.portela@eeg.uminho.pt](mailto:miguel.portela@eeg.uminho.pt)
- **Tiago Tavares** — Department of Economics, ISEG – Lisbon School of Economics
  & Management, University of Lisbon.
  [Website](https://www.tgstavares.com/) ·
  [tgstavares@iseg.ulisboa.pt](mailto:tgstavares@iseg.ulisboa.pt)

## Acknowledgements

We are grateful to Paulo Guimarães for encouraging us to develop `xhdfe` and
for his support throughout its development. We also thank him and Nelson
Areal for discussions and workshop collaboration on earlier versions.

We thank Leo Liu for making [`fixreg`](https://github.com/leoliu0/fixreg)
available. His work on preconditioning and
[combining sample selection with data input in Stata](https://github.com/leoliu0/fixreg/blob/3c429415155b6a096435ac785b69ffcddca581f0/crates/fixreg-stata/src/spi.rs#L378)
informed the [experimental CPU revision of `xhdfe`](#algorithmic-and-software-provenance).

Miguel Portela thanks the [Banco de Portugal Microdata Research Laboratory
(BPLIM)](https://bplim.bportugal.pt/) for its support and for the favourable
research environment in which he worked on `xhdfe`.

`xhdfe` is a high-performance, `reghdfe`-compatible implementation: the
`reghdfe` estimator, defaults, and reporting conventions remain its reference.
The roles of the prior HDFE packages, the direct Fischer–Schröder algorithmic
credit, the `fereg` credit for the reduced-system route, and the distinct `xhdfe`
contribution are summarised in
[Validation, development provenance, and contributions](#validation-development-provenance-and-contributions).

The AKM layer builds on the worker-firm literature and on
[`pytwoway`](https://github.com/tlamadon/pytwoway) by Thibaut Lamadon and Adam
A. Oppenheimer. Its leave-out decomposition is validated against `pytwoway` and
against Raffaele Saggio's canonical
[`LeaveOutTwoWay`](https://github.com/rsaggio87/LeaveOutTwoWay)
implementation. `xhdfe` also exports its leave-out sample in the
`pytwoway`/`bipartitepandas` format, while leaving structural CRE and BLM models
to `pytwoway`. The Gelbach decomposition is validated against Jonah Gelbach's
`b1x2`. Its design also drew on the decomposition interface of `pyfixest`
(groups of covariates, tables, plots and bootstrap intervals), on Guimarães,
Portugal and Reis (2026) as the starting point for the decomposition with
high-dimensional fixed effects, on Gaure's `lfe` article in *The R Journal*
(2013) for what is estimable about absorbed effects, and on the literature
that delimits how such a decomposition
may be read: Kohler, Karlson and Holm (2011) for nonlinear probability models,
Fortin, Lemieux and Firpo (2011) for its relation to Oaxaca–Blinder
decompositions, Cameron, Gelbach and Miller (2008) for bootstrap inference with
clustered errors, and Acharya, Blackwell and Sen (2016) and Tingley et al.
(2014) for causal mediation, which the decomposition does not identify.

We are especially grateful to Marta Silva, whose sustained and rigorous testing
has been fundamental to the development and validation of `xhdfe`. Her
contribution goes well beyond reporting individual bugs: she has systematically
tested whether features are present and work as intended, scrutinized numerical
precision and the accuracy of the estimates, and compared `xhdfe` results with
`reghdfe` across demanding empirical specifications. Her careful reports —
including recent evidence on convergence and residual-sum-of-squares
discrepancies in `group()` / `individual()` models — have helped us reproduce
problems, identify their numerical origins, and validate the resulting
solutions. The reliability, precision, and `reghdfe` compatibility of `xhdfe`
have materially benefited from her persistence, judgement, and detailed
feedback.

We especially thank Sergio Correia for developing [`reghdfe`](https://scorreia.com/software/reghdfe/)
and for making his benchmark datasets available in
[Datasets for benchmarking high-dimensional fixed-effect algorithms and their implementations](https://scorreia.com/data/hdfe/index.html).
We are grateful for his feedback on benchmarking, tolerances, and
`reghdfe`-comparable validation.

We thank Alex Fischer for taking the time to discuss our work and for sharing
[PyFixest](https://pyfixest.org/) with us.

We thank Alexander Fischer and Kristof Schröder for sharing their paper,
[*Graph Preconditioning for High-Dimensional Fixed Effects Regression*](https://github.com/py-econometrics/within-paper).
We also thank them for making the `within` materials available and for discussing
their graph-preconditioned fixed-effects solver with us.

All remaining errors are ours.

## References

High-dimensional fixed effects — the `reghdfe` universe `xhdfe` replicates:

- Cornelissen, T. 2008. The Stata command `felsdvreg` to fit a linear model
  with two high-dimensional fixed effects. *Stata Journal* 8(2): 170-189.
- Guimaraes, P., and P. Portugal. 2010. A simple feasible procedure to fit
  models with high-dimensional fixed effects. *Stata Journal* 10(4): 628-649.
- Gaure, S. 2013. OLS with multiple high dimensional category variables.
  *Computational Statistics & Data Analysis* 66: 8-18.
- Correia, S. 2016. `reghdfe`: Estimating linear models with multi-way fixed
  effects. Stata Conference, Stata Users Group.
- Correia, S. 2017. Linear models with high-dimensional fixed effects: An
  efficient and feasible estimator. Working paper.
  http://scorreia.com/research/hdfe.pdf (the estimator that `reghdfe`
  implements.)
- Constantine, N., and S. Correia. 2021. `reghdfe`: Stata module for linear and
  instrumental-variable/GMM regression absorbing multiple levels of fixed
  effects. https://ideas.repec.org/c/boc/bocode/s457874.html
- Correia, S., P. Guimaraes, and T. Zylkin. 2020. Fast Poisson estimation with
  high-dimensional fixed effects. *Stata Journal* 20(1): 95-115.
- Bergé, L. R., K. Butts, and G. McDermott. 2026. Fast and user-friendly
  econometrics estimations: The R package `fixest`. arXiv preprint
  arXiv:2601.21749. doi:10.48550/arXiv.2601.21749
- The PyFixest Authors. `pyfixest`: Fast high-dimensional fixed effect
  estimation in Python. https://github.com/py-econometrics/pyfixest
  (https://pyfixest.org/)
- Gomez, M., and contributors. `FixedEffectModels.jl`: Fast estimation of
  linear models with IV and high dimensional categorical variables. Julia
  package. https://github.com/FixedEffects/FixedEffectModels.jl
- Roodman, D. `reghdfejl`: High-dimensional fixed-effect estimation in Stata
  using Julia. https://github.com/droodman/reghdfejl
- Liu, L. `fixreg` (named `fereg` until December 2026): Fast high-dimensional
  fixed-effects regressions for Stata, Python and R, on one Rust core.
  https://github.com/leoliu0/fixreg
- Fischer, A., and K. Schröder. 2026. *Graph Preconditioning for
  High-Dimensional Fixed Effects Regression*. Mimeo, draft of June 2026.
  https://github.com/py-econometrics/within-paper
- Fischer, A., and K. Schröder. `within`: Fast solvers for high-dimensional
  fixed effects. Rust crate and Python package.
  https://github.com/py-econometrics/within
- Abowd, J. M., R. H. Creecy, and F. Kramarz. 2002. Computing person and firm
  effects using linked longitudinal employer-employee data. Longitudinal
  Employer-Household Dynamics Technical Paper TP-2002-06, U.S. Census Bureau.
- Mittag, N. 2019. A simple method to estimate large fixed effects models
  applied to wage determinants. *Labour Economics* 61: 101766.
  doi:10.1016/j.labeco.2019.101766
- Somaini, P., and F. A. Wolak. 2016. An algorithm to estimate the two-way
  fixed effects model. *Journal of Econometric Methods* 5(1): 143-152.
  doi:10.1515/jem-2014-0008
- Roodman, D. 2025. Julia as a universal platform for statistical software
  development. *Stata Journal* 25(2): 255-284. doi:10.1177/1536867X251341105
- Schmieder, J. F. 2026. `fereg`: Fast high-dimensional fixed-effects
  regressions in Stata. CEPR Discussion Paper No. 22170. CEPR Press, Paris &
  London. https://cepr.org/publications/dp22170 (author's copy, November 2026:
  https://johannes-schmieder.com/papers/fereg.pdf; software:
  https://github.com/johannes-schmieder/fereg)

Numerical methods and inference:

- Frisch, R., and F. V. Waugh. 1933. Partial time regressions as compared with
  individual trends. *Econometrica* 1(4): 387-401. doi:10.2307/1907330
- Lovell, M. C. 1963. Seasonal adjustment of economic time series and multiple
  regression analysis. *Journal of the American Statistical Association*
  58(304): 993-1010. doi:10.1080/01621459.1963.10480682
- Hestenes, M. R., and E. Stiefel. 1952. Methods of conjugate gradients for
  solving linear systems. *Journal of Research of the National Bureau of
  Standards* 49(6): 409-436. doi:10.6028/jres.049.044
- Irons, B. M., and R. C. Tuck. 1969. A version of the Aitken accelerator for
  computer iteration. *International Journal for Numerical Methods in
  Engineering* 1(3): 275-277. doi:10.1002/nme.1620010306
- Fong, D. C.-L., and M. Saunders. 2011. LSMR: An iterative algorithm for
  sparse least-squares problems. *SIAM Journal on Scientific Computing* 33(5):
  2950-2971. doi:10.1137/10079687X
- Spielman, D. A., and S.-H. Teng. 2014. Nearly linear time algorithms for
  preconditioning and solving symmetric, diagonally dominant linear systems.
  *SIAM Journal on Matrix Analysis and Applications* 35(3): 835-885.
  doi:10.1137/090771430
- Gao, Y., R. Kyng, and D. A. Spielman. 2026. AC(k): Robust solution of
  Laplacian equations by randomized approximate Cholesky factorization. *SIAM
  Journal on Scientific Computing* 48(3): A1643-A1684. doi:10.1137/24M1673577
- Cameron, A. C., J. B. Gelbach, and D. L. Miller. 2011. Robust inference with
  multiway clustering. *Journal of Business & Economic Statistics* 29(2):
  238-249. doi:10.1198/jbes.2010.07136
- Driscoll, J. C., and A. C. Kraay. 1998. Consistent covariance matrix
  estimation with spatially dependent panel data. *Review of Economics and
  Statistics* 80(4): 549-560. doi:10.1162/003465398557825

Worker-firm (AKM) leave-out layer — what `xhdfe` borrows from the `pytwoway`
literature (see [Acknowledgements](#acknowledgements)):

- Abowd, J. M., F. Kramarz, and D. N. Margolis. 1999. High wage workers and
  high wage firms. *Econometrica* 67(2): 251-333. (AKM two-way model.)
- Andrews, M. J., L. Gill, T. Schank, and R. Upward. 2008. High wage workers
  and low wage firms: negative assortative matching or limited mobility bias?
  *Journal of the Royal Statistical Society A* 171(3): 673-697. (AGSU
  homoskedastic correction.)
- Kline, P., R. Saggio, and M. Sølvsten. 2020. Leave-out estimation of
  variance components. *Econometrica* 88(5): 1859-1898. (KSS leave-out
  heteroskedasticity-robust correction and inference.)
- Andrews, I., and A. Mikusheva. 2016. A geometric approach to nonlinear
  econometric models. *Econometrica* 84(3): 1249-1264.
  (Weak-identification q=1 confidence intervals used by KSS.)
- Gelbach, J. B. 2016. When do covariates matter? And which ones, and how
  much? *Journal of Labor Economics* 34(2): 509-543. (Conditional
  decomposition of coefficient movements.)

Gelbach decomposition — further sources studied in its design (see
[Acknowledgements](#acknowledgements)):

- Guimarães, P., P. Portugal, and H. Reis. 2026. Labor market sorting in
  Portugal, with a practitioner corner on the decomposition of the regression
  coefficient estimates. *Banco de Portugal Economic Studies* XII(3).
- Gaure, S. 2013. lfe: Linear group fixed effects. *The R Journal* 5(2):
  104-116. doi:10.32614/RJ-2013-031
- Kohler, U., K. B. Karlson, and A. Holm. 2011. Comparing coefficients of
  nested nonlinear probability models. *Stata Journal* 11(3): 420-438.
  doi:10.1177/1536867X1101100306
- Fortin, N., T. Lemieux, and S. Firpo. 2011. Decomposition methods in
  economics. In *Handbook of Labor Economics*, vol. 4A, 1-102.
  doi:10.1016/S0169-7218(11)00407-2
- Cameron, A. C., J. B. Gelbach, and D. L. Miller. 2008. Bootstrap-based
  improvements for inference with clustered errors. *Review of Economics and
  Statistics* 90(3): 414-427. doi:10.1162/rest.90.3.414
- Acharya, A., M. Blackwell, and M. Sen. 2016. Explaining causal findings
  without bias: Detecting and assessing direct effects. *American Political
  Science Review* 110(3): 512-529. doi:10.1017/S0003055416000216
- Tingley, D., T. Yamamoto, K. Hirose, L. Keele, and K. Imai. 2014. mediation:
  R package for causal mediation analysis. *Journal of Statistical Software*
  59(5): 1-38. doi:10.18637/jss.v059.i05

## Contributing

See the [public contributor guide](https://github.com/reisportela/xhdfe-xfe/blob/v2.41.0.20261208/CONTRIBUTING.md)
for contributions, bug reports and validation cases.

## Platform support

`xhdfe` supports CPU builds on Linux x86-64, Windows x86-64, and macOS Apple
Silicon/Intel. CUDA acceleration is available on Linux with the NVIDIA toolkit;
see the [GPU guide](docs/gpu.md) for installation and verification across Stata,
Python, and R.
