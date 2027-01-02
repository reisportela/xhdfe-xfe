# xhdfe (Stata wrapper)

This folder is self-contained: it includes the Stata wrapper (`xhdfe.ado`, `xhdfe.sthlp`), the C++ plugin source, and all dependencies needed to build the plugin.

## Build the plugin

From this folder, run:

```bash
bash tools/build-plugin.sh --openmp
bash tools/build-xfepout-plugin.sh --openmp
```

This produces `xhdfe.plugin` and `xfepout.plugin` in the same directory.
Production builds require OpenMP. Windows builds link the GNU/OpenMP runtimes
statically; macOS builds need a compatible OpenMP runtime for each architecture.

### Local Linux CPU build

The portable CPU plugin is the default for online installation. To target
the processor of the build machine, run the following from this directory.

```bash
bash tools/build-plugin.sh --linux --openmp --march-native
bash tools/build-xfepout-plugin.sh --linux --openmp --march-native
```

The optional covariance calculations by column in `xhdfe` require the native
Linux x86-64 build with GCC 11.5.0, OpenMP, AVX-512 and fused multiply-add.
Consult `help xhdfe` for the model restrictions and observed-use diagnostics.
For a local CUDA build with the same CPU target, add `--march-native` to the
CUDA commands below and set `XHDFE_FORCE_MARCH_NATIVE_WITH_CUDA=ON` for the
build. Use these binaries only on machines that support the compiled instructions.

### Specialised Windows CPU build

From the repository root, build the specialised CPU/OpenMP profile in a new
directory with the qualified MinGW-w64 GCC 13.2.0 toolchain and Python 3.12+
(the safe Eigen archive extraction uses its tarfile API):

```powershell
python -B stata/tools/build-plugin-windows.py --out build/windows_cpu_01 --cxx C:/Strawberry/c/bin/g++.exe --jobs 2
```

In Bash, the same entry point is available as
`bash stata/tools/build-plugin.sh --windows-cpu --out build/windows_cpu_01`.
It compiles the branch sources separately with the qualified per-unit flags,
checks the SDK/runtime hashes and native arithmetic probes, and puts the
plugin and its matching xhdfe frontend in `build/windows_cpu_01/stata/`.
Use an unused output name and add that directory to the ado path in a
fresh Stata process. The build directory contains the commands, objects and
SHA-256 manifest. The ordinary `--windows` route retains the generic cross-build
profile. The specialised build targets the specified toolchain and produces
the `xhdfe` plugin only. The portable Windows package uses the generic route.

### Linux CUDA build

To build with CUDA support (GPU backend), set `XHDFE_ENABLE_CUDA=ON`, ensure `nvcc`
is on PATH, and target your GPU's compute capability — read it with
`nvidia-smi --query-gpu=compute_cap --format=csv,noheader` and drop the dot
(`9.0` → `90`, `8.6` → `86`; minimum `75`):

```bash
# example: compute capability 9.0 (H100 -> sm_90); use your own value
XHDFE_ENABLE_CUDA=ON XHDFE_CUDA_ARCH=90 bash tools/build-plugin.sh --linux --openmp
XHDFE_ENABLE_CUDA=ON XHDFE_CUDA_ARCH=90 bash tools/build-xfepout-plugin.sh --linux --openmp

# Multi-architecture fatbin for redistribution
XHDFE_ENABLE_CUDA=ON XHDFE_CUDA_ARCHS="75,80,86,89,90" bash tools/build-plugin.sh --linux --openmp
XHDFE_ENABLE_CUDA=ON XHDFE_CUDA_ARCHS="75,80,86,89,90" bash tools/build-xfepout-plugin.sh --linux --openmp
```

To confirm Stata is actually using CUDA instead of silently falling back to CPU, in a new Stata session:

```stata
which xhdfe
which xfepout

webuse nlswork, clear
xhdfe ln_wage ttl_exp tenure, absorb(idcode year) gpubackend(cuda) numthreads(8) tolerance(1e-8)
di e(gpu_used)
di "`e(gpu_backend)'"

webuse nlswork, clear
xfepout ln_wage ttl_exp tenure, absorb(idcode year) gpubackend(cuda) numthreads(8) tolerance(1e-8) clear
di e(gpu_used)
di "`e(gpu_backend)'"
```

Expected result: `e(gpu_used) == 1` and `e(gpu_backend) == "cuda"`.
If `gpubackend(cuda)` was requested but CUDA is unavailable, the commands now stop with an error instead of silently
returning CPU output.
After rebuilding or switching plugin binaries, restart Stata to ensure the new
native code is loaded; `discard` does not unload the plugin. Ordinary
repeated calls do not require a restart when the plugin binary is unchanged.

For a more detailed local build checklist, see `BUILD_CUDA.md` in this folder.

### Optional resident upload

`xhdfeupload` captures selected numeric columns after you finish preparing the
Stata frame. With `ram`, the CPU snapshot uses the ordinary `xhdfe` plugin and
needs neither Python nor CUDA. See `help xhdfeupload` for a preparation example.

For VRAM on Linux x86-64 with CUDA SM90, use `xhdfegpu, resident` in Stata/MP.
The installer builds both helpers from the matching source archive, tests them
in a fresh session and refuses to replace existing files. Start a fresh Stata
session after installation. Stata's Python environment needs
NumPy, CuPy and the CUDA libraries used by CuPy. The SM90 library,
`xhdfe_rgpu_absorb_sm90_v2.so`, is not among the release binaries, and the
command looks for it beside `xhdfeupload.ado`. From this directory, the
resident absorption library and the optional native capture plugin can be
built with the installed CUDA toolkit and CPython development headers:

```bash
bash tools/build-rgpu-absorb.sh
bash tools/build-rgpu-binding.sh
```

The resident library and both optional native bindings are absent from the
online installer. The capture script builds ABI-2 with CPython 3.11 or later
and OpenMP. It uses the Python executable given to the script, or `python3`
by default. The Stata Python interface can capture and check the columns
without the bindings. ABI-2 alone provides native comparison and marker
writing, with parallel capture and comparison on a qualified host. Existing
ABI-1 installations retain their serial comparison and marker writer.

## Install / use in Stata

For a released online install from `xhdfe-xfe`, use the generated Stata
net-install site:

```stata
net install xhdfe, from("https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata") replace
net install xfepout,   from("https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata") replace
```

`xfepout` replaces the former `xfe` command. Existing standalone `xfe`
installations can be removed with `ado uninstall xfe` before installing
`xfepout`; no compatibility alias is shipped.

That site uses Stata platform-specific `g` lines for plugins, and uppercase
`G` lines for external platform runtimes, so Linux, macOS, and Windows
users receive the matching CPU plugin binary when it exists in the release.
The Windows plugins are self-contained with respect to GNU/OpenMP runtimes;
the loader does not depend on DLLs installed under Stata's `plus/l` directory.
Linux CUDA fatbin plugins are distributed as separate release assets; install
one of those bundles explicitly or build locally with `XHDFE_ENABLE_CUDA=ON`
as shown above. For a local development checkout or an unzipped release
bundle, point `net install` at the folder containing `stata.toc` and the
`.pkg` files:

```stata
net install xhdfe, from("/path/to/xhdfe/stata") replace
net install xfepout,   from("/path/to/xhdfe/stata") replace
```

Alternatively, put this full folder on your Stata `adopath`. From the root
of the source checkout, a fresh Stata session can run the public-data
upload example directly:

```stata
adopath ++ "`c(pwd)'/stata"
do stata/xhdfe_example_upload.do
```

Example (reghdfe-style):

```stata
webuse nlswork, clear
xhdfe ln_wage grade ttl_exp union, absorb(idcode ind_code occ_code year) vce(robust)
xhdfe ln_wage grade ttl_exp union, absorb(idcode ind_code occ_code year) vce(cluster idcode)
xhdfe ln_wage grade ttl_exp union, absorb(idcode ind_code occ_code year, savefe) vce(cluster idcode)
```

For the full option set (savefe/savefes, fetolerance/ferecoverymethod, caching/mobility profiles,
and GPU backend selection), see `help xhdfe` in Stata.
