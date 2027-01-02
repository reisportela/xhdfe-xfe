# xhdfe 2.48.0.20270102 and xfepout 1.16.2

2 January 2027 · [Validation and scope](VALIDATION_2.48.0.20270102.md)

## RAM preparation with Stata's default PLUS

On Unix, `xhdfeupload, ram` now expands a leading `~/` in the plugin path
before loading the plugin. This fixes `r(601)` when Stata finds `xhdfe.ado`
in the default PLUS. The ordinary CPU plugin provides RAM preparation.

## Installing the resident GPU components

The online installation supplies the Stata commands and the source archive.
For VRAM on Linux x86-64 with an SM90 GPU, run `xhdfegpu, resident` in
Stata/MP after installing the package. This builds the absorption library and
the ABI-2 reader, checks a synthetic fit, and creates the two files beside
`xhdfe.ado`. Start a fresh Stata session. Use `zip()` for an offline build
with the matching source archive. Existing helper files are protected from
replacement. The ordinary CPU and CUDA plugins keep their installed bytes.

The build needs a CUDA toolkit with `nvcc`, a C++ compiler with OpenMP and
CPython 3.11 or later with development headers. Stata's Python environment
needs NumPy, CuPy and matching CUDA libraries. The [installer help](../../stata/xhdfegpu.sthlp)
lists requirements and examples.

ABI-2 alone now handles native capture, frame comparison and `e(sample)`
posting. The existing ABI-1 path remains supported. A qualified Stata/MP
host can compare columns in parallel. The comparison still checks the
values and order against the snapshot. See `r(capture_threads)` after
upload and `e(rgpu_sample_compare_readers)` and `e(rgpu_sample_binding)`
after fitting.

For conventional CUDA estimation, follow the separate instructions in the
[Stata guide](../../stata/README.md). An update through the CPU net-install
site can replace a previously installed CUDA plugin. Check `xhdfegpu, status`
and restore the CUDA build for this version if needed.

The C++ estimation and inference algorithms are unchanged. The shared
package and plugin revision are dated 2 January 2027.
