{smcl}
{* *! version 2.48.0 02jan2027}{...}
{vieweralsosee "xhdfeupload" "help xhdfeupload"}{...}
{vieweralsosee "xhdfe" "help xhdfe"}{...}
{title:xhdfe, rgpu}

{p 4 4 2}Explicit ordinary least squares with numeric fixed effects and
resident FP64 columns on an NVIDIA SM90 CUDA device.{p_end}

{p 8 15 2}{cmd:xhdfe} {it:depvar} [{it:indepvars}] {ifin}{cmd:, rgpu}
[{opt absorb(varlist)} {opt vce(vcetype)} {opt nosample} {opt keepsingletons}
{opt noconstant} {opt tolerance(#)} {opt maxiter(#)} {opt optsettings(settings)}
{opt timeit}]{p_end}

{pstd}Start with {cmd:xhdfeupload varlist}. Include all response,
regressor, fixed-effect, cluster and numeric {cmd:if} columns. Use their
full names. The estimator reads the snapshot values in VRAM. It supports
numeric level fixed effects, complete cases, removal of singletons by default,
and {cmd:vce(unadjusted)}, {cmd:vce(robust)} or {cmd:vce(cluster varname)}.
The {opt noabsorb}, {opt robust}, {opt cluster(varname)}, and table-display
options {opt level(#)}, {opt noheader}, {opt notable}, {opt nofootnote},
{opt noci} and {opt nopvalues} are also available.{p_end}

{pstd}{cmd:rgpu} requires an existing resident CUDA copy, sufficient CUDA memory,
the SM90 package library and a fit that meets the comparable convergence
check. {cmd:gpubackend(cuda)} and {cmd:tolerancemode(reghdfe-comparable)} may
be written explicitly. The estimator refuses incompatible backend or mode
requests, the native CPU thread options and unsuccessful CUDA fits.
Weights, factor and time-series syntax, weighted or slope fixed effects,
multiway clustering, saved effects and residuals are unavailable on this route.{p_end}

{pstd}{opt tolerance(#)} defaults to 1e-8 and {opt maxiter(#)} to 100000.
A numerical expression, including one in quotes such as {cmd:tolerance("1/100")},
is accepted. Spaces between digits of a number, variable names and function calls
give {cmd:r(198)}.
Both require positive values. See {help xhdfeupload} for the Stata 16 or later,
Linux x86-64, Python and CUDA requirements.{p_end}

{pstd}{cmd:optsettings(parallel_read(off))} requests serial verification of
the live frame. Either native binding can compare the frame and write the
sample marker. Parallel comparison requires ABI-2, a qualified host and
a request for more than one reader. ABI-2 can capture a frame in parallel.
The later comparison has its own admission checks. The resident fit reports
its scope and observed reader count. Its
configuration and other requested settings remain available in
{cmd:e(opt_settings)} and {cmd:e(opt_setting_outcomes)}.
See {help xhdfe##runtime_settings:Runtime settings}.{p_end}

{pstd}A dedicated {cmd:gpubackend(cuda)} takes priority over a generic
{cmd:gpu_backend()} setting, whose outcome is then {cmd:overridden}.
Without a dedicated backend, an explicit {cmd:rgpu} request conflicts with
{cmd:optsettings(gpu_backend(cpu))} or {cmd:optsettings(gpu_backend(metal))}
on the same command. Session backend settings yield to an explicit {cmd:rgpu}
request. After upload, automatic selection honours the resolved backend,
including the session list and the legacy Stata global
{cmd:XHDFE_GPU_BACKEND}. It uses the conventional estimator when the
resolved backend is CPU or Metal.{p_end}

{pstd}Automatic selection accepts the usual {cmd:xhdfe} display option
{opt fvwrap(#)} with a nonnegative integer. Explicit {cmd:rgpu} does not
accept this option.{p_end}

{pstd}{cmd:if} evaluates numeric expressions on the snapshot. Use exact
column names, numeric literals, {cmd:_n}, {cmd:_N}, parentheses, arithmetic,
comparisons, Boolean operators and the functions {cmd:missing()}, {cmd:inlist()},
{cmd:inrange()}, {cmd:abs()}, {cmd:sqrt()}, {cmd:mod()}, {cmd:ceil()},
and {cmd:floor()}. {cmd:in} uses the captured observation
positions and accepts {cmd:f}, {cmd:l}, and negative offsets from the end.
All other expression syntax raises an error.{p_end}

{pstd}The snapshot stores all numeric missing codes in one representation.
{cmd:missing(x)}, {cmd:x < .}, {cmd:x >= .}, and comparisons with finite
limits keep their Stata meanings. A condition that would distinguish {cmd:.}
from {cmd:.a} through {cmd:.z} is refused when the answer depends on a code
lost in a captured column. This includes comparisons between two missing
columns and {cmd:inlist()} where missing codes affect membership. Use
{cmd:missing(x)} to select any numeric missing, or generate and capture an
indicator such as {cmd:generate byte regular_missing = (x == .)} before
{cmd:xhdfeupload}. This applies with or without {cmd:nosample}.{p_end}

{pstd}By default, the command verifies the current frame and compares the
FP64 values and order of all model and qualifier columns against the
snapshot's RAM copy before posting {cmd:e(sample)}. The optional Linux
sample-binding plugin compares and writes directly through the Stata Plugin
Interface. If the plugin is absent, the Stata Python interface performs the
same exact verification. A capture by {cmd:xhdfeupload} requires the source frame.
A positional qualifier that splits a set of otherwise indistinguishable
observations cannot post a sample marker. Recapture after a change or specify
{cmd:nosample} to fit the snapshot without accessing the current frame's values.
{cmd:nosample} leaves {cmd:e(sample)} empty.{p_end}

{pstd}After a successful fit, {cmd:xhdfe} replays the stored table. The posted
{cmd:e(b)} and {cmd:e(V)} are available for coefficient tests. An explicit
{cmd:rgpu} fit disables data-dependent postestimation, including
{cmd:predict} and {cmd:margins}. Automatic resident dispatch uses the usual
{cmd:xhdfe} postestimation programs. It supports {cmd:predict, xb} and
{cmd:predict, stdp} in the live frame. Residual-based predictions require a
residual variable, which the resident fit cannot save. Stata manages any
posted estimation sample under its usual frame and sort rules.{p_end}

{marker diagnostics}{...}
{title:Diagnostics}

{pstd}{cmd:e(gpu_backend)} is {cmd:cuda}, {cmd:e(gpu_used)} is 1, and
{cmd:e(gpu_status)} is {cmd:used}.
{cmd:e(gpu_device)} identifies the device. {cmd:e(rgpu_provider)} names the
snapshot provider and {cmd:e(rgpu_absorption_method)} identifies the method.
{cmd:e(rgpu_version)} records the package version and native kernel ABI.
{cmd:e(rgpu_wall_seconds)} covers the estimation command through posting, with
table replay outside the timer. {cmd:e(rgpu_fit_seconds)} covers model
preparation, absorption, inference, synchronisation and final aggregate readback.
{cmd:e(rgpu_sample_binding)} records {cmd:native-fp64-v1} when the ABI-1 sample
binding is active, including parallel comparison through ABI-2.
With ABI-2 alone the binding reports {cmd:native-fp64-v2}.
Without a compatible binding, serial Stata Python verification reports {cmd:sfi-fp64}.
An explicit {cmd:rgpu nosample} fit reports {cmd:none}.
{cmd:e(rgpu_sample_seconds)} sums frame comparison, automatic
qualifier evaluation when applicable, mask readback, and marker writing.
The comparison, mask, and write components are
{cmd:e(rgpu_sample_compare_seconds)}, {cmd:e(rgpu_sample_mask_seconds)}, and
{cmd:e(rgpu_sample_write_seconds)}.
{cmd:e(rgpu_sample_compare_readers)} counts the readers that actually compared
the frame with the snapshot. It is 0 when comparison is skipped and 1 for
serial verification through a native binding or Stata's Python interface.
Parallel verification applies the same exact check.
{cmd:e(rgpu_sample_read_bytes)} counts the compared Stata values in FP64 units.
{cmd:e(rgpu_sample_check_d2h_bytes)} and {cmd:e(rgpu_sample_mask_bytes)} count
VRAM verification and mask readbacks. {cmd:e(rgpu_sample_store_bytes)} counts
the final byte marker and {cmd:e(rgpu_sample_guard_bytes)} records temporary
guard bytes written during native marker validation.
{cmd:e(rgpu_input_upload_bytes)} is 0 for a resident fit. Capture and upload
are separate operations, and any automatic selection transfer is reported
in {cmd:e(rgpu_qualifier_upload_bytes)}. A single geometry slot
belongs to the upload and is reused only for the same model
columns and exact selection. {cmd:e(rgpu_geometry_cache_hit)} reports reuse.
A new capture or {cmd:xhdfeupload, clear} discards the slot.{p_end}

{pstd}{cmd:e(rgpu)} is 1 after a fit from a resident snapshot and
{cmd:e(rgpu_device_id)} is the CUDA ordinal of the device that holds it.
The certificate of the absorption is reported by its largest value over the
model columns. {cmd:e(abs_residual_rel)} is the relative residual of the
absorption, as in {help xhdfe}. {cmd:e(fe_moments_rel)} is the largest
fixed-effect moment of a partialled-out column, relative to the norm of the
original column. {cmd:e(schur_residual_rel)} is the relative residual of the
reduced system, and 0 with a single fixed effect, where none is solved.
A fit is accepted only when the three meet their limits: 8*min(tol,1e-9)
for the residual and min(tol,1e-9) for the moments, neither below 64 machine
epsilons, and min(tol,1e-11) for the reduced system.
{cmd:e(fe_moments_within_rel)} gives the same moment relative to the
partialled-out column, with 0 for a column that the fixed effects annihilate;
it is a diagnostic without a limit. {cmd:e(refinements)} is 1 when the solver
ran a second round of iterations after its first measurement, and 0 otherwise.
{cmd:e(normal_defect_rel)} is the relative defect of the normal equations
solved for the coefficients. With automatic dispatch from an active upload,
{cmd:e(rgpu_qualifier_seconds)} is the time taken to evaluate {cmd:if} and
{cmd:in} on the Stata data, and {cmd:e(rgpu_qualifier_upload_bytes)} the size
of the selection sent to the device, 0 without qualifiers.{p_end}
{pstd}
With the resident estimator invoked through {cmd:xhdfe}, the current fit
records the resident decision, accepted geometry-cache hit and observed
sample-comparison readers in {cmd:e(opt_diagnostics)}. See
{help xhdfe##optimisation_results:Optimisation diagnostics}.{p_end}
