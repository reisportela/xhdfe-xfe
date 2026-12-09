{smcl}
{* *! version 2.41.0 08dec2026}{...}
{vieweralsosee "xhdfeupload" "help xhdfeupload"}{...}
{vieweralsosee "xhdfe" "help xhdfe"}{...}
{title:xhdfe, rgpu}

{p 4 4 2}Explicit ordinary least squares with numeric fixed effects and
resident FP64 columns on an NVIDIA SM90 CUDA device.{p_end}

{p 8 15 2}{cmd:xhdfe} {it:depvar} [{it:indepvars}] {ifin}{cmd:, rgpu}
[{opt absorb(varlist)} {opt vce(vcetype)} {opt nosample} {opt keepsingletons}
{opt noconstant} {opt tolerance(#)} {opt maxiter(#)} {opt timeit}]{p_end}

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
{cmd:e(b)} and {cmd:e(V)} are available for coefficient tests. Data-dependent
postestimation commands such as {cmd:predict} and {cmd:margins} are unavailable.
Stata manages any posted estimation sample under its usual frame and sort rules.{p_end}

{title:Diagnostics}

{pstd}{cmd:e(gpu_backend)} is {cmd:cuda}, {cmd:e(gpu_used)} is 1, and
{cmd:e(gpu_device)} identifies the device. {cmd:e(rgpu_provider)} names the
snapshot provider and {cmd:e(rgpu_absorption_method)} identifies the method.
{cmd:e(rgpu_version)} records the package version and native kernel ABI.
{cmd:e(rgpu_wall_seconds)} covers the estimation command through posting, with
table replay outside the timer. {cmd:e(rgpu_fit_seconds)} covers model
preparation, absorption, inference, synchronisation and final aggregate readback.
{cmd:e(rgpu_sample_binding)} records {cmd:native-fp64-v1}, {cmd:sfi-fp64},
or {cmd:none}. {cmd:e(rgpu_sample_seconds)} covers comparison, mask readback
and writing. The components are available as {cmd:e(rgpu_sample_compare_seconds)},
{cmd:e(rgpu_sample_mask_seconds)} and {cmd:e(rgpu_sample_write_seconds)}.
{cmd:e(rgpu_sample_compare_readers)} counts the threads that compared the
frame with the snapshot: on the hosts qualified for parallel Stata reads (the
test of {cmd:xhdfeupload}'s capture) a team, otherwise one, and 0 when no
comparison ran; a team's verdict is that of the serial comparison.
{cmd:e(rgpu_sample_read_bytes)} counts the compared Stata values in FP64 units.
{cmd:e(rgpu_sample_check_d2h_bytes)} and {cmd:e(rgpu_sample_mask_bytes)} count
VRAM verification and mask readbacks. {cmd:e(rgpu_sample_store_bytes)} counts
the final byte marker and {cmd:e(rgpu_sample_guard_bytes)} records temporary
guard bytes written during native marker validation.
{cmd:e(rgpu_input_upload_bytes)} counts host-to-device model-column bytes during
the fit. Capture and upload are separate operations. A single geometry slot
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
