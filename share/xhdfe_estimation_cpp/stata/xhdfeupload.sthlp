{smcl}
{* *! version 2.48.0 02jan2027}{...}
{vieweralsosee "xhdfe" "help xhdfe"}{...}
{title:xhdfeupload}

{p 4 4 2}
Capture selected numeric columns of the current Stata frame in RAM and CUDA
VRAM for repeated {help xhdfe} fits.

{title:Syntax}

{p 8 16 2}
{cmd:xhdfeupload} {it:varlist} [{cmd:,} {opt optsettings(settings)}]

{p 8 16 2}
{cmd:xhdfeupload} [{cmd:, status}]

{p 8 16 2}
{cmd:xhdfeupload, clear}

{p 8 16 2}
{cmd:xhdfeupload} {it:varlist}{cmd:, vram} {opt absorb(varlist)} {opt project(varlist)}
[{opt tolerance(#)} {opt maxiter(#)} {opt keepsingletons} {opt optsettings(settings)}]

{p 8 16 2}
{cmd:xhdfeupload, vram} [{cmd:status} | {cmd:clear}]

{p 8 16 2}
{cmd:xhdfeupload} {it:varlist}{cmd:, ram} [{opt optsettings(settings)}]

{p 8 16 2}
{cmd:xhdfeupload} {it:varlist}{cmd:, ram} {opt absorb(varlist)} {opt project(varlist)}
[{opt numthreads(#)} {opt tolerance(#)} {opt maxiter(#)} {opt keepsingletons}
{opt optsettings(settings)}]

{p 8 16 2}
{cmd:xhdfeupload, ram} [{cmd:status} | {cmd:clear}]

{title:Experimental CPU snapshot in RAM}

{p 4 4 2}
{cmd:ram} creates a separate native FP64 copy in process memory for
{help xhdfe##rcpu:xhdfe, rcpu}. No Python or CUDA is required for this
route. It preserves extended missing codes. Capturing a replacement requires
space for both snapshots until publication. Memory can be paged by the OS.
Capture does not change automatic GPU routing. The two snapshots can coexist.
{cmd:xhdfeupload, ram clear} releases the CPU snapshot and its entries.
{cmd:xhdfeupload, clear} affects the CUDA snapshot only. Use separate
{cmd:status} requests to inspect them.

{p 4 4 2}
The {cmd:ram} results are {cmd:r(active)}, {cmd:r(generation)}, {cmd:r(frame)},
{cmd:r(N)}, {cmd:r(columns)}, {cmd:r(host_bytes)}, {cmd:r(structure_bytes)},
{cmd:r(projection_bytes)}, {cmd:r(projection_cols)}, {cmd:r(capture_threads)},
{cmd:r(capture_seconds)} and {cmd:r(backend)}. The projection count includes
the outcome and all retained regressors. It is zero until a projection is
stored. With {cmd:rcpu_subsets(on)}, the retained projection may be wider
than the latest model. Bytes describe array payloads, excluding allocation
overhead and temporary workspaces. Releasing storage need not reduce RSS
immediately. A capture without {cmd:project()} starts with empty entries.

{title:Prepare a projection during RAM capture}

{p 4 4 2}
Specify {cmd:absorb()} and {cmd:project()} together. Both lists must contain
plain numeric columns in the capture. Use additive fixed effects and list
each column once within its list. The command removes the fixed effects from
each column in {cmd:project()} and certifies the result before publishing the
new snapshot. It uses the captured buffers, performs no regression and
leaves {cmd:e()} in place. If preparation fails, the previous snapshot stays
available. Use {cmd:xhdfe, rcpu optsettings(rcpu_subsets(on))} to request
these columns in any order, including on the first fit.

{p 4 4 2}
Preparation uses the rows with observed values for all projected columns
and fixed effects, followed by the usual singleton rule. Other captured
columns have no effect on this sample. Every fit marks its own sample,
including any cluster column, {cmd:if} and {cmd:in}. If the marked rows differ,
the estimator solves the requested model on its own sample. Use the same
ordered effects, {cmd:numthreads()}, tolerance, iteration limit, singleton
rule and solver settings. See {help xhdfe##rcpu:rcpu} for the conditions.

{phang2}{cmd:. sysuse auto, clear}{p_end}
{phang2}{cmd:. xhdfeupload price weight length foreign, ram absorb(foreign) project(price weight length) numthreads(4)}{p_end}
{phang2}{cmd:. xhdfe price weight length, absorb(foreign) vce(robust) rcpu numthreads(4) optsettings(rcpu_subsets(on))}{p_end}
{phang2}{cmd:. xhdfe length weight, absorb(foreign) rcpu numthreads(4) optsettings(rcpu_subsets(on))}{p_end}
{phang2}{cmd:. xhdfeupload, ram clear}{p_end}

{p 4 4 2}
{cmd:r(prepared)} is one when a prepared block is available. The following
results are also available from {cmd:xhdfeupload, ram status} and are zero
when no prepared block is present.

{synoptset 26 tabbed}{...}
{synopt:{cmd:r(project_N_full)}}marked rows before singleton removal{p_end}
{synopt:{cmd:r(project_N)}}rows retained for the projection{p_end}
{synopt:{cmd:r(project_singletons)}}rows removed as singletons{p_end}
{synopt:{cmd:r(project_iterations)}}absorption iterations{p_end}
{synopt:{cmd:r(project_certified)}}one after successful certification{p_end}
{synopt:{cmd:r(project_rel)}}relative residual of the absorption certificate{p_end}
{synopt:{cmd:r(project_method)}}absorption method code as in {cmd:e(absorption_method_used)}{p_end}
{synopt:{cmd:r(project_threads)}}maximum observed team in the core{p_end}
{synopt:{cmd:r(project_workers)}}active workers observed by the core{p_end}
{synopt:{cmd:r(project_seconds)}}elapsed time from the end of capture to the end of projection{p_end}
{synopt:{cmd:r(project_absorb_s)}}absorption time within preparation{p_end}
{synopt:{cmd:r(project_copy_bytes)}}materialised input bytes counted by the plugin{p_end}
{p 4 4 2}
Use an external Stata timer around the upload and first fit for the total
elapsed time. The preparation time excludes the initial capture and final
publication. The byte counter excludes temporary workspaces and internal
solver copies.

{marker vram}{...}
{title:Prepare a projection in CUDA VRAM}

{p 4 4 2}
The experimental {cmd:vram} route uses the CUDA snapshot. Specify
{cmd:absorb()} and {cmd:project()} together, with plain numeric columns
from the capture and no repetitions within either list. Frame aliases
are excluded from preparation. The command removes the additive fixed
effects from the entire projection list and certifies the FP64 result on
the GPU. It leaves {cmd:e()} in place and performs no regression or inference.
The first entry in {cmd:project()} can later be a regressor. For a full
sample, placing the projected columns consecutively in the capture list,
in projection order, allows direct use of the uploaded matrix.

{p 4 4 2}
Only the projection list and fixed effects determine the complete cases
before singleton removal. Include any cluster or qualifier variables in
the capture list. A cluster affects the sample only when requested in a fit.
Use {cmd:rgpu} and {cmd:optsettings(rgpu_projection_cache(on))} for reuse.
Match the ordered fixed effects, singleton policy, {cmd:tolerance()} (default
1e-8), {cmd:maxiter()} (default 100000) and solver settings. With three
effects, {cmd:rgpu_project_once(on)} selects the specialised CUDA product.
Use it in both commands or omit it in both. The preparation accepts neither
{cmd:numthreads()} nor {cmd:rgpu_project_once(verify)}.

{phang2}{cmd:. sysuse auto, clear}{p_end}
{phang2}{cmd:. xhdfeupload price weight length foreign, vram absorb(foreign) project(price weight length)}{p_end}
{phang2}{cmd:. xhdfe price weight, absorb(foreign) vce(robust) rgpu gpubackend(cuda) optsettings(rgpu_projection_cache(on))}{p_end}
{phang2}{cmd:. xhdfe length weight price, absorb(foreign) rgpu gpubackend(cuda) optsettings(rgpu_projection_cache(on))}{p_end}
{phang2}{cmd:. xhdfeupload, vram status}{p_end}
{phang2}{cmd:. xhdfeupload, vram clear}{p_end}

{p 4 4 2}
The preparation requires a working CUDA environment. Failure preserves
the earlier snapshot. Allow space for both generations and temporary
workspaces during preparation. A successful replacement or clearing the
CUDA snapshot releases its prepared block. A plain {cmd:vram} capture
without {cmd:project()} is equivalent to an ordinary CUDA capture.

{p 4 4 2}
{cmd:r(prepared)} is one for a certified block. The following results
also appear on {cmd:xhdfeupload, vram status}. Numeric preparation
fields are zero in the absence of a block.

{synoptset 26 tabbed}{...}
{synopt:{cmd:r(project_names)}}ordered projection list{p_end}
{synopt:{cmd:r(project_absorb)}}ordered fixed effects{p_end}
{synopt:{cmd:r(projection_cols)}}number of transformed columns{p_end}
{synopt:{cmd:r(projection_bytes)}}FP64 transformed matrix plus any gathered original columns{p_end}
{synopt:{cmd:r(project_copy_bytes)}}bytes of gathered originals, zero when borrowing the capture{p_end}
{synopt:{cmd:r(project_N_full)}}complete cases before singleton removal{p_end}
{synopt:{cmd:r(project_N)}}retained observations{p_end}
{synopt:{cmd:r(project_singletons)}}observations removed as singletons{p_end}
{synopt:{cmd:r(project_certified)}}one after the CUDA certificate passes{p_end}
{synopt:{cmd:r(project_rel)}}maximum relative absorption residual over the block{p_end}
{synopt:{cmd:r(project_iterations)}}maximum iteration count across solver batches{p_end}
{synopt:{cmd:r(project_once_used)}}one if the specialised product ran in the solve{p_end}
{synopt:{cmd:r(project_method)}}CUDA absorption method name{p_end}
{synopt:{cmd:r(project_seconds)}}preparation time after capture and transfer{p_end}
{synopt:{cmd:r(project_absorb_s)}}time in absorption and certification{p_end}
{p 4 4 2}
Projection bytes exclude the snapshot, masks, fixed-effect structures and
working memory. For the entire session cost, time the upload and all
requested fits together. See {help xhdfe##vram:reuse in xhdfe}.

{title:CUDA capture without ram}

{p 4 4 2}
After loading, merging, transforming, or subsetting your data in Stata,
pass the model, fixed-effect and clustering columns to {cmd:xhdfeupload}.
List each numeric column once and use a frame with at least one observation.
The command takes a double-precision copy in
observation order and transfers it to CUDA VRAM. All Stata numeric missing
values are represented as NaN in the copied columns.

{p 4 4 2}
Usual {cmd:xhdfe} fits can select the resident path when the model and frame
are compatible. Recapture after changing the data or row order when you want
to use the new state on the GPU. With a compatible CUDA environment,
{cmd:xhdfe, rgpu} can explicitly select the resident path.

{p 4 4 2}
The resident build requires Stata 16 or later on Linux x86-64, an SM90 CUDA device, Stata's Python
integration, NumPy, CuPy with its CUDA libraries, and the SM90 absorption library
{cmd:xhdfe_rgpu_absorb_sm90_v2.so} beside {cmd:xhdfeupload.ado}. The public release supplies the source of
that library, not the binary. Use {cmd:xhdfegpu, resident} to build the library
and native reader from the matching source archive, then start a fresh Stata
session. See {help xhdfegpu} for requirements. Without this
environment, {cmd:xhdfeupload} reports CPU and the same do-file continues with
ordinary {cmd:xhdfe} fits. A capture
failure returns an error and preserves any previous snapshot. Both snapshots
must fit in memory while a replacement is being captured.
If a transfer fails and CUDA cannot confirm completion of its stream,
the failed attempt can retain its buffers until a later capture confirms
completion or the Stata session ends.

{p 4 4 2}
With the OpenMP capture binding, the ordinary {cmd:xhdfeupload} syntax
automatically reads in parallel on the qualified Linux x86-64 Stata/MP 19.5
build dated 04nov2026 when rows times columns is at least 2,000,000.
The team is limited by Stata's processor setting, CPU affinity, the OpenMP
thread limit and the number of 16,384-row blocks. The capture is serial for
one available reader, smaller inputs, frame aliases, other Stata builds or
an already active OpenMP region. Set {cmd:parallel_read(off)} in
{opt optsettings()} for one upload or in the Stata session global
{cmd:XHDFE_OPTSETTINGS} for subsequent commands. The per-command setting
takes priority. See {help xhdfe##runtime_settings:Runtime settings}.
For a capture, {cmd:optsettings("parallel_read(off)")} and
{cmd:optsettings(parallel_read(off))} are equivalent. The command accepts
{cmd:optsettings()} only with a variable list. Inspection and {cmd:clear}
reject the option and leave the session settings alone.
The parallel reader requires the matching ABI-2 binding. This binding also
supports native comparison and sample posting on its own. After a successful
upload, {cmd:display r(capture_threads)} reports the number of
workers that actually read observations.

{p 4 4 2}
{cmd:xhdfeupload, status} shows the current snapshot. {cmd:xhdfeupload, clear}
releases its RAM, VRAM and cached fixed-effect structures. Each Stata
session owns its snapshot independently. The command leaves the data and
estimation results in place.

{title:Example}

{pstd}Run the commands below with the package installed or its {cmd:stata/}
directory on the ado-path. Use {cmd:net get xhdfe} from the package site to
copy the longer example {cmd:xhdfe_example_upload.do} to the Stata directory
for ancillary files. The project's source tree also includes it under
{cmd:stata/}.{p_end}

{phang2}{cmd:. sysuse auto, clear}{p_end}
{phang2}{cmd:. keep if !missing(price, weight, foreign)}{p_end}
{phang2}{cmd:. xhdfeupload price weight foreign}{p_end}
{phang2}{cmd:. xhdfe price weight, absorb(foreign) vce(robust)}{p_end}
{phang2}{cmd:. xhdfeupload, clear}{p_end}

{title:Stored results}

{p 4 4 2}
{cmd:xhdfeupload} stores the following in {cmd:r()}.

{synoptset 22 tabbed}{...}
{synopt:{cmd:r(gpu_ready)}}1 if the reported snapshot is in CUDA VRAM{p_end}
{synopt:{cmd:r(active)}}1 if a snapshot is active in this session{p_end}
{synopt:{cmd:r(N)}}number of captured observations{p_end}
{synopt:{cmd:r(columns)}}number of captured columns{p_end}
{synopt:{cmd:r(host_bytes)}}bytes in the FP64 RAM copy{p_end}
{synopt:{cmd:r(gpu_bytes)}}bytes in the FP64 VRAM copy{p_end}
{synopt:{cmd:r(capture_threads)}}workers that read rows, 1 for serial or SFI capture, 0 when no snapshot is reported{p_end}
{synopt:{cmd:r(capture_seconds)}}elapsed time to create the RAM copy{p_end}
{synopt:{cmd:r(transfer_seconds)}}elapsed time for the copy and CUDA stream synchronisation{p_end}
{synopt:{cmd:r(names)}}names of captured columns{p_end}
{synopt:{cmd:r(frame)}}name of the capture frame{p_end}
{synopt:{cmd:r(device)}}name of the CUDA device{p_end}
{synopt:{cmd:r(upload_reader)}}{cmd:native}, {cmd:sfi}, or {cmd:none}{p_end}
{synopt:{cmd:r(backend)}}{cmd:cuda} or {cmd:cpu}{p_end}
{synopt:{cmd:r(status)}}{cmd:ready}, {cmd:unavailable}, {cmd:inactive}, or {cmd:cleared}{p_end}
{synopt:{cmd:r(reason)}}reason code when inactive or unavailable{p_end}

{p 4 4 2}
Capture and transfer times apply to the published snapshot. CUDA and Python
environment checks precede these measurements. The byte counts refer to the
copied columns. An unavailable attempt reports {cmd:r(gpu_ready)=0}, zero
captured rows and bytes, and an availability reason in {cmd:r(reason)}.
If {cmd:r(active)=1} after that attempt, {cmd:xhdfeupload, status} shows the
earlier snapshot.{p_end}
