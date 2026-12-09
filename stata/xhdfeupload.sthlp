{smcl}
{* *! version 2.41.0 08dec2026}{...}
{vieweralsosee "xhdfe" "help xhdfe"}{...}
{title:xhdfeupload}

{p 4 4 2}
Capture selected numeric columns of the current Stata frame in RAM and CUDA
VRAM for repeated {help xhdfe} fits.

{title:Syntax}

{p 8 16 2}
{cmd:xhdfeupload} {it:varlist}

{p 8 16 2}
{cmd:xhdfeupload} [{cmd:, status}]

{p 8 16 2}
{cmd:xhdfeupload, clear}

{title:Description}

{p 4 4 2}
After loading, merging, transforming, or subsetting your data in Stata,
pass the model, fixed-effect and clustering columns to {cmd:xhdfeupload}.
The command takes a double-precision copy in
observation order and transfers it to CUDA VRAM. All Stata numeric missing
values are represented as NaN in the copied columns.

{p 4 4 2}
Usual {cmd:xhdfe} fits can select the resident path when the model and frame
are compatible. Recapture after changing the data or row order when you want
to use the new state on the GPU. With a compatible CUDA environment,
{cmd:xhdfe, rgpu} can explicitly select the resident path.

{p 4 4 2}
The resident build requires Linux x86-64, an SM90 CUDA device, Stata's Python
integration, NumPy, CuPy and the packaged CUDA libraries. Without this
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
an already active OpenMP region. Set {cmd:XHDFE_PARALLEL_READ=0} in the
environment before starting Stata to select serial capture. After a
successful upload, {cmd:display r(capture_threads)} reports the number of
workers that actually read observations.

{p 4 4 2}
{cmd:xhdfeupload, status} shows the current snapshot. {cmd:xhdfeupload, clear}
releases its RAM, VRAM and cached fixed-effect structures. Each Stata
session owns its snapshot independently. The command leaves the data and
estimation results in place.

{title:Example}

{pstd}With the package installed or its {cmd:stata/} directory on the ado-path,
run {cmd:do xhdfe_example_upload.do} after obtaining that example with
{cmd:net get xhdfe}.{p_end}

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
{synopt:{cmd:r(capture_threads)}}workers that read rows for the reported snapshot, 1 for serial or SFI capture{p_end}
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
earlier snapshot.
