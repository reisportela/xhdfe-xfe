{smcl}
{* *! version 1.16.2 02jan2027}{...}
{vieweralsosee "hdfe" "help hdfe"}{...}
{vieweralsosee "reghdfe" "help reghdfe"}{...}
{vieweralsosee "xhdfe" "help xhdfe"}{...}
{viewerjumpto "Development process" "xfepout##development"}{...}
{viewerjumpto "Syntax" "xfepout##syntax"}{...}
{viewerjumpto "Absvar Syntax" "xfepout##absvar"}{...}
{viewerjumpto "Options" "xfepout##options"}{...}
{viewerjumpto "Examples" "xfepout##examples"}{...}
{viewerjumpto "Stored results" "xfepout##results"}{...}
{title:Title}

{p2colset 5 18 20 2}{...}
{p2col :{cmd:xfepout} {hline 2}}Partial-out variables with respect to multiple levels of fixed effects via the xhdfe C++ absorption core{p_end}
{p2colreset}{...}

{pstd}{cmd:xfepout} is a separate package from {cmd:xhdfe} and ships its own plugin binary
({cmd:xfepout.plugin}). It is a partialling-out command (no coefficient table).{p_end}

{marker development}{...}
{title:Development process}

{pstd}{cmd:xfepout} shares the {help xhdfe##development:xhdfe development and validation process}.{p_end}

{marker syntax}{...}
{title:Syntax}

{pstd}Replace current dataset:

{p 8 15 2}
{cmd:xfepout}
{it:varlist}
{ifin}
{it:{weight}}
{cmd:,}
{opth abs:orb(xfepout##absvar:absvars)}
{opt clear}
[{opth keepv:ars(varlist)} {opt keepid:s}]
[{opth clusterv:ars(varlist)} {help xfepout##options:options}]
{p_end}

{pstd}Keep current dataset and add transformed variables:

{p 8 15 2}
{cmd:xfepout}
{it:varlist}
{ifin}
{it:{weight}}
{cmd:,}
{opth abs:orb(xfepout##absvar:absvars)}
{opt gen:erate(stubname)}
[{opt sample(newvarname)}]
[{opth clusterv:ars(varlist)} {help xfepout##options:options}]
{p_end}

{pstd}Show package version:

{p 8 15 2}
{cmd:xfepout, version}
{p_end}
{p 4 6 2}The version query clears the current {cmd:e()} results and stores
the version string in {cmd:e(version)}. A new partial-out call also clears
previous estimates. Its {cmd:if} condition may still use them, as in {cmd:if e(sample)}: they are
cleared once the sample is marked. A command that fails leaves {cmd:e()} empty.{p_end}

{p 4 6 2}{bf:Important:} {it:varlist} must contain existing numeric variables (no factor-variable or time-series operators in the varlist).{p_end}
{p 4 6 2}{opt absorb(absvars)} is required.{p_end}
{p 4 6 2}A value may be written in quotes, as in {cmd:absorb("id year")} or {cmd:clustervars("firm")}, and is read as without
them. A quotation mark inside a word, as in {cmd:absorb("id"#"year")}, and quotes around a number are errors. Earlier versions
refused {cmd:absorb()} in quotes and, without a message, ignored {cmd:clustervars()} and {cmd:dofadjustments()}.{p_end}
{p 4 6 2}Specify exactly one of {cmd:clear} or {cmd:generate()}. {cmd:sample()} is only allowed with
{cmd:generate()}, while {cmd:keepvars()} and {cmd:keepids} are only allowed with {cmd:clear}.{p_end}
{p 4 6 2}A command that fails after it started, for any reason and also after Break, leaves no estimates and
none of the variables it created: the {cmd:generate()} columns, {cmd:groupvar()}, {cmd:sample()} and the
identifiers kept by {cmd:keepids} are dropped. In {cmd:clear} mode the columns of {it:varlist} already replaced
are not restored.{p_end}
{p 4 6 2}{cmd:fweight}s, {cmd:aweight}s, {cmd:pweight}s, and {cmd:iweight}s are allowed; see {help weight}.{p_end}
{p 4 6 2}Negative importance weights are rejected; zero-weight rows are excluded.{p_end}

{marker absvar}{...}
{title:Absvar Syntax}

{pstd}{cmd:absorb()} and {cmd:clustervars()} accept categorical identifiers and categorical interactions
with two or more components, written with {cmd:#}/{cmd:##} (for example {cmd:a#b#c}). For reghdfe/xhdfe
compatibility, categorical-only {cmd:##} terms in {cmd:absorb()} are treated as one joint absorbed FE, not
expanded into main effects plus the interaction. In {cmd:clustervars()}, two-component {cmd:##} expands to
the two main cluster dimensions plus their interaction; {cmd:##} with more than two components is rejected
(list the cluster dimensions explicitly). {cmd:reghdfe} treats {cmd:a##b} in {cmd:vce(cluster)} as one joint
factor, like {cmd:a#b}; use {cmd:a#b} for that meaning in both commands. The grammar is intentionally narrower than {cmd:xhdfe}: these
options are for fixed-effect or cluster identifiers, not for heterogeneous slopes.{p_end}

{p 4 6 2}- Interactions are materialized with {cmd:egen group()} over all their components after the
estimation sample is defined. Plain numeric identifiers are passed directly to the plugin;
string identifiers are coded with {cmd:egen group()} before the plugin call ({cmd:xfepout} does not use the
frame-based coding of string identifiers in {helpb xhdfe}).{p_end}
{p 4 6 2}- Factor-style prefixes such as {cmd:i.}, {cmd:ib#.}, {cmd:bn.}, and {cmd:ibn.} are stripped
for compatibility before the underlying variable names are resolved.{p_end}
{p 4 6 2}- Prefix {cmd:c.} and heterogeneous-slope syntax such as {cmd:var#c.x} or {cmd:var##c.x}
are rejected. They are not interpreted as categorical identifiers in {cmd:xfepout}.{p_end}
{p 4 6 2}- {cmd:absorb()} suboptions such as {cmd:savefe} are not supported in {cmd:xfepout}.{p_end}

{marker options}{...}
{title:Options}

{dlgtab:HDFE-specific}
{phang}{opt clear} overwrite the current dataset with the kept estimation sample, replacing {it:varlist}
by its residualised version. The resulting dataset keeps the transformed variables plus absorbed/clustering
variables, weights, optional {cmd:groupvar()}, anything requested in {cmd:keepvars()}, and any
materialized FE/cluster ids requested through {cmd:keepids}.{p_end}
{phang}{opt generate(stub)} keep the current dataset and create new double-precision transformed variables
named {it:stub}{it:varname}. Each new variable is labelled {cmd:Residuals: <source label>}.{p_end}
{phang}{opt sample(newvar)} save a sample marker (1=kept, 0=dropped/outside sample). Only with
{opt generate()}; the generated variable is labelled {cmd:[XFEPOUT Sample]}.{p_end}
{phang}{opt keepvars(varlist)} in {opt clear} mode, keep additional variables in the rewritten dataset.{p_end}
{phang}{opt keepids} in {opt clear} mode, keep the materialized integer FE/cluster ids created for the
plugin (for example {cmd:__xfe_ID*__} and {cmd:__xfe_CL*__}). An existing variable with one of these names is
replaced only when an earlier {cmd:xfepout, keepids} created it (it carries the characteristic
{cmd:xfepout_keepid}) and it is not an input of the call; any other such variable is an error and is never
replaced. Without {opt keepids} the ids are temporary variables.{p_end}
{phang}{opt clustervars(varlist)} supplies cluster identifiers for absorbed-DoF
bookkeeping in {cmd:e(df_a)}. Missing cluster identifiers exclude rows from
the sample used for all transformed variables. Aliases are {opt cl()} and
{opt cluster()}.{p_end}

{dlgtab:Optimization}
{marker opt_tolerance}{...}
{phang}{opt tolerance(#)} absorber tolerance (default 1e-8; valid range (0,1)).
The selected method uses reghdfe-comparable semantics, matching the default mode
of {cmd:xhdfe}, together with the required projection-precision checks.
Ordinary three-effect CUDA projections can use a completion step at the same
tolerance.{p_end}
{phang}{opt maxiter(#)} maximum total absorption iterations (default 100000),
including any continuation within the remaining budget.{p_end}
{pmore}A failed necessary precision check after continuation returns no estimates.
Some ill-conditioned three-effect CUDA partial-out cases still refuse with multiple
workers; use {cmd:gpubackend(cpu)} for these designs.
{p_end}
{phang}{opt transform(str)} accept hdfe-style transform names: {it:kac}, {it:cim}, {it:sym}. {it:sym}
turns on symmetric sweeps; {it:kac} and {it:cim} only steer method choice when
{cmd:absorptionmethod(auto)} is in effect.{p_end}
{phang}{opt absorptionmethod(str)} backend method. Supported values are:{p_end}
{pmore}{it:auto}; {it:gauss-seidel} (aliases {it:gauss_seidel}, {it:gs});
{it:symmetric-gauss-seidel} (aliases {it:symmetric_gauss_seidel}, {it:sym},
{it:symmetric}, {it:symgs}); and {it:jacobi}.{p_end}
{pmore}{it:lsmr} (aliases {it:plain-lsmr}, {it:plain_lsmr});
{it:mlsmr} (aliases {it:modified-lsmr}, {it:modified_lsmr}, {it:within},
{it:within-additive}, {it:within_additive}); and {it:auto-mlsmr}
(aliases {it:auto_mlsmr}, {it:mlsmr-auto}, {it:mlsmr_auto}).{p_end}
{pmore}Without this option, or with {it:auto}, the backend chooses the method as {helpb xhdfe} does, provided that
{cmd:transform()} and {cmd:symmetricsweep} are omitted. With two or more fixed effects the
{help xhdfe##reduced_pcg:reduced-system tier} runs first, on the CPU or, without weights, {cmd:groupvar()} or cache
files and with at most five fixed effects, on CUDA. When it declines,
sweeps run, symmetric Gauss-Seidel (or Gauss-Seidel when {it:auto} is named and there are three or more fixed effects),
and for a {cmd:tolerance()} of at most 1e-8 they end by
the rule of the {help xhdfe##auto_retry:retry}: MLSMR on the CPU, or LSMR on CUDA (after the tier, in a weighted call with
at most five fixed effects), solves the original data again when the
sweeps stop with a relative residual above 1e-11 or pass 200 iterations, or, on CUDA, when the weights are more than
65,536 times apart, within the same {cmd:maxiter()} budget. At any tolerance
MLSMR also serves the rows of small weight that the sweeps leave unsolved, and runs from the start, on the CPU,
when the largest weight is more than 65,536 times the smallest. {cmd:e(method_used)} reports the accepted method and
{cmd:e(auto_retry_status)} what became of the sweeps.{p_end}
{pmore}Before 2.44.0 of the package, {cmd:xfepout} returned the result of the sweeps, and on weakly connected data the
regression on its variables could be more than 1e-8 in a coefficient, or 1e-7 in relative terms in a standard error,
away from {cmd:xhdfe}. Setting {cmd:XHDFE_PARTIAL_OUT_FINISH=0} before Stata starts restores that route in calls with
{cmd:compatibility(environment)}.{p_end}
{pmore}Explicit {it:lsmr} and {it:mlsmr} requests are CPU-only.{p_end}
{phang}{opt symmetricsweep} force forward/backward sweeps per iteration.{p_end}
{phang}{opt jacobirelaxation(#)} Jacobi relaxation parameter (default 0, which uses 2/(J+1), where J is the
number of FE dimensions; values above 1 are capped at 1, and negative values are refused).{p_end}
{phang}{opt keepsingletons} do not drop singleton observations.{p_end}

{dlgtab:Threading}
{phang}{opt numthreads(#)} direct OpenMP thread request (0=auto). A positive
request bypasses auto-only workload and {opt maxthreads()} heuristics and is
limited only by the logical processors/OpenMP limit visible to the process.{p_end}
{phang}{opt defaultthreads(#)} default auto-thread count when {opt numthreads(0)}.{p_end}
{phang}{opt maxthreads(#)} cap for auto-thread selection (0=no cap).{p_end}
{phang}{opt minparallelrows(#)} minimum rows before automatic parallelisation is considered.{p_end}
{phang}{opt targetrowsperthread(#)} target row budget per thread in auto-threading.
The default, 0, is automatic: one thread per 25,000 rows within the problem-size
cap (one thread below 100,000 rows, at most 8 below 250,000 and at most 16
otherwise). A positive value applies that fixed budget; 500000 restores the
automatic rule of package version 2.30.1. Setting {cmd:XHDFE_AUTO_ROWS_PER_THREAD}
to a positive integer before Stata starts replaces the 25,000 in calls with
{cmd:compatibility(environment)}.{p_end}
{phang}On Linux and macOS the automatic teams of one user's simultaneous fits
share the machine as described under {help xhdfe##opt_parallel:parallel execution}
in {help xhdfe}: an automatic team never exceeds the rule above nor falls below
that of {cmd:targetrowsperthread(500000)}, a positive {opt numthreads()} is never
reduced, and {cmd:e(thread_limit_code)} 6 reports a team lowered by the
coordination. {cmd:XHDFE_AUTO_TEAM_COORDINATION=0} before Stata starts turns it
off in calls with {cmd:compatibility(environment)}.{p_end}

{dlgtab:GPU}
{phang}{opt gpubackend(cpu|cuda|metal)} selects the backend. CUDA needs a
CUDA-enabled plugin and an available device. Metal is reserved. An explicit
non-CPU request that the requested backend cannot answer with an accepted
result returns an error: 498 when the command refuses the result, or 198 when
the backend itself refuses (an unavailable device, an absorption that does not
converge). A certified CPU restart after a CUDA attempt can
return a result with {cmd:e(gpu_used)=0}, {cmd:e(gpu_backend)=cpu},
{cmd:e(gpu_status)=cpu_restart_after_cuda}, and
{cmd:e(cuda_tail)=host-mlsmr-restart}. A CPU completion that uses the CUDA
sweeps reports {cmd:e(cuda_tail)=host-mlsmr} and retains {cmd:e(gpu_used)=1}.
See {helpb xhdfegpu} for Linux CUDA builds. Restart Stata after replacing a
plugin or changing its {cmd:adopath} entry; {cmd:discard} does not unload the
plugin.{p_end}

{dlgtab:Cache and Profile}

{pstd}
Option aliases are expanded only at the top level. Text inside an argument,
such as {cmd:"cache a(1).bin"}, keeps its original spelling.{p_end}
{phang}{opt mobilityprofile} write/update a mobility profile at the path supplied by
{cmd:mobfile()} or, if no path is supplied, at {cmd:xfepout_mobility_profile.txt}.{p_end}
{phang}{opt mobfile(path)} mobility profile path; enables profile auto mode at that path.
{cmd:mobilityfile()} and {cmd:mobilityprofilefile()} are accepted as aliases.{p_end}
{pmore}Version-2 profiles have explicit {cmd:standard} scope and FE-structure signatures. They are
method-selection hints, not transformed-data caches: the applicable signature and scope must match before
reuse. Legacy version-1 files and mismatches are safe misses. A suggested Krylov route works within
the same {opt maxiter()} budget as any other and is not replaced by the automatic choice: if it has
not converged when it reaches that limit, {cmd:xfepout} stops with error r(198) and returns no
estimates, so increase {opt maxiter()} or drop the profile. A suggested sparse solver that does not
converge gives way to the automatic choice. CPU-only method hints are not forced on CUDA runs, and
profiles are written only after convergence and certification.{p_end}
{phang}{opt absorptioncache(path)} specifies a cache of transformed variables.
{opt abscachefile()} is an alias.{p_end}
{phang}{opt abscachemode(mode)} selects {it:off}, {it:auto}, {it:read}, or {it:write}.
{opt absorptioncachemode()} is an alias. Active caching needs an explicit
cache path or a profile path from which the companion cache path is derived.
Reuse requires matching input, FE structure, weights and solver contract.
Version-6 entries written by a fit with saved effects have a distinct
signature. A version-5 entry is eligible only where its solver signature
or recorded CPU refinement identifies a writer without captured effects.
An entry written before 2.44.0 of the package by a call that names no method is not read.
{it:read} leaves the file untouched, {it:write} writes a fresh certified
result, and {it:auto} reads valid entries and can replace misses.
CUDA absorption skips reads from this cache.{p_end}
{phang}{opt fescache(path)} path for FE-structure cache payload.{p_end}
{phang}{opt festructurecache} use default FE-structure cache path relative to {cmd:xfepout.ado}.
{cmd:festructurecache()} and {cmd:festructurecachefile()} are accepted as aliases for
{cmd:fescache()}.{p_end}
{phang}{opt fecachemode(mode)} FE-structure cache mode: {it:off}, {it:auto}, {it:read}, {it:write}.
{cmd:fescachemode()} and {cmd:festructurecachemode()} are accepted as aliases.
The FE-structure cache file is trusted input, like the dataset: its digest detects accidental
corruption but does not authenticate where the file came from, and a file altered outside
{cmd:xfepout} can change the estimation sample, so keep it in a trusted folder; on a successful write,
{cmd:fescachemode(write)} rewrites a file of the previous format in the current one.{p_end}
{pmore}If a cache or profile file that was asked for, by its path or by the mode {it:write}, cannot be
written, {cmd:xfepout} displays a note; the results are not affected.{p_end}

{dlgtab:DoF}
{phang}{opt dofadjustments(list)} reghdfe-style DoF adjustments (tokens include {it:all},
{it:none}, {it:firstpair}/{it:first}, {it:pairwise}/{it:pair}, {it:clusters}/{it:cluster},
{it:continuous}/{it:cont}). {cmd:dof()} is accepted as an alias.{p_end}
{phang}{opt groupvar(newvar)} saves the connected component of each observation in the graph of the first
two absorbed effects. The components are numbered from 1, as in {helpb xhdfe} and {helpb reghdfe}; {cmd:xfepout}
through 1.15.0 ({cmd:xhdfe} package 2.45.0) numbered them from 2. With a single effect the new variable is entirely missing.
{cmd:dofadjustments()} has to include {cmd:all}, the default, {cmd:firstpair} or {cmd:pairwise}.{p_end}

{dlgtab:Compatibility}
{phang}{opt compat:ibility(stata|environment)} says where the settings of the call come from. With
{it:stata}, the default, the call ignores process environment settings for the command: only its options
count, as in {help xhdfe##runtime_settings:xhdfe}, and the environment is left as it was. With
{it:environment} the recognised {cmd:XHDFE_} variables of the process act on the call, as in versions up
to 1.14.10. The two can alternate within a session. An {cmd:xfepout.plugin} of an earlier version, still
loaded after the package was replaced, is refused with error r(498): restart Stata.{p_end}
{phang}{opt maxiterations(#)} alias for {opt maxiter(#)}.{p_end}
{phang}{opt iterate(#)}, {opt iterations(#)}, and {opt iter(#)} are aliases for {opt maxiter(#)}.{p_end}
{pmore}A single dot, as in {cmd:iterate( . )}, sets the budget to 1,000,000,000 iterations.
A space between the option name and its opening parenthesis is allowed.{p_end}
{phang}{opt a(...)}/{opt abs(...)} are aliases for {opt absorb(...)}; {opt groupv()} is an alias
for {opt groupvar()}.{p_end}
{phang}{opt nowarn} suppress singleton warning messages; transformation is unchanged.{p_end}
{phang}{opt poolsize(#)}, {opt acceleration(str)}, {opt prune} and
{opt verbose(#)} are accepted for hdfe compatibility and leave the
transformation unchanged.{p_end}
{phang}{opt timeit} print plugin wall-clock time from the ado layer.{p_end}

{marker examples}{...}
{title:Examples}

{pstd}Partial out firm and year effects, then calculate the within slopes.
Use {helpb xhdfe} when you need absorbed DoF and regression inference.{p_end}
{phang2}{cmd:. use "https://www.stata-press.com/data/r19/grunfeld.dta", clear}{p_end}
{phang2}{cmd:. xfepout invest mvalue kstock, absorb(company year) generate(within_) sample(in_fit)}{p_end}
{phang2}{cmd:. regress within_invest within_mvalue within_kstock if in_fit, noconstant}{p_end}

{marker results}{...}
{title:Stored results}

{pstd}
{cmd:xfepout} stores the following in {cmd:e()}:

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Scalars}{p_end}
{synopt:{cmd:e(df_a)}}absorbed DoF after configured adjustments{p_end}
{synopt:{cmd:e(df_a_levels)}}total FE levels before redundancy adjustments{p_end}
{synopt:{cmd:e(df_a_exact)}}exact absorbed DoF count used in reporting{p_end}
{synopt:{cmd:e(df_a_nested)}}DoF nested in clustering dimensions{p_end}
{synopt:{cmd:e(N_hdfe)}}number of absorbed FE dimensions{p_end}
{synopt:{cmd:e(N)}}kept observations after singleton handling; 0, with a note, when every observation was
dropped as a singleton{p_end}
{synopt:{cmd:e(N_full)}}candidate observations before singleton handling{p_end}
{synopt:{cmd:e(num_singletons)}}number of dropped singleton observations{p_end}
{synopt:{cmd:e(iterations)}}absorption iterations used by the backend{p_end}
{synopt:{cmd:e(converged)}}1 if converged, 0 otherwise{p_end}
{synopt:{cmd:e(threads_requested)}}raw request; 0 denotes automatic selection{p_end}
{synopt:{cmd:e(threads_effective)}}request after runtime/automatic limits{p_end}
{synopt:{cmd:e(threads_used)}}largest OpenMP team observed executing real work{p_end}
{synopt:{cmd:e(parallel_workers_active)}}largest number of workers doing useful work in one observed region{p_end}
{synopt:{cmd:e(thread_capacity)}}runtime-visible logical processor capacity{p_end}
{synopt:{cmd:e(openmp_enabled)}}1 when the plugin has OpenMP support{p_end}
{synopt:{cmd:e(thread_limit_code)}}0 none, 1 runtime capacity, 2 auto policy, 3 auto maxthreads, 4 OpenMP unavailable,
5 automatic request made inside an active OpenMP region, 6 automatic team shared with the same user's
simultaneous fits; its label is the macro {cmd:e(thread_limit_reason)}{p_end}
{synopt:{cmd:e(gpu_used)}}1 if GPU backend was effectively used, 0 if CPU path was used{p_end}
{synopt:{cmd:e(gpu_status_code)}}GPU status code: 0 not requested, or requested with no observation left to absorb
({cmd:e(gpu_status)} {cmd:empty_sample}), 1 used, 2 unavailable, 3 not converged, 4 failed, 5 CPU cache/profile
result, 9 certified CPU restart after a CUDA attempt{p_end}
{synopt:{cmd:e(gpu_attempted)}}1 if GPU absorption was attempted, 0 otherwise{p_end}
{synopt:{cmd:e(gpu_absorption_converged)}}1 if attempted GPU absorption converged, 0 if not, missing if not attempted{p_end}
{synopt:{cmd:e(gpu_absorption_iterations)}}GPU absorption iterations, missing if GPU absorption was not attempted{p_end}
{synopt:{cmd:e(cuda_tail_code)}}CUDA completion: 0 none, 1 device LSMR, 2 CPU MLSMR from CUDA-transformed data,
3 CPU MLSMR restarted from the original data (see {help xhdfe##opt_gpu:backend selection}){p_end}
{synopt:{cmd:e(method_used)}}method code: 0 auto, 1 Gauss-Seidel, 2 symmetric Gauss-Seidel,
3 Jacobi, 4 Schwarz/CG, 5 LSMR, 6 MLSMR, 7 Auto-MLSMR, 8 the reduced-system tier, 9 Krylov-PCG
(a profile-selected route). Internal direct methods can report the chosen sweep code. Codes 5 and 6 are
reported when the LSMR or MLSMR absorber produced the projection. On the CPU an {it:auto-mlsmr} request
reports 1, the Gauss-Seidel sweep it runs; 7 comes only from an absorption-cache record of an earlier
version.{p_end}
{synopt:{cmd:e(auto_retry_status_code)}}0 no sweep, or none that the retry serves, 1 below trigger, 2 retry used,
3 retry failed and the sweep returned, 4 the sweep left early and retry used; its label is the macro
{cmd:e(auto_retry_status)}{p_end}
{synopt:{cmd:e(auto_retry_primary_iterations)}}iterations of the sweep before the retry{p_end}
{synopt:{cmd:e(auto_retry_iterations)}}iterations of the retry{p_end}

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Macros}{p_end}
{synopt:{cmd:e(absvars)}}canonical FE specification used by {cmd:absorb()}{p_end}
{synopt:{cmd:e(extended_absvars)}}alias of {cmd:e(absvars)}{p_end}
{synopt:{cmd:e(absorption_method)}}reported absorption method label; see {cmd:e(method_used)}{p_end}
{synopt:{cmd:e(auto_retry_status)}}label of {cmd:e(auto_retry_status_code)}: {cmd:ineligible}, {cmd:below_trigger},
{cmd:used}, {cmd:failed}, or {cmd:left_early}{p_end}
{synopt:{cmd:e(gpu_backend_requested)}}explicit backend request, or {cmd:cuda} after a CPU restart following a CUDA attempt{p_end}
{synopt:{cmd:e(gpu_backend)}}effective backend after an explicit request or a CPU restart following a CUDA attempt{p_end}
{synopt:{cmd:e(gpu_status)}}GPU status label: {cmd:not_requested}, {cmd:used},
{cmd:backend_unavailable}, {cmd:gpu_absorption_not_converged},
{cmd:gpu_backend_failed}, {cmd:cpu_cache_or_profile_result}, {cmd:cpu_restart_after_cuda}, or
{cmd:empty_sample} (a GPU was requested and no observation was left to absorb; code 0){p_end}
{synopt:{cmd:e(cuda_tail)}}label of {cmd:e(cuda_tail_code)}: {cmd:none}, {cmd:device-lsmr},
{cmd:host-mlsmr}, or {cmd:host-mlsmr-restart}{p_end}
{synopt:{cmd:e(cuda_tail_source)}}input passed to CPU MLSMR: {cmd:cuda_sweeps} or {cmd:original_data}, for the two labelled host routes{p_end}
{synopt:{cmd:e(thread_limit_reason)}}label of {cmd:e(thread_limit_code)}{p_end}
{synopt:{cmd:e(version)}}xfepout version string{p_end}
{synopt:{cmd:e(cmd)}}{cmd:xfepout}{p_end}
{synopt:{cmd:e(cmdline)}}command line used to invoke xfepout{p_end}

{p2colreset}{...}
{p 4 6 2}{cmd:xfepout} does not post {cmd:e(b)}, {cmd:e(V)}, or {cmd:e(sample)}. It is a partialling-out
command, not a regression estimator.{p_end}
