{smcl}
{* *! version 2.47.0 31dec2026}{...}
{vieweralsosee "[R] areg" "help areg"}{...}
{vieweralsosee "[R] xtreg" "help xtreg"}{...}
{vieweralsosee "" "--"}{...}
{vieweralsosee "reghdfe" "help reghdfe"}{...}
{vieweralsosee "ivreghdfe" "help ivreghdfe"}{...}
{vieweralsosee "ppmlhdfe" "help ppmlhdfe"}{...}
{vieweralsosee "" "--"}{...}
{vieweralsosee "xfepout" "help xfepout"}{...}
{vieweralsosee "xhdfeakm" "help xhdfeakm"}{...}
{vieweralsosee "xhdfeconnected" "help xhdfeconnected"}{...}
{vieweralsosee "xhdfegelbach" "help xhdfegelbach"}{...}
{vieweralsosee "xhdfegelbachbootstrap" "help xhdfegelbachbootstrap"}{...}
{vieweralsosee "xhdfegelbachetable" "help xhdfegelbachetable"}{...}
{vieweralsosee "xhdfegelbachcoefplot" "help xhdfegelbachcoefplot"}{...}
{vieweralsosee "CUDA plugin setup" "help xhdfegpu"}{...}
{vieweralsosee "Resident CUDA upload" "help xhdfeupload"}{...}
{vieweralsosee "Explicit resident CUDA" "help xhdfe_rgpu"}{...}
{vieweralsosee "Public-data examples" "help xhdfe_examples"}{...}
{vieweralsosee "" "--"}{...}
{viewerjumpto "Syntax" "xhdfe##syntax"}{...}
{viewerjumpto "Absorb syntax" "xhdfe##absorb"}{...}
{viewerjumpto "Description" "xhdfe##description"}{...}
{viewerjumpto "Development process" "xhdfe##development"}{...}
{viewerjumpto "Group FEs" "xhdfe##group_fes"}{...}
{viewerjumpto "Options" "xhdfe##options"}{...}
{viewerjumpto "Runtime settings" "xhdfe##runtime_settings"}{...}
{viewerjumpto "Postestimation Syntax" "xhdfe##postestimation"}{...}
{viewerjumpto "Known limitations" "xhdfe##known_limitations"}{...}
{viewerjumpto "Differences from reghdfe" "xhdfe##reghdfe_compatibility"}{...}
{viewerjumpto "Examples" "xhdfe##examples"}{...}
{viewerjumpto "Stored results" "xhdfe##results"}{...}
{viewerjumpto "Optimisation results" "xhdfe##optimisation_results"}{...}
{viewerjumpto "Authors" "xhdfe##contact"}{...}
{viewerjumpto "Acknowledgements" "xhdfe##acknowledgements"}{...}
{viewerjumpto "References" "xhdfe##references"}{...}
{title:Title}

{p2colset 5 18 20 2}{...}
{p2col :{cmd:xhdfe} {hline 2}}Linear regression with multiple fixed effects via a C++ backend{p_end}
{p2colreset}{...}

{marker syntax}{...}
{title:Syntax}

{pstd}
{bf:Least-squares regression without fixed effects:}

{p 8 15 2} {cmd:xhdfe}
{it:depvar} [{it:indepvars}]
{ifin} {it:{weight}}
[{cmd:,} {help xhdfe##options_table:options}]
{p_end}

{pstd}
{bf:Fixed effects regressions:}

{p 8 15 2} {cmd:xhdfe}
{it:depvar} [{it:indepvars}]
{ifin} {it:{weight}} {cmd:,} {opth a:bsorb(xhdfe##absorb:absvars)} [{help xhdfe##options_table:options}]{p_end}

{pstd}
{bf:Fixed effects regressions with group-level outcomes:}

{p 8 15 2} {cmd:xhdfe}
{it:depvar} [{it:indepvars}]
{ifin} {it:{weight}} {cmd:,} {opt g:roup(groupvar)} [{opth a:bsorb(xhdfe##absorb:absvars)} {help xhdfe##options_table:options}]{p_end}

{pstd}
{bf:Fixed effects regressions with group-level outcomes and individual FEs:}

{p 8 15 2} {cmd:xhdfe}
{it:depvar} [{it:indepvars}]
{ifin} {it:{weight}} {cmd:,} {opt g:roup(groupvar)} {opt i:ndividual(indvar)} [{opth a:bsorb(xhdfe##absorb:absvars)} {help xhdfe##options_table:options}]{p_end}

{pstd}
{bf:IV/2SLS with optional fixed effects:}

{p 8 15 2} {cmd:xhdfe}
{it:depvar} [{it:exogvars}] {it:endogvars}
{ifin} {it:{weight}} {cmd:,} [{opth a:bsorb(xhdfe##absorb:absvars)}]
{opt endog:enous(endogvars)} {opt instr:uments(instvars)} [{help xhdfe##options_table:options}]{p_end}

{pstd}
{bf:Show package version:}

{p 8 15 2} {cmd:xhdfe, version}{p_end}
{pstd}Displays the package version and date and stores them in {cmd:e(version)}.{p_end}

{pstd}
{bf:Show, clear or list the runtime settings:}

{p 8 15 2} {cmd:xhdfe, optsettings}{p_end}
{p 8 15 2} {cmd:xhdfe, resetoptsettings}{p_end}
{p 8 15 2} {cmd:xhdfe, listoptsettings}{p_end}
{pstd}The first shows the session list and its mode, the second clears the list, and the third lists the
setting definitions; see {help xhdfe##runtime_settings:runtime settings}.{p_end}


{marker options_table}{...}
{synoptset 22 tabbed}{...}
{synopthdr}
{synoptline}
{syntab:Standard FEs {help xhdfe##opt_absorb:[+]}}
{synopt: {opth a:bsorb(xhdfe##absorb:absvars)}}categorical fixed effects, labelled absorbs, categorical interactions, and heterogeneous slopes{p_end}
{synopt: {cmdab:a:bsorb(}{it:label}{cmd:=}{it:absvar}{cmd:)}}label an absorbed effect and use {it:label} as the saved-FE base name{p_end}
{synopt: {cmdab:a:bsorb(}{it:fe}{cmd:#c.}{it:x}{cmd:)}}absorb group-specific slopes without a level FE{p_end}
{synopt: {cmdab:a:bsorb(}{it:fe}{cmd:##c.}{it:x}{cmd:)}}absorb a level FE plus group-specific slopes{p_end}
{synopt: {cmdab:a:bsorb(}{it:...}{cmd:,} {cmd:savefe)}}save all fixed effect contributions, as {it:label} or with the {it:__hdfe*} prefix{p_end}
{synopt: {opth savefes(prefix)}}save fixed effect contributions using a prefix{p_end}
{synopt: {opt noa:bsorb}}explicitly fit without absorbed effects; ignored, with a note, when {cmd:absorb()} is specified{p_end}
{synopt : }{bf:- note:} savefe/savefes are not supported when both {cmd:group()} and {cmd:individual()} are specified{p_end}

{syntab:Group FEs {help xhdfe##opt_group_fes:[+]}}
{synopt : {opth g:roup(xhdfe##opt_groupvar:groupvar)}}categorical variable representing each group (e.g. patent_id){p_end}
{synopt : }{bf:- note:} using {cmd:group()} without {cmd:individual()} is equivalent to running the regression on 1 observation per group{p_end}
{synopt : {opth i:ndividual(xhdfe##opt_indvar:indvar)}}categorical variable representing each individual whose fixed effect will be absorbed{p_end}
{synopt : }{bf:- note:} the {cmd:individual()} option requires {cmd:group()}{p_end}
{synopt : }{bf:- note:} by default, {cmd:individual()} is appended to {cmd:absorb()} if not already listed{p_end}
{synopt : }{bf:- alias:} {cmd:i(}{it:indvar}{cmd:)} is accepted as a shorthand for {cmd:individual(}{it:indvar}{cmd:)}{p_end}
{synopt : {opth ag:gregation(xhdfe##opt_aggregation:str)}}aggregation for individual FEs
within a group: {it:mean} (default), {it:sum}; {it:avg}/{it:average} are aliases for mean{p_end}

{syntab:Model {help xhdfe##opt_model:[+]}}
{synopt : {opth vce:(xhdfe##opt_vce:vcetype)}}{it:vcetype} may be
{opt unadjusted} (default), {opt robust}, {opt cl:uster} {help fvvarlist} (multiway), or {opt dk:raay} [{it:#}]{p_end}
{synopt : {opt rob:ust}}equivalent to {cmd:vce(robust)}{p_end}
{synopt : {opth cl:uster(varlist)}}equivalent to {cmd:vce(cluster ...)};
multiway clustering allowed; supports categorical interactions with {cmd:#}
(two or more components) and two-component {cmd:##}{p_end}
{synopt : {opth res:iduals(newvar)}}save regression residuals{p_end}
{synopt : {opt res:iduals}}save regression residuals in {cmd:_reghdfe_resid}{p_end}
{synopt : {opt keep:singletons}}do not drop singleton observations{p_end}
{synopt : {opt nocon:stant}}suppress the intercept in the slope regression{p_end}
{synopt : {opt con:stant}}explicitly retain the default intercept; incompatible with {cmd:noconstant}{p_end}

{syntab:IV/2SLS {help xhdfe##opt_iv:[+]}}
{synopt : {opth endog:enous(varlist)}}endogenous regressors (subset of slopes){p_end}
{synopt : {opth instr:uments(varlist)}}instruments for IV/2SLS{p_end}
{synopt : {opt first}}display first-stage regressions and excluded-instrument tests{p_end}
{synopt : {opt ffirst}}display only the first-stage diagnostic summary{p_end}

{syntab:Degrees-of-Freedom Adjustments {help xhdfe##opt_dof:[+]}}
{synopt :{opt dof:adjustments(list)}}select absorbed-DoF adjustment rules; default is {cmd:all}{p_end}
{synopt :{opt ssc(str)}}fixest-style small-sample corrections (K/G/t.df){p_end}
{synopt :{opt statstyle(str)}}fit-statistics style: {it:reghdfe} (default) or {it:legacy} (pre-change xhdfe){p_end}
{synopt: {opth groupv:ar(newvar)}}identifier for the first mobility group{p_end}

{syntab:Optimization {help xhdfe##opt_optimization:[+]}}
{synopt :{opt tol:erance(#)}}convergence tolerance (default 1e-8), also a number or numerical expression in quotes{p_end}
{synopt :{opt tolerancemode(str)}}absorber convergence mode:
{it:reghdfe-comparable} (default since 2.7.0), {it:xhdfe-fast} (pre-2.7.0 fast trigger),
or {it:strict-residual}{p_end}
{synopt :{opt convergence(str)}}stopping criterion for iterative sweeps:
{it:auto} (default; follows {cmd:tolerancemode()}),
{it:normchange}, {it:reghdfe}, or {it:both}{p_end}
{synopt :{opt fetol:erance(#)}}fixed-effect recovery tolerance for {cmd:savefe}/{cmd:savefes} (default 1e-6){p_end}
{synopt :{opt ferecoverym:ethod(str)}}fixed-effect recovery method: {it:hybrid} (default) or {it:map}{p_end}
{synopt :{opt maxit:er(#)}}maximum absorber iterations (default 100000){p_end}
{synopt :{opt iterate(#)}}alias of {cmd:maxiter(#)} for reghdfe compatibility; so are {cmd:iter(#)} and {cmd:iterations(#)}{p_end}
{synopt :{opt iterate(.)}}use a budget of 1,000,000,000 iterations. Spaces around the dot are allowed{p_end}
{synopt :{opt absorptionm:ethod(str)}}absorption method (auto, gauss-seidel, symmetric-gauss-seidel, jacobi, schwarz,
mlsmr, lsmr, auto-mlsmr; aliases supported){p_end}
{synopt :{opt reducedpcg(on|off)}}reduced-system tier for this fit; built-in value on{p_end}
{synopt :{opt reducedpcgcuda(on|off)}}CUDA variant of the tier for this fit, on CUDA fits only;
built-in value on{p_end}
{synopt :{opt reducedpcgjoint(on|off)}}joint factor of the CPU reduced-system tier for this fit;
built-in value on{p_end}
{synopt :{opt reducedpcgsplit(on|off)}}experimental short-effect operator for the CPU tier;
built-in value off{p_end}
{synopt :{opt reducedpcgssor(on|off)}}experimental multicolour SSOR for eligible CPU fits with three absorbed effects.
Automatic selection when omitted; {cmd:off} disables it. The request lasts for one estimation only.{p_end}
{synopt :{opt checkedread(auto|on|off)}}check for missing values during the parallel read of simple numeric inputs.
The default {cmd:auto} considers whole-frame fits only.{p_end}
{synopt :{opt reducedpcgruns(on|off)}}operator by runs of consecutive periods of the CPU tier for this fit;
built-in value on{p_end}
{synopt :{opt reducedpcgdevice(on|off)}}device PCG controller of the CUDA tier for this fit;
used where eligible when omitted{p_end}
{synopt :{opt tilednormal(on|off)}}tiled normal equations of the OLS moments for this fit;
used where eligible when omitted{p_end}
{synopt :{opt slopecgaccept(on|off)}}accept the certified iterate of a stalled CUDA CG stage in the refinement of
heterogeneous slopes; built-in value on{p_end}
{synopt :{opt reducedpcgfine(auto|#)}}finer blocks of the tier's segment pass for this fit, {it:#} from 1 to 8;
built-in value auto{p_end}
{synopt :{opt slopesolver(off|schur|network|direct|auto)}}optional reduced solver for {help xhdfe##opt_slopesolver:eligible heterogeneous slopes};
default {cmd:auto}{p_end}
{synopt :{opt slopescores(on|off)}}eligible two-way cluster score reuse for the slope solver{p_end}
{synopt :{opt slopecsrowner(on|off)}}parallel sparse assembly for the slope solver{p_end}
{synopt :{opt readpretouch(on|off)}}who touches first the pages of the parallel read: {cmd:on} the calling
thread, {cmd:off} the readers; built-in value off{p_end}
{synopt :{opt sym:metricsweep}}forward + backward sweep per iteration{p_end}
{synopt :{opt jacobirel:axation(#)}}Jacobi relaxation parameter (0 = default){p_end}

{syntab:GPU {help xhdfe##opt_gpu:[+]}}
{synopt :{opt gpubackend(str)}}backend selector: {it:cpu}, {it:cuda}, or {it:metal}; errors if a requested non-CPU backend is unavailable{p_end}
{synopt :{help xhdfeupload:xhdfeupload}}capture numeric columns for automatic resident CUDA estimation{p_end}
{synopt :{help xhdfe_rgpu:rgpu}}explicitly fit an eligible model from a resident CUDA snapshot{p_end}
{synopt :{help xhdfe##rcpu:rcpu}}use a verified, session-local CPU snapshot from {cmd:xhdfeupload ..., ram} (experimental){p_end}
{synopt :{opt weightedcpuroute(on|off)}}request CPU for eligible weighted CUDA fits; default {cmd:off}{p_end}

{syntab:Parallel execution {help xhdfe##opt_parallel:[+]}}
{synopt :{opt numthr:eads(#)}}threads used by the absorber (0 = auto){p_end}
{synopt :{opt defaultthr:eads(#)}}default threads when auto-threading is enabled{p_end}
{synopt :{opt maxthr:eads(#)}}maximum threads when auto-threading is enabled{p_end}
{synopt :{opt minparallelrows(#)}}minimum rows for automatic parallel absorption{p_end}
{synopt :{opt targetrowsperthread(#)}}target rows per thread (0 = auto){p_end}

{syntab:Reporting {help xhdfe##opt_reporting:[+]}}
{synopt :{opt l:evel(#)}}set confidence level; default is {cmd:c(level)}{p_end}
{synopt :{opt noheader}}suppress the header block; forwarded to the xhdfe display layer for reghdfe compatibility{p_end}
{synopt :{opt notable}}suppress the coefficient table; header/footnote behaviour follows Stata e-class display conventions{p_end}
{synopt :{opt nofootnote}}suppress the absorbed-DoF footnote table{p_end}
{synopt :{opt noomit:ted}}hide omitted coefficients in the coefficient table{p_end}
{synopt :{opt noempty}}hide empty cells in factor-variable displays; {opt noemptycells} is a synonym{p_end}
{synopt :{opt baselevels}}show base levels in factor-variable displays{p_end}
{synopt :{opt allbaselevels}}show all base levels in factor-variable displays{p_end}
{synopt :{opt cformat(fmt)}}display format for coefficients, standard errors and confidence limits{p_end}
{synopt :{opt pformat(fmt)}}p-value display format; forwarded to {cmd:ereturn display}{p_end}
{synopt :{opt sformat(fmt)}}display format for the t or z statistic{p_end}
{synopt :{opt fvwrap(#)}}factor-variable wrapping option, a nonnegative integer{p_end}
{synopt :{opt vsquish}}compact vertical display; forwarded to {cmd:ereturn display}{p_end}
{synopt :{opt nolstretch}}disable line stretching in table display; forwarded to {cmd:ereturn display}{p_end}
{synopt :{opt nofvlab:el}}suppress factor-value labels in table display; forwarded to {cmd:ereturn display}{p_end}
{synopt :{opt coefl:egend}}show how to refer to each coefficient instead of its statistics; {opt selegend} does so for the standard errors{p_end}
{synopt :{opt noci}}hide confidence intervals in the coefficient table{p_end}
{synopt :{opt nopv:alues}}hide p-values in the coefficient table{p_end}
{synopt :{opt abbrev}, {opt noabbrev}}use Stata's default abbreviation or show full names{p_end}
{synopt :{opt citype(type)}, {opt markdown}}confidence interval type and Markdown table format{p_end}
{synopt :{opt cnsr:eport}, {opt nocnsr:eport}, {opt fullcnsr:eport}}Stata's constraint-report options{p_end}
{synopt :{opt coding}, {opt versus}, {opt compare}}Stata's factor-variable display options{p_end}
{synopt :{opt nobase:levels}, {opt noallbase:levels}}suppress the corresponding base levels{p_end}
{synopt :{opt omit:ted}, {opt empty:cells}, {opt fvlab:el}, {opt lstretch}}undo the matching {cmd:set} of the session for this display{p_end}
{synopt :{opt he:ader}, {opt tab:le}, {opt foot:note}}the default; accepted for reghdfe compatibility{p_end}
{synopt :{opt quietdisplay(on|off)}}with the output suppressed, compute the results of the coefficient table without
Stata's table machinery; default {cmd:on}{p_end}
{synopt :{opt nosample}}do not save {cmd:e(sample)}; reduces memory use but disables postestimation that requires the sample marker{p_end}
{synopt :{opt nowarn}}suppress singleton and compatibility notes; estimation is unchanged{p_end}
{synopt : }Specify {cmd:nowarn} and {cmd:nocnsreport} at most once. Double negatives such as {cmd:nonoreg} give {cmd:r(198)}{p_end}
{synopt :{opt warn}, {opt reg:ress}, {opt partial:out}}the default behaviour{p_end}

{syntab:Compatibility}
{synopt :{opt timeit}, {opt v:erbose(#)}, {opt parallel(str)}}accepted for reghdfe compatibility{p_end}
{synopt :{opt tec:hnique(str)}, {opt accel:eration(str)}, {opt tra:nsform(str)}, {opt prec:onditioner(str)}}accepted for reghdfe
compatibility, with the values that {cmd:reghdfe} takes; any other value is an error{p_end}
{synopt :{opt accel_start(#)}, {opt accel_freq(#)}}ignored integer controls, with a positive frequency{p_end}
{synopt :{opt abort(1)}, {opt miniter(0)}, {opt min_ok(1)}}accepted defaults only{p_end}
{synopt :{opt prune}, {opt fastregress}, {opt poolsize(#)}, {opt compact}}accepted for reghdfe compatibility{p_end}
{synopt :{opt version(3)}, {opt version(5)}}accepted for reghdfe compatibility; other values give {cmd:r(198)}{p_end}
{synopt :{opt reghdfecompat}}use selected {help xhdfe##reghdfe_compatibility:conventions} of {cmd:reghdfe} 6.14.1{p_end}
{synopt :{opt fvwrapon(style)}}accepted for display compatibility{p_end}

{syntab:Diagnostics {help xhdfe##opt_diagnostics:[+]}}
{synopt :{opt optsettings(specification)}}configure advanced execution settings for the current fit.
See {help xhdfe##runtime_settings:runtime settings} for the catalogue.{p_end}
{synopt :{help xhdfe##optimisation_results:optimisation results}}requested settings, accepted paths and alternatives in {cmd:e()}{p_end}
{synopt :{opt mobilityprofile}}compute mobility profile and save to {cmd:xhdfe_mobility_profile.txt}{p_end}
{synopt :{opth mobfile(filename)}}read or save mobility profile file (aliases: {cmd:mobilityfile()}, {cmd:mobilityprofilefile()}){p_end}
{synopt :{opth absorptioncache(filename)}}read or save an explicit absorption cache file{p_end}
{synopt :{opt absorptioncachemode(str)}}absorption cache mode: off, auto, read, write{p_end}
{synopt :{opt festructurecache}}build/reuse a fixed-effect structure cache in the {cmd:xhdfe.ado} directory{p_end}
{synopt :{opth fescache(filename)}}read or save a fixed-effect structure cache file
at an explicit path (aliases: {cmd:festructurecache()}, {cmd:festructurecachefile()}){p_end}
{synopt :{opt fescachemode(str)}}fixed-effect structure cache mode: off, auto, read, write{p_end}
{synopt : }{bf:- note:} when a profile file exists and matches the data, xhdfe auto-loads it to guide absorber ordering{p_end}
{synopt : }{bf:- note:} FE structure caches speed up repeated runs with the same {cmd:absorb()} structure; use {cmd:fescache()} for a fixed path{p_end}

{synoptline}
{p 4 6 2}The compatibility options in the table leave estimation unchanged.
{cmd:accel_start()} and {cmd:accel_freq()} appear in {cmd:e(opt_compat_ignored)} and in the compatibility note.
{cmd:xhdfe} requires convergence under its own stopping rule. Other values of {cmd:abort()}, {cmd:miniter()}
and {cmd:min_ok()} give an error. {cmd:iterate()} requires an integer. The programming options
{cmd:noregress}, {cmd:nopartialout}, {cmd:keepmata} and {cmd:varlist_is_touse} require the {cmd:reghdfe} Mata interface.
{cmd:version(3)} and {cmd:version(5)} appear in the compatibility note and {cmd:e(opt_compat_ignored)}.
{cmd:xhdfe, version} (without a number) reports the package version. Use {opt numthreads()} to control
in-process OpenMP parallelism.{p_end}
{p 4 6 2}The {cmd:if} condition may use the results of the previous estimation, as in {cmd:if e(sample)}: they are
cleared once the sample is marked. A command that fails leaves {cmd:e()} empty.{p_end}
{p 4 6 2}A single surviving observation after sample selection and singleton removal gives {cmd:r(2001)}.
The count uses rows before weighting, one per group with {cmd:group()}. Earlier versions allowed a fit on one row
or could return a solver error on that row with heterogeneous slopes.{p_end}
{p 4 6 2}A value may be written in quotes, as in {cmd:absorb("id year")} or {cmd:vce(cluster "firm")}, and is read as without
them, as in {helpb reghdfe}. A quotation mark inside a word, as in {cmd:absorb("id"#"year")}, and quotes around a number, as in
{cmd:level("90")}, are errors. Earlier versions gave no message and ignored {cmd:absorb()}, {cmd:vce()}, {cmd:cluster()},
{cmd:dofadjustments()}, {cmd:technique()}, {cmd:transform()}, {cmd:acceleration()}, {cmd:preconditioner()}, {cmd:parallel()}
and the display formats when their value was in quotes.{p_end}
{p 4 6 2}The dependent variable permits time-series operators. The regressors permit
{help fvvarlist:factor variables} and {help tsvarlist:time-series operators}.
Factor-variable prefixes are supported in slopes. In {cmd:absorb()}, categorical interactions with
{cmd:#}/{cmd:##} are supported, as are heterogeneous slopes of the form {cmd:fe#c.x}
(group-specific slopes) and {cmd:fe##c.x} (group intercepts plus group-specific slopes), where
{cmd:fe} may be an interaction such as {cmd:a#b}; see {help xhdfe##absorb:absorb() syntax}.
In {cmd:cluster()} and {cmd:vce(cluster ...)}, {cmd:c.x} denotes the clustering variable {cmd:x}.
Stata expands {cmd:c.x-y} and {cmd:c.(x y)} into separate dimensions, and accepts {cmd:c.c.x}.
The compound prefix {cmd:c.i.x} gives {cmd:r(198)}. Earlier versions could accept it and reject {cmd:c.(x y)}.
Categorical interactions with {cmd:#}/{cmd:##} are supported, and interactions with continuous-factor
terms such as {cmd:c.x#f} are rejected. When using {cmd:endogenous()/instruments()},
factor-variable operators in the slope list are not supported.{p_end}
{p 4 6 2}Supported weights are {cmd:aweight}, {cmd:fweight}, {cmd:pweight}, and {cmd:iweight}.
With {cmd:pweight} and no {cmd:vce()}, xhdfe defaults to robust SEs; probability weights cannot
be combined with {cmd:vce(unadjusted)}. Negative importance weights are rejected; zero-weight
rows are excluded. For unadjusted importance-weighted fits, the reported observation count and residual degrees of
freedom follow the Stata importance-weight convention. See {help xhdfe##opt_vce:weights and VCE}.{p_end}

{marker opt_gpu}{...}
{title:Backend selection}

{marker rcpu}{...}
{phang}
{cmd:rcpu} selects the CPU explicitly. In a fresh session capture the numeric
outcome, regressors, fixed effects and cluster variable once with
{help xhdfeupload:xhdfeupload varlist, ram}. The command checks the current
frame name, row count, names, storage types and FP64 values of the required
columns, in order, even outside the sample. A change requires recapture.
Stata evaluates {cmd:if} and {cmd:in} on each call. The default route is unchanged.

{phang}
This experiment supports unweighted {cmd:reghdfe-comparable} OLS with plain
numeric columns, additive fixed effects and conventional, robust or one-way
clustered inference. Use ordinary estimation for weights, IV, interactions,
slopes, group or individual models, stored effects and file caches.
Do not combine {cmd:rcpu} with {cmd:rgpu} or a non-CPU backend.

{phang}
Use {cmd:optsettings(rcpu_structure(off) rcpu_projection(off))} for columns
alone. The defaults are {cmd:rcpu_structure(on)} and {cmd:rcpu_projection(off)}.
Structure reuse requires the same ordered effects, marked rows and singleton
rule. It supplies the retained rows and FE codes for another outcome or design.
{cmd:rcpu_projection(on)} additionally requires structure reuse, identical
ordered model columns, cluster, settings and execution team. The first call
builds the entry. A hit runs OLS and inference again on the certified transform.
Settings on the command take precedence over {cmd:XHDFE_OPTSETTINGS} in Stata.

{phang}
Use {cmd:rcpu optsettings(rcpu_subsets(on))} to reuse a certified projection
for a different model. This enables structure and projection reuse. Setting
either to {cmd:off} at the same time is an error. For example, after fitting
{cmd:y x1 x2}, a fit of {cmd:x2 y} can use the stored columns if the ordered
effects, marked and retained rows, singleton rule, constant, solver settings
and team agree. The outcome and regressors must each occur once in the
stored projection. You can change the VCE or clustering variable if the
sample stays the same. Each call checks its input columns against the
capture. A different model uses the requested columns in their new order,
checks the absorption certificate again and computes fresh estimates,
inference and {cmd:e(sample)}.

{phang}
With {help xhdfeupload:xhdfeupload ..., ram absorb() project()}, you can
prepare the block before the first fit. All projected columns are eligible
as outcomes or regressors. Use {cmd:rcpu optsettings(rcpu_subsets(on))}
and the same absorption contract. A request for the entire block in the same
order uses the stored certificate and lends the transformed matrices to the
fit for reading. A subset or permutation uses the certificate checks above.
{cmd:e(rcpu_prepared_hit)} indicates use of this block. On a full ordered hit
{cmd:e(rcpu_reason)} is {cmd:projection_prepared} and {cmd:e(rcpu_borrowed)}
is one. With {cmd:residuals(newvar)} the estimator solves the model again.

{phang}
With an explicitly prepared RAM block and {cmd:rcpu_subsets(on)}, the
{cmd:hc_columns()} and {cmd:cluster_columns()} settings may be selected
at estimation time. They affect only the current covariance calculation.
They need not be supplied to {cmd:xhdfeupload}. Check {cmd:e(rcpu_prepared_hit)}
for the projection and {cmd:e(opt_setting_outcomes)} for the covariance path.
The usual checks on the sample and absorption settings still apply.

{phang}
The session keeps one projection. An explicit preparation stays available
until the next capture or {cmd:xhdfeupload, ram clear}. A miss estimates
the requested model on its own sample. The structure and projection byte
counts describe the retained block. On such a miss, the two origin
diagnostics are zero.

{phang}
Without explicit preparation, a subset hit keeps the wider projection.
If a requested column is absent from it, or the absorption contract changes,
the entire requested model is fitted and replaces the entry after successful
publication. Changing effects or the sample also rebuilds the structure.
Capture all the columns you expect to use with {cmd:xhdfeupload ..., ram}.
{cmd:e(rcpu_subsets)} records the switch. On a hit for a different model
{cmd:e(rcpu_reason)} is {cmd:projection_subset}. {cmd:e(rcpu_projection_cols)}
counts the columns retained, including the original outcome.

{phang}
Inspect {cmd:e(rcpu_route)}, {cmd:e(rcpu_reason)}, {cmd:e(rcpu_generation)},
{cmd:e(rcpu_structure_hit)} and {cmd:e(rcpu_projection_hit)}. On a projection
hit {cmd:e(iterations)} is zero. {cmd:e(rcpu_origin_iterations)} and
{cmd:e(rcpu_origin_certified)} describe the stored solve. No SSOR products
are charged for the hit. {cmd:e(reduced_pcg_cache_hit)} retains its separate
file-cache meaning. {cmd:e(rcpu_readers)} and {cmd:e(rcpu_workers)} count
active validators and materialisation workers. Phase times in seconds are
{cmd:e(rcpu_verify_s)}, {cmd:e(rcpu_materialise_s)}, {cmd:e(rcpu_prepare_s)},
{cmd:e(rcpu_absorb_s)} (includes retrieval), {cmd:e(rcpu_inference_s)} and
{cmd:e(rcpu_sample_s)}. They exclude ado overhead. Byte counters cover
validated input, materialised columns plus projection copies, and the retained
structure and transformation payloads, respectively
({cmd:e(rcpu_checked_bytes)}, {cmd:e(rcpu_copy_bytes)},
{cmd:e(rcpu_structure_bytes)}, {cmd:e(rcpu_projection_bytes)}).

{phang}
{opt gpubackend(cpu|cuda|metal)} selects the absorption backend for this fit.
With the option omitted, selection follows {cmd:optsettings(gpu_backend(...))},
the Stata global {cmd:XHDFE_GPU_BACKEND}, then the build default (normally CPU).
{help xhdfe##runtime_settings:Environment compatibility mode} can import a lower-priority setting.
CUDA requires a CUDA-enabled plugin and
a supported NVIDIA device. Metal is reserved. A required CUDA result that is
unavailable, fails, or would reuse CPU absorption returns error 498. The
certified CPU restart and the explicitly requested weighted route below
return estimates with their own status.

{phang}
Check {cmd:e(gpu_used)}, {cmd:e(gpu_backend)} and {cmd:e(gpu_status)}.
A value of 1 for {cmd:e(gpu_used)} confirms that device work contributed to
the projection. {cmd:e(cuda_tail)} identifies device LSMR ({cmd:device-lsmr}),
CPU MLSMR on the CUDA-transformed data ({cmd:host-mlsmr}), or CPU MLSMR restarted
from the original data ({cmd:host-mlsmr-restart}). A certified restart returns
{cmd:e(gpu_status)=cpu_restart_after_cuda}, {cmd:e(gpu_attempted)=1},
{cmd:e(gpu_used)=0} and {cmd:e(gpu_backend)=cpu}. These completions preserve
the requested tolerance. {cmd:e(iterations)} counts the full absorption budget
used and {cmd:e(gpu_absorption_iterations)} counts the CUDA work in either
CPU completion. {cmd:e(cuda_tail_source)} records the input to CPU MLSMR.
Earlier saved estimates with {cmd:host-mlsmr} may have either source.
{cmd:none} identifies a route with no separately labelled completion.

{phang}
Use {help xhdfeupload} after preparing the active Stata frame. The command
reports CPU and lets the do-file continue when CUDA SM90 on Linux x86-64 or
the required Python and CUDA libraries are unavailable. After
{cmd:xhdfeupload} publishes a CUDA snapshot, {cmd:xhdfe} automatically
uses it for eligible unweighted OLS with plain numeric regressors and
additive numeric fixed effects. Supported VCEs are unadjusted, robust, and
one-way numeric clustering. For qualifying {cmd:if} and {cmd:in} expressions,
the active Stata frame supplies the selection, including Stata's extended
missing-value codes. The frame identity, observation count, and the values
and order of the columns used in the specification are checked before the
resident fit.

{phang}
If the frame or specification cannot use the snapshot, {cmd:xhdfe} gives the
reason and runs its conventional estimator on the current frame. CPU and
conventional solver requests also use that route. Check {cmd:e(upload_route)}
and {cmd:e(upload_reason)} for the dispatch, and {cmd:e(gpu_used)} and
{cmd:e(gpu_backend)} for the backend actually used. A numerical or runtime
error in a resident fit is reported as an estimation error.
See {help xhdfe_rgpu##diagnostics:resident CUDA diagnostics} for the snapshot,
transfer, and timing results in {cmd:e()}.

{phang}
Automatic {cmd:nosample} still validates the active frame. To deliberately
fit the frozen snapshot without validating the active frame or posting a
sample marker, specify {cmd:rgpu nosample}. See {help xhdfe_rgpu}.

{marker vram}{...}
{title:Experimental CUDA projection in VRAM}

{p 4 4 2}
Use {help xhdfeupload##vram:xhdfeupload, vram absorb() project()} to
prepare a certified block before fitting any model. Request
{cmd:rgpu gpubackend(cuda) optsettings(rgpu_projection_cache(on))}.
For three effects, include {cmd:rgpu_project_once(on)} in both commands
when using the specialised product. This reuse requires explicit {cmd:rgpu}
with sample posting. Automatic dispatch and {cmd:rgpu nosample} use their
ordinary routes.

{p 4 4 2}
The first fit can choose any response and any ordered subset of the
prepared columns. Each fit checks the frame identity, storage types, values
and row order for the requested variables. All Stata numeric missings
share a single representation in the snapshot. Qualifiers that depend on
the identity of a missing code are subject to the restrictions in
{help xhdfe_rgpu}. A changed column in an explicit fit requires recapture.

{p 4 4 2}
The ordered effects, singleton policy, solver mode, tolerance and iteration
limit must match. The complete-case mask, including the requested cluster
and qualifiers, must agree row by row before singleton removal. A mismatch
or a model column available only in the capture triggers a fresh absorption
on the requested sample. The prepared block remains available. A missing
capture column is an error. Every fit recomputes coefficient selection,
estimates, degrees of freedom and the requested VCE on the GPU. Clustering
on an absorbed effect uses its group structure. Other clusters are encoded
on the retained rows.

{p 4 4 2}
{cmd:e(rgpu_prepared_hit)} identifies reuse of the upload projection.
{cmd:e(rgpu_projection_cache_hit)} includes both this case and reuse of
the last exact model. On a prepared hit, {cmd:e(rgpu_borrowed)} is one
when the regressors form a contiguous run in the projection list and the
fit borrows both matrices directly. Otherwise the requested regressors
are assembled in order. The response is always a view. The resident
projection byte count refers to the source block on a prepared hit.

{p 4 4 2}
{cmd:e(iterations)}, {cmd:e(gpu_absorption_iterations)} and
{cmd:e(refinements)} are zero on a prepared hit. The preparation
contributes {cmd:e(rgpu_origin_iterations)}, {cmd:e(rgpu_origin_refinements)}
and {cmd:e(rgpu_origin_once)}. The last field records use of the specialised
product at preparation time. The absorption certificate reports the maxima
over the entire certified block, which bound the corresponding diagnostics
for the selected columns. {cmd:e(normal_defect_rel)} belongs to the current
regression. See {help xhdfe_rgpu##diagnostics:resident CUDA diagnostics}.

{marker gpu_weighted_cpu_route}{...}
{phang}
{opt weightedcpuroute(on|off)} defaults to {cmd:off}. With {cmd:on}, a fit
requesting available CUDA runs on CPU if it uses weights and at least two
distinct absorbed terms in {it:reghdfe-comparable} or {it:strict-residual} mode.
This includes unit weights and the collapsed {cmd:group()} fit. Combined
{cmd:group()}/{cmd:individual()} fits and {it:xhdfe-fast} retain their own
routing. As an example of how terms are counted, {cmd:absorb(a a)} is one term
and {cmd:absorb(g##c.z)} is one combined term. The routed fit uses CPU cache
and profile rules. It reports {cmd:e(gpu_used)} = 0, {cmd:e(gpu_status_code)} =
7, {cmd:e(gpu_status)} = {cmd:weighted_cpu_route}, {cmd:e(gpu_backend)} =
{cmd:cpu} and {cmd:e(gpu_backend_requested)} = {cmd:cuda}.

{phang}
Ordinary weighted CUDA fits with two to four categorical effects and
unweighted fits with four categorical effects have a per-column FE-moment
check in Comparable and Strict modes at all supported sample sizes.
A failed check can trigger device LSMR within the remaining
{cmd:maxiter()} budget. This repair can be very slow on ill-conditioned
designs. {cmd:gpubackend(cpu) absorptionmethod(mlsmr)} selects the CPU solver.
{cmd:weightedcpuroute(on)} selects the CPU at initial dispatch for eligible
weighted fits. A simultaneous explicit CUDA request with
{cmd:absorptionmethod(mlsmr)} is rejected before that dispatch.
Ordinary unweighted three-effect Comparable fits
have their own completion path. See {help xhdfe##known_limitations:limitations}
and {help xhdfe##opt_reducedpcgcuda:reducedpcgcuda()} for the CUDA reduced-system tier.

{phang}
See {helpb xhdfegpu} for the Linux CUDA plugin requirements and build
instructions. After replacing a plugin or changing its
{cmd:adopath} entry, restart Stata; {cmd:discard} does not unload the plugin.
See {help xhdfe_examples##cuda:a CUDA example with public data}.

{marker description}{...}
{title:Description}

{pstd}
{cmd:xhdfe} estimates linear models with high-dimensional fixed effects (HDFE) using a C++ backend.
It mirrors the reporting and defaults of {cmd:reghdfe} where possible, while exposing fixest-style
small-sample corrections and ideas from pyfixest, FixedEffectModels.jl, the {it:within} solvers of Fischer
and Schroeder, and {cmd:fereg} by Schmieder (see {help xhdfe##acknowledgements:Acknowledgements}).
The command supports multiway fixed
effects, weights, robust and multiway-cluster inference, reghdfe-style singleton dropping and
DoF adjustments, and (optionally) the group()/individual() machinery.

{pstd}
Additional features include:{p_end}

{phang2}  1. A fast absorber with multiple iterative methods and multi-threading.{p_end}
{phang2}  2. Multiway clustered inference and cluster diagnostics.{p_end}
{phang2}  3. Storage of fixed-effect contributions (savefe/savefes).{p_end}
{phang2}  4. Reghdfe-style DoF logic (dofadjustments) and fixest-style SSC controls (ssc).{p_end}
{phang2}  5. Heterogeneous slopes and IV/2SLS for supported standard-FE designs.{p_end}


{marker development}{...}
{title:Development process}

{pstd}
The authors directed an AI-assisted development and validation process and
are responsible for the econometric specifications, validation criteria and
released code.{p_end}

{marker group_fes}{...}
{title:Description of individual fixed effects in group setting}

{pstd}{cmd:xhdfe} supports estimations that include individual fixed effects with group-level outcomes.
This requires long-format data where the group and individual identifiers uniquely identify observations
(e.g. "isid patent_id inventor_id").

{pstd}If {cmd:group()} is specified without {cmd:individual()}, the regression is run on one observation
per group (equivalent to collapsing to a representative row per group). In group/individual mode,
{cmd:e(sample)} and output variables are written on that representative row.
Singleton bookkeeping in this mode is done after the group-level representative-row construction, so
{cmd:e(num_singletons)} can differ from reghdfe's pre-collapse row count even when the effective estimation
sample is the same.{p_end}

{pstd}On CPU, {cmd:absorptionmethod(auto)} uses a joint matrix-free LSMR operator for the
combined standard and individual fixed effects. {cmd:absorptionmethod(lsmr)} selects that
CPU path explicitly. If an automatic LSMR solve cannot pass its independent certificate,
{cmd:auto} retries the previous sweep path from the original data; the reported method code
always identifies the result actually used. On CUDA, {cmd:auto} retains the GPU group/individual
solver and accepts it only when the authoritative certificate passes. Explicit LSMR with CUDA
is rejected because this LSMR implementation is CPU-only. Explicit {cmd:gauss-seidel} and
{cmd:symmetric-gauss-seidel} remain available; {cmd:jacobi}, {cmd:mlsmr}, and
{cmd:auto-mlsmr} are not supported in group/individual mode.{p_end}


{marker links}{...}
{title:Links to online documentation}

{p2col 8 10 10 2: -}{browse "https://github.com/reisportela/xhdfe-xfe":xhdfe repository}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/sergiocorreia/reghdfe":reghdfe repository}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/lrberge/fixest":fixest repository}{p_end}
{p2col 8 10 10 2: -}{browse "https://pyfixest.org/":pyfixest documentation}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/py-econometrics/pyfixest":pyfixest repository}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/FixedEffects/FixedEffectModels.jl":FixedEffectModels.jl repository}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/py-econometrics/within":within repository}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/py-econometrics/within-paper":Fischer and Schroeder (2026), within paper}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/johannes-schmieder/fereg":fereg repository (Johannes F. Schmieder)}{p_end}
{p2col 8 10 10 2: -}{browse "https://cepr.org/publications/dp22170":Schmieder (2026), fereg paper (CEPR DP22170)}{p_end}
{p2col 8 10 10 2: -}{browse "https://johannes-schmieder.com/papers/fereg.pdf":Schmieder (2026), fereg paper (author's copy)}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/leoliu0/fixreg":fixreg repository (Leo Liu; named fereg until December 2026)}{p_end}
{p2col 8 10 10 2: -}{browse "https://github.com/droodman/reghdfejl":reghdfejl repository}{p_end}


{marker absorb}{...}
{title:Absorb() syntax}

{synoptset 22}{...}
{synopthdr:absvar}
{synoptline}
{synopt:{it:varname}}categorical variable to be absorbed{p_end}
{synopt:{it:label}={it:varname}}label the absorbed effect and use {it:label} as the saved-FE base name{p_end}
{synopt:{it:var1#var2#...}}categorical interaction FE with two or more components; categorical-only {cmd:##} is accepted as the same joint FE{p_end}
{synopt:{it:fe#c.var}}group-specific slope without a level FE{p_end}
{synopt:{it:fe##c.var}}level FE plus group-specific slope{p_end}
{synopt:{it:fe##c.(var1 var2)}}level FE plus one group-specific slope for each variable{p_end}
{synopt:{it:fe##}{cmd:1.}{it:g}}level FE plus group-specific slope of the indicator {it:g} = 1{p_end}
{synoptline}
{p2colreset}{...}
{p 4 6 2}- Categorical interactions with two or more components are supported via {cmd:#} or {cmd:##}. For reghdfe
compatibility, categorical-only {cmd:##} terms are treated as one joint absorbed FE, not expanded into
main effects plus the interaction. Specify {cmd:var1 var2 var1#var2} explicitly if all three absorbed
components are intended.
Interaction FEs are coded after the estimation sample is defined: with {cmd:egen group()} over their
components when all of them are numeric; when a component is a string, by sorting only the identifier
columns of the estimation sample in a temporary frame, which leaves the order of the data untouched,
with {cmd:egen group()} as the fallback. Plain numeric FE identifiers are passed directly to the plugin;
string identifiers are coded by the same frame sort before the plugin call.{p_end}
{p 4 6 2}- Use {cmd:fe#c.x} for group-specific slopes only, or {cmd:fe##c.x} for a level FE plus
group-specific slopes. {it:fe} is one variable or an interaction: {cmd:a#b##c.x} gives an intercept and a slope to
each observed combination of {cmd:a} and {cmd:b}, as {cmd:ab##c.x} does after {cmd:egen ab = group(a b)}. Several
slope variables go in parentheses, {cmd:fe##c.(x z)} or {cmd:fe##(c.x c.z)}, and may carry time-series operators.
Interactions of two continuous variables, terms without a categorical component and terms that mix the two operators
({cmd:a##b#c.x}) are rejected.{p_end}
{p 4 6 2}- One or more levels of a factor can take the place of the continuous variable. {cmd:i.worker##1.treated}
absorbs a worker FE and the worker's own effect of {cmd:treated} = 1; it is {cmd:worker##c.d} with the indicator
{cmd:d = (treated == 1)}. {cmd:i(1 2 3).g} and {cmd:i(1/3).g} give one slope to each level listed.
{cmd:reghdfe} refuses this form in {cmd:absorb()}.{p_end}
{p 4 6 2}- Variable lists such as {cmd:id?} or {cmd:id1-id3} and the prefixes {cmd:i.}, {cmd:ib2.} and
{cmd:ib(last).} are accepted. The base makes no difference, as every level is absorbed.{p_end}
{p 4 6 2}- Use {it:label}={it:var} to label absorbed effects in output and saved-FE names.
For {cmd:##}, label the joint term as a single component or specify the components separately if you
explicitly include them separately.{p_end}
{p 4 6 2}- When {it:label}={it:var} is used, xhdfe saves FE contributions even without
{cmd:savefe}/{cmd:savefes}. For categorical FEs the output variable is {it:label}; for
heterogeneous slopes {it:label} is used as the base name, with {cmd:Slope1} added for slope
contributions. The generated variable names must be new, unless {cmd:absorb(..., replace)} says to replace
variables that the command does not use. To store group-coded IDs instead,
pre-create them (e.g., {cmd:egen label = group(var)}) and use that variable in {cmd:absorb()}.{p_end}
{p 4 6 2}- To save all absorbed contributions, use {cmd:absorb(..., savefe)}, for which {cmd:generate} is a
synonym, or {cmd:savefes(prefix)}. With {cmd:savefe}, labels name their effects as in {cmd:reghdfe}.
{cmd:absorb(wfe=worker firm, savefe)} saves {cmd:wfe} and {cmd:__hdfe2__}.
{cmd:savefes(prefix)} uses the prefix for all saved effects. For example,
{cmd:absorb(wfe=worker firm) savefes(out)} saves {cmd:out_wfe} and {cmd:out_firm}.{p_end}
{p 4 6 2}- Saving FE contributions is not supported when both {cmd:group()} and {cmd:individual()} are specified.{p_end}
{p 4 6 2}- Saved fixed effects are contributions, not ids; they may not be identified in all designs.{p_end}


{marker options}{...}
{title:Options}

{marker opt_absorb}{...}
{dlgtab:Standard FEs}

{phang}
{opth a:bsorb(xhdfe##absorb:absvars)} list of categorical variables representing the fixed effects to be absorbed.
This is equivalent to including an indicator/dummy for each category of each absvar.

{pmore}
Categorical interactions with two or more components can be specified with {cmd:#} or {cmd:##}; categorical-only {cmd:##}
is canonicalized to the same joint FE as {cmd:#}, matching reghdfe's absorbed-DoF presentation.
Interaction FEs are coded after the estimation sample is defined, with {cmd:egen group()} when all their
components are numeric and, when a component is a string, by sorting only the identifier columns in a
temporary frame ({cmd:egen group()} is the fallback). Plain numeric FE identifiers are passed directly to the
plugin; string identifiers are coded by the same frame sort.

{pmore}
For example, {cmd:absorb(a#b#c)} absorbs one effect for each observed joint category,
equivalent to precomputing {cmd:egen abc = group(a b c)} and using {cmd:absorb(abc)}
on the same estimation sample. {cmd:absorb(a b c)} instead absorbs three separate
additive effects; grouping them changes that model. Named effects such as
{cmd:absorb(effect=a#b#c)} are also supported.

{pmore}
Heterogeneous slopes can be specified as {cmd:fe#c.x} or {cmd:fe##c.x}. The first absorbs
group-specific slopes only; the second absorbs both the FE intercept and the group-specific slopes.
Heterogeneous slopes are supported with {cmd:group()} alone.
They are unavailable with {cmd:individual()} or with
{cmd:absorptionmethod(lsmr/mlsmr)}.
In {it:reghdfe-comparable} with heterogeneous slopes, the slope-block certificate judges a regressor omitted
as collinear with the absorbed effects in its input scale, so that its rounding residue is not a precision
target and does not cause a refusal; the estimates are those of the fit without that regressor up to the
accuracy of the mode (to rounding when both solves stop at the same iteration).
{cmd:optsettings(slope_absorbed_input_scale(off))} judges it in its absorbed scale, as every
other column.

{marker opt_slopesolver}{...}
{pmore}
{cmd:slopesolver(schur)} requests the reduced solver with a diagonal preconditioner
for eligible unweighted OLS with two ordinary fixed effects and either two slope dimensions
with the same identifiers, at least one with an intercept, or one slope with its intercept,
as in {cmd:absorb(i t f##c.z)}. {cmd:slopesolver(network)}
uses a forest preconditioner and {cmd:slopesolver(direct)} selects sparse direct
factorisation, both CPU only. On CUDA it also needs the CUDA variant of the tier,
on by default since 2.37.0 ({cmd:reducedpcgcuda(off)} turns it off). The one-slope form
takes {cmd:schur} and {cmd:direct} on the CPU only; {cmd:network} and CUDA fits leave it to the
standard absorber, with reason {cmd:single_slope_network} or {cmd:single_slope_device}. For
that form the solver follows the fit's rank decision for each slope identifier (see the
limitation on slopes nearly constant within a level): since 2.41.0 that decision is taken once
per fit and read by every step, so the solver no longer declines with reason
{cmd:single_slope_rank_mismatch}. The route requires the reduced-system tier to be on,
automatic absorption and convergence in {it:reghdfe-comparable} mode,
and no saved effects or group variable. Turn off the absorption cache,
FE-structure cache and mobility profile for these fits. An accepted solve reports method code 9 and passes the slope
certificate. A recoverable decline retains the reason and uses the standard absorber within the remaining iterations.

{pmore}
{cmd:slopesolver(auto)} starts with the standard absorber and makes at most one attempt of
{cmd:schur} when the absorber is predicted to need many more iterations. It applies to unweighted
OLS on the CPU with three fixed effects and one slope with its intercept, as in
{cmd:absorb(i t f##c.z)}, or, since 2.44.0, two slopes on the same identifiers, as in
{cmd:absorb(i t f##c.z f#c.x)}, automatic absorption and convergence in {it:reghdfe-comparable} mode,
the reduced-system tier on, and no saved effects, group variable, instruments, forced solver,
mobility profile or configured absorption or FE-structure cache; fits on the GPU are left to the
standard absorber ({cmd:auto_shape} for two slopes). Between iterations the absorber reads
u = {it:update error}/{it:tolerance} every W = lcm(12, check interval) iterations; with three
successive readings u0 >= u1 >= u2 > 1, the faster observed contraction q = min(u1/u0, u2/u1)^(1/W)
predicts h = ceil(log(u2)/-log(q)) further iterations, and the attempt starts when min(h, M-P) >= k
and at least 16 iterations remain; when both intervals are flat (q = 1) there is no prediction and
the attempt starts when M-P >= k and at least 16 iterations remain. Here k counts the
iterations of the current phase (the primary solve or a refinement stage), P those of the fit and
M = {opt maxiter()}. The attempt starts from zero on the original data with the public tolerance
and at most min(1500, M-P) iterations. Accepted after J iterations, it is published as
{cmd:slopesolver(schur)} would publish it: method code 9, {cmd:e(ic)} = J (also in
{cmd:e(slope_solver_network_iters)}), and the absorber's P iterations before the attempt in
{cmd:e(slope_solver_discarded_iters)}. Declined, whether by the solver's own checks, because a slope
absorbed without its intercept is nearly constant within a level ({cmd:nearly_constant_slope}), for
memory ({cmd:memory}) or for any other error of the solver ({cmd:network_error}), the absorber
continues from where it stopped, with the iterates, the stopping rule and the whole {opt maxiter()} budget of
{cmd:slopesolver(off)}: for example, with {cmd:maxiter(2000)}, an attempt that starts after 37
iterations and declines after 400 leaves {cmd:e(ic)} at the absorber's count and reports the 400 in
{cmd:e(slope_solver_discarded_iters)}. A fit whose trigger never fires reports status
{cmd:not_triggered} and the bits of {cmd:slopesolver(off)}, which reproduces the previous route. The
decision reads only the fit's own iterations: no environment variable, timing or machine load.

{pmore}
The option takes precedence over {cmd:optsettings(slope_solver(...))} and the
global {cmd:XHDFE_SLOPE_SOLVER}. The advanced direct, network and Schur
switches remain available when a mode has not been specified.
The built-in setting is {cmd:auto} (until 2.39.0, {cmd:off}), reported with source {cmd:builtin}; an
explicit {cmd:slopesolver(off)} disables the
route and both helpers, including when a lower-priority setting enables it.
First-stage fits keep the relevant choices recorded by the original fit.

{pmore}
{cmd:slopescores(on)} requests eligible two-way cluster score reuse when the
cluster partitions match the ordinary fixed effects. {cmd:slopecsrowner(on)} requests
parallel sparse assembly. Both default to on for an active mode set by the option,
the global or the built-in setting. Advanced controls are
{cmd:experiment_network_scores()} and {cmd:experiment_network_csr_owner()}.
Specify {cmd:off} in either helper option to disable it for this fit.
Use {cmd:optsettings(experiment_slope_trace(on))} for the optional trace.

{pmore}
On Linux, CUDA {cmd:slopesolver(schur)} opens matching cuBLAS and cuSPARSE libraries on first use
through the system loader. If a library or required symbol is unavailable, the fit stops with
{cmd:r(498)} and leaves no estimates. Make the libraries visible to the loader before restarting
Stata. The loader result is remembered until the Stata session ends. CPU fits and conventional
CUDA fits can run without these libraries.

{pmore}
Absorb entries can be labelled as {it:label}={it:var} to control FE names in output and saved-FE names;
for {cmd:##}, label the joint term as one absorb entry or specify separate components explicitly.
Labels also instruct xhdfe to store FE contributions even without {cmd:savefe}/{cmd:savefes}. For
categorical FEs the output variable is {it:label}; for heterogeneous slopes {it:label} is the base
name and xhdfe adds {cmd:Slope1} to slope contributions. Generated names must not already exist, unless
{cmd:absorb(..., replace)} is specified.
Only the labelled terms are saved: unlabelled terms in the same {cmd:absorb()} (e.g. {cmd:year} in
{cmd:absorb(year wfe=worker ffe=firm)}) are absorbed as usual but leave no variable behind.

{pmore}
{cmd:absorb(..., savefe)} saves fixed effect contributions into {it:__hdfe1__}, {it:__hdfe2__}, ...
(reghdfe-compatible naming). An effect with a label is saved under it, and the numbers count the labelled
effects as well: {cmd:absorb(wfe=worker firm, savefe)} saves {it:wfe} and {it:__hdfe2__}. Earlier versions
ignored the labels when {cmd:savefe} was specified. Two outputs with the same name give {cmd:r(110)},
even with {cmd:replace}. So does naming an effect after its own identifier, as in {cmd:absorb(id=id f, savefe)}.
This option cannot be combined with {cmd:savefes()}.
Saving FE contributions is not supported when both {cmd:group()} and {cmd:individual()} are specified.
For heterogeneous slopes, {cmd:g##c.z} saves the base FE and a {it:Slope1} variable
(for example, {it:__hdfe1__} and {it:__hdfe1__Slope1}); {cmd:g#c.z} saves only
the {it:Slope1} coefficient variable, matching reghdfe's savefe layout.
For {cmd:g##c.(x z)}, the two slope coefficients are named
{it:__hdfe1__Slope1} and {it:__hdfe1__Slope2} within the same FE block.
Repeated calls may refresh automatic FE variables created by xhdfe. After a successful {cmd:savefe},
xhdfe removes its earlier automatic columns that the new fit no longer writes. Earlier versions left them in the
data. A column belongs to xhdfe when it has the mark that xhdfe gives to the columns it creates and still has its
original name. The values are not compared, so an edited column is removed or replaced as well:
save an edited effect under a different name before using {cmd:savefe}.
Variables without the mark, copies under other names, renamed columns, inputs and sort, panel or time keys
are protected.
Models with only absorbed slopes and no constant or regressors return fit
statistics and predictions without coefficient or covariance matrices.
With {cmd:ferecoverymethod(hybrid)} (default), xhdfe accumulates FE alphas during absorption when feasible,
so savefe/savefes typically avoids a second recovery sweep. {cmd:fetolerance()} decides whether they are
accepted as captured, and is the target of the recovery that completes them otherwise. The recovery of the effects of a
term with several slopes, as in {cmd:g##c.(x z)}, can use up to twice {cmd:maxiter()} iterations.

{pmore}
Since 2.44.0, in {it:reghdfe-comparable} with {cmd:absorptionmethod(auto)}, a fit with saved effects
({cmd:savefe}, {cmd:savefes()} or labelled {cmd:absorb()} terms) goes first to the
{help xhdfe##reduced_pcg:reduced-system tier} when it meets the tier's conditions. A fit that the tier accepts has
the coefficients, covariance, standard errors, residuals and constant of the fit without saved effects. The saved
effects are those that formed its residuals, so {it:y} = {it:xb} + constant + saved effects + residuals holds to
rounding. When one more sweep would move one of these effects by more than {cmd:fetolerance()}, recovery sweeps
complete them, and the identity then holds to about that tolerance.

{pmore}
The other fits, and those the tier declines, run an effect-capturing sweep, whose exit is looser than the route
of the mode. When that sweep is certified but stopped above the floor of the mode (the Krylov parity floor,
{cmd:1e-11} at the default tolerance, the target of MLSMR and of the tier), or needed more than 200 iterations at
a {cmd:tolerance()} of at most 1e-8, the projection is computed again without capture by that route, and the
coefficients, covariance, standard errors, residuals and constant are those of that projection, the same as those
of the fit without saved effects. Since 2.44.0 a sweep on the CPU stops as soon as it is predicted to end that
way. {cmd:e(iterations)} then counts both solves, and can exceed {cmd:maxiter()}. Otherwise the sweep itself is
published. When the projection is published, the residuals are those of the accurate fit, so the identity above
holds only to the accuracy of the saved effects (see {help xhdfe##known_limitations:Known limitations}).
{cmd:optsettings(savefe_accurate_projection(off))} publishes the capturing sweep in every case.

{pmore}
Since 2.44.0 the projection of CPU fits with instruments is computed again in the same way. On the CPU, MLSMR
completes the effects of these fits, those of a sweep that stopped early or needed more than 200 iterations, and
those that 200 recovery sweeps leave short of {cmd:fetolerance()}. The identity then holds to about 1e-10 of the
range of the outcome. If that recovery fails, the fit is computed as in earlier versions.

{marker opt_savefes}{...}
{phang}
{opt savefes(prefix)} saves fixed effect contributions into new variables named
{it:prefix}{it:fevar}, falling back to {it:prefix}fe{it:#} if names are too long or already exist.
Labels in {cmd:absorb()} leave this naming rule in force.
Saving FE contributions is not supported when both {cmd:group()} and {cmd:individual()} are specified.


{marker opt_group_fes}{...}
{dlgtab:Group FEs}

{marker opt_groupvar}{...}
{phang}
{opth g:roup(xhdfe##opt_groupvar:groupvar)} categorical variable representing each group (e.g. patent_id).
If only {cmd:group()} is specified, the regression is run on one observation per group.
A string {it:groupvar} is coded by the same frame sort as string FE identifiers ({cmd:egen group()} is the
fallback); a float or double one is coded with {cmd:egen group()}.

{pmore}
With {cmd:group()} alone, the first eligible observation of each group
in data order supplies the group-level values. Each heterogeneous slope
variable must be identical across the eligible observations of its group.
A difference returns {cmd:r(198)}, including differences that are small
relative to the variable's mean. Missing slope values are excluded before
the representative is selected. This requirement is stricter than
{cmd:reghdfe}'s treatment of slope variables.
Saved effects, residuals and {cmd:e(sample)} refer to the representative
observations retained after singleton removal.

{pmore}
With {cmd:group()}, {cmd:iweight}s and {cmd:vce(unadjusted)}, {cmd:e(N_full)}
is the integer part of the sum of the weights on the first eligible observation
of each group in data order, before singleton removal. This also applies with
{cmd:individual()} and either aggregation method.

{marker opt_indvar}{...}
{phang}
{opth i:ndividual(xhdfe##opt_indvar:indvar)} categorical variable representing each individual.
If {cmd:individual()} is specified you must also call {cmd:group()}.
By default xhdfe appends {cmd:individual()} to the absorb list and places it last for estimation.
With {cmd:reghdfecompat}, include the individual explicitly in {cmd:absorb()} to absorb its effect.
{cmd:i(}{it:indvar}{cmd:)} is accepted as a shorthand for {cmd:individual(}{it:indvar}{cmd:)} for reghdfe compatibility.

{marker opt_aggregation}{...}
{phang}
{opt ag:gregation(str)} method of aggregation for individual components in group FEs.
Valid options are {cmd:mean} (default; aliases {cmd:avg}/{cmd:average}) and {cmd:sum}. Values are case-insensitive.
Any other value is an error, also without {cmd:group()}.

{phang}
{bf:Combining options:} depending on which of {cmd:absorb()}, {cmd:group()}, and {cmd:individual()} you specify:

{pmore}  1. If none is specified, xhdfe runs OLS with a constant.{p_end}
{pmore}  2. If only {cmd:absorb()} is present, xhdfe runs a standard fixed-effects regression.{p_end}
{pmore}  3. If {cmd:group()} is specified (but not {cmd:individual()}), this is equivalent to #1 or #2 with only one observation per group.{p_end}
{pmore}  4. If all are specified, this is a fixed-effects regression at the group level with individual FEs.{p_end}


{marker opt_model}{...}
{dlgtab:Model}

{marker opt_vce}{...}
{phang}
{opth vce:(xhdfe##opt_vce:vcetype)} specifies the type of standard error reported.

{pmore}
{opt un:adjusted} (aliases: {cmd:ols}, {cmd:homoskedastic}, {cmd:classical}, {cmd:conventional}) estimates conventional
standard errors (default).

{pmore}
{opt r:obust} (alias: {cmd:hc1}) estimates heteroskedasticity-consistent standard errors (HC1-style).
Inside {cmd:vce()} the aliases of {cmd:unadjusted} and {cmd:robust} must be written in full.

{pmore}
{opt cl:uster} (alias: {cmd:clustered}) {it:clustervars} estimates standard errors clustered by one or more variables.
Multiway clustering is supported by listing multiple cluster variables.

{pmore}
If multiway inclusion-exclusion produces an indefinite covariance matrix,
xhdfe applies the positive-semidefinite correction to the slope block and
preserves that corrected block when repairing the reported constant.
The constant's cross-covariances are projected onto the retained slope space;
its variance is increased only as needed to make the complete covariance
positive semidefinite. Coefficients and degrees of freedom are unchanged.
The constant's standard error and contrasts involving it can change substantially;
{cmd:statstyle(reghdfe)} does not imply equality of that repaired row with reghdfe.
The policy applies in both tolerance modes and to ordinary and grouped models.
Numerically positive IV score covariance is classified before the ill-conditioned
covariance transformation, avoiding an unnecessary repair of a valid constant.

{pmore}
Each {it:clustervar} may be a variable or a categorical interaction with two or more components
specified with {cmd:#}. Two-component {cmd:##} expands to the two main dimensions plus their
interaction; {cmd:##} with more than two components is rejected (list the cluster dimensions explicitly).
With {cmd:reghdfecompat}, {cmd:a##b} in {cmd:vce(cluster)} or {cmd:cluster()} is one joint cluster,
as in {cmd:reghdfe} 6.14.1. Use {cmd:a#b} for the joint factor in either mode.
Interaction clusters are coded after sample marking, with {cmd:egen group()} when all their components
are numeric and, when a component is a string, by sorting only the identifier columns in a temporary
frame ({cmd:egen group()} is the fallback). Plain numeric cluster identifiers are passed directly to the
plugin; string identifiers are coded by the same frame sort.

{pmore}
{cmd:robust} and {cmd:cluster()} are equivalent to {cmd:vce(robust)} and {cmd:vce(cluster ...)}; do not combine them with {cmd:vce()}.

{pmore}
{opt dk:raay} [{it:#}] computes Driscoll-Kraay standard errors using cross-sectional
score sums and the Bartlett kernel. Requires {cmd:tsset} or {cmd:xtset} with a time
variable. {it:#} is a positive integer bandwidth: {cmd:vce(dkraay 4)} includes
three lags. With {cmd:vce(dkraay)}, the bandwidth is
{it:floor(4*(T/100)^(2/9))+1}, capped at {it:T}, the number of observed periods in
the final estimation sample. An explicit bandwidth above {it:T} is also capped.

{pmore}
As in reghdfe 6.14.1, lags index chronologically ordered {it:observed} periods.
Entirely absent periods are not inserted as zero scores; this differs from a
calendar-gap HAC calculation. Unbalanced panels are supported. Missing times
are excluded, and periods removed with singletons do not enter {it:T}.
Weights enter the period score sums once; frequency weights represent literal
replication. Coefficients, absorption and FE recovery use the existing estimator.

{pmore}
Under the default {cmd:statstyle(reghdfe)}, the finite-sample multiplier is
{it:(N-1)/(N-df_m-df_a) * T/(T-1)} and inference uses
{it:min(N-df_m-df_a,T-1)} degrees of freedom; {cmd:ssc()} switches still apply.
FE nesting is evaluated against time. When FEs are nested in time, reghdfe's DK
convention omits the extra nested-constant subtraction used by cluster VCE;
thus bandwidth one equals time clustering when that subtraction is inactive.
With fewer than two periods, inference is unavailable as for one cluster.
The covariance includes the reported constant. Serial covariance is computed
on the CPU after the selected CPU or CUDA absorption.

{pmore}
For IV models with nearly collinear projected regressors, the period influences
and recovered constant retain the precision of the IV solve before the
Bartlett covariance is formed. This also covers common shifts of the regressors.

{phang}
{opth res:iduals(newvar)} saves regression residuals in a new variable.
{cmd:residuals} without parentheses is also accepted and saves residuals in {cmd:_reghdfe_resid},
matching reghdfe: an earlier {cmd:_reghdfe_resid}, and only a variable of exactly that name, is dropped when
the command starts, and the command is an error when the model uses {cmd:_reghdfe_resid}.
This is required for {cmd:predict, d}, {cmd:predict, xbd}, and {cmd:predict, dresiduals}.

{phang}
{opt keep:singletons} do not drop singleton observations. When enabled, inference may be biased;
xhdfe prints the reghdfe warning at
{browse "http://scorreia.com/reghdfe/nested_within_cluster.pdf":nested_within_cluster.pdf}.

{phang}
{opt nocon:stant} remove the intercept from the slope regression.
With {cmd:reghdfecompat} and no absorbed effects, it hides the fitted intercept instead.

{phang}
{opt con:stant} explicitly requests the default intercept treatment; do not
combine it with {cmd:noconstant}. {opt noa:bsorb} explicitly selects a model
without absorbed effects; with {cmd:absorb()} it is ignored, as in {helpb reghdfe},
and a note says so.


{marker opt_iv}{...}
{dlgtab:IV/2SLS}

{phang}
{opth endog:enous(varlist)} identifies endogenous regressors (subset of slope regressors).

{phang}
{opth instr:uments(varlist)} provides instruments for IV/2SLS.
Both {cmd:endogenous()} and {cmd:instruments()} must be specified together.
Factor-variable operators are not supported with IV, and IV is not supported in {cmd:group()} mode.

{pmore}
Redundant instrument columns are accepted when their retained span identifies the declared endogenous regressors.
An effective zero instrument span or an underidentified model returns an error.
Included exogenous regressors enter the instrument set automatically. If their
variable names also appear in {cmd:instruments()}, the extra entries are removed
before absorption on both CPU and CUDA; they do not count as excluded instruments.
Exactly proportional nonzero instruments are removed before absorption on both
CPU and CUDA, including columns with different variable names. Distinct, nearly
proportional instruments are retained. More general linear dependencies, or
those created only by absorption, can still trigger rank-deficiency errors on CUDA.

{phang}
{opt first} displays the regression of each endogenous variable on the included
exogenous regressors, excluded instruments, and absorbed fixed effects, followed
by the first-stage diagnostic summary. {opt ffirst} displays just the summary.
Both store {cmd:e(first)}, with one column per endogenous regressor and rows
{cmd:pr2}, {cmd:F}, {cmd:df}, {cmd:df_r}, and {cmd:pvalue}. The F-test jointly tests
the excluded-instrument coefficients; redundant restrictions are omitted.
With {cmd:ssc(t.df=inf)} it is a chi-squared test: {cmd:F} and {cmd:df_r} are missing, and a sixth row,
{cmd:chi2}, holds the statistic.
Partial R-squared is {it:1 - RSS_unrestricted/RSS_restricted}, where the restricted
first stage includes the exogenous controls and fixed effects only.

{pmore}
The auxiliary regressions use the final IV estimation sample, weights, fixed
effects (the same {cmd:absorb()} terms, without FE output names), covariance estimator (including
{cmd:vce(dkraay} [{it:#}]{cmd:)} with the same bandwidth), DoF/SSC settings, and
selected CPU/CUDA backend.
They run only when requested, and preserve the structural coefficients,
covariance matrix, estimation sample, and other {cmd:e()} results. These options
perform additional xhdfe regressions and therefore add computation time.
Aliases such as {cmd:absorb(firm_effect=firm)} save the structural effects only;
the auxiliary regressions leave those variables unchanged.

{pmore}
F-statistics follow the same small-sample conventions as a direct xhdfe or
reghdfe first-stage regression followed by {cmd:test}. When fixed effects are
nested within clusters, reghdfe charges an additional intercept degree of
freedom relative to ivreghdfe; the resulting F-statistics can differ by that
known finite-sample factor. With multiple endogenous regressors, these are
per-equation relevance tests, not Sanderson-Windmeijer conditional tests or
Kleibergen-Paap weak-identification statistics. They do not test instrument validity.

{pmore}
With absorbed fixed effects, the reported {cmd:_cons} is the finite
normalization mean({it:y}) - mean({it:X})*{it:b}, under zero-mean absorbed
contributions. It is normalization-dependent and is not a structural IV
parameter.


{marker opt_dof}{...}
{dlgtab:Degrees-of-Freedom Adjustments}

{phang}
{opt dof:adjustments(list)}, also accepted as {opt dof(list)}, sets the absorbed DoF adjustments.
Tokens can be combined and separated by spaces or commas. If {cmd:dofadjustments()} is omitted or contains only spaces,
the default is {cmd:all}. When supplied, only the listed tokens are enabled (reghdfe-style).
Valid tokens (case-insensitive) are {cmd:all}, {cmd:none}, {opt first:pair},
{opt pair:wise}, {opt cl:usters}, and {opt cont:inuous}; the last four may be shortened as underlined.
{cmd:all} enables the full reghdfe logic. {cmd:none} disables FE DoF correction. {cmd:firstpair}
and {cmd:pairwise} select the FE DoF method. {cmd:clusters} enables adjustments for clusters
nested within absorbed FEs. {cmd:continuous} enables reghdfe-compatible checks for redundant
continuous-interaction slopes. One further token, {cmd:exact}, is accepted only with both {cmd:group()} and
{cmd:individual()}: it computes the exact rank of the absorbed design (see
{help xhdfe##known_limitations:Known limitations}). The calculation is bounded: a design above its size limit
returns an error and no estimates, never an approximate count. Without {cmd:group()} and {cmd:individual()},
{cmd:dofadjustments(exact)} is an error.

{pmore}
A slope-only term {cmd:fe#c.x} receives no credit for being nested within a cluster; only dimensions with
an intercept do, as in {helpb reghdfe}. Until 2.39.0, when the identifier of a slope-only term was a cluster
variable, {cmd:e(df_a)} could be one too low and the clustered standard errors slightly too small; since
2.40.0 the count is that of {helpb regress} with explicit indicators and of reghdfe. When {it:x} is constant
and non-zero within every level of {it:fe}, the slopes span the levels of {it:fe}; xhdfe then follows
reghdfe's count by term, one more than the literal rank that regress reports.

{phang}
{opt ssc(str)} fixest-style small-sample corrections. Each entry is a key with its value, written
{it:key}{cmd:=}{it:value} or {it:key}{cmd:(}{it:value}{cmd:)}, in any case and with or without spaces; entries are separated by
spaces or commas, and parentheses around whole entries only group them. An unknown or repeated key, a wrong value, a value
without its key and a parenthesis that is empty or has no pair are errors. Earlier versions read {cmd:K.adj(0)} and, with
spaces, {cmd:K.adj = 0} as {cmd:K.adj} alone, that is {cmd:K.adj=1}: the zero was lost. They also ignored an unknown key.
Supported keys:{p_end}

{p2colset 7 24 27 2}{...}
{p2col:{cmd:K.adj}}(0/1/true/false/yes/no; value omitted implies 1){p_end}
{p2col:{cmd:K.fixef}}({cmd:full}|{cmd:none}|{cmd:nonnested}|{cmd:non-nested}|{cmd:non_nested};
{cmd:true}/{cmd:yes} => full, {cmd:false}/{cmd:no} => none){p_end}
{p2col:{cmd:K.exact}}(0/1/true/false/yes/no; value omitted implies 1){p_end}
{p2col:{cmd:G.adj}}(0/1/true/false/yes/no; value omitted implies 1){p_end}
{p2col:{cmd:G.df}}({cmd:min}|{cmd:conventional}|{cmd:conv}){p_end}
{p2col:{cmd:t.df}}(numeric | {cmd:min} | {cmd:conventional}){p_end}
{p2colreset}{...}

{p 4 6 2}Example: {cmd:ssc(K.adj=1 K.fixef=nonnested G.df=min)}. The default is
{cmd:K.fixef=full} with {cmd:statstyle(reghdfe)} and {cmd:K.fixef=nonnested} with
{cmd:statstyle(legacy)}.{p_end}
{p 4 6 2}{cmd:t.df=min} sets df_r to N_clust-1; {cmd:t.df=conventional} sets df_r to df_r_unadj. A positive number is used as
given, with clusters as well, and {cmd:t.df=inf} takes the critical values of the normal distribution, with {cmd:e(df_r)},
{cmd:e(F)} and {cmd:e(p)} missing. The number changes the p-values, the confidence intervals, {cmd:e(p)} and the first-stage
tests, never the standard errors. A saturated model keeps its own df_r for all these requests.
Zero and negative numbers ask for nothing. Earlier versions ignored the requested value with {cmd:iweight}s
and {cmd:vce(unadjusted)}, and with clusters under {cmd:statstyle(reghdfe)}, the default.{p_end}

{phang}
{opt statstyle(str)} selects the convention for fit statistics and small-sample scaling.
{cmd:reghdfe} (default) matches reghdfe's RMSE, adjusted R-squared, and cluster scaling.
{cmd:legacy} reproduces the pre-change xhdfe statistics.{p_end}

{phang}
{opth groupv:ar(newvar)} identifier for the first mobility group (1-based IDs). This requires at least two
absorbed intercepts and a mobility method ({cmd:all}, {cmd:firstpair} or {cmd:pairwise} in {cmd:dofadjustments()}).
Pure slopes and the effect in {cmd:individual()} are excluded. A shared intercept such as that in
{cmd:g##c.(z w)} counts once. With fewer than two eligible intercepts or no mobility method, xhdfe issues a note
and leaves the variable uncreated, as in {helpb reghdfe}. Earlier versions could create a variable full of missing values.


{marker opt_optimization}{...}
{dlgtab:Optimization}

{phang}
{opth tol:erance(#)} specifies the tolerance criterion for convergence; default is {cmd:tolerance(1e-8)}.
{cmd:tolerance("1e-10")} is read as {cmd:tolerance(1e-10)}. A numerical expression such as
{cmd:tolerance(1/100)} is evaluated once and its value is passed to the estimator and any first-stage fits.
The quoted form {cmd:tolerance("1/100")} has the same effect. Spaces around
operators are allowed, as in {cmd:tolerance(1 / 100)}. Spaces between digits
of one number, variable names and function calls give {cmd:r(198)}.

{phang}
{opt tolerancemode(str)} selects the absorber convergence mode.
{cmd:tolerancemode(reghdfe-comparable)} is the default since version 2.7.0: the accelerated absorber
stops when one full sweep moves the working data by less than {cmd:tolerance()} in relative norm —
the same meaning {helpb reghdfe} attaches to its tolerance — so coefficients match reghdfe at the
same nominal tolerance (down to the conditioning of the problem). Ordinary no-slope LSMR/MLSMR
paths use {cmd:min(effective tolerance,1e-11)} in comparable and strict-residual modes; requested
tolerances already at or below {cmd:1e-11} are unchanged. The {help xhdfe##reduced_pcg:reduced-system tier}
uses a confirmed acceptance-quantity target of {cmd:1e-12} when the requested tolerance is at least
{cmd:1.25e-12}; smaller requested tolerances retain its former stopping rule. Comparable CUDA {cmd:auto}
uses device LSMR on sparse ordinary unweighted two-FE graphs, with the same Krylov floor
and ordinary degrees of freedom. MAP/sweep, fast, group()/individual() and heterogeneous-slope routes, and the
effect-capturing sweep of savefe, retain their established stopping rules (a savefe fit can publish instead the
projection by the route of the mode; see {help xhdfe##opt_absorb:absorb()}).
Since 2.38.0, in {cmd:reghdfe-comparable} fits the collinearity check of the clustered path accumulates its
moments in fixed local arrays with the same expressions, which can matter only for a regressor at the boundary
of the check; the coefficients, {cmd:e(V)}, the fit statistics and {cmd:xhdfe-fast} fits are unchanged.
{cmd:optsettings(collinearity_fixed(off))} restores the former
accumulation. {cmd:optsettings(fit_stats_chunked(on))} sums the fit statistics in fixed blocks of rows on
the thread team instead (diagnostic, off by default: the last bits of {cmd:e(r2)} and {cmd:e(r2_within)} can
then differ).
Since 2.40.0, unweighted {cmd:reghdfe-comparable} fits with nine to 64 regressors, an explicit
{opt numthreads()} and no intercept column take the normal equations that this check formed instead of
forming them again; a one-way clustered covariance with nine to 64 regressors sums its scores on the thread
team, in observation order; and in large unweighted fits the mobility groups of a single pair of effects are
counted on the thread team. The coefficients, {cmd:e(V)} and the fit statistics are unchanged.
{cmd:tolerancemode(xhdfe-fast)} restores the pre-2.7.0 stopping rule: typically ~1.5-3x fewer
absorber iterations than the comparable rule on the same route, with an effective precision that is
data-dependent and can be looser than the nominal tolerance on ill-conditioned (e.g. sparse bipartite)
designs — appropriate for exploration and for speed benchmarking (state the mode when citing timings).
For combined {cmd:group()}/{cmd:individual()} CUDA fits, xhdfe nevertheless applies an internal
{cmd:min(tolerance(),1e-12)} floor before certification; fast mode never authorizes a materially
inaccurate early GS stop there.
{cmd:tolerancemode(strict-residual)} is a heavier audit mode: it treats a final absolute check as
authoritative, may use additional iterations up to {cmd:maxiter()}, and reports non-convergence if that check
is not met. On the CPU the check is the largest absolute group mean of the absorbed outcome and of every
absorbed regressor for sweep methods, for fits with both {cmd:group()} and {cmd:individual()}, and for
ordinary LSMR or MLSMR projections without saved effects. In the latter case, a failed absolute check can trigger one
continuation in the same solver within the remaining {cmd:maxiter()} budget. Cached projections
are also checked. For the sparse direct and Krylov-PCG solvers, the solver's stopping rule and the
relative certificate apply.
An ordinary categorical CUDA fit checks the largest absolute group mean of the residuals it delivers,
using the fit's weights. With instruments it reads the structural residuals. With {cmd:savefe}
it reads the reconstruction from the saved effects. An unweighted fit in the automatic Comparable-based
Strict route can continue from its projected state. Other ordinary CUDA fits can take one device LSMR
projection on the original columns when the absolute check fails. Both continuations use the remaining
{cmd:maxiter()} budget. An eligible fit with {cmd:weightedcpuroute(on)} uses the CPU's strict fit.
Fits with both {cmd:group()} and {cmd:individual()} use their grouped-absorption checks.
The check of the delivered residuals is absolute, in the units of the dependent variable. When the residuals are
so large in those units that the tolerance is within a few units of roundoff of them (observed on one synthetic
panel, with {cmd:tolerance(1e-8)}, from residuals of about 2e7 to 4e7), the check may be unattainable in double
precision: the fit can then use iterations up to {cmd:maxiter()} and reports non-convergence, in some runs well
before that limit, and close to that point the same fit can be accepted in one run and refused in the next.
Rescale the dependent variable, raise {cmd:tolerance()}, or use {cmd:tolerancemode(reghdfe-comparable)}, whose
criteria are relative.
The mode used is returned in {cmd:e(tolerance_mode)}.
When ordinary no-slope LSMR/MLSMR runs, {cmd:e(krylov_internal_tolerance)} records
that internal value. {cmd:e(krylov_max_final_backward_error)},
{cmd:e(krylov_max_condition)}, and
{cmd:e(krylov_max_cond_backerr)} are deterministic maxima
over the outcome/design right-hand sides; the condition value is the maximum
running estimate observed by each solve before RHS aggregation. All four are
zero on non-Krylov paths. A nonfinite/DBL_MAX diagnostic is returned as Stata
missing rather than as a finite-looking extreme value.
The separate Krylov-PCG path is not covered by this parity floor and continues
to report zeros in these fields. No additional PCG work target is imposed.
The {help xhdfe##reduced_pcg:reduced-system tier} is a different conjugate-gradient solver with the
stopping rule described below; it leaves these four fields at zero itself.

{phang}
Independently of the stopping mode, xhdfe verifies the returned within transform against the
normal equations. {cmd:e(abs_residual)} is the largest absolute
{cmd:||D' W v_tilde||_2} across the outcome and transformed design columns;
{cmd:e(abs_residual_rel)} is the largest scale-normalized residual
{cmd:||D' W v_tilde||_2 / (||D' W||_F ||v||_2)}, where {cmd:v} is the
corresponding original, pre-absorption right-hand side.
{cmd:e(precision_certified)} is one when this explicit check is finite and no larger than the
documented numerical certificate limit. These diagnostics are computed after CPU, GPU, and
cache-backed absorption. For ordinary heterogeneous slopes, the authoritative certificate is
instead scale-invariant and undiluted: every ordinary-FE intercept and slope block is checked
separately against every transformed {it:y}/{it:X} right-hand side. It records the maximum
Frobenius-scaled, RMS diagonal-scaled, and worst-group moment in
{cmd:e(slope_block_residual_rel)} and the component diagnostics listed below; the legacy
{cmd:e(abs_residual_rel)} remains unchanged for compatibility. In the combined
{cmd:group()}/{cmd:individual()} path the explicit
certificate additionally checks the canonical preconditioned operator {cmd:A=W^(1/2) D C}, using
weighted residuals, moments {cmd:C D' W r}, and a Frobenius norm over active normalized columns.
Each right-hand side must pass either the consistent-system residual ratio
{cmd:||W^(1/2)r||/||W^(1/2)b||} or the least-squares optimality ratio
{cmd:||C D' W r||/(||A||_F ||W^(1/2)r||)}.
The public residual diagnostics above retain their established scale for compatibility, while
{cmd:e(precision_certified)} requires the canonical gate. Additional full sweeps are counted in
{cmd:e(iterations)}, and {cmd:e(converged)} is one only when {cmd:e(precision_certified)} is also
one. Heterogeneous-slope Auto/Auto-MLSMR requests whose first sweep solution misses the new gate
restart from the original {it:y}/{it:X} with the same GS/SGS method at bounded tighter internal tolerances; the public requested
{cmd:tolerance()} does not change, all iterations are cumulative, and exhaustion fails closed.
Explicit {cmd:convergence()} choices keep their stopping rule and receive the honest certificate
without adaptive continuation. Slope-free absorption is unchanged.

{phang}
Estimation returns error 498 if absorption lacks convergence or fails the
required precision checks. Unsuccessful recovery of explicitly saved effects
also returns error 498. Errors in {cmd:level()}, the confidence interval type of a requested table or
incompatible display options are checked before output variables are prepared. Such a refusal preserves
the earlier columns. A command that fails after it started, for any reason and also after Break,
leaves no estimates and no output variable: the residuals, the {cmd:groupvar()} variable and the saved
effects and slopes ({cmd:savefe}, {cmd:savefes()}, labelled {cmd:absorb()} terms) that the call created or
emptied are dropped.

{phang}
Comparable mode can select conjugate gradients or a Krylov solver for
poorly connected multiway FE graphs. The accepted route and convergence
diagnostics are available under {help xhdfe##results:stored results}.

{phang}
{opt convergence(str)} selects the stopping criterion for iterative sweeps in ordinary and
heterogeneous-slope absorption. Direct and Krylov solvers use their own stopping tests.
{cmd:auto} (default) follows {cmd:tolerancemode()}: under
{it:reghdfe-comparable} the slope absorber stops on the reghdfe-style update criterion at the nominal
{cmd:tolerance()}, and under {it:xhdfe-fast} it uses the historical norm-change trigger. For Auto
requests in {it:reghdfe-comparable}, this trigger produces a candidate only: the independent
per-block certificate governs acceptance and may add visible same-method continuation sweeps.
In {it:xhdfe-fast}, the historical aggregate residual certificate governs acceptance; block checks
and block-driven continuation are skipped, including with an explicit {cmd:convergence()} rule.
An aggregate failure can still trigger same-method refinement or refusal.
The estimator, public tolerance and numerical failure guards are retained. Fast mode can therefore
return less accurate absorption than comparable mode on difficult slope designs.
{cmd:tolerancemode(strict-residual)} is not supported with heterogeneous slopes and exits with an
error before estimation; use {cmd:tolerancemode(reghdfe-comparable)} or {cmd:tolerancemode(xhdfe-fast)}
for those designs. Within supported tolerance modes, explicit values override the auto mapping:
{cmd:normchange} stops on the relative change in transformed-vector norms; {cmd:reghdfe} uses the
reghdfe-style vector update criterion based on the maximum weighted mean relative difference between
successive transformed {it:y}/{it:X} columns; {cmd:both} requires both criteria.
Aliases are {cmd:norm}, {cmd:norm_change}, {cmd:current} and {cmd:xhdfe} for
{cmd:normchange}; {cmd:vector}, {cmd:vectors}, {cmd:reghdfe-style} and
{cmd:reghdfe_style} for {cmd:reghdfe}.

{phang}
{opth fetol:erance(#)} specifies the tolerance criterion for fixed-effect recovery (savefe); default is {cmd:fetolerance(1e-6)}.
This tolerance is separate from {cmd:tolerance()}. Effects captured during absorption are accepted when one more
sweep would move none of them by more than this amount; otherwise the recovery runs until that holds.
It bounds the maximum absolute update in recovered effects, whereas the
absorption tolerance uses its selected convergence criterion. Their numeric
values therefore do not define interchangeable accuracy requirements.

{phang}
{opth ferecoverymethod(str)} selects the fixed-effect recovery strategy. Valid values are
{cmd:map} and {cmd:hybrid} (default). {cmd:hybrid} can reuse effects captured during absorption
or start the recovery from them, with MAP sweeps or with MLSMR (see {help xhdfe##opt_absorb:absorb()}).
{cmd:map} starts recovery sweeps on the partial residual.

{phang}
{opth maxit:er(#)} specifies the maximum number of absorber iterations; default is {cmd:maxiter(100000)}.
{cmd:iterate(#)} is accepted as a reghdfe-compatible alias for {cmd:maxiter(#)}. The
{help xhdfe##reduced_pcg:reduced-system tier} runs at most {cmd:min(maxiter(),1500)} iterations.
The ordinary fallback after a declined tier attempt receives its full budget. Discarded steps of the
{help xhdfe##reduced_pcg_cuda:hybrid CUDA attempt} count towards the fit's {cmd:maxiter()} budget.
Outside the shared budgets described here and under each route, {cmd:maxiter()} bounds each absorption
rather than the whole fit, so {cmd:e(iterations)} can exceed {cmd:maxiter()} when a fit runs more than one.
The recovery of the saved effects of several slopes on the same identifiers, or of a slope and the separate effect
of its identifier, can take twice {cmd:maxiter()}; {cmd:e(fe_recovery_iterations)} counts them all.

{phang}
{opt absorptionm:ethod(str)} sets the absorption method. Valid values (case-insensitive) are
{cmd:auto}; {cmd:gauss-seidel/gauss_seidel/gs};
{cmd:symmetric/sym/symgs/symmetric-gauss-seidel/symmetric_gauss_seidel};
{cmd:jacobi};
{cmd:schwarz}/{cmd:pcg}/{cmd:schwarz-pcg};
{cmd:mlsmr}/{cmd:modified-lsmr}/{cmd:modified_lsmr}/{cmd:within}/{cmd:within-additive}/{cmd:within_additive};
{cmd:lsmr}/{cmd:plain-lsmr}/{cmd:plain_lsmr}; and
{cmd:auto-mlsmr}/{cmd:auto_mlsmr}/{cmd:mlsmr-auto}/{cmd:mlsmr_auto}.
Explicit LSMR/MLSMR requests use matrix-free Krylov absorbers and are CPU-only.
{cmd:auto} first uses the probe-based auto-MLSMR selector on eligible CPU, standard-FE designs with up to three
fixed-effect dimensions. It promotes
slow-converging large designs to {cmd:mlsmr}; otherwise it resolves to a sweep fallback ({cmd:gauss-seidel} by
default, {cmd:symmetric-gauss-seidel} only with {cmd:symmetricsweep}). This avoids a second survey by the
Schwarz/Jacobi-PCG gate after the selector has already chosen a sweep. That second CPU gate runs its probe only
when the absorbed identifiers satisfy 0 <= id and max(id)+1 <= 2N (N the observations of the fit). With the
default settings, where the selector above runs (up to three fixed effects, or four with at most 2,000,000
observations) it decides before that gate. Under {cmd:tolerancemode(xhdfe-fast)},
MLSMR promotion is limited to large, many-RHS, multi-way moderate-rho designs. Designs with four or more fixed
effects stay on the full-data gate/sweep path so the 200k-sample probe cannot over-promote large, well-connected
many-way graphs (raise the cap with {cmd:optsettings(auto_mlsmr_default_max_fes(#))}; {cmd:absorptionmethod(auto-mlsmr)}
is uncapped). Comparable CUDA {cmd:auto} selects device LSMR for ordinary unweighted
two-FE graphs identified by the existing low group-occupancy detector; it reports {cmd:lsmr}
as the method used. Fast, explicit methods/convergence and heterogeneous-slope paths, and the effect-capturing
sweep of savefe, retain their primary routing (a savefe fit can publish instead the projection by the route of
the mode; see {help xhdfe##opt_absorb:absorb()}). A broken ordinary Comparable CG recurrence
restarts with device LSMR within the remaining iteration budget.
Combined {cmd:group()}/{cmd:individual()} fits use their dedicated routing:
joint LSMR for CPU {cmd:auto}, the existing certified solver for CUDA {cmd:auto}, and an optional
certified sweep fallback if automatic CPU LSMR cannot be accepted. Disable MLSMR gate
promotions with {cmd:optsettings(mlsmr_auto_gate(off))}. {cmd:absorptionmethod(mlsmr)} forces MLSMR; {cmd:auto-mlsmr}
runs the same probe-based selector explicitly. For standard FE designs,
{cmd:mlsmr}/{cmd:lsmr}/{cmd:auto-mlsmr} do not support {cmd:savefe} or heterogeneous slopes.
In group/individual mode only plain {cmd:lsmr} is supported, and only on CPU; explicit
{cmd:mlsmr}/{cmd:auto-mlsmr}/{cmd:jacobi}/{cmd:schwarz} requests are rejected.
{cmd:absorptionmethod(schwarz)} runs the additive-Schwarz preconditioned conjugate-gradient absorber
({cmd:e(absorption_method_used)} = 4). It is CPU-only and requires at least two absorbed fixed effects, no
weights, no saved fixed effects ({cmd:savefe}, {cmd:savefes()} or labelled {cmd:absorb()} terms), no
heterogeneous slopes and at most 16 absorbed columns counting the dependent variable (the constant and the
instruments count when they are absorbed); a forced Krylov route ({cmd:optsettings(use_krylov(on))}) conflicts
with it. Outside these conditions, or when the absorber does not converge, the request is an error and leaves
no estimates; use {cmd:absorptionmethod(auto)} instead. {cmd:auto} can try the same absorber by itself.
{cmd:e(absorption_method_used)} is 4 when, and only when, the Schwarz absorber produced the published projection
(a projection read from an absorption-cache record written by 2.42.0 or earlier reports the code stored with it).
When {cmd:auto} abandons an attempt, the fit reports the route that completed it: its code when it has one (6 after
an MLSMR repair, for example), otherwise the code of the sweep selected for the fit.
{cmd:reduced-pcg} (8) and {cmd:krylov-pcg} (9) are reported, never requested.
{cmd:gs}/{cmd:gauss_seidel}, {cmd:sym}/{cmd:symgs}/{cmd:symmetric}/{cmd:symmetric_gauss_seidel},
{cmd:pcg}/{cmd:schwarz-pcg},
{cmd:plain-lsmr}/{cmd:plain_lsmr}, {cmd:modified-lsmr}/{cmd:modified_lsmr}/{cmd:within}/{cmd:within-additive}/{cmd:within_additive},
and {cmd:auto_mlsmr}/{cmd:mlsmr-auto}/{cmd:mlsmr_auto} are aliases for the corresponding methods above.

{marker auto_retry}{...}
{pmore}
{it:MLSMR retry}. In {it:reghdfe-comparable}, a CPU sweep chosen by {cmd:absorptionmethod(auto)} can pass the
precision certificate with a verified relative residual ({cmd:e(abs_residual_rel)}) above 1e-11, or below it
after more than 200 iterations, when the residual says little about the error. In a weighted fit the residual is
also computed with each level counted by its number of observations instead of its weight, and the larger of the
two values decides: a few weights far above the others would hide the error of the remaining levels. MLSMR then
solves the original data again, and its result is published if it converges and passes the same certificate;
otherwise the sweep's result stands. When the sweep's own progress predicts a final residual above that level,
MLSMR starts before the sweep ends. In a weighted fit the sweep goes on until the residual is at most 1e-11,
instead of giving way to MLSMR, when that is expected to take less work. When the largest weight in the sample is
more than 65,536 times the smallest, a fit that the reduced-system tier below does not serve makes no sweep: MLSMR
solves the data from the start, to a residual of 1e-14.
{cmd:e(auto_retry_status)} reports which of these happened. Since 2.44.0
the retry serves fits with instruments, fits with {cmd:groupvar()}, any number of absorbed fixed effects with or
without weights, and every {cmd:tolerance()} of at most 1e-8. Earlier versions published the sweep for several of
them, and on weakly connected data their coefficients could be more than 1e-8, or their standard errors more
than 1e-7 in relative terms, away from those of the same fit at {cmd:tolerance(1e-12)}. A fit with
{cmd:groupvar()} now takes the same route as without it, and one with {cmd:group()} but not {cmd:individual()}
that of the regression on one observation per group. Fits with heterogeneous slopes or {cmd:individual()} keep
their own routes.

{pmore}
On CUDA, since 2.44.0, the sweeps of the same fits end by the same rule, with a solver on the device instead of MLSMR:
it solves the original data again when the residual is above 1e-11, after more than 200 iterations, or when the
weights are more than 65,536 times apart, within what is left of {cmd:maxiter()}. With weights more than 4 times
apart the rule holds at every {cmd:tolerance()}. In a weighted fit with two to five absorbed fixed effects that solver is
the {help xhdfe##reduced_pcg_cuda:reduced-system tier}; in the other fits, and when the tier declines, it is LSMR. A solve
that passes 200 iterations stops there. If LSMR fails, the sweep runs to its own end and stands. Unweighted fits with
three effects keep the LSMR completion that they already had. Earlier versions published the sweep, and with five or more effects, weights,
saved effects or instruments some coefficients were up to 7e-7, and some standard errors up to 9e-6 in relative terms,
away from those of the CPU. With {cmd:savefe}, the same solver also gives the effects of the fits that it solves.
{cmd:optsettings(cuda_finish(off))} publishes the sweep.

{marker reduced_pcg}{...}
{pmore}
{it:Reduced-system tier} ({cmd:reduced-pcg}), on by default. Before the route chosen above runs, an ordinary
fit with {cmd:absorptionmethod(auto)}, {cmd:tolerancemode(reghdfe-comparable)}, the default {cmd:convergence()},
two or more absorbed fixed effects and no CUDA or Metal backend request ({cmd:gpubackend()} or
{cmd:optsettings(gpu_backend(cpu))}), and without heterogeneous slopes, {cmd:individual()} or the
writing of a mobility profile, first eliminates exactly the fixed effect with the most levels and solves for
the others by preconditioned conjugate gradients on the CPU, with the fit's threads, in at most
{cmd:min(maxiter(),1500)} iterations. For a requested tolerance of at least {cmd:1.25e-12}, a column stops
when its reduced-system acceptance quantity is at most {cmd:1e-12}, confirmed after recomputing the
reduced residual. Existing exits for trivial or compatible systems remain available. Below that
tolerance the former stopping criterion is unchanged. Passing this fixed stopping target does not
replace the independent final precision certificate.
The result is published only if it passes the certificate the other routes pass, including the requested
tolerance, and the unchanged acceptance trigger, with a verified relative residual
({cmd:e(abs_residual_rel)}) of at most 1e-11. A published fit reports {cmd:e(absorption_method_used)} = 8,
{cmd:e(reduced_pcg_status)} = 1 and the tier's iterations in {cmd:e(iterations)} (plus those of a normal-equation
correction, should one follow); the CPU {cmd:auto} retry does not run ({cmd:e(auto_retry_status)} is
{cmd:ineligible}). The method is reported, not requested: {cmd:absorptionmethod(reduced-pcg)} is an error.
With saved fixed effects ({cmd:savefe}, {cmd:savefes()} or labelled {cmd:absorb()} terms) the tier runs before any
effect-capturing sweep and supplies the effects (see {help xhdfe##opt_absorb:absorb()}).
Before 2.44.0 it ran only after a certified sweep stopped above the floor of the mode, and excluded fits with
weights, instruments, {cmd:groupvar()}, {cmd:group()} or more than five absorbed fixed effects.
The design follows {cmd:fereg} 0.6.0 (Schmieder 2026); see {help xhdfe##acknowledgements:Acknowledgements}.

{pmore}
In a weighted fit a column stops only when its moments, on the scale of the weights, meet the tolerance too, and
the 1e-11 also applies to the residual with each level counted by its observations. The attempt declines with
reason {cmd:weights} when the largest weight is more than about 1e24 times the smallest, or when the eliminated
effect leaves less than about 1e-12 of the weight of some level of the others.

{pmore}
Otherwise the attempt declines: {cmd:e(reduced_pcg_status)} = 2, {cmd:e(reduced_pcg_reason)} names the reason
(for example {cmd:stall}, {cmd:ceiling}, {cmd:projected}, {cmd:memory}, {cmd:certificate} or {cmd:trigger}) and
{cmd:e(reduced_pcg_discarded_iterations)} counts its iterations. Its work is discarded and the route runs from
the original data with its own {cmd:maxiter()} budget, so the estimates, {cmd:e(iterations)},
{cmd:e(absorption_method_used)} and the thread diagnostics are those of the route, as with the tier off. The
attempt needs working memory besides the data: it declines with reason {cmd:memory} when its estimate exceeds
the larger of 1 GiB and 16 bytes per observation for each column and each absorbed effect, or when an allocation
fails. The columns are the outcome, the regressors and the weight; fewer than eight count as eight. Up to three
effects count one by one; from four on, each pair counts. Weights double the count of effects, which stops at 24.
A fit outside the conditions above, or whose solver a matching mobility profile forces, reports
{cmd:e(reduced_pcg_status)} = 0 and the condition in {cmd:e(reduced_pcg_reason)}.

{pmore}
With an absorption cache, an entry the tier published is read back as such ({cmd:e(reduced_pcg_status)} = 1,
reason {cmd:none}); another route's entry gives reason {cmd:cache}; while the tier is on for a fit, entries
written with it off or by an earlier version are not read, and while it is off, entries written with it on are
not read. For diagnosis, {cmd:optsettings(reduced_pcg_trace(1))} writes
the tier's plan and decision to standard error
({cmd:2} adds the verified residual of each column of a published fit). The internal
regressions of {helpb xhdfeakm} and {helpb xhdfegelbach} never enter the tier.

{marker reduced_pcg_cuda}{...}
{pmore}
{it:CUDA variant} (on by default since 2.37.0). The one exception to the condition of no CUDA request above: a
fit on CUDA ({cmd:gpubackend(cuda)} or {cmd:optsettings(gpu_backend(cuda))}) that requests the variant (the default since
2.37.0, or {help xhdfe##opt_reducedpcgcuda:reducedpcgcuda(on)}), meets the other conditions, has at most five absorbed fixed
effects, no weights, no instruments and no {cmd:groupvar()}, and uses no mobility profile,
absorption cache or fixed-effect structure cache attempts the tier with the products of the reduced system
computed on the GPU. The recurrence runs on the CPU, or on the GPU where the
{help xhdfe##opt_reducedpcgdevice:device controller} is eligible, with the same steps and stopping decisions.
The acceptance trigger and certificate are computed on the CPU. A weighted fit without those three files
runs the sweeps first, and the tier, with the host controller, solves again what they leave (see the
{help xhdfe##auto_retry:retry}), also with instruments or {cmd:groupvar()}. A published fit reports
{cmd:e(absorption_method_used)} = 8, {cmd:e(reduced_pcg_status)} = 1, {cmd:e(gpu_used)} = 1 and
{cmd:e(gpu_status)} = {cmd:used}; requesting CUDA alone does not prove entry, so check all of them. If such a
fit then fails a normal-equation check and its one correction restarts from the original data (three effects),
the tier's projection is replaced: the fit reports {cmd:e(reduced_pcg_status)} = 2, reason
{cmd:fit_postcondition_restart}, the method of the correction, and the tier's iterations in
{cmd:e(reduced_pcg_discarded_iterations)}. A declined
attempt runs the CUDA route that the fit takes without the request. A CUDA fit without the request reports
{cmd:e(reduced_pcg_reason)} = {cmd:gpu}; with the request, a fit kept out by a mobility profile or a cache
reports {cmd:mobility_profile}, {cmd:absorption_cache} or {cmd:fe_structure_cache} (the first that applies, in
that order; a file {cmd:xhdfe_mobility_profile.txt} in the working directory is a mobility profile) and runs that
same route. An attempt that cannot obtain device memory, or cannot page-lock the rows it exchanges with the GPU,
declines with {cmd:e(reduced_pcg_reason)} = {cmd:memory} or {cmd:pinned} and runs that same route.
Where that confirmed stopping rule is in force (a requested tolerance of at least {cmd:1.25e-12} and
{cmd:reduced_pcg_chat_stop()} left on), the product used to recompute the reduced residual is computed on
the GPU as well. With the host controller, the stopping decisions stay on the CPU.
{cmd:optsettings(reduced_pcg_cuda_replacement(off))} keeps that product on the CPU.
The acceptance trigger and the certificate,
computed on the CPU, are unchanged.

{pmore}
{marker reduced_pcg_joint_cuda}{...}
{it:Joint factor on CUDA.} An eligible CUDA reduced-system attempt can use a joint factor computed on the
CPU, with the products still on the GPU. The route requires conventional unweighted Comparable OLS
with two to four absorbed effects, at least one regressor and no saved effects. It requires the
joint factor and the confirmed residual stopping rule to be enabled. The existing CUDA tier gates and
certificate apply. With no setting, the factor waits for a stall: the first attempt keeps the
diagonal, whose iterations cost little on the GPU, and only if it stalls does the tier start again,
from the original data, with the factor. If this attempt fails too, the fit goes on from the stall as
it does without the factor. The second attempt costs nothing to {cmd:maxiter()}.
The auxiliary first-stage fits of an instrumental-variables regression do not make this choice.
{cmd:optsettings(reduced_pcg_joint_cuda(off))}, for a fit or for the session, switches it off.
{cmd:optsettings(reduced_pcg_joint_cuda(on))} asks for it in the first attempt, where the probe of the
iterations decides, as on the CPU: it reads iterations 6 and 12 and asks for the factor where the
iterations it saves pay for it. A declined attempt then leaves only the remaining iteration budget to
the fallback. The request is not eligible with three effects and four to six regressors, the forms of
the {help xhdfe##opt_reducedpcgdevice:device controller}.
The {cmd:reduced_pcg_joint_cuda} diagnostic row records whether a setting or the
automatic choice decided, eligibility, attempts, refusals and alternatives. {cmd:e(reduced_pcg_joint_cpu_used)}
is 1 when an application of the factor contributed to the accepted
projection. A continuation from that projection retains the contribution.
A restart from the original inputs clears the contribution and retains
the attempt in the diagnostics.

{pmore}
For comparison with the former stopping rule, use {cmd:optsettings(reduced_pcg_chat_stop(off))}.
This restores the former stopping criterion and preserves the tier's
acceptance trigger and certificate. If the confirmed target is not reached, the attempt declines to the
unchanged route. Requested tolerances below {cmd:1.25e-12} retain
the former rule with either setting.

{marker opt_reducedpcg}{...}
{pmore}
{opt reducedpcg(on|off)} switches the tier on or off for this fit. The advanced
setting is {cmd:reduced_pcg()}, with fallback to the Stata global
{cmd:XHDFE_REDUCED_PCG} ({cmd:0} off, {cmd:1} on) and then the built-in value on.
A fit with the tier switched off reports {cmd:e(reduced_pcg_status)} = 0 and
{cmd:e(reduced_pcg_reason)} = {cmd:off}. The IV model's own absorption is
eligible on the CPU since 2.44.0, and ineligible with a GPU request. Auxiliary
first-stage fits keep the relevant recorded choices.

{marker opt_reducedpcgcuda}{...}
{pmore}
{opt reducedpcgcuda(on|off)} requests the {help xhdfe##reduced_pcg_cuda:CUDA variant} of the tier
for this fit. It acts on CUDA, with {cmd:reducedpcg(off)} keeping the whole
tier off. The advanced setting is {cmd:reduced_pcg_cuda()}, with fallback to
the Stata global {cmd:XHDFE_REDUCED_PCG_CUDA} ({cmd:0} off, {cmd:1} on).
The built-in value is on since 2.37.0.

{marker opt_reducedpcgjoint}{...}
{pmore}
{opt reducedpcgjoint(on|off)} turns the joint factor of the CPU reduced-system tier on or off for this fit,
inside the session. When the tier's Jacobi recurrence is slow (sparse mobility networks: long chains of firms,
few movers), a read-only probe at its iterations 6 and 12 projects the work left and, where an exact factor of
the reduced system pays for itself within hard budgets, builds it once for the fit and finishes every column
with it; each column then leaves only when an energy verdict on the factor confirms its convergence. If the
probe declines, the tier resumes the same recurrence. Its result stays within the
precision contract either way; the certificate and the acceptance trigger of the tier are unchanged, and a
failure of the factor repeats the tier without it. The idea of a joint factor decided by an early probe, the
probe's iterations and its hard budgets follow Leo Liu's {browse "https://github.com/leoliu0/fixreg":fixreg}, then named {cmd:fereg}.
The advanced setting is {cmd:reduced_pcg_joint()}, with fallback to the
Stata global {cmd:XHDFE_REDUCED_PCG_JOINT} ({cmd:0} off, {cmd:1} on).
The built-in value is on. The joint factor acts on eligible CPU Comparable
fits with two or more fixed effects and no slopes, since 2.44.0 also with weights.
{helpb xfepout} has no such option.

{marker opt_reducedpcgssor}{...}
{pmore}
{opt reducedpcgssor(on|off)} requests the experimental multicolour SSOR solver
for one CPU fit. Omitting the option lets the matching plugin consider SSOR
when the alternative reduced-system solvers have their built-in settings.
Automatic selection examines the geometry after singleton removal for a large,
low-mobility effect (4,096 levels or more) and short effects, subject to construction
and memory limits. The short effect of an unweighted fit with three effects has 2 to 64
levels. With weights or more effects, the short ones have 2 to 256 levels in all. The
selection leaves the periodic band route available and requires a fit without an active
cache or a mobility profile. Explicit {cmd:reducedpcgssor(off)} disables it.
{cmd:reducedpcgssor(on)} supplies {cmd:reducedpcg(on)} {cmd:reducedpcgsplit(on)}
{cmd:reducedpcgjoint(off)} {cmd:reducedpcgruns(off)} when those options are omitted.
Explicit contradictory choices return error 198. An incompatible plugin returns error 498.
The solver requires comparable mode and the confirmed Chat stopping rule. An
explicit request also requires three eligible ordinary fixed effects, without weights
or saved effects. The automatic selection takes more effects, saved effects, and
weights at most 65,536 times apart. Heterogeneous slopes and group/individual fits
retain their established routes. A request can be declined on structure, cost or memory
grounds. Explicit SSOR uses the split geometry and can handle a short block of 2 to 256 levels. It is most useful
when many observations share worker-firm pairs. The ordinary split without
SSOR retains its 64-level limit. The original operator confirms convergence
and the final absorption certificate still applies. If an automatic trial fails,
the fit resumes the original reduced-system route and its existing recourses.
{p_end}
{pmore}
{cmd:xhdfe y x1 x2, absorb(worker firm year) vce(cluster worker) gpubackend(cpu) reducedpcgssor(on)}
{p_end}

{marker opt_checkedread}{...}
{pmore}
{opt checkedread(auto|on|off)} controls a separate input optimisation.
{cmd:auto} allows the parallel reader to check missing values while copying
all rows in an eligible numeric fit. {cmd:on} also considers a native
{cmd:if} or {cmd:in} marker. {cmd:off} keeps the usual sample marking.
The reader remains subject to host, team and input-size checks. It is
considered from 250,000 rows and two million input values, with no
importance weights, group or individual effects, slopes, string identifiers
or factor-variable expansion. If a value is missing, or a weight is not
positive, Stata marks the sample and the plugin retries before estimation.
Singleton pruning and the meaning of {cmd:e(sample)} stay the same.
{p_end}

{marker opt_reducedpcgsplit}{...}
{pmore}
{opt reducedpcgsplit(on|off)} requests the experimental short-effect operator for the CPU tier in
{cmd:tolerancemode(reghdfe-comparable)}. It requires the confirmed Chat stopping rule and three absorbed
effects, leaving one transposed effect and one of 2 to 64 levels after elimination. Eligible fits are
unweighted and have no slopes. The split is subject to a cost and memory check.
With the joint factor enabled, only a definitive refusal without a factor lets the split take over.
The split applies to the Jacobi search direction. Residual replacement, stopping and the certificate
use the original operator. With the option omitted, the Stata global {cmd:XHDFE_REDUCED_PCG_SPLIT}
({cmd:1} on, {cmd:0} off) is used after {cmd:optsettings(reduced_pcg_split(...))}.
The default is off. In {cmd:e(opt_diagnostics)}, the row
{cmd:reduced_pcg_split} reports accepted use in column {cmd:used}
and the number of operator applications in {cmd:effective}.
For details of an attempt, {cmd:optsettings(reduced_pcg_trace(1))}
also reports {cmd:split=used} and the count {cmd:split_applies} when it ran.

{marker opt_reducedpcgruns}{...}
{pmore}
{opt reducedpcgruns(on|off)} decides whether the CPU tier may work on runs of consecutive periods instead of on every
observation. This can shorten the iterations in panels where each unit spends many periods in a row in the same
group, such as monthly employment panels. The default is on. A fixed rule then decides whether the fit takes the runs;
it measures no time, so a gain is not guaranteed. The rule asks for a CPU fit in
{cmd:tolerancemode(reghdfe-comparable)} with three additive effects. The tier eliminates the largest; one of the other
two needs more than 256 levels and the other 65 to 256. The fit may have up to eight columns, counting the outcome,
and no weights, slopes, {cmd:reducedpcgsplit(on)}, cache or mobility profile. The probe of the
{help xhdfe##opt_reducedpcgjoint:joint factor} must have found the factor too large for its budget with many iterations
still ahead, and the runs must average at least eight periods. To check the last condition the tier counts the
changes of group: one pass over the rows and a small block of memory, also when the count rules the runs out. Where
the runs do not act, the results are the same with the option on or off.

{pmore}
The Windows x86-64 OpenMP build also admits a two-effect search product with three columns, counting the outcome.
It requires ordered, distinct unit cells, one remaining private effect with at most 256 levels, and a complete
segment covering those levels. Strictly increasing remaining codes in every segment and at least eight cells
per interval are required. The PCG replacement of the residual and the absorption certificate keep the cell
operator. Memory and iteration reserves are checked before the optimisation. The diagnostic trace identifies
this path separately as {cmd:interval2}, including compressed and cell search products.

{pmore}
The row {cmd:reduced_pcg_runs} of {cmd:e(opt_outcomes)} says whether the runs acted, and
{cmd:e(opt_diagnostic_detail)} says why they did not, for example {cmd:levels}, {cmd:columns}, {cmd:weights},
{cmd:split}, {cmd:absorption_cache} or {cmd:probe}. Where they act, the order of the sums changes and with it the last
digits of the results, within the precision of the mode; {cmd:reducedpcgruns(off)} restores the earlier order.
With the option omitted, the Stata global {cmd:XHDFE_REDUCED_PCG_RUNS} ({cmd:1} on, {cmd:0} off) is used after
{cmd:optsettings(reduced_pcg_runs(...))}. The option is never set from the process environment.

{marker opt_reducedpcgdevice}{...}
{pmore}
{opt reducedpcgdevice(on|off)} controls the device PCG controller inside the
conventional CUDA reduced-system tier. The dedicated option was introduced
in 2.37.1. It changes where the recurrence runs and uses the same steps and acceptance
checks: the results do not depend on it. It requires a plugin built with the
Ready study device-controller API. The controller works on the inputs to
that fit. {help xhdfeupload} and {help xhdfe_rgpu:rgpu} use a separate
resident snapshot and estimator. Without the option, the Stata global {cmd:XHDFE_READY_RESIDENT_TEST}
decides ({cmd:device} or {cmd:1} on, {cmd:off} or {cmd:0} off) after
the advanced setting {cmd:ready_resident_test()}. With none of them, an eligible fit uses the controller:
three absorbed effects with the one with the most levels first in {cmd:absorb()}, four to six regressors, no saved
effects, the confirmed residual stopping rule, the residual product on the GPU, and enough memory.
Every other fit runs the iterations from the CPU. {cmd:reducedpcgdevice(off)} does so for an eligible fit.
{cmd:lockstep} is a diagnostic of the study. With an active {help xhdfeupload}
snapshot, the option sends the fit to the conventional estimator.

{marker opt_tilednormal}{...}
{pmore}
{opt tilednormal(on|off)} turns on or off the tiled accumulation of the normal equations of the OLS moments for this
fit (new in 2.37.1). It acts on the final check of an unweighted {cmd:reghdfe-comparable} OLS fit on CUDA without
heterogeneous slopes or saved effects, and adds the same terms in the same order: the results do not depend on it.
The advanced setting is {cmd:original_normal_tiled()}, with fallback to the Stata global
{cmd:XHDFE_ORIGINAL_NORMAL_TILED} ({cmd:1} on, {cmd:0} off). With none of them, such a fit uses the tiles;
{cmd:tilednormal(off)} switches them off. Builds without the x87 tiling ignore it. With an active
{help xhdfeupload} snapshot, the option sends the fit to the conventional estimator.

{marker opt_slopecgaccept}{...}
{pmore}
{opt slopecgaccept(on|off)} decides, for this fit, what follows a stall of the block conjugate-gradient stage in the
automatic refinement of a CUDA fit with heterogeneous slopes (new in 2.38.1). When the first solve of a
{cmd:reghdfe-comparable} fit meets the tolerance but not the residual target of the slope block, xhdfe continues at
tighter internal tolerances. With {cmd:on}, the default, when the slow-mode stall rule stops the conjugate-gradient
stage of such a stage, the iterate it left is accepted as the stage's result if the stage's certificate (the checks
every stage passes) and the slope-block target (normally 1e-9) pass, and if budget is left after the work done so far,
which counts the sweeps that the reported iterations leave out and charges a failed GPU attempt its whole budget; only
the conjugate-gradient stopping rule at the stage's internal tolerance is then waived. Otherwise, and for any other
breakdown or an exhausted budget, the path of earlier versions runs: a restart, which could take thousands of
iterations, or a refusal when no budget is left. The option never acts on the first solve, with an explicit
{opt convergence()} criterion, with weights, or in fits with {opt savefe} or retained effects. {cmd:off} restores the
decision of 2.38.0 (diagnostic). The advanced setting is
{cmd:cuda_slope_cg_accept()}, with fallback to the Stata global
{cmd:XHDFE_SLOPE_CG_ACCEPT} and built-in on.

{pmore}
On CUDA, a first solve with heterogeneous slopes that takes more than 200 iterations converges slowly, and can meet
every residual target with relative errors above 1e-7 in the clustered standard errors. By default a
{cmd:reghdfe-comparable} fit then runs one
stage of the refinement all the same, the first of the sequence, at an internal tolerance a hundred times below
{opt tolerance()}. The 200 include the work that the reported iterations leave out: the few finishing sweeps and, when
the conjugate-gradient stage ends the solve, the accelerated sweeps before it. The first solve is published only if the
refinement does not converge within the budget, misses its checks or runs out of memory. This applies to automatic fits
with regressors and a {opt tolerance()} above 1e-10, without an explicit {opt convergence()} criterion, weights,
{opt savefe} or retained effects. {cmd:optsettings(cuda_slope_slow_refine(off))} publishes the first solve at once, as
earlier versions did (diagnostic).

{marker opt_reducedpcgfine}{...}
{pmore}
{opt reducedpcgfine(auto|#)} sets, for this fit, the blocks of the segment pass of the tier's operator, in
fits where the tier's kernel for that pass runs (builds compiled with GCC, as the Linux plugin; an absorbed
effect whose rows of the reduced system take at least 2 MiB). {it:#} from 1 to 8 asks for blocks that many
times finer than those of the tier's other passes; the factor is then halved while the private sums of the
small effects would take more than 4 MiB, and it is kept only if its extra bytes fit the attempt's memory
budget (otherwise the attempt runs on the coarse blocks). {cmd:reducedpcgfine(1)} keeps the blocks of
xhdfe 2.34.2. {cmd:reducedpcgfine(auto)} starts from 8 and halves the factor while the cells of the
operator's segments per finer block stay below 16 384, then applies the same rules; it depends on the data
only, never on the number of threads. A factor above 1 changes the last bits of the fits the kernel takes,
within the precision contract. The sums of the small effects are grouped by block.
The tier still applies its stopping rule and certificate. The
partition does not depend on the threads requested; it depends on the processors visible to Stata only
above 48 of them. When an attempt that took finer blocks declines because an allocation failed, the tier
repeats it once on the coarse blocks and publishes that second, complete result, and the fit writes no
absorption-cache entry. The advanced setting is {cmd:reduced_pcg_apply_fine()},
with fallback to the Stata global {cmd:XHDFE_REDUCED_PCG_APPLY_FINE}
({cmd:auto} or 1 to 8). The built-in value is {cmd:auto} since 2.37.0.
{cmd:e(reduced_pcg_fine_request)} and {cmd:e(reduced_pcg_fine_source)} report the request in force and
where it came from; {cmd:e(reduced_pcg_fine_used)}, {cmd:e(reduced_pcg_fine_parts)} and
{cmd:e(reduced_pcg_hinted_applies)} what the attempt did ({help xhdfe##results:Stored results}). Read them
together: the first two say which blocks the attempt chose, not that the kernel ran on them;
{cmd:e(reduced_pcg_hinted_applies)} counts the applications of the operator that went through the kernel,
and it is 0 when the chosen blocks were applied in none.

{marker opt_readpretouch}{...}
{pmore}
{opt readpretouch(on|off)} chooses, for this fit, who touches first the memory pages that the parallel read
of the data (Stata 19/StataNow MP on Linux x86-64, Stata/MP 19.5 on Windows x86-64 with OpenMP and, since
2.44.0, Stata/MP 19.5 on Apple silicon) writes: {cmd:on} makes the calling thread touch every
destination page before the parallel pass, as xhdfe 2.34.2 does; {cmd:off} leaves the first access to the
readers. The estimation results do not depend on this setting.
The advanced setting is {cmd:parallel_read_pretouch()}, with fallback to
the Stata global {cmd:XHDFE_PARALLEL_READ_PRETOUCH} and built-in off.
{cmd:e(read_pretouch)} and {cmd:e(read_pretouch_source)} report
the policy the plugin resolved for the fit and its source; they are not a record of which thread touched the
pages. {cmd:e(read_parallel)} is 1 when the fused parallel read of the estimation variables ran to its end,
and {cmd:e(read_fallback)} is 1 when that fused read was attempted and fell back to the serial reader; both
are 0 when it was not attempted ({cmd:e(read_parallel_reason)}, or too few rows), and neither covers the
selection of the sample or the read of wide identifiers, which have their own paths.

{pmore}
The parallel reader is eligible automatically on these qualified hosts. On Apple silicon each block is read
twice and the two reads are compared; if a value differs, the serial reader replaces the parallel one until
Stata is restarted, and the reasons below report {cmd:read_difference}. {cmd:optsettings(parallel_read_twice(on))}
asks for the second read on the other hosts, and {cmd:off} omits it. {cmd:optsettings(parallel_read(off))}
disables the parallel reader, and {cmd:numthreads(1)} keeps the reads serial. The resolved fit team, the number of row blocks
and the minimum number of values still govern admission. {cmd:e(read_parallel_final_reason)} reports the outcome,
{cmd:e(read_parallel_limit_reason)} a cap applied to its planned team, and {cmd:e(selection_parallel_reason)}
the sample-selection outcome. In {cmd:e(opt_tuning)}, {cmd:fused_read_team_observed} is the actual fused read
team, {cmd:read_workers_observed} counts its active readers, and {cmd:read_team_planned} is its planned team.
{cmd:read_team_observed} keeps the historical maximum across input stages. The selection count and fill teams
and active workers are reported separately. A value of {cmd:e(read_parallel)} equal to 1 means that the
fused reader finished, including when its observed team was smaller than planned.

{phang}
{opt sym:metricsweep} performs a forward + backward sweep per iteration for Gauss-Seidel methods
and can influence {cmd:absorptionmethod(auto)} selection when multiple FEs are present.

{phang}
{opt jacobirel:axation(#)} Jacobi relaxation parameter (<= 0 uses default 2/(J+1), where J is the
number of FE dimensions; values above 1 are capped at 1).

{marker opt_parallel}{...}
{dlgtab:Parallel execution}

{phang}
{opth numthr:eads(#)} requested OpenMP threads (0 = auto). A positive request
is authoritative and bypasses the automatic row-count, FE-shape, and
{cmd:maxthreads()} heuristics. It is clamped only to the logical processors
and OpenMP runtime limit visible to the process.

{pstd}
Automatic Stata fits start from the available capacity, independently of {cmd:OMP_NUM_THREADS}.
The usual {cmd:defaultthreads()}, {cmd:maxthreads()}, row and coordination rules still apply.
{cmd:OMP_THREAD_LIMIT} and the processors visible to the OpenMP runtime still
limit the team. Settings such as {cmd:OMP_PROC_BIND} and {cmd:OMP_PLACES}
can reduce the number of processors available to Stata and the plugin.

{phang}
{opth defaultthr:eads(#)} default threads when auto-threading is enabled.

{phang}
{opth maxthr:eads(#)} maximum threads when auto-threading is enabled.
It never reduces a positive {cmd:numthreads()} request.

{phang}
{opth minparallelrows(#)} minimum number of estimation rows for an automatic thread team; the default is
{cmd:minparallelrows(20000)} and # must be positive. Without a positive {cmd:numthreads()}, a fit with fewer
rows runs on one thread ({cmd:e(thread_limit_code)} 2, {cmd:auto_policy}); a positive {cmd:numthreads()} is not
affected. The first-stage fits of IV estimation use the same value.

{phang}
{opth targetrowsperthread(#)} rows per thread when auto-threading sizes the team.
The default, {cmd:targetrowsperthread(0)}, is automatic: one thread per 25,000 rows
when the fixed effects are absorbed without being saved, within the problem-size
cap (one thread below 100,000 rows, at most 8 below 250,000 and at most 16
otherwise), and one thread per 500,000 rows when they are saved ({cmd:savefe},
{cmd:savefes()}) or nothing is absorbed. A positive value applies that fixed
number of rows per thread on every path; {cmd:targetrowsperthread(500000)}
restores the automatic rule of version 2.30.1.
{cmd:optsettings(auto_rows_per_thread(#))} replaces the 25,000.

{phang}
{bf:Simultaneous sessions:} on Linux and macOS, the automatic teams of one
user's simultaneous fits share the machine. Each fit whose team has more than
one thread records it in a small file of that user ({cmd:xhdfe-teams-}{it:uid}
in {cmd:/dev/shm}, or in the temporary directory where {cmd:/dev/shm} does not
exist) when it starts and again when its absorption starts. An automatic fit
that absorbs fixed effects without saving them then takes the smallest of its
automatic team, the logical processors divided by the number of fits running,
and the processors not taken by the absorptions of the other fits, but never
fewer threads than {cmd:targetrowsperthread(500000)} would give. A positive
{cmd:numthreads()} is never reduced; it is recorded so that automatic fits
leave room for it. A fit running alone keeps its automatic team. When the
coordination lowered the team of at least one phase of the fit (its start or
its absorption), {cmd:e(thread_limit_code)} is 6 and
{cmd:e(thread_limit_reason)} is {cmd:auto_team_coordination}; the team then
depends on what else the user is running, so the last bits of the estimates
can differ from those of the same fit run alone. The parallel reading of the
data precedes the fit and keeps its automatic team, so in a batch
{cmd:e(threads_used)} can exceed {cmd:e(threads_effective)}. Other users and
other programs are not seen. {cmd:optsettings(auto_team_coordination(off))}
turns coordination off. Coordination is available on Linux and macOS.
{cmd:optsettings(auto_team_registry_dir(directory))} selects an absolute
directory for the file; it is meant for diagnostics and
tests.

{phang}
{bf:OpenMP:} parallel absorption requires a plugin built with OpenMP support.
If a positive request above one is made against a serial build, xhdfe exits
with an error rather than reporting fictitious parallelism. {cmd:e(threads_used)}
is the largest OpenMP team observed while executing a real xhdfe loop;
{cmd:e(parallel_workers_active)} is the largest number of distinct workers
that processed useful units in the same observed region.
Both include the parallel reading of the data where the plugin uses it, whose
sample selection scans the whole data range, so {cmd:e(threads_used)} can
exceed {cmd:e(threads_effective)} when {cmd:if}/{cmd:in} or singleton dropping
leaves the estimation sample much smaller than the data.
On Linux, the build script will try OpenMP automatically; to force it (recommended for performance), from the repository root:

{phang2}
{cmd:. bash stata/tools/build-plugin.sh --linux --openmp}


{marker opt_reporting}{...}
{dlgtab:Reporting}

{phang}
{opt l:evel(#)} sets the confidence level. Estimation, first-stage displays and replay default to the session
level {cmd:c(level)} set by {cmd:set level}. Earlier versions used 95 at estimation. As in Stata's estimation commands, values
must be between 10 and 99.99, with at most two digits after the decimal point.

{phang}
{opt noheader}, {opt notable}, and {opt nofootnote} suppress the header block, coefficient table,
and absorbed-DoF footnote table, respectively. These affect display only; estimation results are still stored.

{phang}
{opt noomit:ted}, {opt noempty}, {opt noemptycells}, {opt baselevels}, {opt allbaselevels}, {opt cformat()},
{opt pformat()}, {opt sformat()}, {opt fvwrap()}, {opt vsquish},
{opt nolstretch}, {opt nofvlab:el}, {opt coeflegend}, {opt selegend}, {opt noci}, and {opt nopv:alues} are forwarded to Stata's
{cmd:ereturn display} layer to keep the coefficient table behaviour close to {cmd:reghdfe}.
So are the positive forms {opt omit:ted}, {opt empty:cells}, {opt fvlab:el} and {opt lstretch}, which prevail over
{cmd:set showomitted}, {cmd:set showemptycells}, {cmd:set fvlabel} and {cmd:set lstretch}; a form and its opposite together
are an error.
{opt fvwrap(0)} leaves the display setting unchanged. A negative argument is
an error at estimation or replay, including with automatic resident selection.
{opt fvwrapon()} is accepted for compatibility and has no effect on display.

{phang}
{opt abbrev}, {opt noabbrev}, {opt citype()}, {opt markdown}, {opt cnsr:eport}, {opt nocnsr:eport},
{opt fullcnsr:eport}, {opt coding}, {opt versus}, {opt compare}, {opt nobase:levels} and {opt noallbase:levels}
apply both on estimation and on replay. They use Stata's table machinery even under {cmd:quietly}.
{cmd:abbrev} selects the default abbreviation because Stata 19.5 rejects the explicit word on a visible table.
{cmd:noabbrev} is passed through. {cmd:nocnsreport} and {cmd:fullcnsreport} use {cmd:_coef_table}.
Specify at most one constraint-report option. {cmd:compare} excludes both {cmd:coding} and {cmd:versus}.
{cmd:allbaselevels} excludes {cmd:nobaselevels} and {cmd:noallbaselevels}.

{phang}
{opt quietdisplay(on|off)} controls how {cmd:xhdfe} leaves coefficient-table
results when its output is suppressed ({cmd:quietly} or {cmd:capture}).
With {cmd:on}, the default, eligible displays compute the usual {cmd:r()},
{cmd:e()} and {cmd:s()} results directly. With {cmd:off}, Stata runs
{cmd:ereturn display}. This option applies to the fit or replay that specifies it.
See {help xhdfe##results:Stored results} for the eligible Stata build, models
and display options. An explicit setting with an active {help xhdfeupload}
snapshot sends the fit to the conventional estimator.

{phang}
{opt nosample} prevents {cmd:xhdfe} from posting {cmd:e(sample)}. This reduces memory use, but
postestimation commands that rely on {cmd:e(sample)} may not be available afterward.


{marker opt_diagnostics}{...}
{dlgtab:Profiles and caches}

{pstd}
Option aliases are expanded only at the top level. Text inside an argument,
such as {cmd:"cache a(1).bin"}, keeps its original spelling.{p_end}

{phang}
{opt mobilityprofile} writes a method-selection profile for the FE structure.
The default path is {cmd:xhdfe_mobility_profile.txt} in the working directory.
{opth mobfile(filename)} sets the path and enables reuse of a matching profile
unless {opt mobilityprofile} requests a new one. Aliases are {opt mobilityfile()}
and {opt mobilityprofilefile()}. A profile may guide a fit with another outcome
if the relevant signature matches. Writing a profile can make the reduced-system
tier ineligible. When it writes a profile, the method trial compares certified
absorptions and can adopt a projection other than the one ordinary estimation
publishes. Group/individual profiles have their own scope. They keep CPU
Auto on the joint LSMR route and CUDA Auto on the grouped device solver.

{phang}
{opth absorptioncache(filename)} specifies a cache of transformed outcome and
regressors. With a profile path and caching enabled, the default cache path is
the profile path with {cmd:.absorption_cache} appended. Reuse requires matching
inputs, sample, weights, intercept handling, FE structure and solver contract,
including backend, requested tolerance, methods and threads. CUDA absorption,
heterogeneous slopes and combined {cmd:group()}/{cmd:individual()} fits skip
transform-cache reuse. The file can contain observation-level transformed data.
A projection read from the cache keeps the method label its writer recorded; in
an entry written by 2.42.0 or earlier that label can name a sweep other than the
one that ran.

{pmore}
For fits with saved effects, a matching cache entry restores the saved
effects in the writer's normalisation, along with its constant and residuals.
Inference is computed for the current VCE request. Reuse also requires the
same recovery settings and the same coefficients and OLS residuals before
recovery. The entry adds eight bytes per observation for the residuals and
normally twelve bytes per FE level for its index and value, plus metadata.

{pmore}
Version-6 cache entries record whether the fit captured fixed effects.
Version-5 entries are still reused where the solver signature or recorded
CPU refinement proves that the writer did not capture effects. A legacy
entry with ambiguous provenance is a cache miss.
Under {cmd:tolerancemode(strict-residual)}, a cache written by an earlier
version is not read: the fit computes the transform, which the {cmd:auto} and
{cmd:write} modes then save in its place; in {cmd:read} mode the earlier entry
stays unread, and each call computes the transform.

{phang}
{opth fescache(filename)} caches only the FE structure and singleton filter.
Aliases are {opt festructurecache()} and {opt festructurecachefile()}.
The bare flag {opt festructurecache} selects the default path beside
{cmd:xhdfe.ado} or in the working directory if the ado path cannot be found.
Specify one form. The structure may be reused when the
outcome or regressors change if the marked sample and FE signature still match.
Reusing the structure does not change the route or the results of a call:
with the same data and options, a call gives what it gives when the structure
is computed afresh under the same cache settings, as reproducibly as the route
itself (not to the last bit on CUDA, nor where the parallel probe of the CPU
gate lands on its threshold).
This cache is unavailable with heterogeneous slopes or combined
{cmd:group()}/{cmd:individual()}. Use distinct files when combining the
two caches. For combined group/individual fits, {cmd:mobfile()} governs the
separate mobility profile.
The structure cache file is trusted input, like the dataset: its digest
detects accidental corruption but does not authenticate where the file came
from, and a file altered outside {cmd:xhdfe} can change the estimation
sample, so keep it in a trusted folder; on a successful write,
{cmd:fescachemode(write)} rewrites a file of the previous format in the current
one.

{phang}
{opt abscachemode(mode)} (alias {opt absorptioncachemode()}) and
{opt fecachemode(mode)} (aliases {opt fescachemode()} and
{opt festructurecachemode()}) control the corresponding cache.
A named cache defaults to {cmd:auto}. {opt fescachemode()} requires
{opt fescache()} or the {opt festructurecache} flag, including in {cmd:off} mode.
{cmd:off} disables that cache, {cmd:read} uses a valid entry without writing,
{cmd:write} computes and saves a fresh entry, and {cmd:auto} reads a valid
entry or computes and can replace a missing, stale or invalid entry.
An absorption-cache write requires a successful, certified result.
If a cache or profile file that was asked for, by its path or by the mode
{cmd:write}, cannot be written, {cmd:xhdfe} displays a note; the estimates are
not affected.
Disabling the absorption cache leaves mobility profile selection active.
See {help xhdfe_examples##caches:a cache example}.

{phang}
Use {cmd:optsettings(profile_savefe(on))} to enable stage timings for saved
FE recovery and writeback.

{marker runtime_settings}{...}
{dlgtab:Runtime settings}

{pstd}
Use {cmd:optsettings(}{it:name(value)} {it:name(value)} ...{cmd:)} to set
advanced options for one fit. Supply a quoted path when it contains spaces.
Unknown names, unsupported values, and duplicate names within one scope
return error 198. Use {cmd:mlsmr_skip_pair_dims(none)} to clear a list of
zero-based pairs, or specify pairs as {cmd:mlsmr_skip_pair_dims(0-1 0-2)}.

{phang2}{cmd:. xhdfe y x, absorb(worker firm year) optsettings(reduced_pcg_split(on))}{p_end}
{phang2}{cmd:. xhdfe y x, absorb(worker firm year) optsettings(reduced_pcg_split(off))}{p_end}
{phang2}{cmd:. xhdfe y x, absorb(worker firm year) optsettings(reduced_pcg_split(on))}{p_end}

{pstd}
Dedicated options have priority. Per-fit settings override the session
list in the Stata global {cmd:XHDFE_OPTSETTINGS}, followed by documented
individual Stata globals and built-in defaults. {cmd:xhdfe, optsettings}
shows the session list and its mode. {cmd:xhdfe, resetoptsettings} clears
the list. Use {cmd:optsettings(session(ignore))} to skip it for a fit.
{cmd:xhdfe, listoptsettings} lists the 204 runtime setting definitions and
their value types. See {help xhdfe##optimisation_results:optimisation diagnostics}
for the paths and settings observed in a fit.

{pstd}
The normal mode ignores process environment settings for the command.
Choose {cmd:optsettings(compatibility(environment))} to import recognised
legacy settings below Stata options and globals. The imported values belong
to the current fit. The mode and origins are available in {cmd:e()}.
The loader still needs an installed CUDA device and matching libraries.

{pstd}
{cmd:certify(on)} enables the optional audit. {cmd:profile_cpu(on)},
{cmd:profile_cuda(on)}, {cmd:profile_savefe(on)} and
{cmd:reduced_pcg_trace(0|1|2)} control diagnostics. The optimisation
results are available with profiles and traces off. The portable
software defaults and stopping tolerances are unchanged by this interface.
{cmd:sortpreserve(on)} requests Stata's sort-preserving wrapper. With it off,
xhdfe selects the wrapper if a sort key is a variable it may overwrite.

{pstd}
The following eleven settings introduced in 2.44.0 are on by default.
Switching one off restores the corresponding step of an earlier fit.

{phang2}{cmd:comparable_full_scope(off)}: the fits with instruments, {cmd:groupvar()}, weights or more than five
absorbed effects take the route they had in {it:reghdfe-comparable}{p_end}
{phang2}{cmd:reduced_pcg_weights(off)}: weighted fits do not enter the reduced-system tier{p_end}
{phang2}{cmd:reduced_pcg_narrow(off)}: the memory and the work that the tier may spend on the joint factor fall with the number of
regressors{p_end}
{phang2}{cmd:weighted_sweep_finish(off)}: outside the tier, a weighted fit passes from its sweep to MLSMR by the earlier rule, however
far apart its weights are, and sweeps requested by name do not go on for the observations of small weight{p_end}
{phang2}{cmd:slow_sweep_retry(off)}: a certified sweep of more than 200 iterations is published{p_end}
{phang2}{cmd:cuda_finish(off)}: on CUDA, every certified sweep is published{p_end}
{phang2}{cmd:savefe_projection_first(off)}: a fit with saved effects starts with the effect-capturing sweep{p_end}
{phang2}{cmd:reduced_pcg_joint_null(off)}: the check of the joint factor, on the CPU and inside the CUDA tier, includes
the exact null directions{p_end}
{phang2}{cmd:reduced_pcg_joint_blocks(off)}: the joint factor is assembled and factored by its general routines{p_end}
{phang2}{cmd:reduced_pcg_fixed_loops(off)}: the reduced-system tier uses its general loop (builds for Apple silicon){p_end}
{phang2}{cmd:fused_passes(off)}: after the absorption, the certificate, the regression and the clustered variance read the
rows one after the other, and an IV fit copies its first stage into new matrices{p_end}

{pstd}
With {cmd:comparable_full_scope(off)}, {cmd:slow_sweep_retry(off)} or {cmd:cuda_finish(off)} some fits are less
accurate. With
{cmd:reduced_pcg_narrow(off)} some fits with one or two regressors leave the tier and take longer. The last three
change only the time and, at most, the last digits of the results.

{pstd}
Four further settings control the work that the CPU does after absorption in {cmd:reghdfe-comparable}
fits, on the CPU or on CUDA.
Each defaults to {cmd:on} where the build and fit support it. Set them in {cmd:optsettings()}
or the Stata global {cmd:XHDFE_OPTSETTINGS}. Even {cmd:compatibility(environment)} ignores
process settings for these four controls, including when reconstructing an IV first stage.

{phang2}{cmd:fit_stats_beside(off)} runs the sums of squares before the cross-products.
In an eligible ordinary fit with several threads, each sum can run in full on one thread
while others form cross-products. This requires compatible floating-point controls and
{cmd:fit_stats_chunked(off)}.{p_end}
{phang2}{cmd:gram_reuse_narrow(off)} disables the extra reuse of unweighted cross-products in OLS.
With {opt numthreads()}, a one-way clustered fit can reuse them for up to eight regressors before
the rank check. With automatic threads and at least 4,194,304 retained rows, the limit is 64
before the check for one cluster, or nine to 64 after it without clustering. Reuse requires
{cmd:collinearity_fixed(on)}, no explicit constant column and matching thread and arithmetic settings.{p_end}
{phang2}{cmd:cluster_fixed_sum(off)} restores the general final sum of cluster scores.
With one to eight retained regressors the specialised sum requires the fused pass and an ordered cluster variable.
With nine to 16 it applies to the final sum alone, for ordered or unordered clusters, on the native Linux x86-64
Stata build with GCC 11.5.0, OpenMP, Eigen AVX-512 and fused multiply-add instructions. This path requires CPU dispatch and
execution. It visits observed groups in identifier order for dense tables and in order of first appearance for
sparse tables. Both paths require an unweighted Comparable fit with one cluster variable and fused multiply-add
instructions. The {cmd:profile_cpu(on)} record {cmd:cluster_wide_sum} reports the wider sum separately.{p_end}
{phang2}{cmd:residuals_move(off)} copies the OLS residuals. An ordinary unweighted fit with
fixed effects, on the CPU or on CUDA, can transfer the vector after inference if the copy would run in series or use
the full team already observed. Requests for {cmd:residuals()}, {cmd:savefe} or {cmd:groupvar()},
instruments, heterogeneous slopes and active caches retain the copy.{p_end}

{pstd}
The first three paths require a Linux x86-64 build with GCC and OpenMP. The residual transfer
is available on Linux. A fit that CUDA leaves to the CPU from the original data
({cmd:e(gpu_status)} is {cmd:cpu_restart_after_cuda}) takes none of the four.
For a setting supplied explicitly, {cmd:e(opt_setting_outcomes)}
reports {cmd:used} when the operation ran, {cmd:consulted} when only the setting was read,
and {cmd:not_read} when the fit skipped the setting. The sums of squares count as {cmd:used}
only when they overlapped the cross-products. Built-in defaults have no entry in this list.

{pstd}
{cmd:optsettings(hc_columns(on))} requests parallel computation of the robust OLS covariance
matrix. The default is off. Set it for the fit or in {cmd:XHDFE_OPTSETTINGS}.
{cmd:compatibility(environment)} ignores the process setting. The fit must use
{cmd:vce(robust)}, {cmd:reghdfe-comparable} and the CPU, without weights or clusters,
with at least 262,144 observations and nine to 16 retained columns. Specify
{opt numthreads()} with at least two threads and at most one per lower-triangular entry.
The native Linux x86-64 build requires GCC 11.5.0, OpenMP, AVX-512 and fused multiply-add.
Each entry sums the observations in their original order. Check {cmd:e(opt_setting_outcomes)}
for {cmd:hc_columns=used}. With {cmd:profile_cpu(on)}, the {cmd:hc_columns} record reports
the number of workers and entries for the accepted calculation.

{pstd}
{cmd:optsettings(cluster_columns(on))} requests parallel accumulation of scores for a
single cluster variable. The default is off. The fit or session can set it, including
under {cmd:compatibility(environment)}, which ignores the process setting. The same
build, CPU, Comparable, weight, sample size and column requirements apply as for
{cmd:hc_columns}. Use {opt numthreads()} with at least two threads. The cluster codes
must be nonnegative and unordered, with fewer than 20% of adjacent pairs equal.
The dense range from the smallest to the largest code must cover at least as many
slots as threads and at most twice the sample size. The extra score table must fit
in 128 MiB.

{pstd}
Each column accumulates scores in observation order. The final combination still follows
{cmd:cluster_fixed_sum}. Check {cmd:e(opt_setting_outcomes)} for {cmd:cluster_columns=used}.
With {cmd:profile_cpu(on)}, the {cmd:cluster_columns} record reports the team size,
workers accumulating scores, residual sums and counts, workers transposing the table,
extra bytes and elapsed time. Accumulation has at most two more workers than columns.

{pstd}
{cmd:optsettings(reduced_pcg_rhs_groups(on))} lets the reduced-system tier, on the CPU or on CUDA, form
the right-hand sides in groups of columns. This is the default for eligible unweighted
{cmd:reghdfe-comparable} fits with automatic absorption and two to four fixed effects.
It preserves the order of summation and allows automatic SSOR. Set
{cmd:reduced_pcg_rhs_groups(off)} in {cmd:optsettings()} or {cmd:XHDFE_OPTSETTINGS}
to restore the earlier calculation. The setting is never imported from the environment,
including during first-stage replay.

{pstd}
Grouping requires GCC and OpenMP on Linux x86-64. A single group requires an AVX-512
build. The number of groups depends on the columns, row partitions and threads.
Weights and saved effects keep the earlier calculation. On the CPU so do active caches,
mobility profiles, {cmd:reducedpcgruns(off)} and explicit SSOR. Incompatible floating-point
controls also restore it. With an explicit setting, {cmd:used} requires grouping in
the accepted solve. {cmd:profile_cpu(on)} or {cmd:reduced_pcg_trace(2)} reports
{cmd:event=rhs_groups} for each block attempted, including any subsequently discarded.

{pstd}
{cmd:optsettings(reduced_pcg_ssor_setup(on))} uses byte colours when assembling
the SSOR graph. This is the default for eligible CPU fits in {cmd:reghdfe-comparable}
mode, including weighted fits. It preserves the vertex order and the smallest
available colour. If a 256th colour is needed, the same pass continues with
integer colours. Set {cmd:reduced_pcg_ssor_setup(off)} in {cmd:optsettings()}
or {cmd:XHDFE_OPTSETTINGS} to restore the earlier assembly.
For unweighted SSOR with one short effect of 2 to 64 levels, {cmd:on}
also counts consecutive runs together before dividing by group size.
Repeated levels retain the original calculation. The Jacobi split,
long calendars and the weighted or multiple-effect graph keep their
original block calculation.
This setting leaves automatic SSOR selection unchanged. Device requests and
fits retaining fixed effects use the original assembly. Stata ignores the
environment value, including on first-stage replay.

{pstd}
For an explicit setting, {cmd:e(opt_setting_outcomes)} reports {cmd:used}
only when the accepted solution used SSOR products after byte colouring.
{cmd:profile_cpu(on)} or {cmd:reduced_pcg_trace(2)} reports {cmd:event=ssor_setup}
with {cmd:path=byte} or {cmd:path=int}. {cmd:wide=1} records the change
from byte to integer colours within a pass.
When the short block uses run counts, {cmd:event=split_block_groups}
reports totals for consecutive groups, groups with gaps, groups with
repeated levels and groups with fewer than two rows.

{pstd}
Three further switches default to {cmd:on} where the build and fit qualify.
Set them in {cmd:optsettings()} or the Stata global {cmd:XHDFE_OPTSETTINGS}.
Even with {cmd:compatibility(environment)}, Stata ignores their environment
values, including during first-stage replay. The following descriptions apply
to automatic CPU fits in {cmd:reghdfe-comparable} mode.

{phang2}{cmd:reduced_pcg_full_diagonal(off)} restores the original diagonal
calculation. For each short effect in each nonempty part, the reduced system
can compute one representative and copy it when every segment contains each
level exactly once. Above 64 levels the codes must also be in increasing order.
The check is local to the part and effect. It preserves automatic SSOR and
works independently of right-hand-side grouping. Merged cells and
multiplicities retain the original calculation.{p_end}

{phang2}{cmd:certificate_compact(off)} restores the original certificate sums.
For an unordered effect the CPU tier can store partial sums only for levels
present in each block, with a zero slot per block. The largest block must fit
in 65,535 rows, the level count must exceed its length and the new storage
must be strictly smaller than the dense table and within 256 MiB.
The join still adds every block in order. This choice is independent of
the product over intervals, including with {cmd:reducedpcgruns(off)}.{p_end}

{pstd}
Both paths require the native Linux x86-64 Stata plugin built with GCC 11.5.0,
OpenMP and hardware fused multiply-add, with contraction enabled. They exclude
weights, saved effects, configured caches, mobility profiles and device requests.
The diagonal also requires the runs route to be enabled and excludes explicit
SSOR, split and companion solves. With an explicit setting, {cmd:used} requires
work in the accepted solve. {cmd:profile_cpu(on)} reports {cmd:event=full_diagonal}
and {cmd:label=certificate_compact} for attempts, including discarded ones.

{phang2}{cmd:singleton_rank(off)} restores the original numbering in the
parallel singleton scan. A native OpenMP Stata build can use private ranks
for an effect that needs renumbering. It uses a bitmap where it fits, then
an ordered scan or a stable radix sort when the bitmap exceeds its budget.
The initial queue keeps first-appearance order within each effect.
Temporary storage for the new numbering, excluding the output codes, is
limited to the smaller of 8 bytes per input row and 256 MiB.{p_end}

{pstd}
The scan can run with analytical weights, instruments or heterogeneous slopes.
It excludes groups, frequency weights, input precoding, configured caches,
mobility profiles and GPU requests, including those redirected to the CPU.
{cmd:sparse_rank(off)} also disables the new numbering. A later solver fallback
does not undo work done by the scan. With {cmd:profile_cpu(on)}, look for
{cmd:site=singleton_lite} with {cmd:reason=private_rank} or {cmd:reason=bitmap_budget}.
The latter reports {cmd:path=ordered} or {cmd:path=radix}. A rejected attempt
reports {cmd:label=singleton_rank} with {cmd:used=0} and the reason.

{pstd}
Eight Stata settings control input and singleton removal.
Each defaults to {cmd:on} where the build and fit qualify. Use, for example,
{cmd:optsettings(filter_runs(off))} for one fit or
{cmd:global XHDFE_OPTSETTINGS "filter_runs(off)"} for the session.
The fit takes priority. Stata ignores process values for all eight even with
{cmd:compatibility(environment)}, including when replaying an IV first stage.
The two modes with {cmd:verify} take the words {cmd:off}, {cmd:on} or
{cmd:verify}. The other six are on/off switches.

{pstd}
The first three settings require the parallel fused reader. It normally needs
a qualified Stata/MP host, OpenMP, a sample marker, no aliases through another
frame, several threads and at least 2,000,000 input values.

{phang2}{cmd:parallel_read_dynamic(off)} restores static scheduling. Dynamic
scheduling starts at 16 blocks of 16,384 rows per team member, counting the
last partial block. The profile line {cmd:read_fused_threads} reports the
schedule, chunk size and active workers.{p_end}
{phang2}{cmd:wide_id_code_in_read(off)} restores a separate read for wide
identifiers. The reader can rank a nondecreasing effect or separate cluster
in the fused pass when its first or last selected value is outside the exact
nonnegative 32-bit signed integer range. A decrease restores the separate
read. This needs {cmd:wide_id_read(on)}, with pre-touching and the second
verification read off. Look for {cmd:coded=1} on {cmd:wide_id_read}.{p_end}
{phang2}{cmd:fe_read_facts(off)} restores the scans of each effect for
validation and singleton indexing. The reader can supply the minimum, maximum
and order for a complete matching column. {cmd:fe_read_facts(verify)} checks
them against that column. The profile distinguishes validations avoided
({cmd:fe_read_facts}) from indexing scans avoided ({cmd:fe_read_facts_indexers}).
Groups, frequency weights and input precoding are excluded.{p_end}

{phang2}{cmd:cluster_view(off)} copies the cluster column. An ordinary
{it:reghdfe-comparable} fit, on the CPU or on CUDA, can borrow any one absorbed effect as its
sole cluster and use its filtered column after pruning. Separate or multiple
clusters, {cmd:group()} and {cmd:individual()} keep their own columns.
This requires an optimised native Linux x86-64 build with GCC 11.5.0, OpenMP
and fused multiply-add with contraction enabled. Check the zero-based
dimension on {cmd:cluster_view} and {cmd:cluster_view_filter}. A consumer
needing a copy can still request one ({cmd:cluster_view_recourse}).{p_end}

{pstd}
The remaining four settings concern ordinary {it:reghdfe-comparable}
fits with OpenMP and singleton removal, on the CPU and, except
{cmd:retained_fe_codes}, on CUDA. Groups, input precoding and the weighted fits
that {cmd:weightedcpuroute(on)} sends to the CPU are excluded. The first three require a parallel scan, with an
explicit thread request or at least 4,194,304 input rows, and exclude
frequency weights. A cache hit that bypasses the scan also skips these steps.

{phang2}{cmd:singleton_counts_fused(off)} restores separate initialisation
and the original count and merge passes. The scan can count ordered runs
directly, merge private counts within the team or initialise the atomic
counters in parallel. See {cmd:singleton_count_route} for each effect.{p_end}
{phang2}{cmd:singleton_waves_team(off)} restores the serial queue and removal
waves. With OpenMP atomic capture the team can build the initial queue and
omit the mask when it is empty. A wave needs at least 256 potential removals
per team member to run in parallel. Check {cmd:singleton_waves_team} for the
queue and {cmd:singleton_wave_team} for actual workers and writers by wave.{p_end}
{phang2}{cmd:retained_fe_codes(off)} makes the CPU reduced system code the
retained columns afresh. With automatic absorption and convergence, at least
two effects and no slopes, the first attempt can reuse final counts for
dense effects whose retained range spans at most twice the retained row count.
It subtracts the minimum for consecutive levels and uses a rank table for
gaps. Other columns and retries keep the original coding.
{cmd:retained_fe_codes(verify)} compares the codes, limits and level counts
with a fresh calculation. The profile reports direct, table, declined and
verified columns per attempt. Only an accepted attempt can register use.{p_end}
{phang2}{cmd:filter_runs(off)} restores copying by row index after partial
pruning. A 64-bit build can copy consecutive runs across columns, including
instruments, weights and slopes. Short runs retain indexed copies. Check
{cmd:filter_runs} for selection, use and the fallback reason. This setting
and {cmd:retained_fe_codes} exclude configured caches and mobility profiles.{p_end}

{pstd}
One more Stata setting concerns the first CUDA fit of a session. It defaults
to {cmd:on} and also ignores the process environment.

{phang2}{cmd:cuda_warmup(off)} starts CUDA after the data have been read.
With it on, one thread of the team starts the driver and the device while the
others read the data. A read known by then to be discarded leaves the start to the
next one. The fit must request CUDA explicitly and use the parallel
fused reader with dynamic scheduling. Weights, instruments, heterogeneous
slopes, {cmd:group()}, {cmd:individual()} and a configured absorption cache
keep the start after the read. The fit repeats every check of the device in its
usual place, so an unavailable device gives the same error, and no result
changes. With {cmd:profile_cuda(on)}, {cmd:label=warmup} gives, in a fit on CUDA, the times of the
start, or the reason why it was not early.{p_end}

{pstd}
For an explicit setting, {cmd:e(opt_setting_outcomes)} distinguishes
{cmd:not_read}, {cmd:consulted} and {cmd:used}. For example, using the team
for an empty queue counts as use even though no wave ran. Built-in defaults
leave no setting entry. Use {cmd:profile_cpu(on)} for the records above.

{pstd}
An absorption cache carries the applicable runtime settings of its writer.
The first fit that sees an entry without matching provenance may refit
with reason {cmd:signature_mismatch}. Setting order and the origin of the
same value do not affect a key. Cache I/O modes and output-only tracing
are excluded from the projection key. The FE structure cache keeps
its input and geometry signature. Recreate caches that an earlier version
wrote under other environment controls: a key does not tell those apart.

{marker postestimation}{...}
{title:Postestimation Syntax}

{pstd}
{cmd:xhdfe} stores estimation results for commands such as {cmd:estimates store},
{cmd:estimates table}, {cmd:test}, {cmd:lincom} and {cmd:nlcom}.
For conventional fits and automatic resident dispatch, {cmd:margins} uses the
default {cmd:xb} prediction. Its disallowed prediction types include
{cmd:residuals} and {cmd:score}. Explicit {cmd:rgpu} supports coefficient tests
from the posted estimates. See {help xhdfe_rgpu:resident postestimation}.

{pstd}
Use {cmd:estat summarize} for sample summaries, {cmd:estat vce} for the posted
covariance matrix and {cmd:estat ic} for Stata's information criteria with
{cmd:df(e(df_m)+1)}. IV fits also support {cmd:estat firststage}.

{pstd}
{cmd:estat firststage} reports the first-stage summary and returns its matrix in
{cmd:r(first)} without replacing the IV estimates. It reuses {cmd:e(first)} when
available, or estimates the auxiliary regressions on {cmd:e(sample)} otherwise.
{cmd:r(first_gpu_used)} reports GPU use in the unrestricted and restricted first stages.
{cmd:estat firststage, first} refits and displays the full first-stage regressions.
{opt level(#)} sets the confidence level of those displays.
With {cmd:nosample}, request {cmd:first} or {cmd:ffirst} during estimation to retain
the summary for later use; re-estimating full first stages requires the sample.
Replay with {cmd:xhdfe, ffirst} or {cmd:xhdfe, first} is also supported.

{pstd}
The first stages use the IV estimation sample. {cmd:estat firststage} rejects
{cmd:sample()}, including when a stored summary is available. New IV fits
record the full names of the absorbed variables, slope variables and weight
at estimation. Later refits use those names even if an abbreviation or wildcard
would now select other variables. A missing input stops the refit. Older fits
use their original options.

{pstd}
For absorbed slopes with time-series operators, a refit requires the same
panel, time variable and interval as at estimation. For {cmd:vce(dkraay)}
alone, only the time variable must match. Restore the original {cmd:tsset}
or {cmd:xtset} declaration before refitting. A stored summary remains
available after a change of declaration.

{pstd}
The syntax of {it:predict} is:

{p 8 16 2}
{cmd:predict}
{newvar}
{ifin}
[{cmd:,} {it:statistic}]
{p_end}{col 23}Some statistics require {cmd:residuals()}; see {help xhdfe##opt_model:Model options}.
{col 23}Equation: y = xb + d_absorbvars + e

{synoptset 20 tabbed}{...}
{synopthdr:statistic}
{synoptline}
{syntab :Main}
{p2coldent: {opt xb}}linear prediction without the absorbed FE contribution; the default{p_end}
{p2coldent: {opt xbd}}xb + d_absorbvars (requires {cmd:residuals()}){p_end}
{p2coldent: {opt d}}d_absorbvars (requires {cmd:residuals()}){p_end}
{p2coldent: {opt r:esiduals}}residuals (requires {cmd:residuals()}){p_end}
{p2coldent: {opt dres:iduals}}y - xb (FE component + residual; requires {cmd:residuals()}){p_end}
{p2coldent: {opt sc:ore}}score; equivalent to {opt residuals} and requires {cmd:residuals()}{p_end}
{p2coldent: {opt stdp}}standard error of the prediction (xb component){p_end}
{synoptline}
{p2colreset}{...}
{p 4 6 2}although {cmd:predict} {help data_types:type} {help newvar} is allowed,
the resulting variable will always be of type {it:double}.{p_end}
{p 4 6 2}Except for {cmd:xb} and {cmd:stdp}, all implemented prediction statistics require that
you requested saved residuals at estimation. Use {cmd:if e(sample)} when the marker
is available and you want predictions only on the estimation sample.{p_end}
{p 4 6 2}Use a different {cmd:residuals(}{it:newvar}{cmd:)} for each fit you plan to
restore. {cmd:estimates restore} restores the estimates but does not restore the values
of {cmd:_reghdfe_resid}. For {cmd:residuals}, {cmd:score}, {cmd:d} and {cmd:xbd}, {cmd:predict}
checks that the variable's {cmd:xhdfe_resid_id} characteristic matches {cmd:e(resid_id)}.
It refuses a mismatch, including a missing identifier on just one side. The identifier
uses the command line, sample sizes, degrees of freedom, sums of squares and coefficients in {cmd:e()}, and the
residuals and response in up to 16 observations of the sample. In data with more than 65,536 observations these
come from fixed positions, which can miss a sample of a few rows altogether. Identical refits can reuse the
same residuals on the CPU. On the GPU a fit with heterogeneous slopes does not repeat its last digits, so a refit
gets another identifier and needs its own {cmd:residuals(}{it:newvar}{cmd:)}.
A change in the data between two fits that leaves all of these equal goes undetected, as do later edits to
the saved variable.
Older fits with neither identifier remain usable. Sorting the data is allowed. {cmd:dresiduals} requires the saved variable
but computes {it:y} - {it:xb} without reading its values or checking its identifier.{p_end}
{p 4 6 2}The {cmd:if} condition is evaluated once, before prediction calculations
can change the {cmd:r()} results it uses.{p_end}


{marker reghdfe_compatibility}{...}
{title:Compatibility with reghdfe}

{pstd}
Specify {cmd:reghdfecompat} in full on the estimation command. The first-stage
fits inherit it and replay uses the stored results. An active {cmd:xhdfeupload}
snapshot sends this call to the conventional estimator. Combining the option
with {cmd:rgpu}, {cmd:version(3)} or {cmd:version(5)} gives {cmd:r(198)}.

{pstd}
In this mode {cmd:[w=]} and {cmd:[weight=]}, including the intermediate
abbreviations, specify frequency weights. The values must be integers.
Explicit weight types keep their usual meaning. When the interpretation
changes, the note and {cmd:e(reghdfe_changes)} include {cmd:weight_frequency}.
Without the option, these generic forms specify analytic weights.

{pstd}
In this mode {cmd:vce(cluster a##b)} and {cmd:cluster(a##b)} use one joint cluster,
as does {cmd:a##b##c} for three variables. Explicit margins stay in the list.
For example, {cmd:cluster(a a##b)} has two dimensions. The first spelling of a
repeated dimension is kept in {cmd:e(clustvar)} and {cmd:e(clustvar1)} or its
numbered counterpart. The first stage uses the equivalent {cmd:a#b}. If a margin
is suppressed, the note and {cmd:e(reghdfe_changes)} include {cmd:cluster_interaction}.

{pstd}
With {cmd:reghdfecompat}, {cmd:absorb((a b))} and {cmd:absorb(i.(a b))}
each specify the joint effect {cmd:a#b}. {cmd:absorb((a))} specifies {cmd:a}.
The forms {cmd:a#(b c)}, {cmd:a##(b c)}, {cmd:i.a#(b c)}, {cmd:a#i.(b c)}
and {cmd:(a b)##c} specify {cmd:a#b#c}. The form {cmd:(a b)#c} uses the
order {cmd:a#c#b}. These lists take plain identifiers and cannot be combined
with a slope in the same term. The first stage uses the expanded terms.
{cmd:e(absvars)} retains the parentheses without any output alias, and
{cmd:e(extended_absvars)} gives the joint identifier. The note and
{cmd:e(reghdfe_changes)} include {cmd:absorb_parentheses}.

{pstd}
With {cmd:reghdfecompat}, a chain of single hashes with two or more plain
continuous variables specifies slopes over the joint categorical effect.
For example, {cmd:g#c.z#c.w}, {cmd:i.g#c.z#c.w} and {cmd:c.z#g#c.w}
specify {cmd:g#c.(z w)}. The term {cmd:g#h#c.z#c.w#c.q} specifies
{cmd:g#h#c.(z w q)}. The categorical and continuous variables each retain
their order within the term. The continuous variables must be distinct.
The original term appears in {cmd:e(absvars)} and the separate slopes in
{cmd:e(extended_absvars)}. The first stage uses the expanded slopes.
The note and {cmd:e(reghdfe_changes)} include {cmd:absorb_slopes}.

{pstd}
In this mode {cmd:e(indepvars)} lists the regressors used in the fit, with
{cmd:bn} markers for factor levels and {cmd:_cons} when reported. A base level
of a time-shifted main effect is omitted from this list. The coefficient names
stay as in the ordinary fit. For Driscoll-Kraay inference
{cmd:e(vcetype)} is {cmd:Robust}. {cmd:e(absvars)} groups slopes from a single
term, as in {cmd:firm##c.(x z)}. The header, {cmd:e(title2)} and
{cmd:e(N_hdfe)} count this as one block. {cmd:e(extended_absvars)} and
{cmd:e(N_hdfe_extended)} describe its three dimensions. Without absorbed effects
both lists contain {cmd:_cons} and both counts are one.
An explicit {cmd:i.} prefix appears in {cmd:e(absvars)}, while the expanded
list uses the underlying identifiers. With {cmd:group()} and {cmd:individual()},
the reported effects and the rows of the degrees-of-freedom table follow the
order in {cmd:absorb()}. The fit retains its usual degrees of freedom.

{pstd}
With {cmd:reghdfecompat}, {cmd:group(pat) individual(inv)} absorbs the individual
effect only if {cmd:absorb()} lists {cmd:inv}. Otherwise the fit uses the first
eligible observation per group and retains the other specified effects. Missing
identifiers are excluded. Each eligible pair must be unique, and the group-level
inputs must be constant within each group. The original options remain in
{cmd:e(cmdline)}. In this case {cmd:e(individual)} and {cmd:e(aggregation)}
are empty, and {cmd:e(reghdfe_changes)} and the note include
{cmd:individual_not_absorbed}. The restrictions on heterogeneous slopes, IV
and saving effects still apply when both options are specified.

{pstd}
{cmd:e(reghdfe_changes)} and the compatibility note report changes to the model
or inference. Reporting changes alone leave the list empty and produce no note.
Options accepted without effect are listed separately in {cmd:e(opt_compat_ignored)}.

{title:Differences from reghdfe}

{pstd}
In the factorial designs tested, {cmd:xhdfe} omits the first collinear level and
{cmd:regress} and {cmd:reghdfe} omit the last. By default {cmd:[w=]} denotes analytic weights.
By default {cmd:vce(cluster a##b)} clusters on {cmd:a}, {cmd:b} and {cmd:a#b}.
By default {cmd:noabsorb noconstant} fits without an intercept. With {cmd:group()} and {cmd:individual()},
the default adds a missing individual identifier to {cmd:absorb()}.
{cmd:reghdfe} uses it to validate the groups but absorbs it only if listed in {cmd:absorb()}. A group-level variable that varies within a group
causes an error.

{pstd}
{cmd:xhdfe} does not provide the {cmd:reghdfe} Mata interface used by {cmd:ivreghdfe},
{cmd:ppmlhdfe} and {cmd:did_imputation}. It does not support {cmd:boottest}, heterogeneous slopes
with {cmd:group()} and {cmd:individual()} together, or historical versions of {cmd:reghdfe}.
{cmd:version(3)} and {cmd:version(5)} are compatibility options only.
Repeated regressors and fixed effects are consolidated as in the ordinary fit.
The compatibility mode does not reproduce explicit repetitions in the lists,
coefficient table or counts.

{marker missing_features}{...}
{marker known_limitations}{...}
{title:Restrictions and numerical qualifications}

{p2colset 8 12 12 2}{...}
{p2col: -}Combined {cmd:group()}/{cmd:individual()} cannot be used with saved effects
or heterogeneous slopes. IV/2SLS cannot be used with {cmd:group()} and uses plain
numeric variables in the slope list.
The HAC option is the Bartlett {help xhdfe##opt_vce:Driscoll-Kraay VCE}.{p_end}
{p2col: -}With labelled absorbs, {cmd:savefe} or {cmd:savefes}, the accuracy of published
coefficients and of recovered effects can differ. When Comparable publishes a separate
within projection, the saved effects may reconstruct the outcome only to the FE recovery
accuracy. A fit that publishes the effect-capturing sweep carries that error in its
residuals. Explicit methods, IV with a GPU request, heterogeneous slopes and fits with {cmd:individual()}
can take this route. See {help xhdfe##opt_absorb:absorb()} for the applicable rules.{p_end}
{p2col: -}{cmd:residuals()} stores the within-fit residual. In Strict mode CUDA stores
the residual used for its check, including reconstruction from saved effects when
applicable. On CPU without saved effects a further absorption at {opt tolerance()}
may form the stored residual.{p_end}
{p2col: -}Ill-conditioned CUDA fits may fail the precision check with error 498 and
return no estimates. This includes small, difficult group/individual designs for which
the CUDA result can be checked against a direct CPU projection. Ordinary unweighted
Comparable CUDA OLS without saved effects checks the original normal equations and
can apply one bounded correction. Use {opt gpubackend(cpu)} when the device fit is
refused.{p_end}
{p2col: -}Windows uses 53-bit intermediate arithmetic for an extended-precision
additive-cell projection. Its covariance can be inaccurate in near-perfect fits
(residual below a millionth of the signal), as in 2.31.1, even when the coefficients
and reported certificate agree.{p_end}
{p2col: -}When the {help xhdfe##reduced_pcg:reduced-system tier} does not reach its target,
the fit continues on the previous route after paying for the attempt. Against 2.31.1
this was measured on one hard three-effect design of ten million rows as 1.24 times
the time with 16 threads and 1.47 times with 4. {cmd:reducedpcg(off)} avoids the
attempt.{p_end}
{p2col: -}The reduced-system tier gains most with many threads. With one thread it can
be slower than 2.31.1 on panels where it needs tens of iterations.{p_end}
{p2col: -}An explicit thread request above the number of physical cores can be slower
than in 2.31.1 on the same panels. Positive requests can use logical processors
up to the runtime-visible capacity.{p_end}
{p2col: -}When the reduced-system tier does not serve the fit, {cmd:savefe} with weights can
take about three times the time and twice the memory of 2.31.1 on sparse panels, as the
price of the correction.{p_end}
{p2col: -}Weighted {it:reghdfe-comparable} fits on CUDA may need device LSMR to
meet the precision contract within the existing {cmd:maxiter()} budget.
{cmd:weightedcpuroute(on)} selects the CPU route for eligible fits.{p_end}
{p2col: -}On CUDA, weights tens of thousands of times apart can leave a coefficient less exact than on the CPU: in one
test in which half of the observations weighed 65,536 times the others, it was off by 3e-8.
{cmd:weightedcpuroute(on)} avoids it.{p_end}
{p2col: -}Weights more than 1e9 times others in the same levels can leave a CPU fit less exact. In tests on small
panels {cmd:absorptionmethod(auto)} kept a relative error of at most 1e-7 in the standard errors up to 1e9; at 1e10,
one panel in ten of the hardest designs was off by up to 3e-6, and at 1e12 up to half of them were, one by 3 per cent.
A sweep requested by name in
{cmd:absorptionmethod()} can be wrong from 1e6 on, by a tenth of a standard error at 1e9.{p_end}
{p2col: -}A CUDA library that fails to load is remembered for the life of the process;
recovering needs a new Stata session.{p_end}
{p2col: -}Building from source with {cmd:BUILD_SHARED_LIBS=ON} is not a supported
configuration in this release.{p_end}
{p2col: -}With {cmd:aggregation(sum)} and no ordinary absorbed effect, a separate
projection determines whether the membership columns span a constant. If they do
not, the model reports no {cmd:_cons} and uses the uncentred fit statistics.
When the regressors contain the constant instead, as a column of ones or every indicator of a factor
({cmd:ibn.}{it:x}), {cmd:e(tss)}, {cmd:e(mss)}, {cmd:e(r2)} and {cmd:e(r2_a)} are centred, as in {helpb reghdfe},
still without a {cmd:_cons}. Without regressors no coefficient is left, and {cmd:e(b)} and {cmd:e(V)} are not posted.
By default the grouped absorbed-DoF count adjusts for the known constant
redundancy when applicable. Use {cmd:dofadjustments(exact)} to compute the
exact grouped rank within its size bound.{p_end}
{p2col: -}Variables whose mean is very large beside their variation, such as a calendar year. Centre such a variable
when it is the slope of {cmd:absorb(g##c.x)}, which also absorbs the effect of {it:g}, or when it enters a polynomial
among the regressors of a model with a constant: the fit is the same and keeps more digits. Do not centre the
variable of a slope absorbed without the effect of its own levels, as in {cmd:absorb(g#c.x)}, alone or beside other
effects: with {it:x} centred it is a different model. {cmd:predict, stdp} after a polynomial of such a variable loses
digits, as it does after {helpb reghdfe}. On CUDA, two or more slopes of such variables on the same levels can give a
less exact result, or a refusal that another run of the same command does not repeat. There, a slope without the
effect of its own levels beside another effect, as in {cmd:absorb(g#c.x h)}, can also take tens of thousands of
iterations or be refused with {cmd:r(498)}. Run all these fits on the CPU.{p_end}
{p2col: -}Heterogeneous slopes whose variable is nearly constant within a level. With {cmd:fe##c.x},
xhdfe keeps the slope of a level when the ratio of the centred to the uncentred sum of squares of {it:x}
within that level exceeds {cmd:1e-12} (a variation of about one millionth of the level of {it:x}) and
drops it otherwise. Near that boundary {helpb reghdfe} keeps such slopes and {helpb regress} with explicit
interactions drops them, so the three commands can report different coefficients. Centring {it:x} within
{it:fe} beforehand gives an equivalent model in which the three agree. When {it:x} is also a regressor, it takes
the collinearity test of every regressor, and is omitted when the absorbed terms leave almost nothing of it: its
own slopes, in the usual case, or another effect. If the fit left its slope out of a level in which {it:x} varies,
what remains of {it:x} can pass that test, and its coefficient is then estimated. Under
{cmd:tolerancemode(xhdfe-fast)} the sweeps can stop before another effect has absorbed {it:x}, which can then be
estimated as well.{p_end}
{p2col: -}Since 2.41.0 the decision to keep or drop a slope is taken once per fit, on the centred sum of squares and
with the weights of the fit, and every step of the command reads it. For this decision frequency weights count as
the replicated observations would; that does not extend to the collinearity test of a regressor, where the two can
differ. A level kept close to the boundary is computed on {it:x} centred within the
level, which is the same model; saved effects are reported for {it:x} as given. Until 2.40.0 the test was
repeated on uncentred sums in several places: a fit exactly at the boundary could stop with error 498 and
a message that suggested raising {opt maxiter()}, a level of about one hundred thousand observations or
more with constant {it:x} could count one extra absorbed degree of freedom, and a level close to the
boundary could be kept or dropped according to rounding.{p_end}
{p2col: -}AKM/KSS centring and outcome-shift behaviour are described in
{helpb xhdfeakm}.{p_end}
{p2colreset}{...}

{marker examples}{...}
{title:Examples}

{pstd}Firm and year fixed effects with firm-clustered standard errors.{p_end}
{phang2}{cmd:. use "https://www.stata-press.com/data/r19/grunfeld.dta", clear}{p_end}
{phang2}{cmd:. xhdfe invest mvalue kstock, absorb(company year) vce(cluster company)}{p_end}

{pstd}See {helpb xhdfe_examples} for runnable public-data examples of OLS, multiple
fixed effects, weights, heterogeneous slopes, group outcomes, IV, postestimation,
caches, CUDA and companion commands.{p_end}

{marker results}{...}
{title:Stored results}

{pstd}
{cmd:xhdfe} stores the following in {cmd:e()} according to the fit.
See {help xhdfe_rgpu##diagnostics:resident CUDA diagnostics} for fields specific
to the resident snapshot, transfers and timer boundaries.

{synoptset 24 tabbed}{...}
{syntab:Scalars}
{synopt:{cmd:e(opt_diag_version)}}version of the optimisation diagnostics schema{p_end}
{synopt:{cmd:e(N)}}estimation observations; frequency weights count literal replicas{p_end}
{synopt:{cmd:e(N_full)}}observations before singleton dropping{p_end}
{synopt:{cmd:e(num_singletons)}}singleton count; frequency weights count literal replicas{p_end}
{synopt:{cmd:e(sumweights)}}sum of weights (or {cmd:e(N)} if unweighted){p_end}
{synopt:{cmd:e(drop_singletons)}}1 if the singleton-removal policy is enabled, 0 with {cmd:keepsingletons}{p_end}
{synopt:{cmd:e(df_r)}}residual degrees of freedom (post-SSC){p_end}
{synopt:{cmd:e(df_r_unadj)}}unadjusted residual df (n - k - df_a){p_end}
{synopt:{cmd:e(df_m)}}model degrees of freedom{p_end}
{synopt:{cmd:e(rank)}}effective model rank (omitted coefficients excluded){p_end}
{synopt:{cmd:e(df_a)}}absorbed degrees of freedom (reghdfe-style){p_end}
{synopt:{cmd:e(df_a_levels)}}absorbed levels (M){p_end}
{synopt:{cmd:e(df_a_exact)}}absorbed levels adjusted for collinearity (M_exact){p_end}
{synopt:{cmd:e(df_a_nested)}}absorbed levels nested within clusters (if any){p_end}
{synopt:{cmd:e(df_a_initial)}}absorbed levels before redundancy adjustments (M){p_end}
{synopt:{cmd:e(df_a_redundant)}}redundant absorbed DoF (M - M_exact){p_end}
{synopt:{cmd:e(N_hdfe)}}number of absorbed FE dimensions, or blocks with {cmd:reghdfecompat}{p_end}
{synopt:{cmd:e(reghdfecompat)}}1 when {cmd:reghdfecompat} was specified{p_end}
{synopt:{cmd:e(N_hdfe_extended)}}number of absorbed FE dimensions (extended){p_end}
{synopt:{cmd:e(r2)}}overall R-squared{p_end}
{synopt:{cmd:e(r2_within)}}within R-squared{p_end}
{synopt:{cmd:e(r2_a)}}adjusted R-squared{p_end}
{synopt:{cmd:e(r2_a_within)}}adjusted within R-squared{p_end}
{synopt:{cmd:e(rss)}}residual sum of squares{p_end}
{synopt:{cmd:e(tss)}}total sum of squares{p_end}
{synopt:{cmd:e(tss_within)}}within total sum of squares{p_end}
{synopt:{cmd:e(mss)}}model sum of squares{p_end}
{synopt:{cmd:e(saturated)}}1 when residual degrees of freedom under the fit's design convention
are non-positive, before the cluster limit or a user-specified value for inference; 0 otherwise{p_end}
{synopt:{cmd:e(sigma2)}}estimated residual variance{p_end}
{synopt:{cmd:e(rmse)}}root mean squared error{p_end}
{synopt:{cmd:e(F)}}model F-statistic; missing when it cannot be computed{p_end}
{synopt:{cmd:e(p)}}model F p-value{p_end}
{synopt:{cmd:e(ll)}}log-likelihood{p_end}
{synopt:{cmd:e(ll_0)}}log-likelihood at zeroed regressors (within){p_end}
{synopt:{cmd:e(iterations)}}absorption iterations; with {cmd:e(absorption_method_used)} = 8, those of the
reduced-system tier and of any correction after it (a declined attempt's are in
{cmd:e(reduced_pcg_discarded_iterations)}); with {cmd:savefe}/{cmd:savefes} in {it:reghdfe-comparable}, when the
projection is published, also those of the effect-capturing sweep that precedes it{p_end}
{synopt:{cmd:e(ic)}}alias of {cmd:e(iterations)}{p_end}
{synopt:{cmd:e(converged)}}1 if converged, 0 otherwise{p_end}
{synopt:{cmd:e(abs_residual)}}verified absolute normal-equation residual after absorption{p_end}
{synopt:{cmd:e(abs_residual_rel)}}verified relative normal-equation residual after absorption{p_end}
{synopt:{cmd:e(krylov_internal_tolerance)}}ordinary no-slope LSMR/MLSMR internal solve tolerance; zero otherwise{p_end}
{synopt:{cmd:e(krylov_max_final_backward_error)}}maximum final Krylov test2/backward error across right-hand sides{p_end}
{synopt:{cmd:e(krylov_max_condition)}}maximum running Krylov condition estimate across right-hand sides; missing if nonfinite/DBL_MAX{p_end}
{synopt:{cmd:e(krylov_max_cond_backerr)}}maximum condition times backward error across right-hand sides{p_end}
{synopt:{cmd:e(auto_retry_policy_enabled)}}1 when the {help xhdfe##auto_retry:retry} policy is enabled{p_end}
{synopt:{cmd:e(auto_retry_eligible)}}1 when all retry eligibility gates passed{p_end}
{synopt:{cmd:e(auto_retry_fired)}}1 when the one cold retry ran, with MLSMR on the CPU or LSMR on CUDA{p_end}
{synopt:{cmd:e(auto_retry_status_code)}}0 ineligible/disabled (also when the reduced-system tier published the fit),
1 below trigger, 2 retry used, 3 retry failed and primary returned, 4 primary left early and retry used;
its label is the macro {cmd:e(auto_retry_status)}{p_end}
{synopt:{cmd:e(auto_retry_primary_method)}}primary concrete absorption-method code{p_end}
{synopt:{cmd:e(auto_retry_primary_iterations)}}primary sweep iterations; with {cmd:left_early},
the sweep or conjugate-gradient iterations done before leaving{p_end}
{synopt:{cmd:e(auto_retry_primary_abs_res_rel)}}primary canonical certificate metric (with weights, the larger of the
two values that the retry reads); with {cmd:left_early},
the predicted final certificate that triggered the leave (0 when the leave was at the hand-off to a conjugate-gradient stage
or on CUDA){p_end}
{synopt:{cmd:e(auto_retry_iterations)}}cold retry iterations{p_end}
{synopt:{cmd:e(auto_retry_abs_res_rel)}}retry canonical certificate metric (0 when LSMR failed on CUDA){p_end}
{synopt:{cmd:e(auto_retry_elapsed_seconds)}}retry wall time in seconds{p_end}
{synopt:{cmd:e(slope_block_checked)}}1 if the heterogeneous-slope block check ran; 0 in fast mode or without slopes{p_end}
{synopt:{cmd:e(slope_block_residual_rel)}}heterogeneous slopes: maximum undiluted per-block/RHS certificate;
only meaningful when {cmd:e(slope_block_checked)} is 1 (block fields otherwise contain zero placeholders){p_end}
{synopt:{cmd:e(slope_block_frobenius_rel)}}heterogeneous slopes: maximum Frobenius-scaled block moment{p_end}
{synopt:{cmd:e(slope_block_rms_rel)}}heterogeneous slopes: maximum RMS diagonal-scaled block moment{p_end}
{synopt:{cmd:e(slope_block_max_rel)}}heterogeneous slopes: maximum worst-group block moment{p_end}
{synopt:{cmd:e(slope_block_skipped_max_rel)}}heterogeneous slopes: maximum diagnostic cosine in a rank-skipped group{p_end}
{synopt:{cmd:e(slope_certificate_worst_fe)}}0-based internal FE dimension attaining the slope gate; -1 if not applicable{p_end}
{synopt:{cmd:e(slope_certificate_worst_moment)}}0 for plain/intercept, 1 for slope; -1 if not applicable{p_end}
{synopt:{cmd:e(slope_accuracy_retry_stages)}}number of adaptive same-method slope continuation stages{p_end}
{synopt:{cmd:e(slope_accuracy_retry_iterations)}}slope continuation iterations beyond the primary candidate{p_end}
{synopt:{cmd:e(slope_internal_tolerance)}}last internal slope continuation tolerance; public {cmd:tolerance()} is unchanged{p_end}
{synopt:{cmd:e(precision_certified)}}1 if the selected mode's residual check meets its limit; fast slope fits use the aggregate check{p_end}
{synopt:{cmd:e(fe_recovery_converged)}}(only with {cmd:savefe}/{cmd:savefes}) 1 if fixed-effect recovery converged, 0 otherwise{p_end}
{synopt:{cmd:e(fe_recovery_iterations)}}(only with {cmd:savefe}/{cmd:savefes}) iterations used to recover the fixed effects{p_end}
{synopt:{cmd:e(fe_recovery_max_delta)}}(only with {cmd:savefe}/{cmd:savefes}) maximum change in the final FE recovery sweep{p_end}
{synopt:{cmd:e(report_constant)}}1 if the constant is reported, 0 if {cmd:noconstant}{p_end}
{synopt:{cmd:e(threads_requested)}}raw request; 0 denotes automatic selection{p_end}
{synopt:{cmd:e(threads_effective)}}request after the runtime-visible physical limit and auto policy{p_end}
{synopt:{cmd:e(threads_used)}}largest OpenMP team observed executing real xhdfe work{p_end}
{synopt:{cmd:e(parallel_workers_active)}}largest number of distinct workers processing useful work in one observed region{p_end}
{synopt:{cmd:e(thread_capacity)}}logical processors available after the OpenMP runtime limit{p_end}
{synopt:{cmd:e(openmp_enabled)}}1 when the loaded plugin was compiled with OpenMP{p_end}
{synopt:{cmd:e(thread_limit_code)}}0 none, 1 runtime capacity, 2 auto policy, 3 auto maxthreads, 4 OpenMP unavailable,
5 automatic request made inside an active OpenMP region, 6 automatic team shared with the same user's
simultaneous fits; its label is the macro {cmd:e(thread_limit_reason)}{p_end}
{synopt:{cmd:e(gpu_used)}}1 if GPU backend was effectively used, 0 if CPU path was used{p_end}
{synopt:{cmd:e(gpu_status_code)}}GPU status code: 0 not requested, 1 used, 2 unavailable, 3 not converged, 4 failed, 5 CPU cache/profile result,
7 weighted fit run on the CPU by design, 9 certified CPU restart after a CUDA attempt{p_end}
{synopt:{cmd:e(gpu_attempted)}}1 if GPU absorption was attempted, 0 otherwise{p_end}
{synopt:{cmd:e(gpu_absorption_converged)}}1 if attempted GPU absorption converged, 0 if not, missing if not attempted{p_end}
{synopt:{cmd:e(gpu_absorption_iterations)}}GPU absorption iterations, missing if GPU absorption was not attempted{p_end}
{synopt:{cmd:e(cuda_tail_code)}}CUDA completion: 0 none, 1 GPU LSMR, 2 CPU MLSMR from CUDA-transformed data,
3 CPU MLSMR restarted from the original data{p_end}
{synopt:{cmd:e(absorption_method_used)}}absorption method code: 0 auto,
1 gauss-seidel, 2 symmetric-gauss-seidel, 3 jacobi, 4 Schwarz/CG, 5 LSMR,
6 MLSMR, 7 auto-MLSMR, 8 reduced-PCG (published by the reduced-system tier; never a request),
9 Krylov-PCG (forced Krylov-PCG or an accepted reduced solver for heterogeneous slopes, including Schur
via {cmd:slopesolver(auto)}; never a request). Check {cmd:e(slope_solver_used)} to identify the accepted
slope solver. Codes 1 to 3 name the sweep selected for the fit. They are also reported
when a route without a code of its own served it: the exact projections of weighted designs whose
effects have few levels, the exact sparse solve and the conjugate-gradient accelerator of small path-like two-way
graphs, and the conjugate-gradient stage that can follow the GPU sweeps. Code 4 is reported when, and only when,
the Schwarz absorber produced the published projection, except that a projection read from an absorption-cache
record written by 2.42.0 or earlier reports the code stored with it. When {cmd:auto} abandons a Schwarz attempt, the
fit reports the route that completed it: its code when it has one (6 after an MLSMR repair, for example), otherwise
the code of the sweep selected for the fit. Codes 5 and 6 are reported when the LSMR or MLSMR absorber produced the
published projection, also when the method benchmark of a mobility profile in write mode adopts a sweep's candidate
(except, as above, for a record written by 2.42.0 or earlier){p_end}
{synopt:{cmd:e(reduced_pcg_status)}}reduced-system tier: 0 not applicable (off, ineligible, not reached, or
another route's absorption read from the cache), 1 accepted (the tier published this fit, fresh or read back
from the absorption cache), 2 declined (the route ran from the original data){p_end}
{synopt:{cmd:e(reduced_pcg_discarded_iterations)}}iterations of a declined tier attempt; 0 otherwise{p_end}
{synopt:{cmd:e(reduced_pcg_joint_cpu_used)}}1 when the CPU joint factor contributed to the accepted CUDA-tier projection,
including in a continuation that reused it; 0 otherwise{p_end}
{synopt:{cmd:e(reduced_pcg_fine_used)}}factor of the blocks of the segment pass that the tier's attempt chose
({help xhdfe##opt_reducedpcgfine:reducedpcgfine()}): 1 the coarse blocks; 0 when no attempt on the CPU reached
that choice (the tier not entered, the CUDA variant, an absorption read from the cache){p_end}
{synopt:{cmd:e(reduced_pcg_fine_parts)}}number of those blocks; 0 as above{p_end}
{synopt:{cmd:e(reduced_pcg_hinted_applies)}}applications of the tier's operator whose segment pass went through
the kernel (an attempt can choose finer blocks and apply none: read it with {cmd:e(reduced_pcg_fine_used)}){p_end}
{synopt:{cmd:e(reduced_pcg_fine_alloc_failed)}}1 when the finer blocks could not be allocated and the attempt
ran on the coarse blocks; 0 otherwise{p_end}
{synopt:{cmd:e(reduced_pcg_fine_retry)}}1 when an attempt on finer blocks declined for memory and was repeated
once on the coarse blocks; 0 otherwise{p_end}
{synopt:{cmd:e(reduced_pcg_fine_retry_factor)}}factor of the discarded first attempt; 0 without a repetition{p_end}
{synopt:{cmd:e(reduced_pcg_fine_retry_parts)}}blocks of the discarded first attempt; 0 without a repetition{p_end}
{synopt:{cmd:e(reduced_pcg_fine_retry_iters)}}iterations of the discarded first attempt; 0 without a
repetition{p_end}
{synopt:{cmd:e(reduced_pcg_cache_hit)}}1 when the fit's absorption was read from the absorption cache; 0
otherwise{p_end}
{synopt:{cmd:e(reduced_pcg_ssor_requested)}}1 when this fit explicitly requested {cmd:reducedpcgssor(on)}{p_end}
{synopt:{cmd:e(reduced_pcg_ssor_used)}}1 when this fit used a certified SSOR solution, 0 on a cache hit or fallback{p_end}
{synopt:{cmd:e(reduced_pcg_ssor_products)}}number of SSOR products in the accepted solve of this fit{p_end}
{synopt:{cmd:e(reduced_pcg_ssor_status)}}off, ineligible, shape, cost, used, fallback, discarded or cache for explicit choices;
auto_used, auto_ineligible, auto_rejected, auto_fallback, auto_discarded or auto_cache when omitted{p_end}
{synopt:{cmd:e(checked_read_request)}}auto, on or off{p_end}
{synopt:{cmd:e(checked_read)}}0 for native sample marking, 1 for a checked whole-frame read, 2 for a checked restricted read{p_end}
{synopt:{cmd:e(read_sample_retry)}}1 if the plugin returned to native sample marking before estimation{p_end}
{synopt:{cmd:e(ssor_checked_read)}}compatibility indicator for {cmd:e(checked_read)>0}{p_end}
{synopt:{cmd:e(ssor_sample_retry)}}compatibility name for {cmd:e(read_sample_retry)}{p_end}
{synopt:{cmd:e(slope_solver_discarded_iters)}}iterations spent by a discarded slope solver attempt; under
{cmd:slopesolver(auto)}, the absorber's iterations before an accepted attempt{p_end}
{synopt:{cmd:e(slope_solver_scores_used)}}1 if the published covariance consumed the eligible scores{p_end}
{synopt:{cmd:e(slope_solver_csr_owner_used)}}1 if parallel assembly succeeded, including before a subsequent slope solver decline{p_end}
{synopt:{cmd:e(slope_solver_network_iters)}}iterations of the slope solver attempt made, accepted or declined; 0
without an attempt{p_end}
{synopt:{cmd:e(slope_solver_trigger_phase)}}{cmd:slopesolver(auto)}: phase of the attempt (1 the primary solve,
2 and above its refinement stages); 0 when the trigger did not fire{p_end}
{synopt:{cmd:e(slope_solver_trigger_iter)}}{cmd:slopesolver(auto)}: iterations of the fit at the attempt{p_end}
{synopt:{cmd:e(slope_solver_trigger_phase_iter)}}{cmd:slopesolver(auto)}: iterations of that phase at the
attempt{p_end}
{synopt:{cmd:e(read_parallel)}}1 when the fused parallel read of the estimation variables ran to its end; 0
otherwise (the selection of the sample and the read of wide identifiers are not covered){p_end}
{synopt:{cmd:e(read_fallback)}}1 when that fused parallel read was attempted and the serial reader took over;
0 otherwise (it covers the fused read only){p_end}
{synopt:{cmd:e(read_pretouch)}}first-touch policy the plugin resolved for the parallel reads
({help xhdfe##opt_readpretouch:readpretouch()}): 1 the calling thread, 0 the readers; the policy, not a record
of who touched the pages{p_end}
{synopt:{cmd:e(N_clust)}}minimum number of clusters (if clustered){p_end}
{synopt:{cmd:e(dkraay_bw)}}effective Driscoll-Kraay bandwidth (lags + 1){p_end}
{synopt:{cmd:e(dkraay_lags)}}number of Driscoll-Kraay lags; with {cmd:vce(dkraay)}, {cmd:e(N_clust)} counts observed periods{p_end}
{synopt:{cmd:e(N_clustervars)}}number of cluster dimensions when available{p_end}
{synopt:{cmd:e(N_clust1)}}number of clusters in the first cluster dimension{p_end}
{synopt:{cmd:e(N_clust#)}}cluster count for each dimension in the specified order{p_end}
{synopt:{cmd:e(cluster_scale)}}cluster scaling factor (SSC){p_end}
{synopt:{cmd:e(vcv_psd_fixed)}}1 if the multiway-cluster VCV required the positive-semidefinite
adjustment; the corrected slope block is preserved when repairing the constant, as described
under {help xhdfe##opt_vce:vce()}. A warning is printed.{p_end}
{synoptline}

{pstd}Notes:{p_end}
{phang} {cmd:e(df_a)} uses the exact FE rank ({cmd:e(df_a_exact)}) and does not follow {cmd:ssc_k_*}.{p_end}
{phang} {cmd:e(df_r_unadj)} = {it:N} - {it:k} - {cmd:e(df_a)}; {cmd:e(rmse)} = sqrt(rss/df_r_unadj).{p_end}
{phang} {cmd:e(r2_a)} and {cmd:e(r2_a_within)} use df_r_unadj.{p_end}
{phang} When {cmd:absorb()} contains only slope terms ({cmd:fe#c.x}, no level dimension), the
model has no intercept: no {cmd:_cons} row is reported and {cmd:e(tss)}/{cmd:e(r2)} use the
uncentered total sum of squares, matching {helpb reghdfe} and {helpb regress}{cmd:, noconstant}.{p_end}
{phang} Factor-variable regressors post the full Stata stripe in {cmd:e(b)}/{cmd:e(V)}, including
base levels (e.g. {cmd:1b.cat}) and omitted terms, matching {helpb reghdfe}. The levels are those of the
estimation sample, after the singletons are dropped. When a base level leaves with them, the model is
fitted twice: the iterations, timings and other diagnostics in {cmd:e()} are those of the second fit,
{cmd:e(N_full)} and {cmd:e(num_singletons)} those of the first, and any cache or profile file that was
asked for belongs to the first.{p_end}
{phang} When the total sum of squares is zero (a constant dependent variable), {cmd:e(r2)} and
{cmd:e(r2_within)} are missing rather than one, matching {helpb regress} and {helpb reghdfe}.
{cmd:e(tss)} and {cmd:e(rss)} are still reported as zero.{p_end}
{phang} With {cmd:vce(cluster ...)} and fewer than two clusters, point estimates are still posted
but the standard errors, {it:t} statistics, {it:p}-values, confidence intervals and the model
{it:F} are missing, again matching {helpb regress} and {helpb reghdfe}. This is the same
convention already used for a saturated design. The displayed table therefore matches
{helpb reghdfe}, but the posted {cmd:e(V)} does not: xhdfe writes a small negative sentinel on the
diagonal so that Stata's {cmd:sqrt(V[j,j])} evaluates to missing, whereas {helpb reghdfe} posts
zero. Code reading {cmd:e(V)} directly in this situation will therefore see a negative variance;
read {cmd:_se[]} or check {cmd:e(N_clust)} instead.{p_end}
{phang} With absorbed fixed effects, {cmd:_cons} is the constant recovered by the FE normalization,
mean({it:y}) - mean({it:X})*{it:b}. When a one-way {cmd:vce(cluster)} nests an absorbed intercept
dimension (every cluster is a union of its levels; a slope-only term {cmd:fe#c.x} has no levels,
whereas {cmd:fe##c.x} keeps them), the cluster sums of the residuals are exactly zero, and the
{cmd:_cons} row and column of {cmd:e(V)} are exactly {it:m}'{it:V}{it:m} and -{it:V}{it:m}, where
{it:m} = mean({it:X}) and {it:V} is the slope block of {cmd:e(V)}; this applies on every absorption
route and backend, but not with {cmd:tolerancemode(xhdfe-fast)}, instruments or {cmd:vce(dkraay)}.
That variance is zero when {it:m} = 0 or there are no regressors: {cmd:_se[_cons]} is then 0,
and the coefficient table shows the standard error, {it:t}, {it:p} and confidence interval of
{cmd:_cons} as missing. This does
not mean a structural parameter known without uncertainty; the constant is a normalization of the
absorbed effects. Saturated designs and fewer than two clusters keep the conventions above.{p_end}
{phang} A converged fit never posts a non-finite coefficient, and never posts a non-finite
standard error for a coefficient whose inference is identified; such a result is rejected with an
error instead of being reported.{p_end}
{phang} Finite inputs can nevertheless overflow FP64 cross-products at extreme scales (roughly
{cmd:abs(X) >= 1e153}). {cmd:xhdfe} then exits with an explicit error instead of treating every
slope as collinear; rescale the dependent variable and/or regressors before fitting again.{p_end}

{synoptset 24 tabbed}{...}
{syntab:Macros}
{synopt:{cmd:e(cmd)}}{cmd:xhdfe}{p_end}
{synopt:{cmd:e(cmdline)}}command as typed{p_end}
{synopt:{cmd:e(reghdfe_reference)}}reference version with {cmd:reghdfecompat}{p_end}
{synopt:{cmd:e(reghdfe_changes)}}conventions changed in the model or inference with {cmd:reghdfecompat}{p_end}
{synopt:{cmd:e(title)}}main estimation title{p_end}
{synopt:{cmd:e(title2)}}secondary title reporting the number of absorbed FE groups{p_end}
{synopt:{cmd:e(depvar)}}name of dependent variable{p_end}
{synopt:{cmd:e(indepvars)}}names of independent variables{p_end}
{synopt:{cmd:e(endogenous)}}endogenous regressor list after IV estimation{p_end}
{synopt:{cmd:e(exogenous)}}included exogenous regressor list after IV estimation{p_end}
{synopt:{cmd:e(instruments)}}excluded instrument list after IV estimation{p_end}
{synopt:{cmd:e(firststage_options)}}options passed to the first-stage fits after IV estimation{p_end}
{synopt:{cmd:e(firststage_inputs)}}original variable names required for a first-stage refit{p_end}
{synopt:{cmd:e(firststage_wvar)}}full weight variable name for a weighted IV fit{p_end}
{synopt:{cmd:e(firststage_ts)}}time declaration for IV refits with temporal slopes or Driscoll-Kraay inference{p_end}
{synopt:{cmd:e(opt_firststage_settings)}}stored runtime configuration for first-stage refits after IV estimation{p_end}
{synopt:{cmd:e(wtype)}}weight type, when weights are specified{p_end}
{synopt:{cmd:e(wexp)}}weight expression ({cmd:=} {it:exp}), when weights are specified{p_end}
{synopt:{cmd:e(absorb)}}absorbed FE list{p_end}
{synopt:{cmd:e(absvars)}}alias for absorbed FE list (reghdfe compatibility){p_end}
{synopt:{cmd:e(extended_absvars)}}extended absorbed FE list (reghdfe compatibility){p_end}
{synopt:{cmd:e(absorb_labels)}}labels shown for absorbed effects in output/savefes(){p_end}
{synopt:{cmd:e(dofmethod)}}DoF adjustment tokens applied; empty with {cmd:dofadjustments(exact)}{p_end}
{synopt:{cmd:e(dof_labels)}}labels used in the absorbed-DoF table, when posted{p_end}
{synopt:{cmd:e(clustvar)}}cluster variable list (if clustered){p_end}
{synopt:{cmd:e(vce)}}covariance type used by the fit, including defaults and shorthand{p_end}
{synopt:{cmd:e(vcetype)}}title used to label Std. Err.{p_end}
{synopt:{cmd:e(dkraay_timevar)}}tsset/xtset time variable used by {cmd:vce(dkraay)}{p_end}
{synopt:{cmd:e(resid)}}residuals variable name (if requested){p_end}
{synopt:{cmd:e(resid_id)}}fit identifier shared with the saved residuals (if requested){p_end}
{synopt:{cmd:e(group)}}group variable name (if requested){p_end}
{synopt:{cmd:e(individual)}}individual variable name when the individual effect is absorbed{p_end}
{synopt:{cmd:e(aggregation)}}group aggregation method (if requested){p_end}
{synopt:{cmd:e(marginsnotok)}}prediction types disallowed by {cmd:margins}{p_end}
{synopt:{cmd:e(predict)}}program used to implement {cmd:predict}{p_end}
{synopt:{cmd:e(footnote)}}program used to print the absorbed-DoF footnote{p_end}
{synopt:{cmd:e(estat_cmd)}}program used to implement supported {cmd:estat} subcommands{p_end}
{synopt:{cmd:e(properties)}}{cmd:b V}{p_end}
{synopt:{cmd:e(model)}}model label currently posted by xhdfe{p_end}
{synopt:{cmd:e(version)}}xhdfe version string{p_end}
{synopt:{cmd:e(tolerance_mode)}}absorber tolerance mode used by the command{p_end}
{synopt:{cmd:e(nowarn)}}posted when {cmd:nowarn} was specified{p_end}
{synopt:{cmd:e(auto_retry_status)}}label of {cmd:e(auto_retry_status_code)}: {cmd:ineligible}, {cmd:below_trigger},
{cmd:used}, {cmd:failed}, or {cmd:left_early}{p_end}
{synopt:{cmd:e(thread_limit_reason)}}label of {cmd:e(thread_limit_code)}: {cmd:none}, {cmd:runtime_capacity},
{cmd:auto_policy}, {cmd:auto_max_threads}, {cmd:openmp_unavailable}, {cmd:active_openmp_region}, or
{cmd:auto_team_coordination}{p_end}
{synopt:{cmd:e(gpu_backend_requested)}}requested backend resolved for the fit, when provided;
{cmd:cuda} for a documented CPU result of a CUDA request ({cmd:e(gpu_status_code)} = 7 or 9){p_end}
{synopt:{cmd:e(gpu_backend)}}effective backend when the ado resolves a choice,
when inherited CUDA is used, or when automatic upload dispatch falls back to CPU.
It is {cmd:cpu} for GPU status codes 7 and 9 and may be empty for an ordinary default CPU fit{p_end}
{synopt:{cmd:e(upload_route)}}{cmd:resident} or {cmd:conventional} when an active upload was considered for automatic dispatch{p_end}
{synopt:{cmd:e(upload_reason)}}reason an active upload led to conventional estimation{p_end}
{synopt:{cmd:e(gpu_status)}}GPU status label: {cmd:not_requested}, {cmd:used},
{cmd:backend_unavailable}, {cmd:gpu_absorption_not_converged},
{cmd:gpu_backend_failed}, {cmd:cpu_cache_or_profile_result}, {cmd:weighted_cpu_route},
or {cmd:cpu_restart_after_cuda}{p_end}
{synopt:{cmd:e(cuda_tail)}}label of {cmd:e(cuda_tail_code)}: {cmd:none}, {cmd:device-lsmr},
{cmd:host-mlsmr}, or {cmd:host-mlsmr-restart}{p_end}
{synopt:{cmd:e(cuda_tail_source)}}input passed to CPU MLSMR: {cmd:cuda_sweeps} or {cmd:original_data}, for the two labelled host routes{p_end}
{synopt:{cmd:e(reduced_pcg_reason)}}reason behind {cmd:e(reduced_pcg_status)}: {cmd:none} when accepted; the
ineligibility (e.g. {cmd:weights}, {cmd:iv}, {cmd:gpu}; {cmd:mobility_profile}, {cmd:absorption_cache} or
{cmd:fe_structure_cache} when a profile or a cache keeps a {cmd:reducedpcgcuda()} request out) or decline (e.g.
{cmd:stall}, {cmd:trigger}) reason;
{cmd:off} when switched off; {cmd:not_reached} when the fit took a path that never reaches the tier;
{cmd:cache} when another route's absorption was read from the absorption cache
(a tier result read back reports {cmd:none}, like the fit that wrote it){p_end}
{synopt:{cmd:e(slope_solver_request)}}effective slope solver mode for the fit{p_end}
{synopt:{cmd:e(slope_solver_source)}}source of that mode: {cmd:option}, {cmd:global}, {cmd:environment} or {cmd:builtin}{p_end}
{synopt:{cmd:e(slope_solver_used)}}published slope solver mode, or {cmd:none}{p_end}
{synopt:{cmd:e(slope_solver_status)}}{cmd:off}, {cmd:ineligible}, {cmd:declined}, {cmd:accepted} or, for an
eligible {cmd:slopesolver(auto)} fit whose trigger never fired, {cmd:not_triggered}{p_end}
{synopt:{cmd:e(slope_solver_reason)}}reason for the outcome{p_end}
{synopt:{cmd:e(slope_solver_tried)}}mode of the slope solver attempt made, accepted or declined, or {cmd:none}{p_end}
{synopt:{cmd:e(saturation_basis)}}{cmd:design_df} when the fit assigns {cmd:e(saturated)} from its design degrees of freedom{p_end}
{synopt:{cmd:e(reduced_pcg_fine_request)}}finer blocks in force for the fit: {cmd:auto} or a factor from
{cmd:1} to {cmd:8}{p_end}
{synopt:{cmd:e(reduced_pcg_fine_source)}}where that request came from: {cmd:option}, {cmd:global},
{cmd:environment} or {cmd:built-in}{p_end}
{synopt:{cmd:e(read_pretouch_source)}}where the first-touch policy came from: {cmd:option}, {cmd:global},
{cmd:environment} or {cmd:built-in}{p_end}
{synopt:{cmd:e(read_parallel_reason)}}why the parallel read was allowed or not (e.g. {cmd:qualified_host},
{cmd:host_not_qualified}, {cmd:no_marker}, {cmd:read_difference}); allowed reads still need enough rows{p_end}
{synopt:{cmd:e(read_parallel_final_reason)}}outcome of the fused reader{p_end}
{synopt:{cmd:e(read_parallel_limit_reason)}}reason for a planned reader-team cap, if any{p_end}
{synopt:{cmd:e(selection_parallel_reason)}}outcome of the marker selection{p_end}
{synopt:{cmd:e(checked_read_scope_reason)}}eligibility or completion of deferred sample checks{p_end}
{synopt:{cmd:e(read_sample_retry_reason)}}cause of a deferred sample-check retry{p_end}
{synopt:{cmd:e(read_sample_retry_stats)}}planned, observed team and active readers of that attempt{p_end}
{synopt:{cmd:e(performance_alerts)}}performance requests or attempts that were limited, refused, unavailable, ignored or unverified{p_end}
{synopt:{cmd:e(performance_decisions)}}additional admission and recourse decisions{p_end}
{synoptline}

{synoptset 24 tabbed}{...}
{syntab:Matrices}
{synopt:{cmd:e(first)}}first-stage partial R-squared, excluded-instrument F, numerator/denominator df, and p-value, and chi-squared statistic
after {cmd:ssc(t.df=inf)}; with {cmd:first} or {cmd:ffirst}{p_end}
{synopt:{cmd:e(first_gpu_used)}}GPU use for unrestricted and restricted first stages, one column per endogenous regressor{p_end}
{synopt:{cmd:e(b)}}coefficient vector{p_end}
{synopt:{cmd:e(V)}}variance-covariance matrix of the estimators{p_end}
{synopt:{cmd:e(dof_table)}}absorbed DoF table by FE dimension (if any){p_end}
{synopt:{cmd:e(omit_reason)}}omitted-regressor codes (1=collinear with FEs, 2=other collinearity){p_end}
{synopt:{cmd:e(cluster_diag)}}counts for each cluster combination (bitmask order){p_end}
{synopt:{cmd:e(opt_diagnostics)}}requests, dispatch decisions and observed execution for the current fit{p_end}
{synopt:{cmd:e(opt_tuning)}}values and sources of tuning parameters resolved during the fit{p_end}
{synoptline}

{synoptset 24 tabbed}{...}
{syntab:Functions}
{synopt:{cmd:e(sample)}}marks estimation sample unless {cmd:nosample} was specified{p_end}
{synoptline}

{pstd}
By default ({help xhdfe##opt_reporting:quietdisplay(on)}), and only on the Stata build on which the equivalence
was tested (StataNow 19.5 of 4 November 2026), {cmd:xhdfe} with its output suppressed ({cmd:quietly},
{cmd:capture}) computes the results that {cmd:ereturn display} would leave instead of running Stata's
coefficient-table machinery, which then shows nothing and whose first use in a Stata session costs tens of
milliseconds (it matters in loops, simulations and bootstraps of small fits): {cmd:r(table)}, identical bit for
bit, the hidden {cmd:r(level)}, {cmd:r(k_eform)}, {cmd:r(citype)}, {cmd:r(_r_z__CL)}, {cmd:r(_r_z_abs__CL)} and
{cmd:r(_collect_prefix_get)}, and the hidden {cmd:e(_r_z__CL)} and {cmd:e(_r_z_abs__CL)}; the table of absorbed
degrees of freedom is not built, and {cmd:s()} is left as that display and that table would leave it. Messages
displayed as errors still appear. It applies with {cmd:level()} equal
to {cmd:c(level)}, to estimates with one equation, no factor-variable or time-series operator in the coefficient
names, no zero coefficient, no negative or missing variance and no first-stage results, displayed with no option
other than {cmd:level()}, {cmd:noheader}, {cmd:notable}, {cmd:nofootnote} and {cmd:quietdisplay()}.
{cmd:ereturn display} runs as before under Stata's {cmd:collect} prefix and {cmd:table, command()}, which take
the confidence level from {cmd:ereturn display} itself (detected through {cmd:c(prefix)} for every command they
run); with {cmd:set coeftabresults off}, under which a suppressed {cmd:ereturn display} leaves no results; on the
GPU upload route; on other Stata builds; and with {cmd:quietdisplay(off)}. No environment variable takes part in
this choice.

{p2colreset}{...}

{marker optimisation_results}{...}
{title:Optimisation diagnostics}

{pstd}
Successful fits with a compatible interface store a versioned snapshot of their
optimisation decisions. The snapshot also accompanies estimates stored or saved
through Stata.

{phang2}{cmd:. matrix decisions = e(opt_diagnostics)}{p_end}
{phang2}{cmd:. display `"`e(opt_used)'"'}{p_end}
{phang2}{cmd:. display `"`e(opt_outcomes)'"'}{p_end}
{phang2}{cmd:. matrix list decisions}{p_end}
{phang2}{cmd:. display decisions[rownumb(decisions,"reduced_pcg_split"),colnumb(decisions,"used")]}{p_end}
{phang2}{cmd:. display `"`e(opt_diagnostic_detail)'"'}{p_end}
{phang2}{cmd:. matrix list e(opt_tuning)}{p_end}

{pstd}
Each row names an optimisation or execution path. Schema 3 reports 94 rows,
with 87 native paths and seven Stata rows. It appends {cmd:reduced_pcg_runs}
after the 93 rows of schema 2, which appended {cmd:reduced_pcg_joint_cuda}
after the 92 rows of schema 1, and preserves the nine columns. The
{help xhdfe##runtime_settings:runtime catalogue} has 204 definitions for
configuring a fit. Several settings can contribute to one diagnostic row.
The columns {cmd:request} and {cmd:source} describe the setting resolved for this fit.
Sources are 0 built-in, 1 option, 2 Stata global, 3 process environment, and
4 automatic dispatch. A missing request means that the path did not resolve
the setting. Configured values remain in {cmd:e(opt_settings)}.

{pstd}
{cmd:eligible} is 0 for an ineligible path, 1 for an eligible path, 2 when
different phases gave both answers, and -1 when the gate was not evaluated.
{cmd:attempts} counts path entries and {cmd:rejected} counts declined or
discarded attempts. {cmd:used} is 1 when the work contributed to a published
result or to an acceptance check on that result, 0 when it did not contribute,
and -1 when usage cannot be established. {cmd:effective} records the selected
route, observed quantity or completed action where available. Some effective
values, such as a cache write or the serial team size, apply when {cmd:used} is 0.

{pstd}
{cmd:e(opt_used)} lists the row names whose {cmd:used} value is 1.
{cmd:e(opt_outcomes)} gives {it:row=eligible/used/reason/fallback} for each
row, including unavailable or unverified use. Read the corresponding
row of {cmd:e(opt_diagnostics)} for its request, origin, counts and effective
value.

{pstd}
{cmd:e(opt_settings_mode)} reports the Stata settings mode.
{cmd:e(opt_settings)} and {cmd:e(opt_setting_origins)} keep configured
values and origins even if the corresponding path does not run.
{cmd:e(opt_setting_outcomes)} names each configured key, with outcomes
{cmd:overridden}, {cmd:not_read}, {cmd:consulted}, {cmd:used}, or
a path-specific reason. A consulted value may have decided a threshold
without its path being selected. See {cmd:e(opt_tuning)} for consumed
numeric values and {cmd:e(opt_diagnostics)} for the associated path.

{pstd}
{cmd:e(performance_alerts)} summarises reduced teams, rejected attempts, active requests that could not act,
and unavailable or unverified performance settings, including overridden settings.
{cmd:e(performance_alert_count)} counts those entries. {cmd:e(performance_decisions)} and
{cmd:e(performance_decision_count)} also record the automatic admission decisions and benign recourses.
One short note is displayed when relevant and the command runs noisily. These stored results are also available
after {cmd:quietly}. Read the complete diagnostic rows and setting outcomes for the underlying evidence.
For example, {cmd:. display e(performance_alerts)} and {cmd:. matrix list e(opt_tuning)} show the explanation
and the observed thread counts. A missing or older diagnostics interface is reported as unavailable or unverified.

{pstd}
{cmd:e(opt_firststage_settings)} records the runtime snapshot and the origins
used to configure auxiliary first-stage fits after IV estimation. A refit
uses the original configuration even if the session or individual Stata
globals have since changed. It leaves the original fit's named caches and
mobility profile alone. The auxiliary fits omit the CUDA hybrid setting.
Estimates saved before runtime snapshots were
introduced keep their original first-stage replay behaviour.

{pstd}
{cmd:reason} codes are 0 no refusal, 1 not evaluated, 2 off, 3 ineligible,
4 eligible without a trigger, 5 declined or discarded, 6 cached provenance,
7 unavailable, 8 usage unverified, and 9 accepted compatibility syntax without
an implementation. {cmd:e(opt_diagnostic_detail)} supplies the reason for
each named row as {it:row=reason}. A refusal can be present alongside an
accepted continuation in the same row. {cmd:fallback} codes are 0 none
recorded, 1 baseline, 2 conventional estimator, 3 CPU, 4 CUDA, 5 coarse
blocks, 6 full operator, 7 host controller, 8 MAP, 9 MLSMR, 10 refit, 11 cache,
and 12 serial. An ineligible path can have a known alternative even when no
attempt ran.

{pstd}
Method codes in {cmd:absorption_method} and {cmd:auto_method} are 0 Auto,
1 Gauss-Seidel, 2 symmetric Gauss-Seidel, 3 Jacobi, 4 Schwarz, 5 LSMR, 6 MLSMR,
7 Auto-MLSMR, 8 reduced PCG and 9 Krylov PCG or an accepted reduced slope solver.
For the resident route, the
effective codes are 0 identity, 1 group projection and 2 Schur PCG.
{cmd:preconditioner} uses 0 identity, 1 diagonal, 2 dense Schwarz and 3 additive
Schwarz. {cmd:acceleration} uses 1 CPU Irons-Tuck and 2 CUDA Irons-Tuck.
{cmd:mlsmr_rhs} uses 1 batched and 2 lockstep. {cmd:cg_restart} uses 1 host
MLSMR, 2 device LSMR and 3 device MAP. {cmd:gpu_backend} uses 0 CPU, 1 CUDA
and 2 Metal. {cmd:cuda_tail} requests 0 off, 1 adaptive or 2 forced, with
effective codes 1 device LSMR, 2 host MLSMR from CUDA sweeps and 3 host MLSMR
from the original data. See {cmd:e(cuda_tail)} and {cmd:e(cuda_tail_source)}.

{pstd}
The reduced PCG request rows include {cmd:reduced_pcg}, {cmd:reduced_pcg_cuda},
{cmd:reduced_pcg_fine}, {cmd:reduced_pcg_joint}, {cmd:reduced_pcg_split},
{cmd:reduced_pcg_runs} and {cmd:reduced_pcg_device}. In the main row the
effective value is 1 for CPU and 2 for CUDA. Fine uses -1 for an automatic
request and 1 through 8 for a factor. The effective joint, split and runs
quantities count factor or operator
applications. Device uses 1 for device control and 2 for the diagnostic
lockstep mode. {cmd:reduced_pcg_chat_stop} gives the target when that policy
was active. {cmd:tiled_normal} counts blocks collected by the tiled check.
{cmd:reduced_pcg_companion} describes the optional companion stopping
condition. {cmd:joint_probe_team}, {cmd:joint_pattern_team} and
{cmd:joint_values_team} give the formed team for each accepted or discarded
factor-building phase. A formed team can be observed before the factor is
refused.

{pstd}
{cmd:auto_retry} records the {help xhdfe##auto_retry:retry} of the CPU or of CUDA. {cmd:early_routing}
records a handover to that retry before the primary solve finishes.
{cmd:auto_two_fe_shape} identifies the small two-effect CPU sweep choice
and {cmd:auto_mlsmr_full_probe} the full-data check of the sampled MLSMR
choice. {cmd:krylov_probe} records the capped Jacobi-PCG probe before
Schwarz. {cmd:mlsmr_difficulty_gate} records the MLSMR attempt on the same
difficult-design route before Schwarz.

{pstd}
{cmd:reduced_pcg_cuda_residual} records CUDA recomputation of the reduced
residual for the stopping rule. {cmd:cuda_weighted_completion} records
device LSMR completion on eligible weighted fits. {cmd:cuda_adaptive_cg}
records the probe that can select device CG after preliminary sweeps.
{cmd:precision_continuation} records a refinement after the original-fit
checks request it. {cmd:savefe_projection} records the separate projection
that can supply published coefficients after capturing effects.

{pstd}
{cmd:slope_solver} codes are 1 off, 2 Schur, 3 network, 4 direct and 5 auto.
{cmd:slope_scores}, {cmd:slope_csr_owner}, {cmd:slope_cg_accept} and
{cmd:slope_fuse} describe their own accepted work. The accepted engine
diagnostics in {cmd:e(slope_solver_*)} give further detail.

{pstd}
{cmd:absorption_cache}, {cmd:fe_structure_cache} and {cmd:mobility_profile}
request 0 off, 1 auto, 2 read or 3 write. In the cache rows, effective 1 is
an accepted read and effective 2 is a completed write. Cached results with
insufficient provenance do not imply that a fresh optimisation ran.
{cmd:fe_recovery} uses 0 MAP, 1 reuse of captured effects, 2 mixed MAP,
3 MAP seeded by captured effects and 4 MLSMR. Its request codes are 0 MAP
and 1 hybrid.
{cmd:stored_residuals} uses 1 for the fit vector and 2 for a separate
accepted projection. {cmd:huge_pages} reports the request and outcome of the
page advice. An accepted advice call leaves actual backing unverified.

{pstd}
{cmd:threads} reports the largest observed estimation or input-read team.
{cmd:parallel_read} uses request -1 for host qualification, 0 for off and
1 for on. {cmd:read_pretouch} records stores into buffers whose read was
kept. {cmd:e(opt_diagnostic_scope)} names the conventional or resident
route. The resident route uses {cmd:resident_route},
{cmd:resident_geometry_cache} and {cmd:resident_sample_read}, with the
conventional-only rows marked out of scope. An automatic upload rejection
before the solver can be ineligible without an attempted resident fit.
{cmd:compatibility} flags compatibility-only syntax in conventional fits.
{cmd:e(opt_compat_ignored)} names those options.
{cmd:omit_sample_marker} records whether {cmd:nosample} suppressed the
publication of {cmd:e(sample)}.

{pstd}
{cmd:symmetric_sweep} refers to the reverse part of an accepted sweep.
{cmd:jacobi_relaxation} holds the relaxation actually applied.
{cmd:quiet_display} and {cmd:sort_preserve} describe the corresponding
Stata dispatch. {cmd:wide_id_read}, {cmd:fused_read}, {cmd:sparse_rank},
{cmd:packed_layout} and {cmd:absorption_input_copy} concern data preparation
and layout. {cmd:cluster_fusion}, {cmd:cluster_shared_passes},
{cmd:fit_stats_chunked}, {cmd:collinearity_fixed}, and {cmd:dof_observed_prefix}
describe inference and fit-statistic computations.
{cmd:cuda_exact_tree}, {cmd:exact_cpu_projection}, {cmd:weighted_cell_projection},
{cmd:group_individual_direct} and {cmd:group_cuda_reference} identify the
corresponding projection or check. {cmd:weighted_cpu_route} identifies
weighted CUDA requests whose fit was routed to the CPU.

{pstd}
{cmd:auto_team} reports a reduction of the automatic team due to concurrent
fits by the same user. {cmd:slope_team_indexers} reports parallel indexing
for heterogeneous slopes. {cmd:tls_column_blocks} records column blocking
for per-thread sums. {cmd:packed_fused} and {cmd:packed_polish} report fused
passes and subsequent refinement sweeps in the packed layout.
{cmd:group_fused_operator} records fused parallel regions for the
group/individual absorption operator.

{pstd}
{cmd:mlsmr_domains} records the accepted domain count. The
{cmd:mlsmr_full_*} and {cmd:mlsmr_reduced_*} entries of {cmd:e(opt_tuning)}
count full and reduced factors by type. The build request is coded 0 assembled,
1 reference or 2 legacy. The edge-order request is 0 sorted or 1 hash. The
non-dense reduced factor request is 0 auto, 1 diagonal, 2 approximate Cholesky,
3 incomplete Cholesky, 4 sparse LDLT or 5 another setting. The domain
diagnostic records a refusal or fallback to diagonal when observed.
{cmd:mlsmr_block_elimination} and {cmd:mlsmr_csr_domains} count domains
using block elimination or CSR storage of eliminated-level connections.
{cmd:mlsmr_parallel_schur} counts domains with observed parallel Schur
assembly. {cmd:mlsmr_ac_arena} and {cmd:mlsmr_ac_buckets} report arena
allocation and bucket ordering for approximate Cholesky factors.
{cmd:mlsmr_skip_pairs} records exclusions of configured dimension pairs.
{cmd:e(opt_mlsmr_skipped_pairs)} lists matched explicit exclusions in
one-based fixed-effect dimension order. {cmd:mlsmr_parallel_apply} and
{cmd:mlsmr_disjoint_apply} use the first preconditioner application on each
nonzero right-hand side. {cmd:mlsmr_factor_products} counts the prepared
products used by the accepted lockstep solve.
{cmd:mlsmr_ac_dedup} counts factors with an observed degree update from
deduplication. Bucket ordering is a condition for that update. The request
can remain on when the update is ineligible or no duplicate requires it.

{pstd}
{cmd:multiway_input_copies} and {cmd:multiway_score_copies} report the
copy-avoiding paths, with effective values counting materialised copies.
{cmd:cg_handoff} uses 1 for a divergence-triggered handover or 2 for an
iteration-cap handover. The opt-in {cmd:cuda_accuracy_retry} uses 1 for a
residual request and 2 for a forward-accuracy request, with effective values
1 through 3 for warm stages and 4 for a cold solve. {cmd:cuda_forward_probe}
counts the sweeps of the probe that accompanies the published CUDA result.

{pstd}
{cmd:e(opt_tuning)} lists resolved limits and policies with their sources.
{cmd:e(opt_tuning_keys)} maps the matrix names to the complete runtime keys.
Redundant aliases use the same row. A setting
whose dispatch was never evaluated can be absent from this matrix.
The diagnostics of a particular optimisation are separate from the
coefficient, covariance, convergence and backend diagnostics already in
{cmd:e()}. Earlier estimates and older plug-ins may lack this schema.


{marker contact}{...}
{title:Authors}

{pstd}Miguel Portela{break}
NIPE / Universidade do Minho and BPLIM / Banco de Portugal{break}
Email: miguel.portela@eeg.uminho.pt{break}
Website: {browse "https://reisportela.github.io":https://reisportela.github.io}{p_end}

{pstd}Tiago Tavares{break}
NIPE / Universidade do Minho{break}
Email: tgstavares@eeg.uminho.pt{break}
Website: {browse "https://www.tgstavares.com":https://www.tgstavares.com}{p_end}

{pstd}Only the listed human authors are authors or co-authors of {cmd:xhdfe}. No software tool or AI system is credited as an author or co-author.{p_end}


{marker support}{...}
{title:Support and updates}

{pstd}Released builds of {cmd:xhdfe} are installed via {cmd:net install} from the
online Stata site published by {cmd:xhdfe-xfe}:
{browse "https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata"}.{p_end}
{pstd}For local development checkouts or unzipped release bundles,
{cmd:net install} can also point at the local {cmd:stata/} folder that contains
{cmd:stata.toc}, {cmd:xhdfe.pkg}, and the platform plugin.{p_end}
{pstd}For building the plugin or running validation tests, see the repository README.{p_end}


{marker acknowledgements}{...}
{title:Acknowledgements}

{pstd}
xhdfe is a reimplementation built to validate against and interoperate with prior work. Full credit goes to:
{p_end}
{phang2}{bf:reghdfe} by Sergio Correia (Stata) - {browse "https://github.com/sergiocorreia/reghdfe":Github}{p_end}
{phang2}{bf:fixest} by Laurent Berge and contributors (R) - {browse "https://github.com/lrberge/fixest":Github}{p_end}
{phang2}{bf:pyfixest} by Alexander Fischer and collaborators (Python) - {browse "https://pyfixest.org/":pyfixest.org},
{browse "https://github.com/py-econometrics/pyfixest":Github}{p_end}
{phang2}{bf:FixedEffectModels.jl} by Matthieu Gomez and collaborators (Julia) - {browse "https://github.com/FixedEffects/FixedEffectModels.jl":Github}{p_end}
{phang2}{bf:within} by Alexander Fischer and Kristof Schroeder (Rust and Python) - {browse "https://github.com/py-econometrics/within":Github}{p_end}
{phang2}{bf:fereg} by Johannes F. Schmieder (Stata) - {browse "https://github.com/johannes-schmieder/fereg":Github}{p_end}
{phang2}{bf:fixreg} by Leo Liu (Stata, Python and R; a different package, named {cmd:fereg} until December 2026) -
{browse "https://github.com/leoliu0/fixreg":Github}{p_end}
{phang2}{bf:reghdfejl} by David Roodman (Stata front end to FixedEffectModels.jl) -
{browse "https://github.com/droodman/reghdfejl":Github}{p_end}

{pstd}
The {it:within} materials of Fischer and Schroeder, with their 2026 paper, were the direct starting point for
xhdfe's graph-preconditioned MLSMR/additive-Schwarz route: the factor-pair graph decomposition, the
bipartite-Laplacian representation, the approximate-Cholesky local solves and the additive-Schwarz
preconditioner inside modified LSMR are their contribution.{p_end}

{pstd}
The {help xhdfe##reduced_pcg:reduced-system tier} of version 2.32 ({cmd:reduced-pcg}) follows the design
implemented in {cmd:fereg} 0.6.0 and described in Schmieder (2026), and cites it as such: with two to five fixed
effects, it eliminates exactly the effect with the most levels and solves the remaining system by
Jacobi-preconditioned conjugate gradients. Which effect is eliminated, the range of two to five effects, the
joint treatment of up to eight columns per pass, the limit of 1,500 iterations for that stage and the form of
its stall test (the residual must halve within each window of iterations) follow {cmd:fereg}. Since 2.44.0
xhdfe also applies it on the CPU to more than five effects. As Schmieder (2026) notes, the elimination is the
block reduction of Somaini and Wolak (2016), and iterative solutions have precedents in Abowd, Creecy and
Kramarz (2002) and in Mittag (2019). xhdfe does not implement what
Schmieder (2026) presents as {cmd:fereg}'s distinguishing contribution in this step, the escalation to
stronger preconditioners, including combinatorial multigrid, on poorly connected data: where the
Jacobi-preconditioned iteration stalls, xhdfe hands the fit to its previous routes. xhdfe's part is an
independent C++ implementation inside its own routing, acceptance certificate, fallbacks, diagnostics and
Stata, Python and R front ends. xhdfe contains no {cmd:fereg} source code; its C++ implementation was
written after studying the paper and {cmd:fereg}'s public source. Two changes of version 2.31.0 followed benchmarks against {cmd:fereg}: reading the Stata
data in parallel on qualified hosts, as {cmd:fereg} does, and larger automatic thread teams (one thread per
25,000 rows instead of 500,000), where {cmd:fereg} by default uses all logical processors and sizes the
parallel work of each stage by its amount of work. {cmd:fereg} credits the precedent of parallel copying
from Stata to David Roodman's {cmd:julia} package (Roodman 2025).{p_end}

{pstd}
The performance work of November 2026 (versions 2.32 to 2.34) was measured against successive releases of
Schmieder's {cmd:fereg}, from 0.6.0 to 0.6.7, on public benchmark datasets and on large linked panels. In the
same month we studied Leo Liu's package, then named {cmd:fereg} and now {cmd:fixreg}, for Stata, Python and R,
whose solver, in its author's words, "eliminates the largest fixed effect exactly and solves the remaining
system with a preconditioned conjugate-gradient method on cell-compressed sufficient statistics". We compared
it with xhdfe's reduced-system tier on a large panel. The comparison informed version 2.34.2's
CPU operator prefetch and work on Stata input, fit statistics and sample marking, implemented
in xhdfe. {cmd:reghdfejl}, by David Roodman, runs {cmd:FixedEffectModels.jl}
from Stata through his {cmd:julia} package and is a comparison engine in the Stata benchmarks.{p_end}

{pstd}
Leo Liu's {cmd:fixreg} also informed the use of {cmd:marksample, novarlist} for unrestricted,
unweighted samples and the multicolour SSOR formulation in xhdfe.{p_end}

{pstd}
The numerical methods that xhdfe exposes are established ones and are cited as such in the
{help xhdfe##references:References}: partialling out by the Frisch-Waugh-Lovell theorem, alternating
projections as applied to fixed effects by Guimaraes and Portugal (2010) and Gaure (2013) and as implemented
in {cmd:reghdfe} (Correia 2017), conjugate gradients (Hestenes and Stiefel 1952), LSMR (Fong and Saunders
2011) and the Irons-Tuck acceleration (Irons and Tuck 1969). The approximate-Cholesky local solves of the
graph-preconditioned route are those that Fischer and Schroeder take from the Laplacian-solver literature
(Spielman and Teng 2014; Gao, Kyng and Spielman 2026). Multiway clustering follows Cameron, Gelbach and Miller
(2011) and {cmd:vce(dkraay)} follows Driscoll and Kraay (1998).{p_end}

{pstd}
Comparison packages, current releases checked at their sources on 21 November 2026: {cmd:reghdfe} 6.14.1
(8 July 2026), {cmd:fixest} 0.14.2 (CRAN, 26 June 2026), {cmd:pyfixest} 0.70.0 (8 November 2026),
{cmd:FixedEffectModels.jl} 2.2.1 (16 November 2026), {cmd:fereg} by Schmieder 0.6.7 (20 November 2026) and
{cmd:fereg} by Liu 0.5.0 (21 November 2026), since renamed {cmd:fixreg}. {cmd:reghdfejl} was benchmarked at 1.1.9, its GitHub release of
12 October 2026.{p_end}

{pstd}
We thank Paulo Guimaraes (Banco de Portugal), Marta Silva
(Banco de Portugal), and Nelson Areal (EEG / UMinho) for valuable interactions across
different parts of the project. We especially thank Sergio Correia for feedback on
benchmarking, tolerances, and {cmd:reghdfe}-comparable validation. Nelson Areal and Miguel Portela presented
"Parallel and Cross-Language Computing: A Hands-On Workshop for Empirical Researchers" at BPLIM's Workshop on
{it:Speeding Up Empirical Research: Tools and Techniques for Fast Computing}
({browse "https://github.com/BPLIM/Workshops/tree/master/BPLIM2025":BPLIM2025}), where we
shared an earlier version of this proof of concept. We also
thank Universidade do Minho, Banco de Portugal, and FCT - Portuguese Foundation
for Science and Technology (UID/03182/2025) for financial support. All remaining errors are
ours. The usual disclaimer applies.{p_end}


{marker references}{...}
{title:References}

{pstd}
Selected references for high-dimensional fixed effects and related software include:{p_end}

{phang}
Portela, Miguel, and Tiago Tavares. 2026. "{cmd:xhdfe}: High-dimensional fixed effects
regression via a C++ backend." Version 2.47.0.
{browse "https://github.com/reisportela/xhdfe-xfe":https://github.com/reisportela/xhdfe-xfe}.{p_end}

{phang}
Cornelissen, Thomas. 2008. "The Stata command {cmd:felsdvreg} to fit a linear model with two
high-dimensional fixed effects." {it:Stata Journal} 8(2): 170-189.
{browse "https://doi.org/10.1177/1536867X0800800202":doi:10.1177/1536867X0800800202}.{p_end}

{phang}
Guimaraes, Paulo, and Pedro Portugal. 2010. "A simple feasible procedure to fit models with
high-dimensional fixed effects." {it:Stata Journal} 10(4): 628-649.
{browse "https://doi.org/10.1177/1536867X1101000406":doi:10.1177/1536867X1101000406}.{p_end}

{phang}
Gaure, Simen. 2013. "OLS with multiple high dimensional category variables."
{it:Computational Statistics & Data Analysis} 66: 8-18.
{browse "https://doi.org/10.1016/j.csda.2013.03.024":doi:10.1016/j.csda.2013.03.024}.{p_end}

{phang}
Correia, Sergio. 2016. "{cmd:reghdfe}: Estimating linear models with multi-way fixed effects."
2016 Stata Conference, Stata Users Group.
{browse "https://EconPapers.repec.org/RePEc:boc:scon16:24":https://EconPapers.repec.org/RePEc:boc:scon16:24}.{p_end}

{phang}
Correia, Sergio. 2017. "Linear models with high-dimensional fixed effects: An efficient and feasible
estimator." Working paper (the estimator that {cmd:reghdfe} implements).
{browse "http://scorreia.com/research/hdfe.pdf":http://scorreia.com/research/hdfe.pdf}.{p_end}

{phang}
Constantine, Noah, and Sergio Correia. 2021. "{cmd:reghdfe}: Stata module for linear and
instrumental-variable/GMM regression absorbing multiple levels of fixed effects."
{browse "https://ideas.repec.org/c/boc/bocode/s457874.html":https://ideas.repec.org/c/boc/bocode/s457874.html}.{p_end}

{phang}
Correia, Sergio, Paulo Guimaraes, and Tom Zylkin. 2020. "Fast Poisson estimation with
high-dimensional fixed effects." {it:Stata Journal} 20(1): 95-115.
{browse "https://doi.org/10.1177/1536867X20909691":doi:10.1177/1536867X20909691}.{p_end}

{phang}
Berge, Laurent R., Kyle Butts, and Grant McDermott. 2026. "Fast and user-friendly
econometrics estimations: The R package {cmd:fixest}." {it:arXiv preprint} arXiv:2601.21749.
{browse "https://doi.org/10.48550/arXiv.2601.21749":doi:10.48550/arXiv.2601.21749}.{p_end}

{phang}
The PyFixest Authors. "{cmd:pyfixest}: Fast high-dimensional fixed effect estimation in
Python." Python package.
{browse "https://pyfixest.org/":https://pyfixest.org/} and
{browse "https://github.com/py-econometrics/pyfixest":https://github.com/py-econometrics/pyfixest}.{p_end}

{phang}
FixedEffects.jl contributors. 2025. "{cmd:FixedEffectModels.jl}: Fast Estimation of Linear
Models with IV and High Dimensional Categorical Variables." Julia package.
{browse "https://github.com/FixedEffects/FixedEffectModels.jl":https://github.com/FixedEffects/FixedEffectModels.jl}.{p_end}

{phang}
Abowd, John M., Robert H. Creecy, and Francis Kramarz. 2002. "Computing person and firm effects using linked
longitudinal employer-employee data." Longitudinal Employer-Household Dynamics Technical Paper TP-2002-06,
U.S. Census Bureau.{p_end}

{phang}
Mittag, Nikolas. 2019. "A simple method to estimate large fixed effects models applied to wage determinants."
{it:Labour Economics} 61: 101766.
{browse "https://doi.org/10.1016/j.labeco.2019.101766":doi:10.1016/j.labeco.2019.101766}.{p_end}

{phang}
Somaini, Paulo, and Frank A. Wolak. 2016. "An algorithm to estimate the two-way fixed effects model."
{it:Journal of Econometric Methods} 5(1): 143-152.
{browse "https://doi.org/10.1515/jem-2014-0008":doi:10.1515/jem-2014-0008}.{p_end}

{phang}
Roodman, David. 2025. "Julia as a universal platform for statistical software development."
{it:Stata Journal} 25(2): 255-284.
{browse "https://doi.org/10.1177/1536867X251341105":doi:10.1177/1536867X251341105}.{p_end}

{phang}
Fischer, Alexander, and Kristof Schroeder. 2026. "Graph Preconditioning for High-Dimensional Fixed Effects
Regression." Mimeo, draft of June 2026.
{browse "https://github.com/py-econometrics/within-paper":https://github.com/py-econometrics/within-paper}.{p_end}

{phang}
Fischer, Alexander, and Kristof Schroeder. "{cmd:within}: Fast solvers for high-dimensional fixed effects."
Rust crate and Python package.
{browse "https://github.com/py-econometrics/within":https://github.com/py-econometrics/within}.{p_end}

{phang}
Schmieder, Johannes F. 2026. "{cmd:fereg}: Fast high-dimensional fixed-effects regressions in Stata."
CEPR Discussion Paper No. 22170. CEPR Press, Paris & London.
{browse "https://cepr.org/publications/dp22170":https://cepr.org/publications/dp22170}. Author's copy,
November 2026:
{browse "https://johannes-schmieder.com/papers/fereg.pdf":https://johannes-schmieder.com/papers/fereg.pdf}.
Software:
{browse "https://github.com/johannes-schmieder/fereg":https://github.com/johannes-schmieder/fereg}.{p_end}

{phang}
Liu, Leo. "{cmd:fixreg}: Fast high-dimensional fixed-effects regressions for Stata, Python and R, on one
Rust core." Named {cmd:fereg} until December 2026.
{browse "https://github.com/leoliu0/fixreg":https://github.com/leoliu0/fixreg}.{p_end}

{phang}
Roodman, David. "{cmd:reghdfejl}: High-dimensional fixed-effect estimation in Stata using Julia."
{browse "https://github.com/droodman/reghdfejl":https://github.com/droodman/reghdfejl}.{p_end}

{pstd}
Numerical methods and inference:{p_end}

{phang}
Frisch, Ragnar, and Frederick V. Waugh. 1933. "Partial time regressions as compared with individual
trends." {it:Econometrica} 1(4): 387-401.
{browse "https://doi.org/10.2307/1907330":doi:10.2307/1907330}.{p_end}

{phang}
Lovell, Michael C. 1963. "Seasonal adjustment of economic time series and multiple regression analysis."
{it:Journal of the American Statistical Association} 58(304): 993-1010.
{browse "https://doi.org/10.1080/01621459.1963.10480682":doi:10.1080/01621459.1963.10480682}.{p_end}

{phang}
Hestenes, Magnus R., and Eduard Stiefel. 1952. "Methods of conjugate gradients for solving linear
systems." {it:Journal of Research of the National Bureau of Standards} 49(6): 409-436.
{browse "https://doi.org/10.6028/jres.049.044":doi:10.6028/jres.049.044}.{p_end}

{phang}
Irons, Bruce M., and Robert C. Tuck. 1969. "A version of the Aitken accelerator for computer iteration."
{it:International Journal for Numerical Methods in Engineering} 1(3): 275-277.
{browse "https://doi.org/10.1002/nme.1620010306":doi:10.1002/nme.1620010306}.{p_end}

{phang}
Fong, David Chin-Lung, and Michael Saunders. 2011. "LSMR: An iterative algorithm for sparse least-squares
problems." {it:SIAM Journal on Scientific Computing} 33(5): 2950-2971.
{browse "https://doi.org/10.1137/10079687X":doi:10.1137/10079687X}.{p_end}

{phang}
Spielman, Daniel A., and Shang-Hua Teng. 2014. "Nearly linear time algorithms for preconditioning and
solving symmetric, diagonally dominant linear systems."
{it:SIAM Journal on Matrix Analysis and Applications} 35(3): 835-885.
{browse "https://doi.org/10.1137/090771430":doi:10.1137/090771430}.{p_end}

{phang}
Gao, Yuan, Rasmus Kyng, and Daniel A. Spielman. 2026. "AC(k): Robust solution of Laplacian equations by
randomized approximate Cholesky factorization." {it:SIAM Journal on Scientific Computing} 48(3):
A1643-A1684. {browse "https://doi.org/10.1137/24M1673577":doi:10.1137/24M1673577}.{p_end}

{phang}
Cameron, A. Colin, Jonah B. Gelbach, and Douglas L. Miller. 2011. "Robust inference with multiway
clustering." {it:Journal of Business & Economic Statistics} 29(2): 238-249.
{browse "https://doi.org/10.1198/jbes.2010.07136":doi:10.1198/jbes.2010.07136}.{p_end}

{phang}
Driscoll, John C., and Aart C. Kraay. 1998. "Consistent covariance matrix estimation with spatially
dependent panel data." {it:Review of Economics and Statistics} 80(4): 549-560.
{browse "https://doi.org/10.1162/003465398557825":doi:10.1162/003465398557825}.{p_end}

{pstd}
Worker-firm (AKM) leave-out layer (see {helpb xhdfeakm} and {helpb xhdfegelbach}):{p_end}

{phang}
Saggio, Raffaele. "{cmd:LeaveOutTwoWay}: Leave-out estimation of variance components."
MATLAB package (the canonical Kline-Saggio-Soelvsten implementation).
{browse "https://github.com/rsaggio87/LeaveOutTwoWay":https://github.com/rsaggio87/LeaveOutTwoWay}.{p_end}

{phang}
Lamadon, Thibaut, and Adam A. Oppenheimer. "{cmd:pytwoway}: Two-way fixed-effect models for
worker-firm data in Python."
{browse "https://github.com/tlamadon/pytwoway":https://github.com/tlamadon/pytwoway}.{p_end}

{phang}
Abowd, John M., Francis Kramarz, and David N. Margolis. 1999. "High wage workers and high
wage firms." {it:Econometrica} 67(2): 251-333.{p_end}

{phang}
Andrews, Martyn J., Len Gill, Thorsten Schank, and Richard Upward. 2008. "High wage workers
and low wage firms: negative assortative matching or limited mobility bias?"
{it:Journal of the Royal Statistical Society A} 171(3): 673-697.{p_end}

{phang}
Kline, Patrick, Raffaele Saggio, and Mikkel Soelvsten. 2020. "Leave-out estimation of variance
components." {it:Econometrica} 88(5): 1859-1898.{p_end}

{phang}
Andrews, Isaiah, and Anna Mikusheva. 2016. "A geometric approach to nonlinear
econometric models." {it:Econometrica} 84(3): 1249-1264.{p_end}

{phang}
Gelbach, Jonah B. 2016. "When do covariates matter? And which ones, and how much?"
{it:Journal of Labor Economics} 34(2): 509-543. (Also the {cmd:b1x2} Stata package.){p_end}


{title:Also see}

{psee}
Companion command in the same package: {helpb xfepout} (partials out / residualizes
variables against multiple high-dimensional fixed effects on the same C++ core;
no coefficient table).{p_end}

{psee}
Worker-firm (AKM) post-estimation on the same backend: {helpb xhdfeakm}
(leave-out KSS variance decomposition, component standard errors,
weak-identification confidence intervals), {helpb xhdfeconnected}
(leave-one-out connected set as a sample-preparation utility) and
{helpb xhdfegelbach} (Gelbach decomposition).{p_end}

{psee}
GPU setup and resident data: {helpb xhdfegpu}, {helpb xhdfeupload} and {helpb xhdfe_rgpu}.{p_end}

{psee}
Gelbach inference and output: {helpb xhdfegelbachbootstrap}, {helpb xhdfegelbachetable} and {helpb xhdfegelbachcoefplot}.{p_end}

{psee}
Worked examples: {helpb xhdfe_examples}.{p_end}
