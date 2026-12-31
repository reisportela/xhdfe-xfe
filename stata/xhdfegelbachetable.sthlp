{smcl}
{* *! version 1.0.1  31dec2026}{...}
{vieweralsosee "xhdfegelbach" "help xhdfegelbach"}{...}
{vieweralsosee "xhdfegelbachbootstrap" "help xhdfegelbachbootstrap"}{...}
{vieweralsosee "xhdfegelbachcoefplot" "help xhdfegelbachcoefplot"}{...}
{title:Title}

{p2colset 5 28 30 2}{...}
{p2col :{cmd:xhdfegelbachetable} {hline 2}}Multi-panel Gelbach tables{p_end}
{p2colreset}{...}

{pstd}{bf:Version 1.0.1 (31dec2026), distributed with xhdfegelbach 1.7.3.}{p_end}


{title:Syntax}

{p 8 15 2}
{cmd:xhdfegelbachetable}
[{cmd:,} {it:options}]

{synoptset 28 tabbed}{...}
{synopthdr}
{synoptline}
{synopt :{opt panels(type)}}{cmd:all}, {cmd:levels}, {cmd:share_base}/{cmd:share_full}, or {cmd:share_movement}/{cmd:share_explained}{p_end}
{synopt :{opt format(type)}}{cmd:display} (default), {cmd:markdown}/{cmd:md}, {cmd:latex}/{cmd:tex}, {cmd:html}, or {cmd:csv}{p_end}
{synopt :{opt focal(names)}}unique X1 names; default {cmd:r(focal_names)}, then {cmd:r(x1_names)}{p_end}
{synopt :{opt keep(pattern)}}retain component names matching a regular expression{p_end}
{synopt :{opt drop(pattern)}}drop matching retained component names{p_end}
{synopt :{opt exact}}interpret keep/drop as exact name lists{p_end}
{synopt :{opt labels(spec)}}colon-separated {it:group = display label} entries, one per group{p_end}
{synopt :{opt noother}}suppress the default {cmd:Other (filtered)} aggregate and warn that filtered rows do not close{p_end}
{synopt :{opt digits(#)}}printed decimal places, 0 through 12; default 3{p_end}
{synopt :{opt caption(text)}}caption for Markdown, LaTeX or HTML files{p_end}
{synopt :{opt notes(text)}}additional note, shown in the Results window for CSV output{p_end}
{synopt :{opt level(#)}}analytic confidence level; default {cmd:c(level)}{p_end}
{synopt :{opt interval(type)}}{cmd:auto} (default), {cmd:normal}, or require {cmd:bootstrap}{p_end}
{synopt :{opt sharetol(#)}}override the inherited absolute share-denominator threshold with a nonnegative number{p_end}
{synopt :{opt sharetmin(#)}}override the inherited weak-denominator t threshold with a nonnegative number{p_end}
{synopt :{opt saving(filename)}}write the selected format to a file; {cmd:display} writes plain text{p_end}
{synopt :{opt replace}}replace an existing output file{p_end}
{synoptline}
{p2colreset}{...}


{title:Description}

{pstd}
This command must immediately follow a converged {cmd:xhdfegelbach} or
{cmd:xhdfegelbachbootstrap}; any intervening r-class command can overwrite the
result. It reports the base endpoint, selected component contributions, total
movement and full endpoint. The three panels are levels, signed shares of the
base coefficient and signed shares of total movement. The aliases
{cmd:share_full} and {cmd:share_explained} match the reviewed PyFixest
reporting vocabulary. {opt focal()} accepts X1 names only; the normalization-
dependent implicit {cmd:_cons} row is deliberately unavailable in this table
surface.{p_end}

{pstd}
After {cmd:xhdfegelbachbootstrap}, percentile/basic intervals and bootstrap
SEs are used automatically wherever available, including each component row
from {cmd:r(bootstrap_delta_ci)}; {cmd:confidence_method} is stamped
{cmd:bootstrap_percentile} or {cmd:bootstrap_basic}. {opt interval(normal)}
forces analytic reporting at {opt level()}, including after a bootstrap.
{opt interval(bootstrap)} needs an immediate bootstrap result. Its interval
endpoints keep the confidence level set when bootstrapping. After the point command,
analytic normal/delta-method intervals are used where the public covariance
contract permits them. This includes component/base and component/movement
share intervals from the joint covariance, denominator variance and relevant
cross-covariances. A weak denominator retains its numerical interval but
stamps {cmd:normal_delta_diagnostic_only_weak_denominator}; unavailable
intervals remain {cmd:not_available}.{p_end}

{pstd}
An unavailable denominator, including one with absolute value at or below
{opt sharetol()}, leaves the entire corresponding share panel blank for that
coefficient. This includes the identity and {cmd:Other (filtered)} rows.
For a defined share, a missing variance leaves its SE and confidence limits
blank. The delta method uses the signed numerator and denominator, including
when either is negative.{p_end}

{pstd}
Changing {opt sharetol()} in a bootstrap table applies the new threshold to
the point and to the stored draws. The table uses the original bootstrap
confidence level and method. A share with fewer than two usable draws retains
its point estimate if defined, with blank SE and limits and method
{cmd:not_available}. This count is specific to the share. The count in the
bootstrap note refers to successful fits.{p_end}

{pstd}
Selection uses original group names and relabelling happens afterwards.
For ASCII names, the regular expression engine is {cmd:regexm()} under
version 14. For names containing non-ASCII characters, the command uses
{cmd:ustrregexm()}, which matches Unicode characters rather than bytes.
An expression such as {cmd:^.$} therefore matches a single letter such
as {cmd:á}. {opt exact} continues to select by literal name.
Multiple colon-separated {opt labels()} entries remain independent labels.
Repeating a group in {opt labels()} is an error. Use compound double quotes
for text containing quotation marks. CSV doubles quotation marks inside a label.
When {opt keep()} or {opt drop()} filters components, their contributions are
summed by default into one {cmd:Other (filtered)} row in every panel. Its SE
uses the joint covariance from the full omitted-component sub-block of
{cmd:r(cov)}, including cross-component covariances; component SEs are never
added. For bootstrap share panels, the SE and confidence limits of
{cmd:Other (filtered)} are left blank if an omitted component has fewer than
two usable share draws under the table's threshold. The point estimate is
retained when defined. Otherwise the aggregate uses the analytic covariance
as above. The row is
reconciled at the requested display precision so displayed component rows
close to the displayed total. Confidence limits use the unrounded estimate
and SE. {opt noother} restores the former filtered
shape but emits a warning and note that the displayed rows no longer preserve
the accounting identity.
The output is post-processing only: it does not refit or mutate the stored
decomposition. Notes always identify the result as specification accounting,
not causal mediation, and preserve the bootstrap nonregularity warning.{p_end}

{pstd}
When saving a table, the command finishes writing a temporary file before
copying it to the destination. Plain text, Markdown, LaTeX and HTML files
include notes. The eight-column CSV file contains table data only. When
saving CSV, the command prints notes and warnings in the Results window.
Choose a format that includes notes when they need to travel with the table.{p_end}

{pstd}
The Results window uses the same escaping as saved Markdown, LaTeX and HTML
tables. Labels and notes retain interior quotation marks. In display format
the numeric fields expand as needed to keep adjacent values separated.{p_end}


{title:Examples}

{pstd}The {help xhdfe_examples##gelbach:NLS wage example} shows a table
from a point decomposition. The
{help xhdfe_examples##bootstrap:public automobile example} produces a
table with bootstrap intervals.{p_end}

{pstd}Fit a point decomposition using the public automobile dataset. Show
the levels panel and relabel one component. The remaining components
are pooled.{p_end}
{phang2}{cmd:. sysuse auto, clear}{p_end}
{phang2}{cmd:. xhdfegelbach price, x1(weight) x2groups("size = length : efficiency = mpg")}{p_end}
{phang2}{cmd:. xhdfegelbachetable, focal(weight) panels(levels) format(markdown)}
{cmd:keep("efficiency") labels("efficiency = Fuel economy")}{p_end}

{title:Also see}

{psee}
{helpb xhdfegelbach}, {helpb xhdfegelbachbootstrap},
{helpb xhdfegelbachcoefplot}
{p_end}
