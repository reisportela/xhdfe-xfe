{smcl}
{* *! version 1.0.1  31dec2026}{...}
{vieweralsosee "xhdfegelbach" "help xhdfegelbach"}{...}
{vieweralsosee "xhdfegelbachbootstrap" "help xhdfegelbachbootstrap"}{...}
{vieweralsosee "xhdfegelbachetable" "help xhdfegelbachetable"}{...}
{title:Title}

{p2colset 5 28 30 2}{...}
{p2col :{cmd:xhdfegelbachcoefplot} {hline 2}}Identity-preserving Gelbach waterfall{p_end}
{p2colreset}{...}

{pstd}{bf:Version 1.0.1 (31dec2026), distributed with xhdfegelbach 1.7.3.}{p_end}


{title:Syntax}

{p 8 15 2}
{cmd:xhdfegelbachcoefplot}
[{cmd:,} {it:options}]

{synoptset 28 tabbed}{...}
{synopthdr}
{synoptline}
{synopt :{opt focal(name)}}one X1 name; default first {cmd:r(focal_names)}, then first {cmd:r(x1_names)}{p_end}
{synopt :{opt keep(pattern)}}retain component names matching a regular expression{p_end}
{synopt :{opt drop(pattern)}}drop matching retained component names{p_end}
{synopt :{opt exact}}interpret keep/drop as exact name lists{p_end}
{synopt :{opt labels(spec)}}colon-separated {it:group = display label} entries, one per group{p_end}
{synopt :{opt noannotate}}omit signed movement-share labels{p_end}
{synopt :{opt noother}}do not draw the filtered aggregate{p_end}
{synopt :{opt title(text)}}custom title{p_end}
{synopt :{opt notes(text)}}custom footer{p_end}
{synopt :{opt name(name)}}store or replace the named graph in memory{p_end}
{synopt :{opt saving(filename)}}save a Stata graph{p_end}
{synopt :{opt replace}}allow {opt saving()} to overwrite the graph file{p_end}
{synopt :{opt nodraw}}construct without displaying{p_end}
{synoptline}
{p2colreset}{...}


{title:Description}

{pstd}
This command must immediately follow a converged {cmd:xhdfegelbach} or
{cmd:xhdfegelbachbootstrap}. It draws the path from the base coefficient,
through the simultaneous component contributions, to the full coefficient.
Positive and negative contributions use distinct colours. Signed percentages
are shares of total movement and are shown when its absolute value exceeds
1e-12.{p_end}

{pstd}
Selection is evaluated on original group names before labels are applied.
For ASCII names, the regular expression engine is {cmd:regexm()} under
version 14. For names containing non-ASCII characters, the command uses
{cmd:ustrregexm()}, which matches Unicode characters rather than bytes.
An expression such as {cmd:^.$} therefore matches a single letter such
as {cmd:á}. {opt exact} continues to select by literal name.
Each colon-separated {opt labels()} entry is parsed independently, so two or
more display labels cannot collapse into the first step. Repeating a group
in {opt labels()} is an error.
By default, every component hidden by keep/drop is summed into one
{cmd:Other (filtered)} step. Thus filtering does not falsify the accounting
identity and the waterfall still reaches the full coefficient. The explicit
{opt noother} option suppresses that bridge and the reported filtered residual
then quantifies the omitted movement.{p_end}

{pstd}
When {opt noother} hides components, the default note identifies the omission.
A custom {opt notes()} overrides this note. Use compound double quotes in
{opt title()} and {opt notes()} to preserve quotation marks within the text.{p_end}

{pstd}
The graph is post-processing only and does not refit the model. Component
labels remain specification-accounting labels, not evidence of causal
mediation.{p_end}

{pstd}
Graph commands overwrite Stata's volatile {cmd:r()} results. Create all
{helpb xhdfegelbachetable} outputs before calling
{cmd:xhdfegelbachcoefplot}; the plot should be the final reporting command
after each decomposition. This command returns no stored results.{p_end}


{title:Example}

{pstd}Fit a decomposition using the public automobile dataset and plot
the movement in the weight coefficient. The filtered contribution is
pooled by default.{p_end}
{phang2}{cmd:. sysuse auto, clear}{p_end}
{phang2}{cmd:. xhdfegelbach price, x1(weight) x2groups("size = length : efficiency = mpg")}{p_end}
{phang2}{cmd:. xhdfegelbachcoefplot, focal(weight) keep("efficiency")}
{cmd:labels("efficiency = Fuel economy") name(weight_movement)}{p_end}
{pstd}See the {help xhdfe_examples##gelbach:NLS wage example} for a table
and a graph from the same fit.{p_end}

{title:Also see}

{psee}
{helpb xhdfegelbach}, {helpb xhdfegelbachbootstrap},
{helpb xhdfegelbachetable}
{p_end}
