# OpenMP release checklist

## 2.48.0.20270102 gates

The [validation record](../docs/releases/VALIDATION_2.48.0.20270102.md)
describes the Linux tests of the resident installer. Check the versioned
builds and record the workflow runs and SHA-256 digests for the exact
artefacts before signing off the following items.

- [ ] Verify revision 20270102, package metadata and production source
  parity. Check both plugin identities and rejection of an older plugin.
- [ ] Exercise the local Linux OpenMP plugins with active workers, an
  analytical reference and a large CPU fit. Confirm CUDA use on H100.
- [ ] Check Python and R CPU and CUDA builds against the reference.
  Record convergence, observed workers and numerical agreement.
- [ ] Check preflight and version-tag builds for portable Linux CPU and
  CUDA, Windows and both macOS slices. Verify OpenMP linkage, native
  worker probes, Windows loading and macOS serial controls.
- [ ] Compare the draft's Python and R packages, runtime libraries, source
  archives, Stata descriptors and installer files with the build records.
  Check the omission of the optional resident binaries from the site.
- [ ] Run the exact draft Linux plugins in licensed Stata/MP on CPU and
  H100. Check coefficients, inference, workers, CUDA use and revision.
  Record separately any missing licensed Windows or macOS runs.
- [ ] Verify a clean Stata installation, an upgrade, companion commands
  and examples. Compare public assets and site files with the validated
  draft after publication.

## 2.47.0.20261231 gates

The [validation record](../docs/releases/VALIDATION_2.47.0.20261231.md)
describes the local Linux comparison of 30 December. Check the versioned
builds and record the workflow runs and SHA-256 digests for the exact
artefacts before signing off the following items.

- [ ] Verify revision 20261231, package metadata and production source
  parity. Check both plugin identities and rejection of an older plugin.
- [ ] Exercise the local Linux OpenMP plugins with active workers, an
  analytical reference and a large CPU fit. Confirm CUDA use on H100.
- [ ] Check Python and R CPU and CUDA builds against the reference.
  Record convergence, observed workers and numerical agreement.
- [ ] Check preflight and version-tag builds for portable Linux CPU and
  CUDA, Windows and both macOS slices. Verify OpenMP linkage, native
  worker probes, Windows loading and macOS serial controls.
- [ ] Compare the draft's Python and R packages, runtime libraries, source
  archives, Stata descriptors and installer files with the build records.
  Check the omission of the optional resident binaries from the site.
- [ ] Run the exact draft Linux plugins in licensed Stata/MP on CPU and
  H100. Check coefficients, inference, workers, CUDA use and revision.
  Record separately any missing licensed Windows or macOS runs.
- [ ] Verify a clean Stata installation, an upgrade, companion commands
  and examples. Compare public assets and site files with the validated
  draft after publication.

## 2.43.0.20261217 gates

The checks below distinguish the Linux development build from the portable
artifacts built by the release workflow.

- [x] Local Linux Stata/MP ran the full Stata suite with CUDA (75 blocks) on
  both versioned plugins, with real device use on the H100.
- [ ] The analytical panel of 1,048,576 observations was not run on the local
  plugins for this release. It ran on the distributed plugins (below).
- [x] The local Python CPU and CUDA modules and the R package were rebuilt
  after the version update. With the options omitted, their CPU results were
  bit for bit those of the reviewed implementation, and the CUDA results
  stayed within the precision contract with confirmed device use.
- [x] Both plugins compiled without OpenMP, the configuration of the macOS
  serial controls, before the preflight tag.
- [x] The version-tag workflow confirmed the portable Linux CPU and CUDA
  pairs, Windows loading and worker checks, and native macOS OpenMP worker and
  serial controls for arm64 and x86_64 on the exact release artifacts.
- [x] The Python and R package receipts, runtime libraries, source archives,
  Stata descriptors and installer files matched the draft.
- [x] Licensed Linux Stata/MP exercised the draft plugins on CPU and on the
  H100 with two workers: numerical agreement with the closed form on
  1,048,576 observations, device use and version identity.
- [x] With the draft site installed in the default `~/ado/plus` of a new
  home, `xhdfeakm`, `xhdfeconnected`, `xhdfegelbach` and
  `xhdfegelbachbootstrap` ran on the distributed plugins by default and with
  `compatibility(environment)`; the plugin of the published 2.42.0 was refused
  with `r(498)`.
- [x] After publication, the asset digests and the installed files from the
  public Stata site matched the validated draft.
- [ ] Licensed Stata/MP on macOS arm64, macOS x86_64 and Windows is **NOT_RUN**.
  The native plugin-interface probes are recorded in the workflow runs.

[Rehearsal 49848848903](https://github.com/reisportela/xhdfe-xfe/actions/runs/49848848903) · [Version tag 49863582632](https://github.com/reisportela/xhdfe-xfe/actions/runs/49863582632) · [Publication 49937486377](https://github.com/reisportela/xhdfe-xfe/actions/runs/49937486377) · [Build and tests of `main` 49937890836](https://github.com/reisportela/xhdfe-xfe/actions/runs/49937890836)

[Validation and scope](../docs/releases/VALIDATION_2.43.0.20261217.md)

## 2.42.0.20261213 gates

The checks below distinguish the Linux development build from the portable
artifacts built by the release workflow. Record the workflow runs and the
digests of the distributed binaries when closing the release.

- [x] Local Linux Stata/MP exercised both versioned plugins with two active
  workers on CPU and verified device use on H100. The regression and
  partial-out results matched an analytical panel of 1,048,576 observations.
- [x] The local Python and R CPU and CUDA builds passed the shared
  analytical checks. The version update retained their native libraries.
  The updated Python package and both installed R packages report 2.42.0.20261213.
- [ ] Confirm the portable Linux CPU and CUDA pairs, Windows loading and
  worker checks, and native macOS OpenMP worker and serial controls for
  arm64 and x86_64 on the exact release artifacts.
- [ ] Verify the Python and R package receipts, runtime libraries, source
  archives, Stata descriptors and installer files against the draft.
- [ ] Exercise the draft Linux plugins in licensed Stata/MP on CPU and H100.
  Check numerical agreement, workers, device use and version identity.
- [ ] After publication, compare asset digests and the installed files from
  the public Stata site with the validated draft.

Licensed Stata/MP checks on Windows and macOS remain **NOT_RUN** unless
separately recorded. The native plugin-interface probes run independently.

[Validation and scope](../docs/releases/VALIDATION_2.42.0.20261213.md)

## 2.41.0.20261208 gates

- [x] Fresh Linux installations from the flat SSC archive and from the staged
  site, each clean and over the published 2.35.1, verified the two installer
  helper files, both generic plugin aliases and the three example do-files.
- [x] The build receipts carried in the version-tag release state OpenMP, the
  portable CPU target and the expected CUDA architectures for the exact Linux
  and Windows plugins. The eight macOS receipts include the serial controls.
- [x] Licensed Linux Stata/MP checked the exact CPU and CUDA binaries with four
  workers, numerical agreement between the devices and real H100 execution.
- [ ] Licensed Stata/MP on macOS arm64, macOS x86_64 and Windows is **NOT_RUN**.
  Native plugin-interface and worker probes are recorded in the workflow runs.
- [ ] The Python wheel and the R package were built and tested by the workflows
  only; they were not exercised on the reference host.
- [x] Final asset digests, Stata site bytes, a fresh Linux installation from
  the published site and the flat SSC package matched the reviewed draft.

[Rehearsal 48254794876](https://github.com/reisportela/xhdfe-xfe/actions/runs/48254794876) · [Rehearsal on the final commit 48287300491](https://github.com/reisportela/xhdfe-xfe/actions/runs/48287300491) · [Version tag 48309694146](https://github.com/reisportela/xhdfe-xfe/actions/runs/48309694146) · [Publication 48327289880](https://github.com/reisportela/xhdfe-xfe/actions/runs/48327289880)

[Validation and scope](../docs/releases/VALIDATION_2.41.0.20261208.md)

## 2.35.1.20261125 gates

- [x] Installer and fresh Linux site tests verified the two required helper files.
- [x] Preflight and version-tag receipts verified OpenMP, portable build metadata,
  the expected CUDA architectures and useful estimator workers on the final
  Linux, Windows and macOS artifacts. The macOS serial controls passed.
- [x] Licensed Linux Stata/MP checked the exact CPU and CUDA binaries, numerical
  agreement and real H100 execution. The native installer passed end to end in
  an isolated PLUS, and both canonical checkouts passed their local gates.
- [ ] Licensed Stata/MP on macOS arm64, macOS x86_64 and Windows is **NOT_RUN**.
  Native plugin-interface and worker probes are recorded separately above.
- [x] Final asset digests, Stata site bytes, a fresh Linux installation and
  the flat SSC package matched the approved payload.

[Preflight 45658833721](https://github.com/reisportela/xhdfe-xfe/actions/runs/45658833721) · [Version tag 45669489138](https://github.com/reisportela/xhdfe-xfe/actions/runs/45669489138) · [Publication 45685145559](https://github.com/reisportela/xhdfe-xfe/actions/runs/45685145559)

[Validation and scope](../docs/releases/VALIDATION_2.35.1.20261125.md)

## 2.35.0.20261125 gates

- [x] Preflight and version-tag jobs passed on Linux, Windows and both native macOS architectures.
- [x] The final Stata plugin bytes passed platform compile/link, useful-worker and numerical checks.
- [x] Installed Linux and Windows wheels and the R package passed the worker and numerical checks.
- [x] The authenticated Linux draft passed licensed Stata CPU/H100 runtime and the site and SSC installations.
- [ ] Licensed Stata/MP runs on native macOS ARM64, macOS Intel and Windows are **NOT_RUN**.
- [x] All published asset identities and Stata site bytes matched the draft. Both canonical Linux checkouts passed their local runtime gates.

[Preflight 45595081309](https://github.com/reisportela/xhdfe-xfe/actions/runs/45595081309) · [Version tag 45605311261](https://github.com/reisportela/xhdfe-xfe/actions/runs/45605311261) · [Publication 45628048791](https://github.com/reisportela/xhdfe-xfe/actions/runs/45628048791)

[Validation and scope](../docs/releases/VALIDATION_2.35.0.20261125.md)

## 2.31.1 release gates

The release adds explicit person-year-centred AKM components and full-model
worker projection inference. The legacy default and ordinary fit sources are
unchanged relative to the final 2.31.0 candidate.

- [x] All four canonical CPU/CUDA builds: OpenMP, native CPU tuning, CUDA `sm_90`; CTest 21/21 in each, independent full-model oracles, actual 1/2/8/16/24/48-worker checks and fresh Stata/Python imports pass. Local R bridge contracts also pass.
- [x] Final local plugin: actual-worker/native SPI gate, twelve new AKM cases, licensed Stata CPU/H100 runs and eight-million-row CPU smoke pass.
- [x] Legacy numerical parity: twenty cases per backend remain bit-identical to the frozen 2.31.0 build. Scoped paired timings retain the existing performance within host resolution.
- [x] Preflight [43153369775](https://github.com/reisportela/xhdfe-xfe/actions/runs/43153369775) and [version-tag 43158637224](https://github.com/reisportela/xhdfe-xfe/actions/runs/43158637224): 13 authenticated assets, ten final plugin/platform receipts, two installed wheels and four serial negative controls.
- [x] Exact version-tag Linux CPU/CUDA plugins exercised in licensed Stata on H100, including the new point/inference/range tests, 1,000-control reproducer and eight-million-row CPU smoke.
- [x] [Publication 43166835168](https://github.com/reisportela/xhdfe-xfe/actions/runs/43166835168), isolated public installation, byte readback of 49 site/37 installed files and canonical reconciliation.
- [ ] Licensed native Mac ARM/Intel Stata/MP checks: NOT_RUN. Native SPI/worker checks are separate; this remains an explicit coverage limit.

Evidence and limits: [2.31.1 validation](../docs/releases/VALIDATION_2.31.1.20261112.md).
The packaged Mac OpenMP runtime is byte-identical to 2.30.1. Its native
licensed-host coverage limit remains explicit. R CMD check passed its tests
and worker probe with two warnings and four notes; those are not a clean-check
claim. The local generated identity manifest is sealed after the final
documentation commits.

## 2.31.0 release gates (history)

The candidate adds the Windows Student-t correction (x87 precision guard), Stata
`residuals()` from the fit's own state, and the weighted CPU MLSMR retry. Its
cache generation is `0x2262484144c1`.

- [x] Fresh local CPU/CUDA native builds with OpenMP and native CPU tuning, CUDA `sm_90`, both Stata plugins; the seven Student-t CTests pass (x87 53-bit guard included).
- [x] Final local functional core: controls, compatibility CPU/CUDA and scoped analytic oracles pass; the analytic battery matches the base verdict for verdict (664 xhdfe passes, 223 expected unsupported). See the [2.31.0 validation](../docs/releases/VALIDATION_2.31.0.20261111.md).
- [ ] Fresh version-tag CI artifacts, including the Windows plugin, and a real Windows host check of the Student-t correction.
- [ ] Final licensed native Mac ARM and Intel Stata/MP host checks.
- [ ] Publication, fresh public installation and byte readback.

## 2.30.1 release gates (history)

The candidate corrects the inherited three-effect CUDA covariance error and
GPU repair accounting, with cooperative GPU reductions and cache generation
`0x22624841443a`. The maintainer accepts the measured ready runtime cost
versus 2.29.1 and continues to defer the full core24 performance campaign.

- [x] Fresh local CPU/CUDA native builds: 16/16 CTests each; both Stata plugins built with OpenMP and native CPU tuning, CUDA `sm_90`.
- [x] Final local functional core: 664 xhdfe numerical passes, 223 expected unsupported cases, adapted reghdfe CPU/CUDA contracts and independent covariance/budget controls.
- [x] Twenty cache migration checks; Python 97 CPU tests and 16 independent CUDA formula cases; R 1,229 passes with the documented warnings and no skips.
- [x] Complete sequential Stata suite and candidate-only core24 CUDA execution, 48/48; final large CPU/CUDA artifact checks retain sample, independent b/V, convergence and actual workers.
- [x] [Fresh version-tag artifacts](https://github.com/reisportela/xhdfe-xfe/actions/runs/39502104954): 13 authenticated assets, ten plugin/platform receipts, two installed-wheel checks and four macOS serial negative controls.
- [x] Exact downloaded H100/CPU runtime gates, full Stata suites, new covariance/budget/partial-out checks and independent full-ready checks.
- [ ] Final licensed native Mac ARM and Intel Stata/MP host checks: **NOT_RUN; the previously authorised publication limit continues**. The OpenMP runtime bytes and relevant build/isolation/host-test source are unchanged.
- [x] [Publication](https://github.com/reisportela/xhdfe-xfe/actions/runs/39509326324), fresh public installation and byte readback: 49 site files and 37 installed/ancillary files. Both canonical `main` checkouts, builds and active artifacts are reconciled.

Current evidence: [2.30.1 validation](../docs/releases/VALIDATION_2.30.1.20261020.md).
The existing maintainer authorisation to publish with this known limit,
followed by the explicit instruction to make this corrected release, is
continued without claiming a new approval response or a native Stata host
test. The exact assets and reviewed notes are bound in the release evidence.

## 2.30.0 release gates

The source integrates PR #15/#17 and the bounded CPU/CUDA recovery fixes.
The maintainer deferred the full core24 performance campaign for this release;
ready-only timings do not waive the artifact and actual-worker checks below.

- [x] [Fresh version-tag builds](https://github.com/reisportela/xhdfe-xfe/actions/runs/39399375729), 13 authenticated assets, ten native plugin/platform worker receipts, two installed-wheel checks and four macOS serial negative controls.
- [x] Exact downloaded Linux CPU/CUDA artifacts validated on Athena/H100, including full Stata suites, CG/CUDA regressions and installed-wheel tests.
- [x] Final macOS runtime export/import isolation on both native slices.
- [ ] Real licensed Stata/MP host checks on final native ARM and Intel artifacts: **NOT_RUN; explicit maintainer publication exception, 20 October 2026**.
- [x] [Public release](https://github.com/reisportela/xhdfe-xfe/releases/tag/v2.30.0.20261020), exact net-install readback (49 site files, 37 installed/ancillary files) and validated canonical runtime/source identity.

The maintainer explicitly authorised "Publicar com os limites documentados"
after reviewing the exact assets and release notes. This permits publication
with the native Stata/MP coverage gap; it is not a passing host test. The
inherited ready CPU/CUDA covariance review and deferred full core24 timings
also remain documented limits.

Current evidence and limitations: [2.30.0 validation](../docs/releases/VALIDATION_2.30.0.20261020.md).

## Issue 14 follow-up: Stata host coexistence

The historical native SPI gates below use a host without OpenMP. They do not
exercise coexistence with Stata MP's own runtime. Issue #14 reproduced an Intel
Stata MP crash despite those gates passing. See
[`ISSUE_14_STATA_FIXES_20261016.md`](../docs/releases/candidates/ISSUE_14_STATA_FIXES_20261016.md)
for the candidate fix, negative controls and current coverage.

For 2.30.0 and subsequent macOS follow-up:

- [x] Build with `tools/macos_openmp.exports`; reject private exports with
  `tools/check_macos_openmp_exports.py` on both final runtime slices.
- [x] Retain all existing native SPI, runtime-identity and serial-negative gates.
- [ ] Run `tools/run_stata_openmp_host.py` on each final packaged artifact in
  licensed native Apple Silicon and Intel Stata MP, with `--threads 1 2 4 0`.
  This checks OLS, IV/first-stage diagnostics and `xfepout`, useful workers,
  numerical agreement and repeated calls in the real host. **NOT_RUN on the
  final 2.30.1 assets; continuing publication exception above.**
- [ ] Record Stata version/edition and check Stata SE when available. A missing
  edition is a coverage limitation, not a passing result.

Example (use a fresh output directory):

```sh
python3 tools/run_stata_openmp_host.py \
  --stata /path/to/StataMP --adopath /path/to/installed/x \
  --arch arm64 --threads 1 2 4 0 --out /path/to/new/host-receipt
```

The supplementary runner can select Intel Stata through Rosetta and records
that translation explicitly. Rosetta results do not satisfy the native Intel
release gate. The issue-14 work used only the maintainer's Mac and Athena;
it is not full release certification.

The 2.29.1 release repeated every gate below with fresh version-tag artifacts
and was published on 14 October 2026 after exact H100 validation and public
installation readback. The historical 2.28.1 record remains below.

The native xhdfe probe now also checks the IV Driscoll–Kraay counterexample
against an independent MP90/MP120 reference, in both tolerance modes and with
one/two threads. Locally, the corrected plugin passes all four cases and the
frozen 2.29.0 plugin is rejected for its incorrect full covariance.

## 2.29.1 completed gates

- [x] [Final preflight 38598859387](https://github.com/reisportela/xhdfe-xfe/actions/runs/38598859387): all 11 required build, platform and assembly jobs passed.
- [x] [Version-tag run 38604829130](https://github.com/reisportela/xhdfe-xfe/actions/runs/38604829130): all 12 required jobs passed, including fresh draft assembly.
- [x] All 13 exact assets match their GitHub digests; the 12 payloads also
  match `SHA256SUMS.txt`.
- [x] Final native receipts match ten plugin/platform cases, two installed
  Python wheels and four macOS serial negative controls. Every production
  plugin has one/two-worker numerical evidence; both final macOS slices ran natively.
- [x] [Exact arithmetic 38597574837](https://github.com/reisportela/xhdfe-xfe/actions/runs/38597574837): 37,632 rational-reference cases passed in each of five native compiler/platform configurations.
- [x] Exact Linux CUDA assets passed licensed Stata/H100 analytic, covariance,
  recovery, cache and first-stage checks with real GPU use. The installed
  Linux wheel passed all 97 frontend tests without skips.
- [x] Five interleaved CPU pairs on 48 million synthetic rows have identical
  b/V, sample and convergence. This is an artifact smoke, not a new core24 claim.
- [x] [Publication 38613871888](https://github.com/reisportela/xhdfe-xfe/actions/runs/38613871888) published the existing draft and site; all 49 site files and 37 installed/ancillary files matched the authenticated snapshot.

The CI R package check has two warnings and four notes, with its tests and
actual-worker gate passed. The complete scope is in
`docs/releases/VALIDATION_2.29.1.20261014.md`.

## Historical gate definitions and 2.28.1 completion

The preflight validates the build and distribution gates below. The version-tag
workflow repeats them; publication additionally requires validation of the exact
version-tag CUDA assets on the maintainer H100. Local builds cannot substitute
for those assets.

- [x] OpenMP-capable macOS arm64/x86_64 toolchains, with deployment targets
  macOS 11 and 10.12 respectively. Both final universal slices run natively.
- [x] Both Stata plugins compile/link with OpenMP on every platform. Release
  configuration refuses serial fallback. Native serial negative controls
  demonstrate rejection for both macOS plugins on both architectures.
- [x] CMake/Python/R production builds require OpenMP. Installed Linux/Windows
  wheels and the checked R package report two actual estimator workers and
  match the one-worker analytic reference.
- [x] Final Linux CPU/CUDA-host, Windows and macOS plugins have compile/link
  and native useful-worker evidence. CUDA device execution is validated on H100.
- [x] Runtime closure, installation layout and provenance are checked. Windows
  Stata embeds GNU/OpenMP/winpthreads runtimes; Python keeps its private DLL
  closure. macOS ships a compatible LLVM runtime and source/licence materials.
- [x] Required failures block assembly and publication. Numerical outputs,
  actual workers, architecture, loaded runtime and exact artifact hashes are
  checked together; compile flags alone are insufficient.
- [x] Preflight, ZIP and net-install validation use the same gates. The active
  private/public release workflows and production sources are synchronized.
- [x] README/help and release notes describe the actual targets, runtime
  requirements and remaining numerical coverage limits.

Completed on 29 September 2026:

- [Preflight 36553876660](https://github.com/reisportela/xhdfe-xfe/actions/runs/36553876660): all build, platform and assembly gates passed.
- [Version-tag run 36558408298](https://github.com/reisportela/xhdfe-xfe/actions/runs/36558408298): fresh builds, installed packages and draft assembly passed.
- All 13 draft assets matched their GitHub SHA-256 digests and `SHA256SUMS.txt`.
  Native receipts matched the final plugin/wheel bytes: ten plugin platform
  cases, two Python wheels and four macOS serial negative controls. The R
  package passed its one/two-worker analytic gate; its pre-existing check
  warnings and notes remain explicit in the validation record.
- The exact Linux CUDA assets passed licensed Stata/H100 analytic b/full-V,
  recovery and cache tests with actual GPU use. Linux CPU assets passed the
  same analytic fixture and a 46.16-million-observation smoke. The downloaded
  Linux wheel passed the 97-test frontend gate again in an isolated prefix.
- Every platform ZIP, the net-install snapshot and the corresponding-source
  bundle passed their closure validators. The offline bundle carries the
  native receipts and provider ledgers used above.

The publication marker is permitted only after these checks; public installation
readback and canonical-checkout sealing complete the publication procedure.
See `docs/releases/VALIDATION_2.28.1.20260929.md` for scope and inherited limits.
