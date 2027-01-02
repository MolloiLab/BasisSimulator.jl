# AGENTS.md

How to work on BasisSimulator.jl: for contributors, and for coding agents, whose one instruction
file this is (there is no CLAUDE.md, and `.gitignore` keeps one out). Keep it true: a change that
makes a line here wrong fixes the line in the same pull request.

## What this is

A GPU-portable CT and photon-counting CT simulator in Julia: polychromatic forward projection
(distance-driven `:dd_fast`, or Siddon), energy-integrating and photon-counting detector physics,
FDK / helical WFBP / hybrid iterative reconstruction, dose (CTDIvol, DLP), and spectral imaging
(the K-channel profile-likelihood decomposition and VMI chain, `vmi_pipeline`, with the
`SpectralHYPR` denoiser). Every kernel runs on the CPU, CUDA, Metal, AMDGPU or oneAPI through
AcceleratedKernels.jl; the package never loads a GPU backend itself.

The public API is five structs — `EICTScanner` / `PCCTScanner` (over `ScannerGeometry`),
`CTProtocol`, `SimOptions`, `ReconOptions`, `Phantom` — and the functions around them:
`create_workspace` (either scanner family), `simulate!`, `reconstruct!`,
`dose_report`, `spectral_basis*`, `vmi_pipeline`.

## Layout

```
src/BasisSimulator.jl   module: includes and exports, in dependency order
src/api/                the five structs' options, workspaces, simulate! / reconstruct!
src/geometry/           ScannerGeometry, the scanner structs, CTGeometry, the recon-grid affine
src/source/             spectra, bowtie, heel effect, focal spot, protocol, dose
src/object/             materials, attenuation tables, Phantom
src/phantoms/           the XCAT artifact loaders
src/projection/         :dd_fast (default), dd, dd transpose, Siddon, polychromatic kernels
src/detector/           EICT physics chain, photon-counting (pcct/: MC response, pile-up), scatter
                        (scatter_kernels.jl reads the Geant4 scatter library, one artifact per scanner;
                        scatter.jl superposes it on each acquisition's rays and corrects it)
src/correction/         water BHC, flat-field and pile-up calibration (`calibrate`), radial cupping
src/reconstruction/     core (filtering, backprojection), fbp (FDK, WFBP), hybrid_ir, ir, vmi, workspace
src/denoising/          SpectralHYPR (hypr.jl), ACNR, T-LBF, sinogram SVD / SF-JSD, median-z, RSKR
src/spectrum/, src/bowtie/   data tables read at run time
test/                   runtests.jl includes one file per area; test/docs.jl checks the API docs
docs/                   the documentation site (below)
lib/BasisMonteCarlo/    BasisMonteCarlo.jl, the Geant4 detector and scatter Monte Carlo: its own
                        package (src/, test/, tables/) and notebooks (docs/notebooks/);
                        scripts/split_scatter_library.jl makes the per-scanner scatter artifacts
```

## Working on the code

- **Julia 1.12 or later** (`julia = "1.12"`; the bundled MC response is in 1.12's serialization
  format, which 1.11 cannot read). The suite passes on 1.12 and 1.13.
  `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
- **Tests:** `julia --project=. -t 8 -e 'using Pkg; Pkg.test()'` (about 6 minutes on 8 CPU threads).
  Tests that need a GPU skip without one ("Skipping … no GPU backend"); run the ones your change
  touches on a GPU and say so in the pull request. `test/nchannel_nb04_reference.jl` is a frozen
  oracle (the published estimator); never edit it.
- **Precompilation:** `src/precompile.jl` runs a miniature scan and every reconstruction, in the package
  for the CPU and in `ext/` for CUDA, Metal and AMDGPU, so each edit of `src/` rebuilds the GPU kernels
  (minutes). While developing, switch it off in your environment's `LocalPreferences.toml`:
  `[BasisSimulator]`, `precompile_workload = false`. A new kernel that a scan or a reconstruction
  uses belongs in that workload.
- **No Float64 in a kernel:** Metal has none. `test/gpu_float32.jl` reads every kernel's compiled code
  (on a CUDA machine).
- **Scatter in tests** runs on a small synthetic library in the real on-disk format
  (`test/scatter_library.jl`, loaded with `scatter_kernels(entry; path)`); the tests never download
  the real kernels. Scanners in tests that simulate scatter name its entries.
- **Every exported name has a docstring**, and every source file that defines one is mapped to a
  section of the API page in `docs/src/api_sections.jl`; `test/docs.jl` enforces both. A new file
  or export therefore needs a docstring and, for a new file, a line in that map.
- **Numbers are the contract.** A change to what the simulator or a reconstruction returns is
  breaking unless the caller asked for it: it needs a test that pins the new numbers and a
  `Breaking` / `Changed` line in `CHANGELOG.md` saying what moved and by how much.
- **Never bump `version`** in a feature pull request, and add every user-visible change under
  `## [Unreleased]` in `CHANGELOG.md`. Releases are one pull request: see `RELEASING.md`. CI's
  `version` job fails if `version` is not the last registered version or a valid next one.
- **Formatting and lint: Fatou** ([jolars/fatou](https://github.com/jolars/fatou), its defaults;
  `fatou.toml` only lists what it skips). Before every pull request: `fatou format .`,
  `julia docs/fatou.jl --write`, then `fatou lint .` (must report "clean"). `docs/fatou.jl` formats
  the Julia Fatou's walk cannot see as code: the Pluto notebooks cell by cell (Pluto rewrites a
  notebook's header, markers and Cell order on every save, so `fatou.toml` excludes those folders),
  the docs pages' `julia(raw"""…""")` listings, and the ```julia examples in `README.md`,
  `AGENTS.md` and docstrings. Without `--write` it checks. Lint the notebooks by name:
  `fatou lint docs/notebooks/*.jl`. Fix lint findings in the code; don't use `fatou lint --fix`.
  The BasisMonteCarlo notebooks are not formatted yet: re-rendering one re-runs Geant4 and
  rewrites its table in `lib/BasisMonteCarlo/tables/`, so they wait for a render mode that
  reads its stored results and writes data only when asked to.
- **Backend-agnostic always:** kernels are `AK.foreachindex` / broadcasts over `AbstractArray`; no
  CUDA- or Metal-only code, no scalar indexing of device arrays, no `Array(...)` round trips in
  hot paths.

## API design rules

The API is a few structs (`Phantom`, `EICTScanner` / `PCCTScanner`, `CTProtocol`, `SimOptions`,
`ReconOptions`) and the functions that take them. Keep it that small.

- **One struct per concept, no presets.** A real scanner is a documented `const` instance of its
  struct (`SOMATOM_FORCE`, `NAEOTOM_ALPHA`, `src/geometry/clinical_scanners.jl`), every value
  sourced in its docstring. A variant is the copy constructor: `PCCTScanner(NAEOTOM_ALPHA;
  detector_rows = 96)`, `CTProtocol(p; mA = 200)`. Never a preset function, a preset or mode
  keyword, or a registry of presets.
- **Fields are single-source and specific.** Each field is one physical quantity in its own units
  (a dexel pitch, a binning factor, a threshold dispersion in keV), set in one place and read where
  it applies. Never a generic switch that implies other values, such as `mode = :standard` /
  `:uhr`: a mode is a combination of specific field values, and if it is common it is its own
  `const` (`NAEOTOM_ALPHA_UHR = PCCTScanner(NAEOTOM_ALPHA; …)`). A field nothing reads is removed.
- **No bloat.** New physics goes into the existing structs' fields, not parallel types, helper
  layers or option bags; an addition replaces something or is essential. Fields may be added and
  dropped across a breaking release when that makes the structs simpler.
- **Several acquisitions are several ordinary acquisitions.** Dual source (`SOMATOM_FORCE` +
  `SOMATOM_FORCE_B`, `SOMATOM_DEFINITION_FLASH` + `_B`) is one (scanner, protocol) pair per tube;
  rapid kVp switching is two protocols on one scanner, each with its share of the view period.
  `simulate!` runs once per acquisition. No dual-energy type or switch.
- **Defects and their corrections come in pairs.** A modelled detector imperfection is a field of
  the scanner (its per-dexel maps drawn reproducibly from a seed); its correction is a
  `calibrate_x(...)` → `apply_x(...)` pair (like `calibrate_bhc` → `apply_bhc!`) that sees only
  simulated calibration acquisitions a real scanner could make (air scans, water, flux sweeps),
  never the true defect. So corrections are realistic, not perfect, and each has a test of its
  residual against the ideal detector. The ideal detector is a copy with the defect set to zero.
- **BasisSimulator never depends on BasisMonteCarlo.** `lib/BasisMonteCarlo` (Geant4) produces
  tables and kernels; BasisSimulator reads only their plain data (arrays, numbers, strings), copied
  into its own `src/` or fetched as an artifact. No dependency, weak dependency or extension.

## The documentation site

A Therapy.jl static site: `docs/app.jl`, pages in `docs/src/routes/`, components in
`docs/src/components/`, Tailwind (`docs/input.css`, `docs/tailwind.config.js`).

- **API reference** (`/api/`) is generated from the docstrings at build time
  (`docs/src/routes/api/index.jl`, sections in `docs/src/api_sections.jl`). Fix the docstring, not
  the page.
- **Examples** are the Pluto notebooks in `docs/notebooks/*.jl` (plain Julia files; edit them
  directly — cells are `# ╔═╡ <uuid>` blocks and the `# ╔═╡ Cell order:` block at the end decides
  order and fold state). They are rendered on a GPU into `docs/notebooks-static/` (committed; the
  site ships these) and write their gallery figures into `docs/assets/`. CI never renders.
- **Build the site locally:** `docs/build.sh` (verifies the exports, instantiates the docs env,
  Tailwind, then `app.jl build` into `docs/dist/`), or
  `BASISSIM_SKIP_NB_EXPORT=1 julia --project=docs docs/app.jl build` to skip the export check while
  iterating on pages. Serve with `python3 -m http.server -d docs/dist` (islands need HTTP, not
  `file://`).
- **Render the notebooks:** `docs/render_notebooks.sh` re-renders every stale export, one exporter
  per GPU (NVIDIA: one lane per `nvidia-smi` GPU, or `BASISSIM_GPUS="0 1"`; Mac/CPU: one lane),
  then runs `docs/verify_notebook_exports.py` (`BASISSIM_LANES_PER_GPU=3` runs three per GPU on the lab's 96 GB cards; a lane that dies is retried once). `docs/render_notebooks.sh 04_pcct_vmi` renders the
  named ones. Logs: `docs/render-logs/`. On the lab's two-GPU node all 12 take about 17 minutes (about 15 per GPU).
- **Why an export goes stale:** its fingerprint hashes what decides the page: the notebook,
  `docs/notebooks/DATA_PROVENANCE.sha256`, Snapshot's locked tree, `docs/build_env/Manifest.toml`,
  both docs lockfiles (without the `version` lines of BasisSimulator and BasisMonteCarlo) and
  `EXPORT_CONTRACT` in `docs/extract_all.jl`. Not `src/`, `Project.toml` or the exporter scripts'
  bytes: a code change or a version bump does not make pages stale (the user, 2026-11-08: the docs
  must not rebuild on every change). Editing a notebook makes its page stale. When a change moves
  what notebooks show, re-render the affected ones by name, or all with
  `BASISSIM_FORCE_NB_REBUILD=1`; a change to how pages are rendered bumps `EXPORT_CONTRACT`. The
  site deploys from `main`; no release is needed. (The BasisMonteCarlo notebooks have their own
  fingerprint: next item.)
- **BasisMonteCarlo notebooks** (`lib/BasisMonteCarlo/docs/notebooks/<stem>.jl`) are the
  second part of the Examples page (three groups in `docs/src/notebook_index.jl`), slug `mc-<stem>`
  (`/examples/mc-04_siemens_force/`). They run on the CPU in their own environment,
  `lib/BasisMonteCarlo/docs/` (each starts 8 Distributed workers), and `docs/extract_montecarlo.jl`
  renders them into the same `docs/notebooks-static/`, saving each one's first figure as its card,
  `docs/assets/mc-<stem>.webp`. Render them by slug: `docs/render_notebooks.sh mc-04_siemens_force`
  (5–15 min each, 03 about 45; `mc-10_scatter_library` about 3.6 h, or minutes where its sweep's
  checkpoints are kept). They render on Julia 1.13: a run's seed goes through Julia's `hash`, so another
  Julia version gives other photons and other tables. With no arguments the script renders every
  stale notebook of both kinds, these on a CPU lane beside the GPU lanes (`BASISSIM_MC_LANES=2` for
  two); `BASISSIM_SKIP_NOTEBOOKS=mc-10_scatter_library` leaves that one out. A render reruns the
  simulations, so it rewrites what the notebook saves (`lib/BasisMonteCarlo/tables/`). Their
  fingerprint hashes the notebook, `lib/BasisMonteCarlo/docs/Project.toml` and its committed
  `Manifest-v*.toml` lockfiles (without this repository's own `version` lines),
  `lib/BasisMonteCarlo/docs/reference_data/`, Snapshot's locked tree, `docs/build_env/Manifest.toml`
  and `MC_EXPORT_CONTRACT`; not `lib/BasisMonteCarlo/src/`, its `Project.toml` or the root `src/`, so
  neither package's code changes re-render them. When BasisSimulator's dependencies change, run
  `Pkg.resolve()` in that environment on both Julia versions; that makes all eleven pages stale.
  Their animations come from `lib/BasisMonteCarlo/src/animation.jl`: recorded Geant4 photons drawn as
  one SVG that plays by itself. The kV sliders of 04–08 are forced
  fallbacks (`MC_FORCE_FALLBACK_BONDS`, mirrored in the verifier). A notebook not rendered yet has
  no page and an unlinked card, and the verifier (so `docs/build.sh` and the deploy) fails until it
  is rendered; `BASISSIM_SKIP_NOTEBOOKS='mc-*' docs/build.sh` builds without them (a trailing `*`
  matches a prefix, in the verifier and the site).
- **Docs lockfiles:** `docs/Manifest-v1.12.toml` and `docs/Manifest-v1.13.toml`, one per Julia minor version
  (Julia reads the one for its version); both on the same GPU stack. The notebooks pick the GPU with
  `CUDA.functional() ? CUDA.CuArray : Array`, not GPUSelect: GPUSelect pins KernelAbstractions 0.9,
  which holds AcceleratedKernels at 0.4 and GPUCompiler at 1.x, the stack that miscompiled three
  kernels (0.16.6, 0.16.7, 0.16.8). Every GPU render starts with `docs/gpu_agreement.jl`, which
  compares the device with the CPU in the docs environment and stops the render if they differ.
- **Render with Julia 1.12** (`julia +1.12`, or `JULIAUP_CHANNEL=1.12 docs/render_notebooks.sh …`): under 1.13 the
  island compiler (WasmTarget) compiles nothing for some sliders (notebooks 01 `tube_mA`, 11 `pitch_x100`), so they
  fall back to static and the verifier refuses the export. Checked 2026-11-04.
- **Data:** notebook 05 reads the XCAT male chest export from `BASISSIM_XCAT_DIR`
  (the lab's copy: `/share/crsp/lab/symolloi/share/XCAT Anatomies/vmale_50/vmale_50_chest_with_plaque`);
  without it the notebook renders its no-data notice. `DATA_PROVENANCE.sha256` holds the checksum
  of every file a render reads, and a render refuses a changed file: after an intended change to
  the data, update its line. Notebook 02 downloads its XCAT slab as a Julia artifact; every other
  notebook is self-contained (07/08 build the QRM-Thorax phantom analytically).
- **Snapshot islands:** the exporter (Snapshot.jl, `docs/build_env/`) compiles a `@bind` group to
  WebAssembly when everything reactive downstream of the slider is plain Julia arithmetic over
  scalars and tuples (upstream scalars are baked in as constants; arrays, structs, package calls and
  CairoMakie are not compilable). The pattern that works (notebook 11's helical-scan calculator):
  an Int `PlutoUI.Slider`; one hidden cell (ending in `;`) that returns a plain tuple; a `md"""…"""`
  readout that only interpolates `$(t[1])`, `$(t[2])`, … in ASCII text. Sliders that drive GPU
  volumes are forced to an honest static fallback (`FORCE_FALLBACK_BONDS` in `docs/extract_all.jl`,
  mirrored in `docs/verify_notebook_exports.py`: 05 `z_helical`, 11 `z_idx`);
  renaming such a bond means updating both lists. The verifier accepts compiled islands and exactly
  those fallbacks; it rejects a partial island or any other fallback. Check a new island in a real
  browser (`python3 -m http.server -d docs/dist`, move the slider).
- **Julia Markdown trap:** a paragraph containing `($(` (an opening parenthesis right before an
  interpolation) loses every interpolation in it — the `$` signs are read as LaTeX. Write
  `, $(x) s` rather than `($(x) s)`. Likewise an underscore inside a word outside backticks
  (`mu_water`) becomes italics: put identifiers in backticks.
- **Notebook rules:** use the package, never a re-implementation of a package stage; keep seeds
  fixed; print no machine paths (the verifier rejects `/home/…`, `/Users/…`, `/tmp/…`); state only
  numbers the notebook computes; pick the GPU with `CUDA.functional() ? CUDA.CuArray : Array`.
- **VMI in notebooks and examples** follows basis-spectral-denoising's final version: view
  integration on every scanner (`SimOptions(; view_samples = 5)`, `view_arc` the duty cycle for
  rapid kVp switching), one projection per exposure shared by its draws (`keep_projection` /
  `projection`), and `vmi_pipeline(; denoiser = SpectralHYPR(), fbp_filter = PairFilter(…),
  pair_basis, composite_energy)` with the scanner's fitted window pair (one window where no pair
  was fitted, as for the Force in notebook 09) and the pair's basis fixed from a separate
  calibration draw.

## CI and deployment (`.github/workflows/`)

- `CI.yml`: the `version` check, `fatou` (format check and lint of every Julia file, plus `docs/fatou.jl` for
  the notebook cells and code snippets, Fatou v0.26.1), the test suite on Linux, Windows and macOS (Julia 1.12; Linux also on 1.13), and
  `lib/BasisMonteCarlo`'s test suite on Linux (`basismontecarlo`; Geant4.jl, plus `g++` for its
  cross-section shim).
- `TagBot.yml`: tags `v<version>` and writes the GitHub Release after the General registry merges a
  registration.
- `docs.yml` (GitHub Pages) and `snapshot.yml` (Snapshot, managed by Snapshot with a marked local
  edit) build `main` on every push that changes `docs/`, `src/`, `Project.toml` or
  `lib/BasisMonteCarlo/`, or any commit by hand from the Actions tab.

## Around this repository

- The lab's repositories that use the package — basis-vmi, basis-spectral-denoising,
  basis-verification, semmd-bayesian, basis-autodiff-mmd, the pimmd-* repositories — are the
  users; grep them before removing or renaming an export. semmd-bayesian stores
  `"<version> <depot slug>"` with every cached scan, so any version change invalidates its cache.
- `feat/reactant-autodiff` (the Reactant/Enzyme functional core) is parked on purpose: it is kept
  merged up with `main` but is not developed; do not port main's changes into it unless asked.
