### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 01000003-0000-4000-8000-000000000001
# ╠═╡ show_logs = false
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
end

# ╔═╡ 210e0e00-598b-4366-ab4e-c8fd48bc6e2b
using WasmMakie:
    WasmMakie,
    Axis,
    BBox,
    Figure,
    heatmap!,
    hidedecorations!,
    hidespines!,
    lines!,
    poly!,
    text!,
    xlims!,
    ylims!

# ╔═╡ aeb30f1e-bad8-454a-9ff5-5562970d349d
begin
    using Base64: base64encode
    using CodecZlib: GzipCompressor
end

# ╔═╡ 12000001-0000-4000-8000-000000000002
using PlutoUI

# ╔═╡ 01000003-0000-4000-8000-000000000005
using Markdown: @md_str

# ╔═╡ 01000003-0000-4000-8000-000000000004
using Statistics: mean, std

# ╔═╡ 2c1ed6fc-a296-4fb2-b334-d7e9a0023f24
using Random: Xoshiro, randperm

# ╔═╡ fac6e900-b15d-442f-add2-e8d87f59c9b5
md"""
# The Five-Struct API

**Describe a CT scan with five structs, simulate it, and reconstruct the image.**

A computed tomography (CT) scan has five parts: an object, a scanner, an acquisition protocol, the
physics that connects them, and the image that comes out. `BasisSimulator.jl` has one plain struct
for each. This notebook builds all five for one example, a Gammex 472 calibration phantom in a
model of the GE Revolution Apex Elite, and follows the example from the phantom to the image. It
then repeats the scan at a quarter of the dose.

### Animation 1: One Simulated Scan

**How to read the animation.** It runs in three steps, and each step reads from left to right.
The scanner is drawn from the front: the X-ray tube (black box) sends a fan of X-rays (orange)
through the phantom to the detector (the curved row of cells). The **sinogram** collects what the
detector reads: every gantry angle adds one column of pixels. The image on the right is
reconstructed from the angles measured so far. The sinogram and the images are this notebook's own
simulation, not drawings.
"""

# ╔═╡ 02000000-0000-4000-8000-000000000000
md"""
## 1. The Phantom (`Phantom`)

A `Phantom` holds three things: a **labeled mask** (a 3-D array of unsigned integers, one region
label per voxel), a **material per label** (an `XrayAttenuation.Material`, which gives the
simulator μ(E) at every energy of the spectrum) and the **voxel size** `(dx, dy, dz)` in cm. It is
centered on the isocenter unless you pass an origin.

`create_gammex_472` builds the Gammex Model 472 multi-energy phantom: a 33 cm solid-water body
with seven calcium rods (50–600 mg/mL) on an inner ring and seven iodine rods (2–20 mg/mL) on an
outer ring, each 28 mm across.
"""

# ╔═╡ 01000004-0000-4000-8000-000000000001
md"""
### The Phantom Decides the Device

`BasisSimulator` writes its kernels once, with
[AcceleratedKernels.jl](https://github.com/JuliaGPU/AcceleratedKernels.jl), and runs them on
whatever array type it is handed: `CuArray` for an NVIDIA GPU (here), `MtlArray` on Apple silicon,
`ROCArray` on AMD, or `Array` for the CPU. Moving the phantom mask to that type is the only thing
that decides where the whole pipeline runs.
"""

# ╔═╡ 01000005-0000-4000-8000-000000000001
begin
    import CUDA
    # the NVIDIA GPU's array type, or Array on a host without one (on Apple silicon, Metal.MtlArray)
    AT = CUDA.functional() ? CUDA.CuArray : Array
    to_gpu(x) = AT(x)
    GPU_BACKEND = (name = string(nameof(AT)),)
end;

# ╔═╡ 01000007-0000-4000-8000-000000000001
Markdown.parse(
    """
**Backend detected:** $(GPU_BACKEND.name)
""",
)

# ╔═╡ 03000001-0000-4000-8000-000000000001
md"""
## 2. The Scanner (`EICTScanner`)

The scanner is the **hardware**: everything that stays the same from one scan to the next. There
are two families, one per detector type, sharing a `ScannerGeometry` (source and detector
distances, detector array, focal spot, gantry, flat filter, bowtie):

- `EICTScanner`: an energy-integrating scintillator detector (material, depth, fill factors,
  detection gain, electronic noise);
- `PCCTScanner`: a photon-counting detector (sensor, energy thresholds, dead time and pile-up,
  binning; its charge sharing and noise are its Geant4 response table's).

Each constructor rejects the other family's keywords, so a photon-counting parameter can't end
up on a scintillator by accident. A clinical scanner is a documented constant: `REVOLUTION_APEX`
models the GE Revolution Apex Elite (256 rows of 0.625 mm, 834 columns, a curved Gemstone
detector, GE's large-body bowtie and a clinical DAS with 3500 e⁻ of electronic noise), and its
docstring gives the source of every value. A variant copies every parameter and replaces the
keywords given: `EICTScanner(REVOLUTION_APEX; detector_rows = 64)`.
"""

# ╔═╡ 04000001-0000-4000-8000-000000000001
md"""
## 3. The Protocol (`CTProtocol`)

The **acquisition**. Two protocols share everything except the tube current: a standard-dose scan
at 200 mA and a low-dose scan at 50 mA, both 120 kVp, 500 views in a 1 s rotation, 15 mm of
collimation and 4.5 mm of extra aluminum filtration.
"""

# ╔═╡ 04000004-0000-4000-8000-000000000001
md"""
The detector is 256 × 0.625 mm = 160 mm wide at the isocenter; `collimation_mm = 15.0` lights only
its central rows. The simulator adds symmetric guard rows where the cone beam needs them to cover
the whole reconstruction cylinder at the edge of the field. Leave `collimation_mm` unset to use the
full detector; add `pitch` and `n_rotations` for a helical scan (notebook 11).
"""

# ╔═╡ 05000001-0000-4000-8000-000000000001
md"""
## 4. The Physics (`SimOptions`)

`SimOptions` chooses the effects of the forward model. Every effect is on by default except
optical crosstalk: fill factor, energy-dependent detector efficiency, patient scatter, focal-spot
blur, quantum and electronic noise, detector lag and the anode heel effect. The polychromatic
spectrum, the bowtie and beam hardening are always part of the model. Turn an effect off to
measure its contribution. `projector = :dd_fast` (the default) is the anti-aliased
distance-driven projector that walks the volume once for the whole spectrum; `:siddon`, the
point-sampled ray tracer, is kept for comparison.

**The detector integrates while the gantry turns.** A clinical detector reads each view for the
whole view period, while the gantry sweeps Δθ = 360° / views, so each reading is the intensity
averaged over that arc: the object blurs along the rotation, more the farther it sits from the
isocenter, while the noise, counted once per view, stays independent from view to view.
`view_samples` samples the arc at sub-views (the midpoint rule, in intensity, before scatter,
noise and the detector effects). Every clinical scanner in these notebooks uses
`view_samples = 5`, which costs five forward projections per view.
"""

# ╔═╡ 05000003-0000-4000-8000-000000000001
md"""
!!! info "Detector-specific physics lives on the scanner"
    `SimOptions` carries only the effects both detector families share. Patient scatter is the
    scanner's Geant4 scatter kernels (BasisMonteCarlo's library, `scatter_kernels`), superposed on
    the phantom's own rays; every clinical constant names its kernels (a download of about 250 MB
    per scanner, cached after the first scan; `BS.scatter_kernels(entry; path)` reads a local copy),
    and a scanner the library has no entry for (`scatter_kernels = ""`) throws unless
    `use_scatter = false`. The detector then subtracts the scatter it estimates from its own data,
    as a real one does (`scatter_correction = true` on both families). Pile-up and the count-noise
    blend are fields of `PCCTScanner`; the scintillator's fill factor, energy response, optical
    crosstalk and lag (`use_fill_factor`, `use_detector_efficiency`, `detector_efficiency_mode`,
    `use_optical_crosstalk`, `use_lag`) are fields of `EICTScanner`, e.g.
    `EICTScanner(BS.REVOLUTION_APEX; use_lag = false)`.
"""

# ╔═╡ 06000001-0000-4000-8000-000000000001
md"""
## 5. The Image Grid (`ReconOptions`)

`ReconOptions` is the **output grid**: matrix size, in-plane field of view and z extent, centered
on the isocenter. Here the 15 mm beam is reconstructed as 24 slices of 0.625 mm on a 512 × 512
grid over 35 cm (0.68 mm pixels). The algorithm and its filter are chosen where they are used,
when the reconstruction workspace is created.
"""

# ╔═╡ 07000000-0000-4000-8000-000000000000
md"""
## 6. Simulate (`simulate!`)

`create_workspace` does all the set-up once: it builds the scan geometry, resolves the source
spectrum through the filters and bowtie, and allocates every device buffer on the phantom's
backend. `simulate!` then runs the forward model into `ws.sinogram`, the log-transformed line
integrals `-log(I/I₀)` of size (columns, rows, views), noise included. The same constructor serves
both detector families: for a `PCCTScanner` it builds the photon-counting workspace, and
`simulate!` returns one sinogram per energy bin.

`simulate!` also returns the **dose** of the acquisition. The CTDI follows IEC 60601-2-44: the
simulated beam is transported by Monte Carlo through the 32 cm PMMA body phantom, and the air
kerma is integrated over a 100 mm pencil chamber at the center and at the periphery, so it
follows this scanner's spectrum, filtration and bowtie rather than a lookup table. Each scan runs
inside a `let` block that keeps only CPU copies, so the device buffers are released before the
next scan starts.
"""

# ╔═╡ dbb9738d-c175-4725-8a6a-00c5fb63e47c
md"""
### Reading the Sinogram

Each view is one gantry angle, and each detector column is one ray of the fan. The sinogram places
the views side by side.

### Animation 2: One Rod Draws One Wave

**How to read the animation.** The red line is the ray through the 600 mg/mL calcium rod. It ends
at the detector column that measures this ray, and the same column is marked on the sinogram
behind it. The gray values are the simulated line integrals `-log(I/I₀)`: white is more
attenuation.
"""

# ╔═╡ db20e4ef-be52-4817-9c3a-dd6a032043b9
md"""
**What Animation 2 shows.** The rod is off the center of rotation, so its ray moves from column to
column as the gantry turns, and returns after one full rotation. One point of the object becomes
one wave, and this is where the name *sinogram* comes from. The bright band under the red line is
the rod itself. The other rods draw the other waves.
"""

# ╔═╡ 08000001-0000-4000-8000-000000000001
md"""
### The Low-Dose Scan

The same two calls with `protocol_lowdose`. The phantom, scanner, physics and grid are reused
unchanged, which is the point of keeping them in separate structs.
"""

# ╔═╡ 08000020-0000-4000-8000-000000000001
md"""
### Repeated Noise Draws

Everything before the noise (the view-integrated forward projection and the physics that
precedes the noise, scatter included) is the same for every noise draw of one phantom, protocol
and workspace. `simulate!(...; keep_projection = true)` returns it as `result.projection`, and
`simulate!(...; projection)` draws a new realization from it, with the seed of the `SimOptions` it
is given, without projecting again. A noise study over many seeds, or a noise-free reference
(`use_noise = false`) that shares the noisy scan's projection, pays for the projection once.
"""

# ╔═╡ d5147cfb-1224-4fdd-b837-65b4004c1683
md"""
## 7. Reconstruct (`reconstruct!`)

### Animation 3: Why Water Needs a Correction

**How to read the animation.** The beam (orange) crosses more and more water, and becomes thinner
as photons are lost. The bars on the left show the energies of the signal that is left, and the
gray outline shows them before the water. The curve on the right is the measured line integral
divided by the water thickness. This is the attenuation that the scanner sees per centimeter.
"""

# ╔═╡ e822573d-6bd8-4e95-b602-7e21754bf2b8
md"""
**What Animation 3 shows.** Water attenuates low energies more than high energies, so the beam that
is left has a higher mean energy. This is **beam hardening**. The hardened beam is attenuated less
per centimeter. Rays through the center of the body cross the most water, so without a correction
the center of the image reads too low. This error is called **cupping**.

### The Water Beam-Hardening Correction (BHC)

`calibrate_bhc_water` removes this error for water. For every detector column it takes the full
detected spectrum (tube, filters, bowtie, heel effect and detector efficiency: exactly the factors
that `sim_opts` switched on) and fits the polynomial that maps the measured water line integrals to
those of one energy, the mean energy of the spectrum. It has no tunable parameters, and nothing in
it is fitted to the data being corrected. `apply_bhc_water` applies it to a sinogram. The
calibration also returns the water μ that `to_hounsfield` needs to put water at 0 HU. Both
protocols share a beam, so one calibration serves both.
"""

# ╔═╡ 09000001-0000-4000-8000-000000000001
md"""
### FBP and Hybrid IR Through One `reconstruct!`

`reconstruct!` dispatches on the reconstruction workspace, so the two algorithms differ only in
the workspace you create. `create_fdk_recon_workspace` is filtered back-projection
(Feldkamp–Davis–Kress for an axial scan, weighted FBP for a helical one) with the `:standard`
kernel by default. `create_hir_recon_workspace(...; strength)` is **Hybrid IR**: an FBP start
followed by ordered-subsets penalized weighted least squares with an edge-preserving Huber prior.
`strength` is a percentage in steps of 10, read like the vendor dials (GE ASIR-V, Siemens
SAFIRE): `0` is plain FBP, `60` the standard clinical setting. HIR's system matrix uses the same
projector as the simulation (`projector = sim_opts.projector`), so it inverts the operator that
made the data.
"""

# ╔═╡ ecb30d39-380e-478a-9172-048523b36d15
md"""
The function below is that whole chain and returns a CPU volume in HU.
"""

# ╔═╡ 10000000-0000-4000-8000-000000000000
md"""
## 8. Results

### Where Each Number Is Measured

Noise is only meaningful inside one material. The phantom labels are carried onto the
reconstruction grid with `resample_to_recon`, and the solid-water label is eroded by 3 pixels so
that only pixels surrounded by water remain: the rods and their partial-volume edges are
excluded. Each rod is measured in its own label eroded by 2 pixels. All statistics use the
central slice; the edge slices of a cone-beam reconstruction see fewer complete rays.
"""

# ╔═╡ 332c09e1-2ad0-402b-83cf-437d21a070b5
md"""
### Animation 4: A Quarter of the Dose

**How to read the animation.** The orange dots are the photons of one view, and some of them stop
in the water. The image is the center of the reconstructed slice, enlarged. The two bars are the
dose of the scan and the noise in its water. The three steps are the 200 mA scan, the 50 mA scan,
and the same 50 mA data reconstructed with Hybrid IR.
"""

# ╔═╡ 12000003-0000-4000-8000-000000000001
md"""
### Dose and Noise at Other Tube Currents

The two scans anchor a simple rule: CTDIvol is proportional to mAs (same beam, same phantom), and
quantum-limited FBP noise scales as 1/√mAs. The table applies it to this protocol at other tube
currents. The detector's electronic noise makes the real noise somewhat higher than this at low
mA, as the measured 50 mA scan shows.
"""

# ╔═╡ 12000003-0000-4000-8000-000000000004
@bind tube_mA PlutoUI.Slider(10:10:500; default = 100, show_value = true)

# ╔═╡ 12000001-0000-4000-8000-000000000001
md"""
### Scroll Through the Slices

The reconstructed slab is 15 mm thick. The edge slices are reconstructed from more oblique rays
than the central ones, so this is where any z-dependence would show first.

Drag the slider under the picture to choose a slice. The pixels are averaged 2 × 2, to keep the
page light.
"""

# ╔═╡ b1292dfd-99ad-4cee-9e7e-093246afa97b
md"""
### Is Water Flat? (`measure_radial_cupping`)

Cupping has to be measured on water alone. Between dense rods the water also carries the rods' own
beam hardening, which a water BHC doesn't correct, so the Gammex would mix the two. This scan
repeats the standard protocol on the same body with every rod replaced by solid water. A curve is
then fitted to the HU against the distance from the center, in every slice. For a correct chain it
is flat, and it sits at 0 HU.
"""

# ╔═╡ 4458c6fc-74b6-45e5-8b10-1e827d539b7e
md"""
# Appendix

Everything below supports the notebook above: the packages, the full list of the scanner's
keywords, the code of the animations, and the style of the figures.
"""

# ╔═╡ 66dc6227-5ea2-443c-9ca1-6ffa6e894fa6
md"""
## A. Setup

The notebook activates the shared `docs/` environment, which takes `BasisSimulator` from this
source tree. CairoMakie draws the figures and WasmMakie draws the animations.
"""

# ╔═╡ 01000003-0000-4000-8000-000000000002
# ╠═╡ show_logs = false
import BasisSimulator as BS

# ╔═╡ 02000002-0000-4000-8000-000000000001
phantom_cpu = BS.create_gammex_472(
    n_voxels = 512, # in-plane voxels across the 35 cm field
    n_slices = 40, # axial slices, 0.625 mm each
    fov_cm = 35.0,
    z_cm = 2.5, # longer than the beam is wide
);

# ╔═╡ 02000003-0000-4000-8000-000000000001
Markdown.parse(
    """
The mask is `$(eltype(phantom_cpu.mask))` of size $(join(size(phantom_cpu.mask), " × ")), with
voxels of $(join(round.(phantom_cpu.voxel_size .* 10; digits = 3), " × ")) mm and
$(length(phantom_cpu.materials)) entries in its material table (entry `L + 1` is the material of
label `L`; labels the phantom doesn't use are air). `Phantom` is parameterized on its mask's array
type, so moving the mask to the device once is enough: every forward projection of this phantom
then runs there.
""",
)

# ╔═╡ 02000004-0000-4000-8000-000000000001
phantom = BS.Phantom(
    to_gpu(phantom_cpu.mask),
    phantom_cpu.materials,
    phantom_cpu.voxel_size,
    phantom_cpu.origin,
    phantom_cpu.extent,
);

# ╔═╡ 03000002-0000-4000-8000-000000000001
scanner = BS.REVOLUTION_APEX;

# ╔═╡ 03000003-0000-4000-8000-000000000001
Markdown.parse(
    """
!!! info "Hardware here, acquisition in the protocol"
    Anything that changes from scan to scan (kVp, mA, views, rotation time, collimation, pitch)
    belongs to `CTProtocol`. That split is what lets one scanner run a sweep of protocols, as the
    two scans below do. This `scanner` has $(scanner.detector_rows) rows × $(scanner.detector_cols)
    columns, a `:$(scanner.detector_shape)` detector and the `:$(scanner.bowtie_filter)` bowtie.
""",
)

# ╔═╡ 04000002-0000-4000-8000-000000000001
protocol_standard = BS.CTProtocol(
    kVp = 120,
    mA = 200.0,
    views = 500,
    rotation_time = 1.0,
    collimation_mm = 15.0, # nominal beam width N·T
    additional_filters = [("Al", 4.5)], # on top of the scanner's 2.5 mm flat filter
);

# ╔═╡ 04000003-0000-4000-8000-000000000001
protocol_lowdose = BS.CTProtocol(
    kVp = 120,
    mA = 50.0, # a quarter of the dose
    views = 500,
    rotation_time = 1.0,
    collimation_mm = 15.0,
    additional_filters = [("Al", 4.5)],
);

# ╔═╡ 05000002-0000-4000-8000-000000000001
sim_opts = BS.SimOptions(
    # fixed noise realization: same seed + same inputs = same sinogram
    seed = 1234,
    projector = :dd_fast,
    # the detector integrates over the arc of each view (5 sub-views)
    view_samples = 5,
    # Any effect can be switched off, for example patient scatter:
    # use_scatter = false,
    # the heel effect and the size of the focal spot:
    # use_heel_effect = false,
    # use_focal_spot = false,
    # or the noise, which leaves the expected sinogram:
    # use_noise = false,
);

# ╔═╡ 06000002-0000-4000-8000-000000000001
recon_opts = let
    slice_thickness_mm = 0.625
    n_slices = round(Int, protocol_standard.collimation_mm / slice_thickness_mm)
    BS.ReconOptions(
        matrix_size = (512, 512, n_slices),
        fov_cm = 35.0,
        z_cm = protocol_standard.collimation_mm / 10,
    )
end;

# ╔═╡ 07000010-0000-4000-8000-000000000001
sim_std = let
    ws = BS.create_workspace(scanner, protocol_standard, sim_opts, recon_opts, phantom)
    result = BS.simulate!(ws, phantom, protocol_standard, sim_opts)

    out = (sino = Array(ws.sinogram), geom = ws.geom, dose = result.dose)
    ws = nothing
    GC.gc(true) # hand the device memory back now
    out
end;

# ╔═╡ 07000011-0000-4000-8000-000000000001
sim_std.dose

# ╔═╡ 08000010-0000-4000-8000-000000000001
sim_low = let
    ws = BS.create_workspace(scanner, protocol_lowdose, sim_opts, recon_opts, phantom)
    result = BS.simulate!(ws, phantom, protocol_lowdose, sim_opts)

    out = (sino = Array(ws.sinogram), geom = ws.geom, dose = result.dose)
    ws = nothing
    GC.gc(true)
    out
end;

# ╔═╡ 08000011-0000-4000-8000-000000000001
sim_low.dose

# ╔═╡ 08000012-0000-4000-8000-000000000001
let
    d_s, d_l = sim_std.dose, sim_low.dose
    Markdown.parse(
        """
    | Protocol | mAs / Rotation | CTDIvol (mGy) | DLP (mGy·cm) | Scan Length (cm) |
    |:--|--:|--:|--:|--:|
    | standard dose | $(round(d_s.mAs_per_rotation; digits = 1)) | $(round(d_s.ctdi_vol_mGy; digits = 2)) | $(round(d_s.dlp_mGy_cm; digits = 2)) | $(round(d_s.scan_length_cm; digits = 2)) |
    | low dose | $(round(d_l.mAs_per_rotation; digits = 1)) | $(round(d_l.ctdi_vol_mGy; digits = 2)) | $(round(d_l.dlp_mGy_cm; digits = 2)) | $(round(d_l.scan_length_cm; digits = 2)) |

    The beam is identical, so CTDIvol scales with the tube current alone: the low-dose scan
    delivers $(round(d_l.ctdi_vol_mGy / d_s.ctdi_vol_mGy; digits = 3)) of the standard dose.
    CTDIw of this beam is $(round(d_s.ctdi_w_mGy_per_100mAs; digits = 2)) mGy per 100 mAs. The
    Monte Carlo's statistical uncertainty is ±$(round(100 * d_s.rel_stat_uncertainty; digits = 2)) %.
    Pass `dose_kwargs = (; phantom = :head16)` to `simulate!` for the 16 cm head phantom.
    """,
    )
end

# ╔═╡ 08000021-0000-4000-8000-000000000001
noise_draws = let
    ws = BS.create_workspace(scanner, protocol_standard, sim_opts, recon_opts, phantom)
    # one full simulation that keeps everything before the noise …
    t_full = @elapsed (
        kept = BS.simulate!(
            ws,
            phantom,
            protocol_standard,
            sim_opts;
            report_dose = false,
            keep_projection = true,
        )
    )
    # … and a second noise realization drawn from it with another seed
    opts_2 = BS.SimOptions(;
        seed = 5678,
        projector = sim_opts.projector,
        view_samples = sim_opts.view_samples,
    )
    BS.simulate!(
        ws,
        phantom,
        protocol_standard,
        opts_2;
        report_dose = false,
        projection = kept.projection,
    )
    sino_reused = Array(ws.sinogram)
    # the same seed simulated from scratch, for comparison
    BS.simulate!(ws, phantom, protocol_standard, opts_2; report_dose = false)
    identical = Array(ws.sinogram) == sino_reused
    t_reuse = @elapsed BS.simulate!(
        ws,
        phantom,
        protocol_standard,
        opts_2;
        report_dose = false,
        projection = kept.projection,
    )
    ws = nothing
    kept = nothing
    GC.gc(true)
    (t_full = t_full, t_reuse = t_reuse, identical = identical)
end;

# ╔═╡ 08000022-0000-4000-8000-000000000001
Markdown.parse(
    """
A full simulation of the standard scan took $(round(noise_draws.t_full; digits = 2)) s; a noise
draw from its kept projection took $(round(noise_draws.t_reuse; digits = 2)) s,
$(round(noise_draws.t_full / noise_draws.t_reuse; digits = 1))× less. The draw from the
projection $(noise_draws.identical ? "is bit-identical to" : "differs from") simulating the same
seed from scratch.
""",
)

# ╔═╡ 09000006-0000-4000-8000-000000000001
bhc = BS.calibrate_bhc_water(sim_opts, protocol_standard; scanner, geom = sim_std.geom);

# ╔═╡ 09000007-0000-4000-8000-000000000001
Markdown.parse(
    """
**Water BHC:** $(length(bhc.water_bhc_per_col)) per-column polynomials · reference energy
$(round(bhc.reference_energy_keV; digits = 1)) keV · water μ = $(round(bhc.μ_water_ref; digits = 5)) cm⁻¹
""",
)

# ╔═╡ 09000002-0000-4000-8000-000000000001
"""
    reconstruct_hu(sim, bhc; algorithm = :fbp, strength = 60) -> Array{Float32, 3}

Water BHC, then FBP (`algorithm = :fbp`) or Hybrid IR (`algorithm = :hir`), then HU.
"""
function reconstruct_hu(sim, bhc; algorithm::Symbol = :fbp, strength::Integer = 60)
    sino = BS.apply_bhc_water(to_gpu(sim.sino), bhc)
    ws = if algorithm === :fbp
        BS.create_fdk_recon_workspace(sino, sim.geom, recon_opts.matrix_size)
    elseif algorithm === :hir
        BS.create_hir_recon_workspace(
            sino,
            sim.geom,
            recon_opts.matrix_size;
            strength,
            projector = sim_opts.projector,
        )
    else
        throw(ArgumentError("algorithm must be :fbp or :hir"))
    end
    μ = BS.reconstruct!(ws, sino, sim.geom)
    hu = Float32.(BS.to_hounsfield(Array(μ); μ_water = bhc.μ_water_ref))
    ws = nothing
    sino = nothing
    μ = nothing
    GC.gc(true)
    return hu
end;

# ╔═╡ 07000021-0000-4000-8000-000000000001
hu_fbp_std = reconstruct_hu(sim_std, bhc; algorithm = :fbp);

# ╔═╡ 09000011-0000-4000-8000-000000000001
hu_hir_std = reconstruct_hu(sim_std, bhc; algorithm = :hir, strength = 60);

# ╔═╡ 08000013-0000-4000-8000-000000000001
hu_fbp_low = reconstruct_hu(sim_low, bhc; algorithm = :fbp);

# ╔═╡ 09000021-0000-4000-8000-000000000001
hu_hir_low = reconstruct_hu(sim_low, bhc; algorithm = :hir, strength = 60);

# ╔═╡ 10000005-0000-4000-8000-000000000001
water_roi = let
    labels = BS.resample_to_recon(
        phantom_cpu,
        sim_std.geom,
        recon_opts.matrix_size;
        method = :nearest,
    )
    nx, ny, nz = size(labels)
    kmid = (nz + 1) ÷ 2
    water = UInt8(BS.REGION_SOLID_WATER)
    r = 3 # erosion radius, voxels
    m = falses(nx, ny)
    for j in (1 + r):(ny - r), i in (1 + r):(nx - r)
        m[i, j] = all(labels[i + di, j + dj, kmid] == water for dj in -r:r, di in -r:r)
    end
    (labels = labels, kmid = kmid, mask = m)
end;

# ╔═╡ 10000006-0000-4000-8000-000000000001
noise = let
    k, m = water_roi.kmid, water_roi.mask
    stat(v) = (mean = Float64(mean(v[:, :, k][m])), σ = Float64(std(v[:, :, k][m])))
    (
        fbp_std = stat(hu_fbp_std),
        hir_std = stat(hu_hir_std),
        fbp_low = stat(hu_fbp_low),
        hir_low = stat(hu_hir_low),
    )
end;

# ╔═╡ 406603dd-af9e-490e-a620-466dd5a5715b
let
    ratio = round(noise.fbp_low.σ / noise.fbp_std.σ; digits = 1)
    Markdown.parse(
        """
    **What Animation 4 shows.** The tube current changes the number of photons and nothing else. A
    quarter of the photons is a quarter of the dose, and the noise is $(ratio) times as high.
    Hybrid IR lowers the noise of the same data without more dose.

    ### FBP and Hybrid IR at Two Doses

    The four reconstructions share the physics, the geometry and the grid. Down the columns, only
    the tube current changes. Across the rows, only the reconstruction changes. Noise is
    proportional to 1/√mAs, so a quarter of the dose should double the FBP noise and leave every
    mean HU where it was.
    """,
    )
end

# ╔═╡ 12000003-0000-4000-8000-000000000002
let
    mA0, ctdi0, σ0 = protocol_standard.mA, sim_std.dose.ctdi_vol_mGy, noise.fbp_std.σ
    rows = [
        "| $(mA) | $(round(ctdi0 * mA / mA0; digits = 2)) | $(round(σ0 * sqrt(mA0 / mA); digits = 1)) |"
        for mA in (25, 50, 100, 200, 300, 400)
    ]
    Markdown.parse(
        """
    | Tube Current (mA) | CTDIvol (mGy) | Expected FBP Water Noise (HU) |
    |--:|--:|--:|
    $(join(rows, "\n"))

    The 50 mA scan measured $(round(noise.fbp_low.σ; digits = 1)) HU.

    **Drag the slider to choose a tube current, in mA:**
    """,
    )
end

# ╔═╡ 10000003-0000-4000-8000-000000000001
let
    band = BS.get_hir_params(60).target_noise_reduction
    red(a, b) = round(100 * (1 - b.σ / a.σ); digits = 1)
    Markdown.parse(
        """
    **Water, central slice, $(count(water_roi.mask)) pixels deep inside the solid-water body:**

    | Protocol | FBP Mean (HU) | FBP σ (HU) | HIR Mean (HU) | HIR σ (HU) | HIR Noise Reduction |
    |:--|--:|--:|--:|--:|--:|
    | 200 mA | $(round(noise.fbp_std.mean; digits = 1)) | $(round(noise.fbp_std.σ; digits = 1)) | $(round(noise.hir_std.mean; digits = 1)) | $(round(noise.hir_std.σ; digits = 1)) | $(red(noise.fbp_std, noise.hir_std)) % |
    | 50 mA | $(round(noise.fbp_low.mean; digits = 1)) | $(round(noise.fbp_low.σ; digits = 1)) | $(round(noise.hir_low.mean; digits = 1)) | $(round(noise.hir_low.σ; digits = 1)) | $(red(noise.fbp_low, noise.hir_low)) % |

    FBP noise ratio, 50 mA / 200 mA = **$(round(noise.fbp_low.σ / noise.fbp_std.σ; digits = 2))×**.
    Quantum noise alone predicts 2×; the fixed electronic noise of the detector weighs more at
    low dose and pushes the ratio a little above that. The package's calibration band for HIR
    at strength 60 is $(band[1])–$(band[2]) % noise reduction.
    """,
    )
end

# ╔═╡ 21350992-9aad-4d29-961d-846688ec3ba6
water_flatness = let
    # the same body, every rod made of solid water
    water = UInt8(BS.REGION_SOLID_WATER)
    mask = [label == 0x00 ? label : water for label in phantom_cpu.mask]
    body = BS.Phantom(
        to_gpu(mask),
        phantom_cpu.materials,
        phantom_cpu.voxel_size,
        phantom_cpu.origin,
        phantom_cpu.extent,
    )

    ws = BS.create_workspace(scanner, protocol_standard, sim_opts, recon_opts, body)
    BS.simulate!(ws, body, protocol_standard, sim_opts; report_dose = false)
    sim = (sino = Array(ws.sinogram), geom = ws.geom)
    ws = nothing
    GC.gc(true)

    hu = reconstruct_hu(sim, bhc; algorithm = :fbp)
    BS.measure_radial_cupping(hu; fov_cm = sim.geom.fov[1])
end;

# ╔═╡ 01000003-0000-4000-8000-000000000003
# ╠═╡ show_logs = false
import CairoMakie as Mke

# ╔═╡ 886270ac-b0c1-4c77-b218-3bb67c8bee20
TableOfContents()

# ╔═╡ 5b21930a-71b3-4682-9602-7c3f1c53ab02
md"""
## B. Every Keyword of the Scanner
"""

# ╔═╡ 006e51e3-bb52-5e9f-9cde-8d1ec973b9bd
# Every keyword of `scanner`: the documented constant `REVOLUTION_APEX`, with any field this notebook changes marked
let s = scanner, constant = BS.REVOLUTION_APEX
    shown(x) = replace(repr(x; context = :compact => true), "|" => "\\|")

    rows = map(propertynames(s)) do f
        value, standard = getproperty(s, f), getproperty(constant, f)
        note = isequal(value, standard) ?
            "" :
            "changed here (the constant has `$(shown(standard))`)"
        "| `$(f)` | `$(shown(value))` | $(note) |"
    end

    Markdown.parse(
        """
        **`scanner` is `$(nameof(typeof(s)))`, from the documented constant `REVOLUTION_APEX`.** Its keywords
        and their values (units and sources: the constant's docstring, `?BS.REVOLUTION_APEX`, and the Scanners
        page). A variant is the same struct with keywords replaced,
        `$(nameof(typeof(s)))(BS.REVOLUTION_APEX; field = value)`.

        | Keyword | Value | |
        |---|---|---|
        $(join(rows, "\n"))
        """,
    )
end

# ╔═╡ 2d2b759f-10b8-4f5d-a40b-0c84388942d9
md"""
## C. The Animations

Each animation is one still picture (the base) and a list of pictures drawn over it in turn. The
page draws them on a canvas, so nothing is computed while an animation plays.

### What the Animations Show

These cells prepare the numbers of the scan for drawing.
"""

# ╔═╡ 92f98c43-251c-4efa-9fda-d62535b9b856
# What Animation 3 draws: the detected spectrum of the central ray, and water at each energy
WATER_BEAM = let
    energies, ŵ = BS.resolve_source_spectrum_full(
        sim_opts,
        protocol_standard;
        scanner,
        geom = sim_std.geom,
    )
    water = phantom_cpu.materials[Int(BS.REGION_SOLID_WATER) + 1]
    E, w = Float64.(energies), Float64.(ŵ[size(ŵ, 1) ÷ 2, size(ŵ, 2) ÷ 2 + 1, :])
    left(cm) = w .* exp.(-[BS.compute_μ_at_energy(water, e) for e in E] .* cm)
    (; E, left, μ_ref = bhc.μ_water_ref, E_ref = bhc.reference_energy_keV)
end;

# ╔═╡ dc891e0e-cc39-45f3-a72c-13fd30b37f1d
# What Animation 4 draws: three images with their dose and noise, and photons in proportion to the tube current
DOSE_CASES = let
    rng = Xoshiro(7)
    # one photon: its angle in the fan, when it leaves the tube, and where it stops (2: it reaches the detector)
    photons = [
        (
            -0.44 + 0.88 * (j - rand(rng)) / 28,
            rand(rng),
            isodd(j) ? 0.4 + 0.3 * rand(rng) : 2.0,
        )
        for j in 1:28
    ][randperm(rng, 28)]
    center(hu) = Float64.(hu[146:401, 130:385, water_roi.kmid])
    [
        (;
            image = center(hu),
            protocol.mA,
            ctdi = sim.dose.ctdi_vol_mGy,
            σ = stat.σ,
            photons = photons[1:round(Int, 28 * protocol.mA / protocol_standard.mA)],
        )
        for (hu, protocol, sim, stat) in (
            (hu_fbp_std, protocol_standard, sim_std, noise.fbp_std),
            (hu_fbp_low, protocol_lowdose, sim_low, noise.fbp_low),
            (hu_hir_low, protocol_lowdose, sim_low, noise.hir_low),
        )
    ]
end;

# ╔═╡ 43a08585-1b7c-4f35-b3de-dce7afeb7201
"""`A` averaged down to `a` × `b` pixels."""
function binned_mean(A, a, b)
    part(i, n, m) = (round(Int, (i - 1) * m / n) + 1):round(Int, i * m / n)
    return [
        Float64(mean(@view A[part(i, a, size(A, 1)), part(j, b, size(A, 2))]))
        for i in 1:a, j in 1:b
    ]
end;

# ╔═╡ 84bfd21e-45f1-4de4-8b2a-816ab3f1fbf1
# The image from the first 1/40, 2/40, … of the views: the same reconstruction with the other views set to zero
partial_images = let
    sino = BS.apply_bhc_water(to_gpu(sim_std.sino), bhc)
    ws = BS.create_fdk_recon_workspace(sino, sim_std.geom, recon_opts.matrix_size)
    n_view = size(sino, 3)
    images = map(1:40) do k
        part = copy(sino)
        part[:, :, (k * n_view ÷ 40 + 1):end] .= 0
        μ = Array(BS.reconstruct!(ws, part, sim_std.geom))
        binned_mean(μ[:, :, water_roi.kmid], 128, 128)
    end
    ws = nothing
    GC.gc(true)
    images
end;

# ╔═╡ 9fa8e367-e3df-4369-9027-b90a97cccfcb
md"""
### The Scenes

Each function draws one moment of its animation, or one position of the slice viewer.
"""

# ╔═╡ 06ba114f-b575-4b0e-8dd3-e951793faac4
"""
The detector column (1-based, fractional) that the ray from the source at gantry angle `θ`
through the point `(x, y)` (cm) reaches. Column numbers grow clockwise across the fan.
"""
function column_through((x, y), θ, scanner)
    sid = scanner.source_to_isocenter / 10
    source = (-sid * sin(θ), -sid * cos(θ)) # view 1 starts below the isocenter
    ray = (x, y) .- source
    γ = atan(
        ray[1] * source[2] - ray[2] * source[1],
        -(source[1] * ray[1] + source[2] * ray[2]),
    )
    radians_per_column = scanner.detector_col_size / scanner.source_to_isocenter
    return (scanner.detector_cols + 1) / 2 -
        γ / radians_per_column +
        scanner.detector_col_offset
end;

# ╔═╡ 2a9b245a-6eba-4a3e-99dd-e77eef57213e
md"""
### The Player and the Drawing Tools
"""

# ╔═╡ da7fcdcc-b044-4015-b69e-27a17d2e69a8
# The colors of the animations: one color, one meaning
INK = (
    paper = "#f8f7f4",
    text = "#2a2520",
    soft = "#6b6560",
    line = "#d4d0c8",
    accent = "#7c3aed",
    beam = "#ee8a1d", # x rays
    water = "#4063d8",
    body = "#cdd8f6", # the water phantom
    calcium = "#cb3c33",
    iodine = "#389826",
    tube = "#4a4540",
    cell = "#ddd8ce", # detector cells
);

# ╔═╡ 4acfc276-8d89-4564-aadb-c694fa3207bd
"""An animation: a still `base` and `frames` drawn over it. At tick `t` (`fps` per second) the page draws the frames `ticks[t]`. It plays by itself, or waits at the tick `paused_at`."""
struct LoopingFigure
    base::Figure
    frames::Vector{Figure}
    fps::Float64
    ticks::Vector{Vector{Int}}
    paused_at::Int # 0: plays by itself
end;

# ╔═╡ bd435229-cc48-4d92-a4dc-1c88d6398a56
"""The drawing commands of a figure, as JSON, its coordinates rounded to a tenth of a pixel."""
function canvas_commands(f::Figure)
    r = WasmMakie.RecordingCtx(; canvas_w = f.width, canvas_h = f.height)
    WasmMakie.render!(f, r)
    json = WasmMakie.to_json(r)
    points = r"\"op\":\s*\"(?:line_to|move_to)\",\s*\"args\":\s*\[[^\]]*\]"
    return replace(json, points => m -> replace(m, r"(\.\d)\d+" => s"\1"))
end;

# ╔═╡ d7bc3c3d-f237-43c3-a336-e2696706cf15
function Base.show(io::IO, mime::MIME"text/html", lf::LoopingFigure)
    w, h = round(Int, lf.base.width), round(Int, lf.base.height)
    # the frames travel compressed, as hidden text next to the player
    data = base64encode(transcode(
        GzipCompressor,
        "[" * join(canvas_commands.(lf.frames), ",") * "]",
    ))
    print(io, "<div class=\"looping-figure\" style=\"position:relative\">")
    show(io, mime, lf.base)
    print(io, "<div class=\"looping-frames\" hidden>", data, "</div>")
    print(
        io,
        """
    <script>
    {
    const me = (typeof currentScript !== "undefined" && currentScript) || document.currentScript;
    const box = me.closest(".looping-figure");
    $(WasmMakie.js_glue())
    $(WasmMakie.replay_js())
    const packed = Uint8Array.from(atob(box.querySelector(".looping-frames").textContent), (c) => c.charCodeAt(0));
    let frames = null;
    new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).json()
      .then((all) => { frames = all.map((f) => f.filter((c) => c.op !== "clear_rect")); });
    const specs = $(WasmMakie.js_specs());
    const ticks = [$(join(["[" * join(k .- 1, ",") * "]" for k in lf.ticks], ","))];
    const top = document.createElement("canvas");
    top.className = "looping-top";
    const token = {};
    box.loopToken = token;
    box.querySelectorAll("canvas.looping-top, .looping-bar").forEach((old) => old.remove());
    top.style.position = "absolute";
    top.style.cursor = "pointer";
    let playing = $(lf.paused_at == 0) && !matchMedia("(prefers-reduced-motion: reduce)").matches;
    let visible = true, alive = true, last = -1, before = 0, pos = $(max(lf.paused_at - 1, 0));
    const bar = document.createElement("div"), button = document.createElement("button"), line = document.createElement("input");
    bar.className = "looping-bar";
    bar.style.cssText = "display:flex;align-items:center;gap:12px;margin:8px 0 0";
    button.type = "button";
    button.style.cssText = "width:72px;padding:4px 0;border:1px solid var(--pill-edge,#d4d0c8);border-radius:999px;background:var(--pill-bg,#fcfaf6);color:var(--ink,#2a2520);font:500 13px sans-serif;cursor:pointer";
    line.type = "range"; line.min = 0; line.max = ticks.length - 1; line.step = 1; line.value = 0;
    line.setAttribute("aria-label", "Position in the animation");
    line.style.cssText = "flex:1;height:6px;margin:0;padding:0;border:0;border-radius:3px;appearance:none;cursor:pointer;accent-color:var(--accent,#7c3aed)";
    const play = (on) => { playing = on; button.textContent = on ? "Pause" : "Play"; };
    play(playing);
    button.onclick = () => play(!playing);
    line.oninput = (e) => { e.stopPropagation(); play(false); pos = Number(line.value); };
    bar.append(button, line);
    box.appendChild(bar);
    const place = () => {
      const c = box.querySelector(".wasmmakie-figure canvas:not(.looping-top)");
      if (!c || c.dataset.wasmmakieDone !== "1") return false;
      if (top.parentNode !== c.parentNode) { c.parentNode.style.position = "relative"; c.parentNode.appendChild(top); }
      return c;
    };
    const draw = (k, c) => {
      canvas2d_setup_hidpi(top, $w, $h);
      Object.assign(top.style, { left: c.offsetLeft + "px", top: c.offsetTop + "px", width: c.clientWidth + "px", height: c.clientHeight + "px" });
      const g = top.getContext("2d");
      g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, top.width, top.height); g.restore();
      for (const i of k) replayCommands(frames[i], top, canvas2d_imports, specs);
    };
    const tick = (now) => {
      if (!alive || box.loopToken !== token) { top.remove(); return; }
      requestAnimationFrame(tick);
      const c = place();
      if (!c || !visible || !frames) return;
      if (playing) pos = (pos + Math.min(now - before, 250) * $(lf.fps) / 1000) % ticks.length;
      before = now;
      const k = Math.floor(pos);
      if (last < 0 || String(ticks[k]) !== String(ticks[last])) draw(ticks[k], c);
      line.value = k;
      const part = 100 * k / Math.max(ticks.length - 1, 1);
      line.style.background = "linear-gradient(to right, var(--accent,#7c3aed) " + part + "%, var(--hairline,#e2ded5) " + part + "%)";
      last = k;
    };
    top.onclick = () => play(!playing);
    new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(box);
    if (typeof invalidation !== "undefined") invalidation.then(() => { alive = false; });
    requestAnimationFrame((now) => { before = now; tick(now); });
    }
    </script></div>
    """,
    )
    return nothing
end;

# ╔═╡ 521c26fa-c3ba-4f01-bc00-470a3b3248f7
"""An empty picture, `w` × `h` pixels: paper for the `:base`, transparent for the others."""
stage(w, h, layer) = Figure(;
    size = (w, h),
    fontsize = 22,
    figure_padding = 0,
    backgroundcolor = layer === :base ? INK.paper : :transparent,
);

# ╔═╡ 87362f71-3b11-4ec4-8eb2-e4f003bb755a
"""A bare axis over the pixels `l` to `r` and `b` to `t` of `fig`, with the limits `xl` and `yl`."""
function stage_axis(
    fig,
    l,
    r,
    b,
    t,
    xl = (Float64(l), Float64(r)),
    yl = (Float64(b), Float64(t)),
)
    ax = Axis(fig; bbox = BBox(l, r, b, t), backgroundcolor = :transparent)
    hidedecorations!(ax)
    hidespines!(ax)
    xlims!(ax, xl...)
    ylims!(ax, yl...)
    return ax
end;

# ╔═╡ a9b15064-536a-4f93-9a7e-55c3148e0ed4
"""`n` points on the circle of radius `r` around `(x, y)`."""
circle_points(x, y, r; n = 60) = [
    (x + r * cos(t), y + r * sin(t))
    for t in range(0, 2π; length = n + 1)[1:n]
];

# ╔═╡ 70e5830c-709c-43ff-bbfc-ae8dc0865a50
"""The photons of Animation 4 at the time `t` (0 to 1) of their way to the detector."""
function photon_scene(photons, t)
    fig = stage(1200, 670, :moving)
    bg = stage_axis(fig, 0, 1200, 0, 670)
    for (angle, start, stop) in photons
        way = mod(start + t, 1.0)
        way > stop && continue
        dot = circle_points(210 + 300 * way * angle, 432 - 296 * way, 5.5; n = 14)
        poly!(bg, dot; color = INK.beam, strokecolor = "#ffffff", strokewidth = 1)
    end
    return fig
end;

# ╔═╡ 1fa04ebd-0d95-4f02-a0e7-8cdfefc7ee30
"""The corners of a box."""
box_points(l, r, b, t) = [(l, b), (r, b), (r, t), (l, t)];

# ╔═╡ 6d688dcf-b6d8-49a7-a069-07cbaa654369
"""The color a fraction `t` of the way from `a` to `b` (both `#rrggbb`)."""
function mix(a, b, t)
    part(k) = parse(Int, a[k:(k + 1)]; base = 16) * (1 - t) +
        parse(Int, b[k:(k + 1)]; base = 16) * t
    return "#" * join(string(round(Int, part(k)); base = 16, pad = 2) for k in (2, 4, 6))
end;

# ╔═╡ 53c73666-bd68-4f25-9e30-c45d37000b37
"""One line of text at `(x, y)`."""
put_text!(
    ax,
    x,
    y,
    s,
    col = INK.text,
    fs = 32;
    align = :center,
    bold = true,
    rotation = 0.0,
) = text!(
    ax,
    Float64(x),
    Float64(y);
    text = s,
    align = (align, :center),
    fontsize = fs,
    font = bold ? :bold : :regular,
    color = col,
    rotation,
);

# ╔═╡ 77fde953-7b08-4422-b00b-02747ae62223
"""The title of a step, one sentence under it, and one dot per step."""
function put_headline!(ax, w, h, title, line, step, steps)
    put_text!(ax, 24, h - 38, title, INK.text, 46; align = :left)
    put_text!(ax, 24, h - 90, line, INK.soft, 34; align = :left, bold = false)
    for k in 1:(steps > 1 ? steps : 0)
        col = k == step ? INK.accent : k < step ? INK.soft : INK.line
        poly!(
            ax,
            circle_points(w - 28 - 32 * (steps - k), h - 38, k == step ? 13 : 8.5);
            color = col,
            strokewidth = 0,
        )
    end
    return nothing
end;

# ╔═╡ afa37019-4356-4c6f-b0ae-efa818be2256
"""A shape with thickness: `points` is its front, `depth` the way to its back. Light comes from the upper left."""
function put_solid!(ax, pts, depth, col; sides = true, front = true, width = 2.0)
    m = length(pts)
    turn = sign(sum(
        pts[i][1] * pts[mod1(i + 1, m)][2] - pts[mod1(i + 1, m)][1] * pts[i][2]
        for i in 1:m
    ))
    ink = mix(col, "#000000", 0.5)
    smooth = m > 8
    seen = falses(m)
    rims = Any[]
    for i in 1:(sides ? m : 0)
        p, q = pts[i], pts[mod1(i + 1, m)]
        long = hypot(q[1] - p[1], q[2] - p[2])
        long < 1.0e-9 && continue
        nx, ny = turn * (q[2] - p[2]) / long, turn * (p[1] - q[1]) / long
        nx * depth[1] + ny * depth[2] > 0 || continue
        seen[i] = true
        light = 0.85 * ny - 0.5 * nx
        shade = light > 0 ?
            mix(col, "#ffffff", 0.35 * light) :
            mix(col, "#000000", (smooth ? 0.0 : 0.12) - 0.45 * light)
        poly!(
            ax,
            [p, q, q .+ depth, p .+ depth];
            color = shade,
            strokecolor = smooth ? shade : ink,
            strokewidth = smooth ? 1.5 : width,
        )
        smooth && push!(rims, [p .+ depth, q .+ depth])
    end
    if smooth && sides
        for i in 1:m
            seen[i] != seen[mod1(i - 1, m)] && push!(rims, [pts[i], pts[i] .+ depth])
        end
        for r in rims
            lines!(ax, first.(r), last.(r); color = ink, linewidth = width)
        end
    end
    front && poly!(ax, pts; color = col, strokecolor = ink, strokewidth = width)
    return nothing
end;

# ╔═╡ f1b25b48-0d77-4d13-9611-63c77fb9a4c3
"""Animation 3 at `step`: the beam behind `cm` of water, with the fraction `u` of the correction applied."""
function water_scene(beam, step, cm, u, layer)
    fig = stage(1200, 790, layer)
    bg = stage_axis(fig, 0, 1200, 0, 790)
    (; E, left, μ_ref, E_ref) = beam
    bins = 20:4:116
    function shares(w)
        inside(b) = sum(w[k] for k in eachindex(E) if b <= E[k] < b + 4; init = 0.0)
        return inside.(bins) ./ sum(w)
    end
    open_beam = shares(left(0.0))
    top = 1.05 * max(maximum(open_beam), maximum(shares(left(35.0))))
    per_cm(c) = log(sum(left(0.0)) / sum(left(max(c, 0.01)))) / max(c, 0.01)
    X(e) = 90 + 430 * (e - 20) / 100
    Y(share) = 90 + 240 * share / top
    P(c) = 730 + 420 * c / 35
    Q(μ) = 90 + 240 * (μ - 0.18) / 0.028
    if layer === :base
        for (l, r) in ((90, 520), (730, 1150))
            lines!(
                bg,
                [l, l, r] .* 1.0,
                [345.0, 90.0, 90.0];
                color = INK.text,
                linewidth = 3,
            )
        end
        foreach(
            e -> put_text!(bg, X(e), 68, string(e), INK.text, 28; bold = false),
            20:20:120,
        )
        foreach(
            c -> put_text!(bg, P(c), 68, string(c), INK.text, 28; bold = false),
            0:10:30,
        )
        for (μ, name) in ((0.18, "0.18"), (0.19, "0.19"), (0.2, "0.20"))
            put_text!(bg, 718, Q(μ), name, INK.text, 28; align = :right, bold = false)
        end
        put_text!(bg, 305, 24, "Photon Energy (keV)")
        put_text!(bg, 940, 24, "Water Crossed (cm)")
        put_text!(bg, 90, 408, "Share of the Signal", INK.text, 32; align = :left)
        put_text!(
            bg,
            90,
            374,
            "Outline: Before the Water",
            INK.soft,
            28;
            align = :left,
            bold = false,
        )
        put_text!(bg, 730, 408, "Attenuation per Centimeter", INK.text, 32; align = :left)
        put_text!(bg, 730, 374, "In 1/cm", INK.soft, 28; align = :left, bold = false)
        return fig
    end
    heads = (
        (
            "1. Water Removes the Low Energies First",
            "The beam that is left has a higher mean energy: it is harder.",
        ),
        (
            "2. So Each Centimeter Counts for Less",
            "A harder beam is attenuated less, so the center reads too low.",
        ),
        (
            "3. The Correction Makes Water Constant",
            "Every reading becomes that of a single energy, $(round(E_ref; digits = 1)) keV.",
        ),
    )
    put_headline!(bg, 1200, 790, heads[step]..., step, 3)

    # the beam through the water; its height follows the signal that is left
    lo, hi, x0, depth = 480.0, 610.0, 200.0, (24.0, 16.0)
    mid, x1 = (lo + hi) / 2, x0 + 21 * cm
    half(c) = 4 + 46 * (sum(left(c)) / sum(left(0.0)))^0.45
    put_solid!(bg, box_points(60.0, 140.0, lo, hi), depth, INK.tube)
    put_text!(bg, 100, mid, "Tube", "#ffffff", 29)
    cm > 0.1 && put_solid!(bg, box_points(x0, x1, lo, hi), depth, INK.body)
    path = [
        (140.0, 0.0)
        [(x0 + 21 * c, c) for c in range(0, cm; length = 24)]
        (985.0, cm)
    ]
    outline = [
        [(x, mid + half(c)) for (x, c) in path]
        [(x, mid - half(c)) for (x, c) in reverse(path)]
    ]
    poly!(bg, outline; color = (INK.beam, 0.75), strokewidth = 0)
    put_solid!(bg, box_points(985.0, 1020.0, lo, hi), depth, INK.cell)
    now = left(cm)
    put_text!(
        bg,
        1060,
        mid + 22,
        "$(round(Int, sum(E .* now) / sum(now))) keV",
        INK.beam,
        38;
        align = :left,
    )
    put_text!(bg, 1060, mid - 20, "Mean", INK.soft, 28; align = :left, bold = false)
    put_text!(
        bg,
        x0 + max(21 * cm / 2, 60),
        lo - 24,
        "$(round(Int, cm)) cm of Water",
        INK.water,
    )

    # the energies of the signal, before and behind the water
    for (b, share) in zip(bins, shares(now))
        share > 1.0e-4 &&
            poly!(
                bg,
                box_points(X(b) + 1, X(b + 4) - 1, 90.0, Y(share));
                color = (INK.beam, 0.6),
                strokewidth = 0,
            )
    end
    lines!(
        bg,
        [X(b + δ) for b in bins for δ in (0, 4)],
        [Y(share) for share in open_beam for _ in 1:2];
        color = INK.soft,
        linewidth = 2.5,
    )

    # what one centimeter of water attenuates, against the water crossed
    if step > 1
        reach = step == 2 ? cm : 35.0
        reading(c) = (1 - u) * per_cm(c) + u * μ_ref
        lines!(bg, [P(0), P(35)], [Q(μ_ref), Q(μ_ref)]; color = INK.water, linewidth = 4)
        put_text!(
            bg,
            P(0) + 14,
            Q(μ_ref) - 24,
            "One Energy, $(round(E_ref; digits = 1)) keV",
            INK.water,
            29;
            align = :left,
        )
        done = range(0, reach; length = 40)
        lines!(bg, P.(done), Q.(reading.(done)); color = INK.beam, linewidth = 6)
        poly!(
            bg,
            circle_points(P(reach), Q(reading(reach)), 9; n = 20);
            color = INK.beam,
            strokecolor = "#ffffff",
            strokewidth = 2,
        )
        name = step == 2 ? "This Beam" : u < 1 ? "Correcting…" : "Corrected Beam"
        put_text!(bg, P(35), Q(0.2045), name, INK.beam, 30; align = :right)
    end
    return fig
end;

# ╔═╡ ebc73c1c-7177-4fbb-a1d0-a0d3600c3178
let n = 24
    frames = [
        [water_scene(WATER_BEAM, 1, cm, 0.0, :moving) for cm in range(0, 35; length = n)]
        [water_scene(WATER_BEAM, 2, cm, 0.0, :moving) for cm in range(0, 35; length = n)]
        [water_scene(WATER_BEAM, 3, 35.0, u, :moving) for u in range(0, 1; length = 12)]
    ]
    twice(ks) = [[k] for k in ks for _ in 1:2]
    ticks = [
        twice(1:n)
        fill([n], 14)
        twice((n + 1):(2n))
        fill([2n], 18)
        twice((2n + 1):(2n + 12))
        fill([2n + 12], 24)
    ]
    LoopingFigure(water_scene(WATER_BEAM, 1, 0.0, 0.0, :base), frames, 10.0, ticks, 0)
end

# ╔═╡ 8abdd0d6-6360-4c32-84ba-bfd7a9c9ed21
"""What stays in place during the whole of Animation 4."""
function dose_base()
    fig = stage(1200, 670, :base)
    bg = stage_axis(fig, 0, 1200, 0, 670)
    put_text!(bg, 210, 520, "One View", INK.text, 36)
    put_text!(bg, 620, 520, "Image, Enlarged", INK.text, 36)
    put_text!(bg, 620, 54, "Gray: −200 to 500 HU", INK.soft, 29; bold = false)
    put_text!(bg, 910, 520, "Dose, CTDIvol", INK.text, 36; align = :left)
    put_text!(bg, 910, 292, "Noise in Water", INK.text, 36; align = :left)
    poly!(
        bg,
        [(210.0, 440.0), (60.0, 130.0), (360.0, 130.0)];
        color = (INK.beam, 0.18),
        strokewidth = 0,
    )
    put_solid!(bg, circle_points(210, 270, 62), (20.0, 14.0), INK.body; width = 2.5)
    for front in (false, true), j in 1:14
        cell = box_points(53 + 22.4 * (j - 1), 53 + 22.4 * j, 106.0, 130.0)
        put_solid!(bg, cell, (12.0, 9.0), INK.cell; front, sides = !front, width = 1.2)
    end
    put_solid!(bg, box_points(180.0, 240.0, 432.0, 474.0), (12.0, 9.0), INK.tube)
    put_text!(bg, 262, 456, "mA", INK.soft, 29; align = :left)
    return fig
end;

# ╔═╡ 75b2c6c4-b6c7-4f2a-94a4-3041b54d968e
"""
The scanner at gantry angle `θ`: tube, fan and detector, with `middle()` drawn between them. The
source is `R` from the center, as in the simulator (view 1 below it), and `D` from the detector.
"""
function put_scanner!(middle, ax, θ, R, D, half; depth = (3.4, 2.4))
    u = (-sin(θ), -cos(θ)) # from the isocenter to the source, as in the simulator
    at(r, a) = (
        R * u[1] - r * (cos(a) * u[1] - sin(a) * u[2]),
        R * u[2] - r * (cos(a) * u[2] + sin(a) * u[1]),
    )
    poly!(
        ax,
        [at(0, 0); [at(D, a) for a in range(-half, half; length = 15)]];
        color = (INK.beam, 0.18),
        strokewidth = 0,
    )
    middle()
    n = 17
    for front in (false, true), j in 1:n
        a0, a1 = -half + 2half * (j - 1) / n, -half + 2half * j / n
        put_solid!(
            ax,
            [at(D, a0), at(D, a1), at(D + 4, a1), at(D + 4, a0)],
            depth,
            INK.cell;
            front,
            sides = !front,
            width = 1.2,
        )
    end
    p = at(0, 0)
    side = (u[2], -u[1])
    q(a, b) = (p[1] + a * u[1] + b * side[1], p[2] + a * u[2] + b * side[2])
    put_solid!(ax, [q(0, -5), q(8, -5), q(8, 5), q(0, 5)], depth, INK.tube)
    poly!(ax, circle_points(p..., 1.3); color = INK.beam, strokewidth = 0)
    return nothing
end;

# ╔═╡ 14d6ed5f-803b-460b-be2c-877e3f480d18
"""The Gammex 472: the water disk and its rods, `scale` times their size in cm."""
function put_phantom!(ax, rods, scale, depth)
    put_solid!(ax, circle_points(0, 0, 16.5 * scale; n = 90), depth, INK.body; width = 2.5)
    for r in rods
        rim = circle_points(r.x * scale, r.y * scale, r.radius * scale; n = 30)
        poly!(
            ax,
            rim;
            color = r.color,
            strokecolor = mix(r.color, "#000000", 0.4),
            strokewidth = 1.5,
        )
    end
    return nothing
end;

# ╔═╡ b537e397-73cf-4466-9c2d-1d7d2487ddaa
"""The matrix `M` in gray over the pixels `(l, r, b, t)` of `fig`: black and white at the ends of `range`."""
function put_picture!(fig, (l, r, b, t), M, range)
    nx, ny = size(M)
    ax = stage_axis(fig, l, r, b, t, (0.5, nx + 0.5), (0.5, ny + 0.5))
    heatmap!(
        ax,
        Float64.(1:nx),
        Float64.(1:ny),
        M;
        colormap = ["#000000", "#ffffff"],
        colorrange = range,
        interpolate = true,
    )
    return ax
end;

# ╔═╡ 6ee68b20-f56b-44a5-9cb1-57ba4a41796a
"""Animation 1 at `step`, after `k` of the 40 parts of the rotation. `layer`: the `:base`, or a `:moving` picture."""
function scan_scene(scan, step, k, layer)
    fig = stage(1200, 640, layer)
    bg = stage_axis(fig, 0, 1200, 0, 640)
    if layer === :base
        for (x, name) in ((215, "Scanner"), (640, "Sinogram"), (1020, "Image"))
            put_text!(bg, x, 490, name, INK.text, 36)
        end
        poly!(bg, box_points(480.0, 800.0, 80.0, 460.0); color = "#000000", strokewidth = 0)
        poly!(
            bg,
            box_points(850.0, 1190.0, 100.0, 440.0);
            color = "#000000",
            strokewidth = 0,
        )
        put_text!(
            bg,
            460,
            270,
            "Detector Column",
            INK.soft,
            29;
            bold = false,
            rotation = π / 2,
        )
        put_text!(bg, 640, 56, "Gantry Angle, 0° to 360°", INK.soft, 29; bold = false)
        return fig
    end
    count_of(calcium) = count(r -> r.calcium == calcium, scan.rods)
    heads = (
        (
            "1. A Phantom Goes In",
            "33 cm of water with $(count_of(true)) calcium rods (red) and $(count_of(false)) iodine rods (green).",
        ),
        (
            "2. The Scanner Turns",
            "Each angle adds a column to the sinogram and a view to the image.",
        ),
        (
            "3. An Image Comes Out",
            "Every rod has its CT number. Water is 0 HU. CTDIvol: $(round(scan.ctdi; digits = 1)) mGy.",
        ),
    )
    put_headline!(bg, 1200, 640, heads[step]..., step, 3)
    ax = stage_axis(fig, 10, 420, 65, 465, (-66.0, 69.0), (-65.0, 66.7))
    if step == 1
        put_phantom!(ax, scan.rods, 3.0, (6.0, 4.4))
        return fig
    end
    put_scanner!(ax, 2π * k / 40, 42.0, 76.0, 0.46) do
        put_phantom!(ax, scan.rods, 1.12, (3.0, 2.2))
    end
    n = 3k
    sx = stage_axis(fig, 480, 800, 80, 460, (0.0, 120.0), (0.5, 104.5))
    heatmap!(
        sx,
        collect(0.5:1:(n - 0.5)),
        Float64.(1:104),
        scan.sino[1:n, :];
        colormap = ["#000000", "#ffffff"],
        colorrange = (0.0, maximum(scan.sino)),
    )
    k < 40 && lines!(sx, [n, n] .* 1.0, [0.5, 104.5]; color = INK.beam, linewidth = 4)
    if step == 2
        # the gray scale of step 3, as attenuation: −1000 to 350 HU
        put_picture!(
            fig,
            (850, 1190, 100, 440),
            scan.partial[k],
            (0.0, 1.35 * scan.μ_water),
        )
    else
        put_picture!(fig, (850, 1190, 100, 440), scan.image, (-1000.0, 350.0))
        put_text!(bg, 1020, 74, "Gray: −1000 to 350 HU", INK.soft, 29; bold = false)
    end
    return fig
end;

# ╔═╡ e5605c6f-3d97-49da-954b-023a1074cf4f
"""Animation 2 after the fraction `u` of the rotation."""
function wave_scene(scan, u, layer)
    fig = stage(1200, 670, layer)
    bg = stage_axis(fig, 0, 1200, 0, 670)
    if layer === :base
        put_text!(bg, 235, 520, "Scanner", INK.text, 36)
        put_text!(bg, 830, 520, "Sinogram", INK.text, 36)
        put_text!(
            bg,
            482,
            285,
            "Detector Column",
            INK.soft,
            29;
            bold = false,
            rotation = π / 2,
        )
        put_text!(bg, 830, 54, "Gantry Angle, 0° to 360°", INK.soft, 29; bold = false)
        put_picture!(fig, (505, 1155, 80, 490), scan.sino, (0.0, maximum(scan.sino)))
        return fig
    end
    rod, scanner = scan.densest, scan.scanner
    put_headline!(
        bg,
        1200,
        670,
        "One Rod Draws One Wave",
        "The red ray always crosses the $(round(Int, rod.mg_per_mL)) mg/mL calcium rod.",
        1,
        1,
    )
    θ, R, D, scale = 2π * u, 40.0, 74.0, 1.12
    ax = stage_axis(fig, 10, 460, 60, 510, (-62.0, 65.0), (-62.0, 65.0))
    put_scanner!(ax, θ, R, D, 0.46) do
        put_phantom!(ax, scan.rods, scale, (3.0, 2.2))
    end
    source = (-R * sin(θ), -R * cos(θ))
    toward = (rod.x * scale, rod.y * scale) .- source
    tip = source .+ (D + 1) .* toward ./ hypot(toward...)
    lines!(ax, [source[1], tip[1]], [source[2], tip[2]]; color = INK.calcium, linewidth = 5)
    poly!(
        ax,
        circle_points(tip..., 2.0; n = 24);
        color = INK.calcium,
        strokecolor = "#ffffff",
        strokewidth = 2,
    )
    # the wave so far, on the sinogram
    height(v) = 80 +
        410 *
            (column_through((rod.x, rod.y), 2π * v, scanner) - 0.5) /
            scanner.detector_cols
    done = range(0, u; length = max(2, round(Int, 48 * u) + 1))
    lines!(
        bg,
        [505 + 650 * v for v in done],
        height.(done);
        color = INK.calcium,
        linewidth = 5,
    )
    poly!(
        bg,
        circle_points(505 + 650 * u, height(u), 11; n = 24);
        color = INK.calcium,
        strokecolor = "#ffffff",
        strokewidth = 3,
    )
    return fig
end;

# ╔═╡ 32e4374f-db9c-4af2-8b5e-dd7c56089609
"""Animation 4 at `step`, without its photons."""
function dose_scene(cases, step)
    fig = stage(1200, 670, :moving)
    bg = stage_axis(fig, 0, 1200, 0, 670)
    reference, case = cases[1], cases[step]
    heads = (
        (
            "1. The Reference Scan: 200 mA",
            "The tube current sets how many photons leave the tube.",
        ),
        (
            "2. A Quarter of the Current: 50 mA",
            "A quarter of the dose, and about twice the noise.",
        ),
        (
            "3. The Same 50 mA Data, Hybrid IR",
            "Iterative reconstruction lowers the noise at the same dose.",
        ),
    )
    put_headline!(bg, 1200, 670, heads[step]..., step, 3)
    put_text!(bg, 210, 453, string(round(Int, case.mA)), "#ffffff", 29)
    put_picture!(fig, (415, 825, 80, 490), case.image, (-200.0, 500.0))
    most_noise = maximum(c.σ for c in cases)
    for (y, value, most, unit, color) in (
            (420.0, case.ctdi, reference.ctdi, "mGy", INK.beam),
            (200.0, case.σ, most_noise, "HU", INK.accent),
        )
        poly!(
            bg,
            box_points(910.0, 1170.0, y - 16, y + 16);
            color = "#e9e4da",
            strokewidth = 0,
        )
        poly!(
            bg,
            box_points(910.0, 910 + 260 * value / most, y - 16, y + 16);
            color,
            strokewidth = 0,
        )
        put_text!(
            bg,
            910,
            y + 46,
            "$(round(value; digits = 1)) $(unit)",
            color,
            40;
            align = :left,
        )
    end
    if step > 1
        note(y, part) = put_text!(
            bg,
            910,
            y,
            "$(part)× That of Step 1",
            INK.soft,
            29;
            align = :left,
            bold = false,
        )
        note(370, round(case.ctdi / reference.ctdi; digits = 2))
        note(150, round(case.σ / reference.σ; digits = 1))
    end
    return fig
end;

# ╔═╡ 4c8783b0-4c74-432b-bc0a-6f437940a2a7
let
    frames = [
        [dose_scene(DOSE_CASES, s) for s in 1:3]
        [photon_scene(DOSE_CASES[1].photons, k / 20) for k in 0:19]
        [photon_scene(DOSE_CASES[2].photons, k / 20) for k in 0:19]
    ]
    ticks = [[s, (s == 1 ? 4 : 24) + mod(k, 20)] for s in 1:3 for k in 0:49]
    LoopingFigure(dose_base(), frames, 10.0, ticks, 0)
end

# ╔═╡ 5e0f7a1c-2b64-4f0e-8c3d-91d7a6b8e053
"""The slice viewer: the `:base` around the pictures, or slice `k` of both `volumes` over it."""
function slice_scene(volumes, slab_mm, k, layer)
    fig = stage(1200, 600, layer)
    bg = stage_axis(fig, 0, 1200, 0, 600)
    nz = size(volumes[1], 3)
    row(i) = 110 + 320 * (i - 1) / nz # the bottom of slice i in the drawing of the slab
    if layer === :base
        put_text!(bg, 85, 470, "The Slab", INK.text, 32)
        for i in 1:nz
            poly!(
                bg,
                box_points(35.0, 135.0, row(i), row(i + 1));
                color = "#ece7dd",
                strokecolor = INK.line,
                strokewidth = 1,
            )
        end
        put_text!(bg, 180, 560, "FBP, 200 mA", INK.text, 38; align = :left)
        put_text!(bg, 640, 560, "Hybrid IR 60, 200 mA", INK.text, 38; align = :left)
        scale = repeat(collect(range(-200.0, 500.0; length = 64))', 2)
        put_picture!(fig, (1095, 1115, 40, 480), scale, (-200.0, 500.0))
        put_text!(bg, 1105, 512, "HU", INK.text, 30)
        for hu in (-200, 0, 200, 400)
            label = replace(string(hu), "-" => "−")
            y = 40 + 440 * (hu + 200) / 700
            put_text!(
                bg,
                1124,
                max(y, 52),
                label,
                INK.text,
                28;
                align = :left,
                bold = false,
            )
        end
        return fig
    end
    poly!(
        bg,
        box_points(35.0, 135.0, row(k), row(k + 1));
        color = INK.accent,
        strokewidth = 0,
    )
    z = round((k - (nz + 1) / 2) * slab_mm / nz; digits = 1)
    put_text!(bg, 85, 72, replace("$(z) mm", "-" => "−"), INK.accent, 32)
    for (l, volume) in ((180, volumes[1]), (640, volumes[2]))
        put_text!(
            bg,
            l,
            512,
            "Slice $(k) of $(nz)",
            INK.soft,
            30;
            align = :left,
            bold = false,
        )
        # rounded to 10 HU, a gray step the eye cannot see
        put_picture!(
            fig,
            (l, l + 440, 40, 480),
            10 .* round.(binned_mean(volume[:, :, k], 256, 256) ./ 10),
            (-200.0, 500.0),
        )
    end
    return fig
end;

# ╔═╡ 12000001-0000-4000-8000-000000000004
let
    volumes = (hu_fbp_std, hu_hir_std)
    slab_mm = 10 * sim_std.geom.fov[3]
    nz = size(hu_fbp_std, 3)
    LoopingFigure(
        slice_scene(volumes, slab_mm, 1, :base),
        [slice_scene(volumes, slab_mm, k, :moving) for k in 1:nz],
        4.0,
        [[k] for k in 1:nz],
        nz ÷ 2, # wait at the middle slice
    )
end

# ╔═╡ 96e2feb3-e76b-4f8c-8e1c-d97bb9794aa9
md"""
## D. The Style of the Figures

BasisSimulator's colors and type, and the drawing helpers of the still figures.
"""

# ╔═╡ 694771e5-23e0-4450-afcf-881e4e62dc6a
# BasisSimulator's colors: the docs site's warm paper and ink, its violet and cyan accents
COLORS = (
    paper = Mke.RGBf(0.973, 0.969, 0.957), # #f8f7f4, every figure's background
    card = Mke.RGBf(0.941, 0.925, 0.894), # #f0ece4, boxes in diagrams
    rule = Mke.RGBf(0.831, 0.816, 0.784), # #d4d0c8, outlines and grid
    ink = Mke.RGBf(0.165, 0.145, 0.125), # #2a2520, text
    muted = Mke.RGBf(0.42, 0.396, 0.376), # #6b6560, secondary text
    night = Mke.RGBf(0.067, 0.067, 0.063), # #111110, the locator band
    night_card = Mke.RGBf(0.137, 0.129, 0.122),
    night_ink = Mke.RGBf(0.94, 0.925, 0.894),
    night_muted = Mke.RGBf(0.62, 0.6, 0.57),
    violet = Mke.RGBf(0.486, 0.227, 0.929), # #7c3aed, BasisSimulator itself
    violet_soft = Mke.RGBf(0.867, 0.839, 0.996), # #ddd6fe
    cyan = Mke.RGBf(0.031, 0.569, 0.698), # #0891b2, measurements and data
    cyan_soft = Mke.RGBf(0.647, 0.953, 0.988), # #a5f3fc
    beam = Mke.RGBf(0.96, 0.62, 0.14), # x rays
    red = Mke.RGBf(0.796, 0.235, 0.2), # Julia red: calcium, failures
    green = Mke.RGBf(0.22, 0.596, 0.149), # Julia green: iodine, passes
    blue = Mke.RGBf(0.251, 0.388, 0.847), # Julia blue: water, references
    purple = Mke.RGBf(0.584, 0.345, 0.698), # Julia purple
);

# ╔═╡ bc83aa9a-649e-44ec-b079-0d8cad213f39
# Large, uncluttered type on warm paper for every figure
THEME = Mke.Theme(
    fontsize = 29,
    backgroundcolor = COLORS.paper,
    textcolor = COLORS.ink,
    figure_padding = (12, 24, 12, 12),
    palette = (color = [
        COLORS.violet,
        COLORS.cyan,
        COLORS.beam,
        COLORS.red,
        COLORS.green,
        COLORS.blue,
        COLORS.purple,
    ],),
    Axis = (
        backgroundcolor = COLORS.paper,
        titlesize = 35,
        titlealign = :left,
        titlegap = 12,
        subtitlesize = 27,
        subtitlecolor = COLORS.muted,
        xlabelsize = 30,
        ylabelsize = 30,
        xticklabelsize = 26,
        yticklabelsize = 26,
        xgridcolor = (COLORS.ink, 0.07),
        ygridcolor = (COLORS.ink, 0.07),
        leftspinecolor = COLORS.rule,
        bottomspinecolor = COLORS.rule,
        xtickcolor = COLORS.rule,
        ytickcolor = COLORS.rule,
        topspinevisible = false,
        rightspinevisible = false,
        xlabelpadding = 8,
        ylabelpadding = 12,
    ),
    Legend = (
        labelsize = 27,
        framevisible = false,
        backgroundcolor = COLORS.paper,
        patchsize = (30, 14),
        rowgap = 8,
    ),
    Colorbar = (labelsize = 29, ticklabelsize = 24),
    Lines = (linewidth = 2.5,),
);

# ╔═╡ 97bd9f6e-d9d6-45a4-8a6f-f1f5b3744663
let
    Mke.set_theme!(THEME)
    sino = sim_std.sino # (columns, rows, views), −log(I/I₀)
    n_col, n_row, n_view = size(sino)
    fig = Mke.Figure(size = (1150, 640))
    ax = Mke.Axis(
        fig[1, 1];
        title = "The Sinogram of the 200 mA Scan",
        subtitle = "Central Detector Row, $(n_view) Views × $(n_col) Columns",
        xlabel = "View",
        ylabel = "Detector Column",
    )
    hm = Mke.heatmap!(
        ax,
        1:n_view,
        1:n_col,
        permutedims(sino[:, n_row ÷ 2 + 1, :]);
        colormap = :grays,
    )
    Mke.Colorbar(fig[1, 2], hm; label = "Line Integral, −log(I / I₀)")
    Mke.save(
        joinpath(@__DIR__, "..", "assets", "sinogram_standard.png"),
        fig;
        px_per_unit = 2,
    )
    fig
end

# ╔═╡ 10000002-0000-4000-8000-000000000001
let
    Mke.set_theme!(THEME)
    k = water_roi.kmid
    window = (-200, 500)
    σ(s) = "σ = $(round(s.σ; digits = 1)) HU in Water"
    panels = [
        (1, 1, hu_fbp_std, "FBP, 200 mA", σ(noise.fbp_std)),
        (1, 2, hu_hir_std, "Hybrid IR 60, 200 mA", σ(noise.hir_std)),
        (2, 1, hu_fbp_low, "FBP, 50 mA", σ(noise.fbp_low)),
        (2, 2, hu_hir_low, "Hybrid IR 60, 50 mA", σ(noise.hir_low)),
    ]

    fig = Mke.Figure(size = (1100, 1040))
    local hm
    for (r, c, volume, title, subtitle) in panels
        ax = Mke.Axis(fig[r, c]; title, subtitle, aspect = Mke.DataAspect())
        hm = Mke.heatmap!(ax, volume[:, :, k]; colormap = :grays, colorrange = window)
        Mke.hidedecorations!(ax)
        Mke.hidespines!(ax)
    end
    Mke.Colorbar(fig[1:2, 3], hm; label = "HU (Window $(window[1]) to $(window[2]))")
    Mke.save(
        joinpath(@__DIR__, "..", "assets", "recon_compare_4panel.png"),
        fig;
        px_per_unit = 2,
    )
    fig
end

# ╔═╡ 06dbb07a-4db9-41a9-9c32-397cd8977cbb
"""A blank drawing area at `position`: equal scales, no axes, limits `(x0, x1, y0, y1)`."""
function canvas(position, limits; background = COLORS.paper)
    ax = Mke.Axis(position; aspect = Mke.DataAspect(), backgroundcolor = background)
    Mke.hidedecorations!(ax)
    Mke.hidespines!(ax)
    Mke.limits!(ax, limits...)
    return ax
end;

# ╔═╡ b852ff0b-a12c-4d33-b0c0-f6c47841df59
"""The corners of a rectangle centered at `c`, `w` × `h`, its corners rounded by `r`."""
function rounded_rect(c, w, h, r)
    x0, y0, x1, y1 = c[1] - w / 2, c[2] - h / 2, c[1] + w / 2, c[2] + h / 2
    r = min(r, w / 2, h / 2)
    arc(cx, cy, θ0) = [
        Mke.Point2f(cx + r * cos(θ), cy + r * sin(θ))
        for θ in range(θ0, θ0 + π / 2; length = 8)
    ]
    return vcat(
        arc(x1 - r, y0 + r, -π / 2),
        arc(x1 - r, y1 - r, 0.0),
        arc(x0 + r, y1 - r, π / 2),
        arc(x0 + r, y0 + r, π),
    )
end;

# ╔═╡ cc7a479c-361d-4f79-b587-b5cb92df08e9
"""An arrow through `points` (two or more): its tip is on the last one, or `gap` pixels before it."""
function arrow!(
    ax,
    points...;
    color = COLORS.ink,
    linewidth = 3,
    head = 20,
    linestyle = :solid,
    gap = 0,
)
    scene = ax.scene
    # in pixels, so that the head keeps its shape and the line ends where the head begins
    shape = Mke.lift(scene.camera.projectionview, scene.viewport) do _, _
        path = [Mke.Point2f(Mke.Makie.project(scene, Mke.Point2f(p))[1:2]) for p in points]
        way = path[end] - path[end - 1]
        along = way / max(hypot(way...), 1.0f-6)
        across = Mke.Point2f(-along[2], along[1])
        tip = path[end] - gap * along
        base = tip - head * along
        (
            line = [path[1:(end - 1)]; [base + along]],
            head = [tip, base + 0.42f0 * head * across, base - 0.42f0 * head * across],
        )
    end
    Mke.lines!(
        ax,
        Mke.lift(s -> s.line, shape);
        space = :pixel,
        color,
        linewidth,
        linestyle,
        joinstyle = :round,
    )
    Mke.poly!(ax, Mke.lift(s -> s.head, shape); space = :pixel, color, strokewidth = 0)
    return nothing
end;

# ╔═╡ df70b269-0011-4839-9d9a-6da1db9101a0
"""
A box in a flow chart: centered at `c`, `w` × `h`, a bold `title` and an optional smaller
`subtitle`. `accent` colors its outline.
"""
function node!(
    ax,
    c,
    title;
    subtitle = "",
    w = 3.0,
    h = 1.0,
    accent = COLORS.violet,
    fill = COLORS.card,
    textcolor = COLORS.ink,
    subcolor = COLORS.muted,
    titlesize = 30,
    subtitlesize = 24,
    code = false,
)
    Mke.poly!(
        ax,
        rounded_rect(c, w, h, 0.14);
        color = fill,
        strokecolor = accent,
        strokewidth = 2,
    )
    font = code ? "DejaVu Sans Mono Bold" : :bold
    dy = isempty(subtitle) ? 0.0 : 0.19 * h
    Mke.text!(
        ax,
        c[1],
        c[2] + dy;
        text = title,
        align = (:center, :center),
        fontsize = titlesize,
        font,
        color = textcolor,
    )
    isempty(subtitle) ||
        Mke.text!(
            ax,
            c[1],
            c[2] - 0.24 * h;
            text = subtitle,
            align = (:center, :center),
            fontsize = subtitlesize,
            color = subcolor,
        )
    return nothing
end;

# ╔═╡ d5877142-69dc-489b-b5a4-829361dbfc2b
"""
A flow chart: `nodes` maps a key to `(x, y, title, subtitle, accent)` (subtitle and accent
optional), `edges` lists `from => to` pairs, drawn as arrows between the boxes' edges, and
`labels` (optional) puts a note on an edge. Returns the canvas.
"""
function flow_chart!(position, nodes, edges; limits, w = 3.0, h = 1.0, labels = Dict())
    ax = canvas(position, limits)
    box(key) = nodes[key]
    function port(from, to)
        a, b = box(from), box(to)
        if abs(b[2] - a[2]) < 1.0e-6
            # side by side
            s = sign(b[1] - a[1])
            return (a[1] + s * w / 2, a[2]), (b[1] - s * w / 2, b[2])
        elseif abs(b[1] - a[1]) < 1.0e-6
            # one above the other
            s = sign(b[2] - a[2])
            return (a[1], a[2] + s * h / 2), (b[1], b[2] - s * h / 2)
        else
            # leave sideways, arrive on the facing side
            s = sign(b[1] - a[1])
            return (a[1] + s * w / 2, a[2]), (b[1] - s * w / 2, b[2])
        end
    end
    for (from, to) in edges
        p, q = port(from, to)
        if abs(p[1] - q[1]) < 1.0e-6 || abs(p[2] - q[2]) < 1.0e-6
            # straight across or straight down
            arrow!(ax, p, q; gap = 5)
        else
            # a right-angled connector: across to the gap's middle, along it, then in
            mx = (p[1] + q[1]) / 2
            arrow!(ax, p, (mx, p[2]), (mx, q[2]), q; gap = 5)
        end
        haskey(labels, from => to) &&
            Mke.text!(
                ax,
                (p[1] + q[1]) / 2,
                q[2] + 0.12;
                text = labels[from => to],
                align = (:center, :bottom),
                fontsize = 24,
                color = COLORS.muted,
            )
    end
    for (_, n) in nodes
        node!(
            ax,
            (n[1], n[2]),
            n[3];
            subtitle = length(n) >= 4 ? n[4] : "",
            accent = length(n) >= 5 ? n[5] : COLORS.violet,
            w,
            h,
        )
    end
    return ax
end;

# ╔═╡ 25c7eadb-a43d-49b5-bf92-bc3a131bad5b
let
    Mke.set_theme!(THEME)
    fig = Mke.Figure(size = (1400, 540))
    nodes = Dict(
        :phantom => (0.0, 4.0, "Phantom", "The Object"),
        :scanner => (0.0, 2.8, "Scanner", "The Hardware"),
        :protocol => (0.0, 1.6, "CTProtocol", "The Acquisition"),
        :sim => (0.0, 0.4, "SimOptions", "The Physics"),
        :recon => (0.0, -0.8, "ReconOptions", "The Image Grid"),
        :ws => (4.7, 1.6, "create_workspace", "Set Up Once", COLORS.cyan),
        :simulate => (9.1, 1.6, "simulate!", "The Sinogram", COLORS.cyan),
        :reconstruct => (13.5, 1.6, "reconstruct!", "FBP or Hybrid IR", COLORS.cyan),
        :hu => (13.5, -0.4, "HU Image", "to_hounsfield", COLORS.green),
        :dose => (9.1, -0.4, "Dose Report", "CTDIvol, DLP", COLORS.beam),
    )
    edges = [
        :phantom => :ws,
        :scanner => :ws,
        :protocol => :ws,
        :sim => :ws,
        :recon => :ws,
        :ws => :simulate,
        :simulate => :reconstruct,
        :reconstruct => :hu,
        :simulate => :dose,
    ]
    flow_chart!(fig[1, 1], nodes, edges; limits = (-1.9, 15.4, -1.5, 4.7), w = 3.5)
    fig
end

# ╔═╡ 7a8a8143-539e-4884-8053-1b0af611dc7b
let
    Mke.set_theme!(THEME)
    fig = Mke.Figure(size = (1300, 400))
    nodes = Dict(
        :sino => (0.0, 1.5, "Sinogram", "From simulate!", COLORS.cyan),
        :apply => (0.0, 0.0, "apply_bhc_water", "Water BHC", COLORS.violet),
        :cal => (0.0, -1.5, "calibrate_bhc_water", "From the Spectrum", COLORS.violet),
        :fdk => (5.6, 0.75, "FBP Workspace", "create_fdk_recon_workspace", COLORS.cyan),
        :hir => (
            5.6,
            -0.75,
            "Hybrid IR Workspace",
            "create_hir_recon_workspace",
            COLORS.cyan,
        ),
        :rec => (11.2, 0.0, "reconstruct!", "μ in 1/cm", COLORS.cyan),
        :hu => (11.2, -1.5, "to_hounsfield", "HU, Water at 0", COLORS.green),
    )
    edges = [
        :sino => :apply,
        :cal => :apply,
        :apply => :fdk,
        :apply => :hir,
        :fdk => :rec,
        :hir => :rec,
        :rec => :hu,
    ]
    flow_chart!(fig[1, 1], nodes, edges; limits = (-2.4, 13.6, -2.2, 2.2), w = 4.4)
    fig
end

# ╔═╡ 0502aa42-5f36-4b12-a551-07b2e8dbca67
"""
A CT gantry seen along z, centered at the origin: the source(s) at radius `sid` (one per entry
of `angles`, degrees), the fan, the detector arc at `sdd` from each source, and a round object
of radius `r_object`. Draws on `ax` in the colors of `dark` (the locator band) or paper.
"""
function gantry!(
    ax;
    sid = 5.4,
    sdd = 9.5,
    angles = (90.0,),
    fan_deg = 50.0,
    r_object = 2.0,
    detector_colors = (COLORS.cyan,),
    labels = ("Tube",),
    dark = true,
    object = true,
)
    ink = dark ? COLORS.night_ink : COLORS.ink
    ring = dark ? COLORS.night_card : COLORS.card
    Mke.poly!(ax, Mke.Circle(Mke.Point2f(0, 0), sid + 0.9); color = ring)
    Mke.poly!(
        ax,
        Mke.Circle(Mke.Point2f(0, 0), sid - 1.6);
        color = dark ? COLORS.night : COLORS.paper,
    )
    for (k, θ) in enumerate(angles)
        θ = deg2rad(θ)
        s = Mke.Point2f(sid * cos(θ), sid * sin(θ))
        half = deg2rad(fan_deg / 2)
        # the fan, from the focal spot to the detector arc (a circle about the source)
        edge = Mke.Point2f[
            s + sdd * Mke.Point2f(cos(θ + π + φ), sin(θ + π + φ))
            for φ in range(-half, half; length = 40)
        ]
        Mke.poly!(
            ax,
            Mke.Point2f.(vcat([s], edge));
            color = (COLORS.beam, 0.22),
            strokewidth = 0,
        )
        Mke.lines!(ax, edge; color = detector_colors[mod1(k, end)], linewidth = 9)
        Mke.scatter!(ax, [s]; marker = :rect, markersize = 26, color = ink)
        Mke.scatter!(ax, [s]; marker = :circle, markersize = 9, color = COLORS.beam)
        Mke.text!(
            ax,
            s * 1.18;
            text = labels[mod1(k, end)],
            align = (:center, :center),
            fontsize = 27,
            font = :bold,
            color = ink,
        )
    end
    object &&
        Mke.poly!(
            ax,
            Mke.Circle(Mke.Point2f(0, 0), r_object);
            color = (COLORS.blue, 0.55),
            strokecolor = ink,
            strokewidth = 1.5,
        )
    return ax
end;

# ╔═╡ 07a2c861-382c-4a40-8334-c620a03115c9
"""`c` mixed toward `base` (the paper): `t = 1` is `c` itself, `t = 0` is `base`."""
function blend(c, t; base = COLORS.paper)
    return Mke.RGBf(
        t * c.r + (1 - t) * base.r,
        t * c.g + (1 - t) * base.g,
        t * c.b + (1 - t) * base.b,
    )
end;

# ╔═╡ 98bca9b1-ce42-4b66-abd0-900b979c517b
"""A Gammex 472 material's insert, `(element, mg_per_mL)`, or `nothing` for water and air."""
function gammex_insert(material)
    m = match(r"([\d.]+) mg/ml (Calcium|Iodine)", material.name)
    return m === nothing ? nothing : (element = m[2], mg_per_mL = parse(Float64, m[1]))
end;

# ╔═╡ 166f5f5a-d6eb-4b4e-b223-aad4c431c9b9
# Every rod's mean HU (central slice, its label eroded by 2 pixels) beside its theoretical HU
rods = let
    labels, k = water_roi.labels, water_roi.kmid
    refE, μw = bhc.reference_energy_keV, bhc.μ_water_ref
    nx, ny, _ = size(labels)

    # in-plane-eroded mask of one label on the central slice
    function eroded(lab; r = 1)
        m = falses(nx, ny)
        for j in (1 + r):(ny - r), i in (1 + r):(nx - r)
            m[i, j] = all(labels[i + di, j + dj, k] == lab for dj in -r:r, di in -r:r)
        end
        return m
    end
    slc(v) = @view v[:, :, k]

    out = NamedTuple[]
    for lab in 1:(length(phantom_cpu.materials) - 1)
        # material entry L + 1 is label L
        lab == Int(BS.REGION_SOLID_WATER) && continue
        m = eroded(UInt8(lab); r = 2)
        count(m) < 20 && continue
        mat = phantom_cpu.materials[lab + 1]
        theory = 1000 * (BS.compute_μ_at_energy(mat, refE) - μw) / μw
        fbp = mean(slc(hu_fbp_std)[m])
        hir = mean(slc(hu_hir_std)[m])
        fbp_low = mean(slc(hu_fbp_low)[m])
        tol = max(15.0, 0.15 * abs(theory))
        ok = abs(fbp - theory) <= tol &&
            abs(fbp - fbp_low) <= max(10.0, 0.03 * abs(theory)) &&
            abs(hir - fbp) <= max(10.0, 0.03 * abs(theory))
        push!(
            out,
            (
                material = mat,
                insert = gammex_insert(mat),
                theory = theory,
                fbp = fbp,
                hir = hir,
                fbp_low = fbp_low,
                tol = tol,
                ok = ok,
            ),
        )
    end
    out
end;

# ╔═╡ 1c047402-475d-44d2-b3a9-03bd76d06caa
let
    d, low = sim_std.dose, sim_low.dose
    Markdown.parse(
        """
    **What Animation 1 shows.** A few angles give only streaks. The rods appear when the views
    surround the phantom, and the image is complete after one rotation. In this scan:

    - **Water reads $(round(noise.fbp_std.mean; digits = 1)) HU** on average. Its true value is 0 HU.
    - **The noise in water is $(round(noise.fbp_std.σ; digits = 1)) HU** at a dose (CTDIvol) of
      $(round(d.ctdi_vol_mGy; digits = 1)) mGy. At a quarter of the dose, $(round(low.ctdi_vol_mGy; digits = 1)) mGy, it is
      $(round(noise.fbp_low.σ; digits = 1)) HU, about twice as high.
    - **$(count(r -> r.ok, rods)) of $(length(rods)) rods** read their theoretical CT number, within the tolerance of Section 9.

    ### Five Structs and Three Calls

    | Struct | What It Describes | Built Here With |
    |:--|:--|:--|
    | `Phantom` | the object: a labeled voxel mask, one `XrayAttenuation.Material` per label, the voxel size | `create_gammex_472` |
    | `EICTScanner` / `PCCTScanner` | the hardware: geometry, detector, focal spot, filtration, bowtie | `REVOLUTION_APEX` |
    | `CTProtocol` | the acquisition: kVp, mA, views, rotation time, collimation, pitch | `CTProtocol(; ...)` |
    | `SimOptions` | the physics: which effects the forward model includes, the noise seed, the projector | `SimOptions(; ...)` |
    | `ReconOptions` | the image grid: matrix size, in-plane field of view, z extent | `ReconOptions(; ...)` |

    Sections 1 to 5 build one struct each. Three calls then run the scan (Sections 6 and 7), as the
    diagram shows. The packages, the drawing code and the animations are in the Appendix, at the
    end of the notebook.
    """,
    )
end

# ╔═╡ 12000002-0000-4000-8000-000000000001
let
    worst(element) = minimum(
        100 * (r.fbp - r.theory) / abs(r.theory)
        for r in rods
        if r.insert.element == element
    )
    Markdown.parse(
        """
    ## 9. Verification

    Pass/fail against physics-derived expectations. The theory for each rod is its monoenergetic
    HU at the BHC reference energy, computed from the same XrayAttenuation data that drove the
    simulation. The tolerance is max(15 HU, 15 %): a water-only BHC maps water exactly, but a
    dense calcium or iodine rod hardens the beam beyond the water curve. That residual grows with
    density (down to $(round(worst("Calcium"); digits = 1)) % for calcium and
    $(round(worst("Iodine"); digits = 1)) % for iodine, below), and a single-energy scan cannot
    resolve it; quantitative high-Z imaging is what the dual-energy and photon-counting VMI
    notebooks (03, 04) are for. Each rod must also read the same at both doses and in both
    reconstructions.
    """,
    )
end

# ╔═╡ e733bacf-be22-4bbc-a4e4-361debea8f67
# What Animations 1 and 2 draw: the rods, the sinogram of the central row, the partial images and the final one
ANIMATED_SCAN = let
    labels = phantom_cpu.mask[:, :, size(phantom_cpu.mask, 3) ÷ 2]
    n, dx = size(labels, 1), phantom_cpu.voxel_size[1]
    present = filter(
        l -> gammex_insert(phantom_cpu.materials[l + 1]) !== nothing,
        sort(unique(labels)),
    )
    rod_list = map(present) do l
        insert = gammex_insert(phantom_cpu.materials[l + 1])
        pixels = findall(==(l), labels)
        calcium = insert.element == "Calcium"
        share = insert.mg_per_mL / (calcium ? 600 : 20)
        (;
            calcium,
            insert.mg_per_mL,
            x = (mean(p[1] for p in pixels) - (n + 1) / 2) * dx,
            y = (mean(p[2] for p in pixels) - (n + 1) / 2) * dx,
            radius = sqrt(length(pixels) / π) * dx,
            color = mix(INK.body, calcium ? INK.calcium : INK.iodine, 0.35 + 0.65 * share),
        )
    end
    (;
        rods = rod_list,
        densest = rod_list[argmax([r.calcium ? r.mg_per_mL : 0.0 for r in rod_list])],
        sino = permutedims(binned_mean(
            sim_std.sino[:, size(sim_std.sino, 2) ÷ 2 + 1, :],
            104,
            120,
        )),
        partial = partial_images,
        μ_water = bhc.μ_water_ref,
        image = binned_mean(hu_fbp_std[:, :, water_roi.kmid], 256, 256),
        ctdi = sim_std.dose.ctdi_vol_mGy,
        scanner,
    )
end;

# ╔═╡ 5d2eceb8-24de-49b4-ba75-31a68f5ec2e9
let
    steps = (1:1, 1:40, 40:40)
    frames = [
        scan_scene(ANIMATED_SCAN, s, s == 1 ? 0 : k, :moving)
        for s in 1:3
        for k in steps[s]
    ]
    ticks = [fill([1], 40); [[1 + k] for k in 1:40 for _ in 1:3]; fill([42], 50)]
    LoopingFigure(scan_scene(ANIMATED_SCAN, 1, 0, :base), frames, 10.0, ticks, 0)
end

# ╔═╡ ed7763b0-7555-424b-ac8b-544abb35d471
let n = 48
    frames = [wave_scene(ANIMATED_SCAN, k / n, :moving) for k in 0:n]
    ticks = [[[k] for k in 1:(n + 1) for _ in 1:2]; fill([n + 1], 20)]
    LoopingFigure(wave_scene(ANIMATED_SCAN, 0.0, :base), frames, 10.0, ticks, 0)
end

# ╔═╡ 498ef857-4c4c-4feb-87fa-8873bbbe1806
"""The color a Gammex 472 material is drawn in: water blue, calcium red, iodine green, deeper for more."""
function gammex_color(material; base = COLORS.paper)
    insert = gammex_insert(material)
    if insert === nothing
        return blend(COLORS.blue, 0.42; base)
    elseif insert.element == "Calcium"
        return blend(COLORS.red, 0.3 + 0.7 * insert.mg_per_mL / 600; base)
    else
        return blend(COLORS.green, 0.3 + 0.7 * insert.mg_per_mL / 20; base)
    end
end;

# ╔═╡ 38f6008d-a7da-4024-8a9b-5a776bf528cf
"""
A slice of Gammex 472 `labels` drawn on `ax` in its material colors, `dx` cm per pixel, centered
on the isocenter (air left clear). `annotate` writes each rod's concentration (mg/mL) on it.
"""
function draw_gammex!(ax, labels, materials, dx; annotate = true, fontsize = 22)
    n1, n2 = size(labels)
    clear = Mke.RGBAf(0, 0, 0, 0)
    color(l) = startswith(materials[l + 1].name, "Air") ?
        clear :
        Mke.RGBAf(gammex_color(materials[l + 1]))
    lut = Dict(l => color(l) for l in unique(labels))
    Mke.image!(
        ax,
        (-n1 / 2 * dx, n1 / 2 * dx),
        (-n2 / 2 * dx, n2 / 2 * dx),
        [lut[l] for l in labels];
        interpolate = false,
    )
    annotate || return ax

    for l in unique(labels)
        insert = gammex_insert(materials[l + 1])
        insert === nothing && continue
        pixels = findall(==(l), labels)
        x = (sum(p[1] for p in pixels) / length(pixels) - (n1 + 1) / 2) * dx
        y = (sum(p[2] for p in pixels) / length(pixels) - (n2 + 1) / 2) * dx
        deep = insert.element == "Calcium" ?
            insert.mg_per_mL >= 300 :
            insert.mg_per_mL >= 7.5
        value = insert.mg_per_mL >= 10 ? round(Int, insert.mg_per_mL) : insert.mg_per_mL
        Mke.text!(
            ax,
            x,
            y;
            text = string(value),
            align = (:center, :center),
            fontsize,
            font = :bold,
            color = deep ? Mke.RGBf(1, 1, 1) : COLORS.ink,
        )
    end
    return ax
end;

# ╔═╡ 02000005-0000-4000-8000-000000000001
let
    Mke.set_theme!(THEME)
    mid = size(phantom_cpu.mask, 3) ÷ 2
    half = size(phantom_cpu.mask, 1) * phantom_cpu.voxel_size[1] / 2

    fig = Mke.Figure(size = (1150, 760))
    ax = Mke.Axis(
        fig[1, 1];
        title = "Gammex 472, Central Slice",
        subtitle = "Rod Concentrations in mg/mL",
        aspect = Mke.DataAspect(),
        xlabel = "x (cm)",
        ylabel = "y (cm)",
    )
    draw_gammex!(
        ax,
        phantom_cpu.mask[:, :, mid],
        phantom_cpu.materials,
        phantom_cpu.voxel_size[1],
    )
    Mke.limits!(ax, -half, half, -half, half)

    swatch(color) = Mke.PolyElement(; color, strokecolor = :transparent)
    Mke.Legend(
        fig[1, 2],
        [
            swatch(blend(COLORS.blue, 0.42)),
            swatch(blend(COLORS.red, 0.65)),
            swatch(blend(COLORS.green, 0.65)),
        ],
        [
            "Solid Water Body, 33 cm",
            "Calcium Rods, 50–600 mg/mL",
            "Iodine Rods, 2–20 mg/mL",
        ];
        valign = :center,
    )
    Mke.save(
        joinpath(@__DIR__, "..", "assets", "gammex_472_phantom.png"),
        fig;
        px_per_unit = 2,
    )
    fig
end

# ╔═╡ 0bf8cbc0-978c-49b0-bbe5-453b0ba93e65
let
    Mke.set_theme!(THEME)
    labels = water_roi.labels[:, :, water_roi.kmid]
    half = recon_opts.fov_cm / 2
    dx = recon_opts.fov_cm / size(labels, 1)

    fig = Mke.Figure(size = (1150, 640))
    ax = Mke.Axis(
        fig[1, 1];
        title = "The Measurement Regions, Central Slice",
        subtitle = "On the 512 × 512 Reconstruction Grid",
        aspect = Mke.DataAspect(),
    )
    Mke.hidedecorations!(ax)
    Mke.hidespines!(ax)
    draw_gammex!(ax, labels, phantom_cpu.materials, dx)
    cyan = Mke.RGBAf(COLORS.cyan.r, COLORS.cyan.g, COLORS.cyan.b, 0.85)
    Mke.image!(
        ax,
        (-half, half),
        (-half, half),
        [m ? cyan : Mke.RGBAf(0, 0, 0, 0) for m in water_roi.mask];
        interpolate = false,
    )
    Mke.limits!(ax, -half, half, -half, half)

    swatch(color) = Mke.PolyElement(; color, strokecolor = :transparent)
    Mke.Legend(
        fig[1, 2],
        [
            swatch(COLORS.cyan),
            swatch(blend(COLORS.red, 0.65)),
            swatch(blend(COLORS.green, 0.65)),
        ],
        [
            "Water: Mean and Noise\n$(count(water_roi.mask)) Pixels",
            "Calcium Rods: Mean HU",
            "Iodine Rods: Mean HU",
        ];
        valign = :center,
    )
    fig
end

# ╔═╡ 183c08aa-31d1-46be-9489-d759e6044d9a
let
    Mke.set_theme!(THEME)
    mid = size(phantom_cpu.mask, 3) ÷ 2
    half = size(phantom_cpu.mask, 1) * phantom_cpu.voxel_size[1] / 2

    fig = Mke.Figure(size = (1400, 620))
    ax0 = Mke.Axis(
        fig[1, 1];
        title = "The Rods",
        subtitle = "Concentrations in mg/mL",
        aspect = Mke.DataAspect(),
    )
    Mke.hidedecorations!(ax0)
    Mke.hidespines!(ax0)
    draw_gammex!(
        ax0,
        phantom_cpu.mask[:, :, mid],
        phantom_cpu.materials,
        phantom_cpu.voxel_size[1],
    )
    Mke.limits!(ax0, -half, half, -half, half)

    ax = Mke.Axis(
        fig[1, 2];
        title = "Each Rod Against Its Theoretical HU",
        subtitle = "Band: the Tolerance, max(15 HU, 15 %)",
        xlabel = "Theoretical HU at $(round(bhc.reference_energy_keV; digits = 1)) keV",
        ylabel = "Measured − Theoretical (HU)",
    )
    order = sortperm([r.theory for r in rods])
    xs = [rods[i].theory for i in order]
    tol = [rods[i].tol for i in order]
    Mke.band!(ax, xs, -tol, tol; color = (COLORS.green, 0.12))
    Mke.hlines!(ax, [0.0]; color = COLORS.rule, linewidth = 1.5)

    color(r) = r.insert.element == "Calcium" ? COLORS.red : COLORS.green
    series = [
        (r -> r.fbp, :circle, "FBP, 200 mA", true, 11),
        (r -> r.fbp_low, :rect, "FBP, 50 mA", false, 19),
        (r -> r.hir, :diamond, "Hybrid IR 60, 200 mA", false, 27),
    ]
    for (value, marker, _, filled, size) in series
        Mke.scatter!(
            ax,
            [r.theory for r in rods],
            [value(r) - r.theory for r in rods];
            marker,
            markersize = size,
            color = filled ? color.(rods) : Mke.RGBAf(0, 0, 0, 0),
            strokecolor = color.(rods),
            strokewidth = filled ? 0 : 2,
        )
    end
    Mke.axislegend(
        ax,
        [
            Mke.MarkerElement(;
                marker,
                color = filled ? COLORS.ink : Mke.RGBAf(0, 0, 0, 0),
                strokecolor = COLORS.ink,
                strokewidth = 2,
                markersize = 14,
            )
            for (_, marker, _, filled, _) in series
        ],
        [label for (_, _, label, _, _) in series];
        position = :lb,
    )
    Mke.colsize!(fig.layout, 1, Mke.Relative(0.36))
    fig
end

# ╔═╡ 471c73a8-5ac6-4a25-b1bf-953dd4eca3c9
"""A dimension line from `a` to `b`, arrowheads at both ends, `text` beside its middle."""
function dimension!(
    ax,
    a,
    b,
    text;
    align = (:left, :center),
    offset = (10, 0),
    fontsize = 26,
)
    m = (Mke.Point2f(a) + Mke.Point2f(b)) / 2
    arrow!(ax, m, a; linewidth = 1.8, head = 11)
    arrow!(ax, m, b; linewidth = 1.8, head = 11)
    Mke.text!(ax, m; text, align, offset, fontsize, color = COLORS.ink)
    return nothing
end;

# ╔═╡ 9dc621c9-6668-4d13-a541-6841e46dfa48
"""A label at `at` with a thin leader line to the point `to`."""
function callout!(
    ax,
    at,
    to,
    text;
    align = (:left, :center),
    fontsize = 26,
    color = COLORS.ink,
)
    Mke.lines!(ax, Mke.Point2f[to, at]; color = (COLORS.ink, 0.35), linewidth = 1.2)
    Mke.scatter!(ax, [Mke.Point2f(to)]; color = (COLORS.ink, 0.55), markersize = 7)
    Mke.text!(
        ax,
        at;
        text,
        align,
        fontsize,
        color,
        offset = (align[1] === :left ? 6 : -6, 0),
    )
    return nothing
end;

# ╔═╡ 4e23ef56-a955-4b27-a13c-61aa1927e123
"""
`scanner` seen along z, to scale (one unit is 10 cm): the source, its fan, the detector arc, the
scan field and a round object `object_cm` across, with the distances that define the geometry.
"""
function draw_scanner!(ax, scanner; object_cm = 33.0)
    sid = scanner.source_to_isocenter / 100
    sdd = scanner.source_to_detector / 100
    fan = rad2deg(
        scanner.detector_cols * scanner.detector_col_size / scanner.source_to_isocenter,
    )
    gantry!(
        ax;
        sid,
        sdd,
        fan_deg = fan,
        r_object = object_cm / 20,
        labels = ("",),
        dark = false,
    )

    r_field = scanner.scan_diameter / 200
    Mke.lines!(
        ax,
        [
            Mke.Point2f(r_field * cos(t), r_field * sin(t))
            for t in range(0, 2π; length = 120)
        ];
        color = COLORS.violet,
        linestyle = :dash,
        linewidth = 2,
    )

    detector_y = sid - sdd
    mm(x) = isinteger(x) ? "$(Int(x)) mm" : "$(x) mm"
    guide(y, x; from = 0.0) = Mke.lines!(
        ax,
        Mke.Point2f[(from, y), (x, y)];
        color = (COLORS.ink, 0.25),
        linewidth = 1,
    )
    guide(sid, 7.8)
    guide(0.0, 7.8; from = object_cm / 20)
    guide(sid, -7.8)
    guide(detector_y, -7.8)
    dimension!(
        ax,
        (7.6, sid),
        (7.6, 0.0),
        "Source to Isocenter\n$(mm(scanner.source_to_isocenter))",
    )
    dimension!(
        ax,
        (-7.6, sid),
        (-7.6, detector_y),
        "Source to Detector\n$(mm(scanner.source_to_detector))";
        align = (:right, :center),
        offset = (-10, 0),
    )

    label(y, text, color; font = :bold) = Mke.text!(
        ax,
        0,
        y;
        text,
        align = (:center, :center),
        fontsize = 27,
        font,
        color,
    )
    label(sid + 0.62, "X-Ray Tube and Bowtie", COLORS.ink)
    label(sid - 1.25, "Fan $(round(fan; digits = 1))°", COLORS.ink; font = :regular)
    label(0.0, "Phantom\n$(round(Int, object_cm)) cm", COLORS.ink)
    label(
        -r_field - 0.45,
        "Scan Field, $(round(Int, scanner.scan_diameter / 10)) cm",
        COLORS.violet,
    )
    label(
        detector_y - 0.55,
        "Detector: $(scanner.detector_cols) Columns × $(scanner.detector_rows) Rows",
        COLORS.cyan,
    )
    return ax
end;

# ╔═╡ 950dd46f-2d1d-4e4a-bbab-f20de8500648
let
    Mke.set_theme!(THEME)
    fig = Mke.Figure(size = (1200, 690))
    ax = canvas(fig[1, 1], (-15.2, 15.2, -7.3, 7.6))
    draw_scanner!(ax, scanner)
    Mke.Label(
        fig[0, 1],
        "The Revolution Apex Elite, Seen Along z, to Scale";
        fontsize = 35,
        font = :bold,
        halign = :left,
        tellwidth = false,
    )
    fig
end

# ╔═╡ dee92749-7bf9-4c42-98e8-2eba17913754
"""
`scanner` seen from the side, z across (stretched `stretch`×, units cm): the full cone of every
detector row, the collimated beam of `collimation_mm`, the phantom `object_z_cm` long, and the
`rows_read` rows the scan reads.
"""
function draw_collimation!(
    ax,
    scanner,
    collimation_mm,
    rows_read;
    stretch = 4.0,
    object_z_cm = 1.0,
)
    sid = scanner.source_to_isocenter / 10
    sdd = scanner.source_to_detector / 10
    magnification = sdd / sid
    detector_y = sid - sdd
    row_cm = scanner.detector_row_size / 10 * magnification * stretch
    half_detector = scanner.detector_rows * row_cm / 2
    half_beam = collimation_mm / 10 * magnification * stretch / 2
    half_read = rows_read * row_cm / 2
    half_object = object_z_cm * stretch / 2
    source = Mke.Point2f(0, sid)

    # the phantom, then the full cone (dashed) and the collimated beam
    Mke.poly!(
        ax,
        Mke.Rect2f(-half_object, -16.5, 2 * half_object, 33.0);
        color = (COLORS.blue, 0.45),
        strokecolor = COLORS.ink,
        strokewidth = 1,
    )
    Mke.poly!(
        ax,
        Mke.Point2f[source, (-half_detector, detector_y), (half_detector, detector_y)];
        color = (COLORS.beam, 0.08),
    )
    for s in (-1, 1)
        Mke.lines!(
            ax,
            Mke.Point2f[source, (s * half_detector, detector_y)];
            color = (COLORS.beam, 0.7),
            linestyle = :dash,
            linewidth = 1.5,
        )
    end
    Mke.poly!(
        ax,
        Mke.Point2f[source, (-half_beam, detector_y), (half_beam, detector_y)];
        color = (COLORS.beam, 0.7),
    )

    # the detector: every row, and the rows read in cyan
    Mke.poly!(
        ax,
        Mke.Rect2f(-half_detector, detector_y - 3.0, 2 * half_detector, 3.0);
        color = COLORS.card,
        strokecolor = COLORS.rule,
        strokewidth = 1,
    )
    Mke.poly!(
        ax,
        Mke.Rect2f(-half_read, detector_y - 3.0, 2 * half_read, 3.0);
        color = COLORS.cyan,
    )
    Mke.scatter!(ax, [source]; marker = :rect, markersize = 26, color = COLORS.ink)
    Mke.scatter!(ax, [source]; marker = :circle, markersize = 9, color = COLORS.beam)

    Mke.text!(
        ax,
        source + Mke.Point2f(0, 4);
        text = "X-Ray Tube",
        align = (:center, :bottom),
        fontsize = 27,
        font = :bold,
    )
    Mke.text!(
        ax,
        0,
        detector_y - 5;
        text = "$(rows_read) of $(scanner.detector_rows) Rows Read",
        align = (:center, :top),
        fontsize = 27,
        font = :bold,
        color = COLORS.cyan,
    )
    Mke.text!(
        ax,
        half_detector,
        detector_y - 5;
        text = "z →",
        align = (:right, :top),
        fontsize = 26,
        color = COLORS.muted,
    )
    full_mm = round(Int, scanner.detector_rows * scanner.detector_row_size)
    callout!(
        ax,
        (half_detector * 0.62, 22.0),
        (half_detector * 0.42, sid - (sid - detector_y) * 0.42),
        "Full Cone: $(scanner.detector_rows) × $(scanner.detector_row_size) mm\n= $(full_mm) mm at the Isocenter",
    )
    callout!(
        ax,
        (-half_detector * 0.5, 30.0),
        (0.0, 30.0),
        "This Scan's Beam:\n$(round(Int, collimation_mm)) mm at the Isocenter";
        align = (:right, :center),
    )
    callout!(
        ax,
        (-half_detector * 0.62, -8.0),
        (-half_object, -8.0),
        "Phantom, $(round(Int, 10 * object_z_cm)) mm Long";
        align = (:right, :center),
        color = COLORS.blue,
    )
    return ax
end;

# ╔═╡ a3de7eb8-1b94-4a25-8406-d6fc413aaed9
let
    Mke.set_theme!(THEME)
    fig = Mke.Figure(size = (1200, 840))
    ax = canvas(fig[1, 1], (-115, 115, -62, 78))
    draw_collimation!(
        ax,
        scanner,
        protocol_standard.collimation_mm,
        size(sim_std.sino, 2);
        object_z_cm = size(phantom_cpu.mask, 3) * phantom_cpu.voxel_size[3],
    )
    Mke.Label(
        fig[0, 1],
        "Collimation Selects the Rows";
        fontsize = 35,
        font = :bold,
        halign = :left,
        tellwidth = false,
    )
    Mke.Label(
        fig[1, 1, Mke.Top()],
        "Seen from the Side, z Stretched 4×";
        fontsize = 27,
        color = COLORS.muted,
        halign = :left,
        tellwidth = false,
    )
    fig
end

# ╔═╡ f878b0bd-2f42-4cec-81bb-04c1332cb81e
"""
One view of a turning gantry: the source's path (radius `r`), the arc `Δθ_deg` it turns through
while the detector reads the view (drawn `exaggeration`× wider), and `n` sub-views, one at the
middle of each `1/n` of the arc.
"""
function draw_view_arc!(ax, n; Δθ_deg = 0.72, exaggeration = 28, r = 6.0)
    half = deg2rad(Δθ_deg * exaggeration / 2)
    arc(ρ, a, b) = [Mke.Point2f(ρ * cos(t), ρ * sin(t)) for t in range(a, b; length = 60)]
    Mke.lines!(ax, arc(r, π / 2 - 1.1, π / 2 + 1.1); color = COLORS.rule, linewidth = 3)
    Mke.poly!(
        ax,
        vcat([Mke.Point2f(0, 0)], arc(r + 0.6, π / 2 - half, π / 2 + half));
        color = (COLORS.violet, 0.1),
    )
    Mke.lines!(ax, arc(r, π / 2 - half, π / 2 + half); color = COLORS.violet, linewidth = 5)
    for s in (-1, 1)
        t = π / 2 + s * half
        Mke.lines!(
            ax,
            Mke.Point2f[(0, 0), ((r + 0.6) * cos(t), (r + 0.6) * sin(t))];
            color = (COLORS.violet, 0.5),
            linestyle = :dash,
            linewidth = 1.5,
        )
    end

    sources = [
        Mke.Point2f(r * cos(t), r * sin(t))
        for t in (π / 2 + half - (k - 0.5) * 2 * half / n for k in 1:n)
    ]
    for s in sources
        Mke.lines!(ax, [s, Mke.Point2f(0, 0)]; color = (COLORS.beam, 0.55), linewidth = 2)
    end
    Mke.scatter!(
        ax,
        sources;
        color = COLORS.beam,
        markersize = 18,
        strokecolor = COLORS.ink,
        strokewidth = 1.5,
    )
    Mke.poly!(
        ax,
        Mke.Circle(Mke.Point2f(0, 0), 1.65);
        color = (COLORS.blue, 0.5),
        strokecolor = COLORS.ink,
        strokewidth = 1.2,
    )
    Mke.text!(
        ax,
        0,
        r + 0.9;
        text = "One View, Δθ = $(Δθ_deg)°",
        align = (:center, :bottom),
        fontsize = 27,
        font = :bold,
        color = COLORS.violet,
    )
    return ax
end;

# ╔═╡ 8b606344-e54f-4566-8a43-728872a93ee9
let
    Mke.set_theme!(THEME)
    fig = Mke.Figure(size = (1300, 540))
    panels = [
        (1, "view_samples = 1: A Point View"),
        (5, "view_samples = 5: The Arc, Integrated"),
    ]
    for (i, (n, title)) in enumerate(panels)
        ax = canvas(fig[1, i], (-6, 6, -2.2, 7.8))
        draw_view_arc!(ax, n; Δθ_deg = 360 / protocol_standard.views)
        Mke.Label(fig[2, i], title; fontsize = 30, font = :bold, tellwidth = false)
    end
    Mke.Label(
        fig[3, 1:2],
        "The Arc Is Drawn 28× Wider Than It Is";
        fontsize = 26,
        color = COLORS.muted,
        tellwidth = false,
    )
    fig
end

# ╔═╡ 7c0e5a52-3f0b-4d57-9a55-0c6f1b7d2e41
md"""
## E. The Numbers Behind the Slider and the Checks

The constants of the dose slider, the test that they still match the scan, and the list of checks
in the verification table.
"""

# ╔═╡ 12000003-0000-4000-8000-000000000003
# The calculator's inputs — this scan's tube current (mA), CTDIvol (mGy) and FBP water noise (HU) —
# written as constants: the browser runs the calculator compiled to WebAssembly, which bakes constants
# in but would have to compile any computation behind them (here, the whole simulation). The next
# cell checks them against the scan, so they cannot go stale.
const DOSE_INPUTS = (200.0, 13.695, 47.75);

# ╔═╡ 12000003-0000-4000-8000-000000000007
let measured = (
    Float64(protocol_standard.mA),
    Float64(sim_std.dose.ctdi_vol_mGy),
    Float64(noise.fbp_std.σ),
)
    all(isapprox.(DOSE_INPUTS, measured; rtol = 0.01)) ||
        error(
            "DOSE_INPUTS = $(DOSE_INPUTS) no longer match this scan, $(measured): update them",
        )
    nothing
end

# ╔═╡ 12000003-0000-4000-8000-000000000005
# tube current, CTDIvol (mGy), expected FBP noise (HU), noise relative to the standard scan
dose_plan = let r = tube_mA / DOSE_INPUTS[1]
    (
        tube_mA,
        round(DOSE_INPUTS[2] * r; digits = 2),
        round(DOSE_INPUTS[3] / sqrt(r); digits = 1),
        round(1 / sqrt(r); digits = 2),
    )
end;

# ╔═╡ 12000003-0000-4000-8000-000000000006
md"""
**At $(dose_plan[1]) mA:** CTDIvol is $(dose_plan[2]) mGy and the expected quantum-limited FBP water noise is $(dose_plan[3]) HU. That is $(dose_plan[4]) times the noise of the 200 mA scan.
"""

# ╔═╡ 12000002-0000-4000-8000-000000000002
verification = let
    checks = NamedTuple[]
    addcheck(name, val, lo, hi) = push!(
        checks,
        (
            name = name,
            value = round(val; digits = 2),
            lo = lo,
            hi = hi,
            pass = lo <= val <= hi,
        ),
    )

    addcheck("water mean, FBP 200 mA (HU)", noise.fbp_std.mean, -6.0, 6.0)
    addcheck("water mean, HIR 200 mA (HU)", noise.hir_std.mean, -6.0, 6.0)
    addcheck("FBP noise ratio 50 / 200 mA", noise.fbp_low.σ / noise.fbp_std.σ, 1.7, 2.4)
    addcheck(
        "HIR noise < FBP noise, 200 mA (ratio)",
        noise.hir_std.σ / noise.fbp_std.σ,
        0.0,
        0.95,
    )
    addcheck(
        "CTDIvol ratio 50 / 200 mA",
        sim_low.dose.ctdi_vol_mGy / sim_std.dose.ctdi_vol_mGy,
        0.2499,
        0.2501,
    )

    # the worst slice of the rod-free water body, within the same ±6 HU as the water mean
    addcheck("cupping, water body (HU)", water_flatness.cup_hu, 0.0, 6.0)
    addcheck("offset at the center, water body (HU)", water_flatness.dc_hu, -6.0, 6.0)

    n_rod = length(rods)
    n_pass = count(r -> r.ok, rods)
    addcheck("rods passing (theory, dose- and algorithm-invariant)", n_pass, n_rod, n_rod)

    (checks = checks, n_ok = count(c -> c.pass, checks), n = length(checks))
end;

# ╔═╡ 91b39992-1ec5-4681-bf48-9f9146d272ce
let
    verdict = verification.n_ok == verification.n ?
        "✅ VERIFICATION PASS ($(verification.n_ok)/$(verification.n))" :
        "❌ VERIFICATION FAIL ($(verification.n_ok)/$(verification.n))"
    rows = join(
        [
            "| $(c.name) | $(c.value) | [$(c.lo), $(c.hi)] | $(c.pass ? "✅" : "❌") |"
            for c in verification.checks
        ],
        "\n",
    )
    rod_row(
        r,
    ) = "| $(r.material.name) | $(round(Int, r.theory)) | $(round(Int, r.fbp)) | " *
        "$(round(r.fbp - r.theory; digits = 0)) ($(round(100 * (r.fbp - r.theory) / max(abs(r.theory), 1.0); digits = 1)) %) | " *
        "$(round(Int, r.fbp_low)) | $(round(Int, r.hir)) | $(r.ok ? "✅" : "❌") |"
    Markdown.parse(
        """
    #### $(verdict)

    | Check | Value | Expected | Pass |
    |:--|--:|:--|:--|
    $(rows)

    **Per rod, central slice.** Theory is the monoenergetic HU at $(round(bhc.reference_energy_keV; digits = 1)) keV.

    | Rod | Theory | FBP 200 mA | FBP − Theory | FBP 50 mA | HIR 200 mA | Pass |
    |:--|--:|--:|--:|--:|--:|:--|
    $(join([rod_row(r) for r in rods], "\n"))
    """,
    )
end

# ╔═╡ 11000001-0000-4000-8000-000000000001
let
    d_s, d_l = sim_std.dose, sim_low.dose
    reduction = round(100 * (1 - noise.hir_std.σ / noise.fbp_std.σ); digits = 1)
    Markdown.parse(
        """
    ## Summary

    | | 200 mA | 50 mA |
    |:--|--:|--:|
    | CTDIvol (mGy) | $(round(d_s.ctdi_vol_mGy; digits = 2)) | $(round(d_l.ctdi_vol_mGy; digits = 2)) |
    | Water, FBP: mean ± σ (HU) | $(round(noise.fbp_std.mean; digits = 1)) ± $(round(noise.fbp_std.σ; digits = 1)) | $(round(noise.fbp_low.mean; digits = 1)) ± $(round(noise.fbp_low.σ; digits = 1)) |
    | Water, Hybrid IR 60: mean ± σ (HU) | $(round(noise.hir_std.mean; digits = 1)) ± $(round(noise.hir_std.σ; digits = 1)) | $(round(noise.hir_low.mean; digits = 1)) ± $(round(noise.hir_low.σ; digits = 1)) |

    - **Five structs describe a scan.** `Phantom` (the object), `EICTScanner` / `PCCTScanner` (the
      hardware), `CTProtocol` (the acquisition), `SimOptions` (the physics, including the view
      integration of a turning gantry) and `ReconOptions` (the output grid). Changing the dose
      meant changing one `CTProtocol` and nothing else.
    - **Three calls produce an image.** `create_workspace` sets everything up once, `simulate!`
      runs the forward model and reports the dose, and `reconstruct!` runs FBP or Hybrid IR,
      depending on the workspace it is given. Hybrid IR lowered the 200 mA water noise by
      $(reduction) %; quartering the dose raised the FBP noise
      $(round(noise.fbp_low.σ / noise.fbp_std.σ; digits = 2))×.
    - **A noise draw can reuse the projection**, $(round(noise_draws.t_full / noise_draws.t_reuse; digits = 1))×
      faster than a full simulation and $(noise_draws.identical ? "bit-identical to it" : "not identical to it").
    - **Every scan reports its dose**, from a Monte Carlo of the simulated beam in the IEC body
      phantom.
    - **The standard reconstruction chain** is `calibrate_bhc_water` → `apply_bhc_water` →
      `reconstruct!` → `to_hounsfield`; `measure_radial_cupping` is a QA measurement, not a
      correction. $(count(r -> r.ok, rods)) of $(length(rods)) rods sit within their tolerance of theory, and
      $(verification.n_ok) of $(verification.n) checks pass.
    - **Where it runs** is decided by the phantom mask's array type (here `$(GPU_BACKEND.name)`);
      the same notebook runs on CUDA, Metal, ROCm, oneAPI or the CPU.

    Every other notebook reuses this pattern: build the structs, create a workspace, `simulate!`,
    `reconstruct!`.
    """,
    )
end

# ╔═╡ Cell order:
# ╟─fac6e900-b15d-442f-add2-e8d87f59c9b5
# ╟─5d2eceb8-24de-49b4-ba75-31a68f5ec2e9
# ╟─1c047402-475d-44d2-b3a9-03bd76d06caa
# ╟─25c7eadb-a43d-49b5-bf92-bc3a131bad5b
# ╟─02000000-0000-4000-8000-000000000000
# ╠═02000002-0000-4000-8000-000000000001
# ╟─02000003-0000-4000-8000-000000000001
# ╟─02000005-0000-4000-8000-000000000001
# ╟─01000004-0000-4000-8000-000000000001
# ╠═01000005-0000-4000-8000-000000000001
# ╟─01000007-0000-4000-8000-000000000001
# ╠═02000004-0000-4000-8000-000000000001
# ╟─03000001-0000-4000-8000-000000000001
# ╠═03000002-0000-4000-8000-000000000001
# ╟─950dd46f-2d1d-4e4a-bbab-f20de8500648
# ╟─03000003-0000-4000-8000-000000000001
# ╟─04000001-0000-4000-8000-000000000001
# ╠═04000002-0000-4000-8000-000000000001
# ╠═04000003-0000-4000-8000-000000000001
# ╟─a3de7eb8-1b94-4a25-8406-d6fc413aaed9
# ╟─04000004-0000-4000-8000-000000000001
# ╟─05000001-0000-4000-8000-000000000001
# ╟─8b606344-e54f-4566-8a43-728872a93ee9
# ╠═05000002-0000-4000-8000-000000000001
# ╟─05000003-0000-4000-8000-000000000001
# ╟─06000001-0000-4000-8000-000000000001
# ╠═06000002-0000-4000-8000-000000000001
# ╟─07000000-0000-4000-8000-000000000000
# ╠═07000010-0000-4000-8000-000000000001
# ╠═07000011-0000-4000-8000-000000000001
# ╟─dbb9738d-c175-4725-8a6a-00c5fb63e47c
# ╟─ed7763b0-7555-424b-ac8b-544abb35d471
# ╟─db20e4ef-be52-4817-9c3a-dd6a032043b9
# ╟─97bd9f6e-d9d6-45a4-8a6f-f1f5b3744663
# ╟─08000001-0000-4000-8000-000000000001
# ╠═08000010-0000-4000-8000-000000000001
# ╠═08000011-0000-4000-8000-000000000001
# ╟─08000012-0000-4000-8000-000000000001
# ╟─08000020-0000-4000-8000-000000000001
# ╠═08000021-0000-4000-8000-000000000001
# ╟─08000022-0000-4000-8000-000000000001
# ╟─d5147cfb-1224-4fdd-b837-65b4004c1683
# ╟─ebc73c1c-7177-4fbb-a1d0-a0d3600c3178
# ╟─e822573d-6bd8-4e95-b602-7e21754bf2b8
# ╠═09000006-0000-4000-8000-000000000001
# ╟─09000007-0000-4000-8000-000000000001
# ╟─09000001-0000-4000-8000-000000000001
# ╟─7a8a8143-539e-4884-8053-1b0af611dc7b
# ╟─ecb30d39-380e-478a-9172-048523b36d15
# ╠═09000002-0000-4000-8000-000000000001
# ╠═07000021-0000-4000-8000-000000000001
# ╠═09000011-0000-4000-8000-000000000001
# ╠═08000013-0000-4000-8000-000000000001
# ╠═09000021-0000-4000-8000-000000000001
# ╟─10000000-0000-4000-8000-000000000000
# ╠═10000005-0000-4000-8000-000000000001
# ╠═10000006-0000-4000-8000-000000000001
# ╟─0bf8cbc0-978c-49b0-bbe5-453b0ba93e65
# ╟─332c09e1-2ad0-402b-83cf-437d21a070b5
# ╟─4c8783b0-4c74-432b-bc0a-6f437940a2a7
# ╟─406603dd-af9e-490e-a620-466dd5a5715b
# ╟─10000002-0000-4000-8000-000000000001
# ╟─10000003-0000-4000-8000-000000000001
# ╟─12000003-0000-4000-8000-000000000001
# ╟─12000003-0000-4000-8000-000000000002
# ╟─12000003-0000-4000-8000-000000000004
# ╟─12000003-0000-4000-8000-000000000006
# ╟─12000001-0000-4000-8000-000000000001
# ╟─12000001-0000-4000-8000-000000000004
# ╟─12000002-0000-4000-8000-000000000001
# ╠═166f5f5a-d6eb-4b4e-b223-aad4c431c9b9
# ╟─b1292dfd-99ad-4cee-9e7e-093246afa97b
# ╠═21350992-9aad-4d29-961d-846688ec3ba6
# ╟─91b39992-1ec5-4681-bf48-9f9146d272ce
# ╟─183c08aa-31d1-46be-9489-d759e6044d9a
# ╟─11000001-0000-4000-8000-000000000001
# ╟─4458c6fc-74b6-45e5-8b10-1e827d539b7e
# ╟─66dc6227-5ea2-443c-9ca1-6ffa6e894fa6
# ╠═01000003-0000-4000-8000-000000000001
# ╠═01000003-0000-4000-8000-000000000002
# ╠═01000003-0000-4000-8000-000000000003
# ╠═210e0e00-598b-4366-ab4e-c8fd48bc6e2b
# ╠═aeb30f1e-bad8-454a-9ff5-5562970d349d
# ╠═12000001-0000-4000-8000-000000000002
# ╠═01000003-0000-4000-8000-000000000005
# ╠═01000003-0000-4000-8000-000000000004
# ╠═2c1ed6fc-a296-4fb2-b334-d7e9a0023f24
# ╠═886270ac-b0c1-4c77-b218-3bb67c8bee20
# ╟─5b21930a-71b3-4682-9602-7c3f1c53ab02
# ╟─006e51e3-bb52-5e9f-9cde-8d1ec973b9bd
# ╟─2d2b759f-10b8-4f5d-a40b-0c84388942d9
# ╠═e733bacf-be22-4bbc-a4e4-361debea8f67
# ╠═84bfd21e-45f1-4de4-8b2a-816ab3f1fbf1
# ╠═92f98c43-251c-4efa-9fda-d62535b9b856
# ╠═dc891e0e-cc39-45f3-a72c-13fd30b37f1d
# ╠═43a08585-1b7c-4f35-b3de-dce7afeb7201
# ╟─9fa8e367-e3df-4369-9027-b90a97cccfcb
# ╠═6ee68b20-f56b-44a5-9cb1-57ba4a41796a
# ╠═e5605c6f-3d97-49da-954b-023a1074cf4f
# ╠═06ba114f-b575-4b0e-8dd3-e951793faac4
# ╠═f1b25b48-0d77-4d13-9611-63c77fb9a4c3
# ╠═8abdd0d6-6360-4c32-84ba-bfd7a9c9ed21
# ╠═32e4374f-db9c-4af2-8b5e-dd7c56089609
# ╠═5e0f7a1c-2b64-4f0e-8c3d-91d7a6b8e053
# ╠═70e5830c-709c-43ff-bbfc-ae8dc0865a50
# ╟─2a9b245a-6eba-4a3e-99dd-e77eef57213e
# ╠═da7fcdcc-b044-4015-b69e-27a17d2e69a8
# ╠═4acfc276-8d89-4564-aadb-c694fa3207bd
# ╠═bd435229-cc48-4d92-a4dc-1c88d6398a56
# ╠═d7bc3c3d-f237-43c3-a336-e2696706cf15
# ╠═521c26fa-c3ba-4f01-bc00-470a3b3248f7
# ╠═87362f71-3b11-4ec4-8eb2-e4f003bb755a
# ╠═a9b15064-536a-4f93-9a7e-55c3148e0ed4
# ╠═1fa04ebd-0d95-4f02-a0e7-8cdfefc7ee30
# ╠═6d688dcf-b6d8-49a7-a069-07cbaa654369
# ╠═53c73666-bd68-4f25-9e30-c45d37000b37
# ╠═77fde953-7b08-4422-b00b-02747ae62223
# ╠═afa37019-4356-4c6f-b0ae-efa818be2256
# ╠═75b2c6c4-b6c7-4f2a-94a4-3041b54d968e
# ╠═14d6ed5f-803b-460b-be2c-877e3f480d18
# ╠═b537e397-73cf-4466-9c2d-1d7d2487ddaa
# ╟─96e2feb3-e76b-4f8c-8e1c-d97bb9794aa9
# ╠═694771e5-23e0-4450-afcf-881e4e62dc6a
# ╠═bc83aa9a-649e-44ec-b079-0d8cad213f39
# ╠═06dbb07a-4db9-41a9-9c32-397cd8977cbb
# ╠═b852ff0b-a12c-4d33-b0c0-f6c47841df59
# ╠═cc7a479c-361d-4f79-b587-b5cb92df08e9
# ╠═df70b269-0011-4839-9d9a-6da1db9101a0
# ╠═d5877142-69dc-489b-b5a4-829361dbfc2b
# ╠═0502aa42-5f36-4b12-a551-07b2e8dbca67
# ╠═07a2c861-382c-4a40-8334-c620a03115c9
# ╠═98bca9b1-ce42-4b66-abd0-900b979c517b
# ╠═498ef857-4c4c-4feb-87fa-8873bbbe1806
# ╠═38f6008d-a7da-4024-8a9b-5a776bf528cf
# ╠═471c73a8-5ac6-4a25-b1bf-953dd4eca3c9
# ╠═9dc621c9-6668-4d13-a541-6841e46dfa48
# ╠═4e23ef56-a955-4b27-a13c-61aa1927e123
# ╠═dee92749-7bf9-4c42-98e8-2eba17913754
# ╠═f878b0bd-2f42-4cec-81bb-04c1332cb81e
# ╟─7c0e5a52-3f0b-4d57-9a55-0c6f1b7d2e41
# ╠═12000003-0000-4000-8000-000000000003
# ╠═12000003-0000-4000-8000-000000000007
# ╠═12000003-0000-4000-8000-000000000005
# ╠═12000002-0000-4000-8000-000000000002
