### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils


# ╔═╡ 9e0038f2-df07-5bc8-b36f-25eae12e74eb
md"""
# Validating the Scatter Library Beyond Water Cylinders

The scatter library of notebook 10 (version 2) was built from water elliptical cylinders, with the
scatter last sent by a Compton and by a Rayleigh scattering kept apart. Patients are not water:
they are elliptical, off-centre, and made of lung, bone and soft tissue. The library stands every
view of a patient in a water ellipse as thick and as wide as the patient's water there, takes each
ray's kernel at the offset whose chord is the ray's water-equivalent length, and scales the
kernel's Compton and Rayleigh parts by how much of each scattering the ray's own materials make
into the angles the detector sees. Each kernel also gives up its own single scatter, computed in
its water ellipse, for the ray's own, computed in the patient as its rays describe it: lungs and a
spine move the scatter across the fan, and a water ellipse cannot. This notebook measures how well
that holds: six phantoms that
are not water cylinders, each simulated directly in Geant4 (every photon of the fan beam, every
scattering scored by forced detection), against the library's prediction and against
BasisSimulator v0.15.1's analytic model (which v0.16 replaced with the library), on a scanner
with a 2-D grid (the SOMATOM Force) and one with a 1-D grid (the Aquilion ONE). The second
thorax is held out: it was not used to choose anything. Every comparison is a number with a
target; the notebook ends with its scorecard.
"""

# ╔═╡ 6c441e5d-e5e6-59ee-ab46-e7bb118e71b5
md"""
## Notebook Setup
"""

# ╔═╡ ddfb77a8-1acd-5fc1-90a3-81b04bd7216e
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
end

# ╔═╡ 3ac59922-7da3-5b41-8448-c49ea6db6ffa
using Markdown: @md_str, Markdown

# ╔═╡ 482f53df-95cc-5eff-8b49-9f50f561f1f2
import PlutoUI

# ╔═╡ d8487463-34bf-5901-8cd4-869baad6d729
import BasisMonteCarlo as MC

# ╔═╡ 5e0d4372-98f1-5e7d-aaf0-4275aceb5d04
import CairoMakie as Mke

# ╔═╡ 3a5cb03a-bff7-51fe-b9d0-04030865ec7d
import BasisSimulator as BS

# ╔═╡ b42b632b-ed78-52a9-8661-c959957e4f4c
import Serialization

# ╔═╡ 10023f1f-dc34-5825-9fe8-618da7e842c5
using Statistics: mean, median, std

# ╔═╡ 7d3fd247-14e0-5f8c-9ed6-868ba1e749a1
PlutoUI.TableOfContents()

# ╔═╡ b9beeb33-1e85-564b-8c42-f8ad1243ad1c
# Eight Geant4 processes run the sweeps in parallel; the rest of the machine stays free
workers = MC.start_workers(8)

# ╔═╡ 62442d0b-ef4d-5cbf-8d1a-e99984d29c0c
# One colour per kind of particle, used by every figure
PALETTE = (
    photon = Mke.RGBf(0.13, 0.36, 0.66),  # the incident photon
    xray = Mke.RGBf(0.9, 0.45, 0.05),  # characteristic x rays
    electron = Mke.RGBf(0.7, 0.12, 0.17),  # electrons, and the light they make
    kept = Mke.RGBf(0.27, 0.55, 0.34),  # the signal
    slab = Mke.RGBAf(0.45, 0.52, 0.62, 0.3),
    slab_edge = Mke.RGBf(0.3, 0.36, 0.44),
    reflector = Mke.RGBf(0.85, 0.83, 0.7),
    ceramic = Mke.RGBf(0.9, 0.92, 0.95),
    ceramic_hit = Mke.RGBf(0.78, 0.85, 0.95),
    tungsten = Mke.RGBf(0.25, 0.25, 0.3),
    reference = Mke.RGBf(0.55, 0.2, 0.6),  # BasisSimulator v0.15.1's analytic model
    ink = Mke.RGBf(0.13, 0.13, 0.16),
    muted = Mke.RGBf(0.42, 0.42, 0.46),
)

# ╔═╡ a6224573-fec9-5281-8cc4-3620e6868dcc
# Large, uncluttered type for every figure
THEME = Mke.Theme(
    fontsize = 18,
    figure_padding = (12, 24, 12, 12),
    Axis = (
        titlesize = 21,
        titlealign = :left,
        titlegap = 14,
        xlabelsize = 19,
        ylabelsize = 19,
        xticklabelsize = 16,
        yticklabelsize = 16,
        xgridcolor = (:black, 0.07),
        ygridcolor = (:black, 0.07),
        topspinevisible = false,
        rightspinevisible = false,
        xlabelpadding = 8,
        ylabelpadding = 12,
    ),
    Axis3 = (
        titlesize = 21,
        titlealign = :left,
        xlabelsize = 18,
        ylabelsize = 18,
        zlabelsize = 18,
        xticklabelsize = 15,
        yticklabelsize = 15,
        zticklabelsize = 15,
    ),
    Legend = (
        labelsize = 17,
        framevisible = false,
        patchsize = (30, 14),
        rowgap = 8,
    ),
    Lines = (
        linewidth = 2.5,
    ),
)

# ╔═╡ 5cfb96aa-3d6a-509a-bc47-89f3c7dafa85
"""
An in-figure annotation on a translucent rounded background, so it never fights the data.
"""
function note!(
        ax,
        x,
        y,
        text;
        align = (:left, :center),
        color = PALETTE.ink,
        fontsize = 16,
        offset = (0, 0),
        alpha = 0.85,
    )
    return Mke.textlabel!(
        ax,
        Mke.Point2f(x, y);
        text,
        text_align = align,
        text_color = color,
        fontsize,
        offset,
        background_color = (:white, alpha),
        strokewidth = 0,
        padding = (7, 7, 4, 4),
        cornerradius = 5,
    )
end

# ╔═╡ bdde2ceb-4db8-572a-82a9-f8fb295ba9e0
# For scatter only the photons matter: electrons stop within a millimetre of where they are made
physics = MC.PhysicsSettings(; production_cut_um = 1000.0, electron_step_um = 1000.0)

# ╔═╡ 17d722cd-bfe7-55b7-9543-462bec58e049
# The machine path stays out of the rendered page
table_dir = joinpath(@__DIR__, "..", "..", "tables");

# ╔═╡ 997fd0c7-f40b-5436-87a1-6b85407c0c61
# The library notebook 10 saved, with its own scorecard
library = Serialization.deserialize(joinpath(table_dir, "scatter_library_v2.jls"))

# ╔═╡ 9ae13765-5bf9-5316-9464-18955d2d91df
Markdown.parse("**The library's own checks (notebook 10):**\n\n" * library.metadata["scorecard"])

# ╔═╡ df809b21-81f0-5d9e-971f-942df142a15f
md"""
## 1. The Phantoms

Each 80 cm long along the patient's axis, centred at the isocentre unless stated:

- **wide ellipse**: water, 36 × 26 cm, its long axis across the fan;
- **tall ellipse**: the same ellipse turned, its long axis along the beam;
- **off-centre cylinder**: water, 30 cm, moved 6 cm across the fan;
- **Gammex 472**: BasisSimulator's phantom of that name, a 33 cm solid-water body with seven calcium
  and seven iodine rods 2.8 cm across, in BasisSimulator's own materials;
- **thorax**: a 34 × 24 cm soft-tissue (water) ellipse with two lungs (ICRP lung, 0.26 g/cm³) and a
  spine (cortical bone).
"""

# ╔═╡ f5ff809e-9476-59fa-9718-dd4859116c80
phantoms = let
    water = MC.DetectorMaterial(:Water)
    gammex_rods = vcat(
        [
            MC.PhantomInsert(;
                    material = MC.DetectorMaterial(m),
                    x_mm = 50.0 * cos(2π * i / 7),
                    y_mm = 50.0 * sin(2π * i / 7),
                    semi_axes_mm = (14.0, 14.0),
                )
                for (i, m) in zip(0:6, (BS.Ca_50, BS.Ca_100, BS.Ca_200, BS.Ca_300, BS.Ca_400, BS.Ca_500, BS.Ca_600))
        ],
        [
            MC.PhantomInsert(;
                    material = MC.DetectorMaterial(m),
                    x_mm = 105.0 * cos(2π * i / 7 + π / 7),
                    y_mm = 105.0 * sin(2π * i / 7 + π / 7),
                    semi_axes_mm = (14.0, 14.0),
                )
                for (i, m) in zip(0:6, (BS.I_2_0, BS.I_2_5, BS.I_5_0, BS.I_7_5, BS.I_10_0, BS.I_15_0, BS.I_20_0))
        ],
    )
    [
        (
            name = "wide ellipse",
            phantom = MC.CylinderPhantom(; semi_axes_mm = (180.0, 130.0)),
        ),
        (
            name = "tall ellipse",
            phantom = MC.CylinderPhantom(; semi_axes_mm = (130.0, 180.0)),
        ),
        (
            name = "off-centre cylinder",
            phantom = MC.CylinderPhantom(300.0; centre_mm = (60.0, 0.0)),
        ),
        (
            name = "Gammex 472",
            phantom = MC.CylinderPhantom(;
                material = MC.DetectorMaterial(BS.solid_water),
                semi_axes_mm = (165.0, 165.0),
                inserts = gammex_rods,
            ),
        ),
        (
            name = "thorax",
            phantom = MC.CylinderPhantom(;
                material = water,
                semi_axes_mm = (170.0, 120.0),
                inserts = [
                    MC.PhantomInsert(;
                        material = MC.DetectorMaterial(:Lung),
                        x_mm = -75.0,
                        y_mm = -5.0,
                        semi_axes_mm = (55.0, 75.0),
                    ),
                    MC.PhantomInsert(;
                        material = MC.DetectorMaterial(:Lung),
                        x_mm = 75.0,
                        y_mm = -5.0,
                        semi_axes_mm = (55.0, 75.0),
                    ),
                    MC.PhantomInsert(;
                        material = MC.DetectorMaterial(:CorticalBone),
                        x_mm = 0.0,
                        y_mm = 90.0,
                        semi_axes_mm = (18.0, 15.0),
                    ),
                ],
            ),
        ),
        (
            name = "thorax, held out",
            phantom = MC.CylinderPhantom(;
                material = water,
                semi_axes_mm = (190.0, 135.0),
                inserts = [
                    MC.PhantomInsert(;
                        material = MC.DetectorMaterial(:Lung),
                        x_mm = -85.0,
                        y_mm = 0.0,
                        semi_axes_mm = (65.0, 90.0),
                    ),
                    MC.PhantomInsert(;
                        material = MC.DetectorMaterial(:Lung),
                        x_mm = 85.0,
                        y_mm = 0.0,
                        semi_axes_mm = (65.0, 90.0),
                    ),
                    MC.PhantomInsert(;
                        material = MC.DetectorMaterial(:CorticalBone),
                        x_mm = 0.0,
                        y_mm = 105.0,
                        semi_axes_mm = (20.0, 16.0),
                    ),
                ],
            ),
        ),
    ]
end

# ╔═╡ 0ec9cb9c-ca21-5509-88c6-45802583bb6b
let
    Mke.set_theme!(THEME)
    fig = Mke.Figure(size = (1500, 380))
    θ = range(0, 2π; length = 160)
    for (k, case) in enumerate(phantoms)
        p = case.phantom
        ax = Mke.Axis(
            fig[1, k];
            title = titlecase(case.name),
            aspect = Mke.DataAspect(),
            limits = ((-230, 230), (-230, 230)),
        )
        Mke.hidedecorations!(ax)
        ellipse(c, a) = [Mke.Point2f(c[1] + a[1] * cos(t), c[2] + a[2] * sin(t)) for t in θ]
        Mke.poly!(
            ax,
            ellipse(p.centre_mm, p.semi_axes_mm);
            color = (PALETTE.photon, 0.15),
            strokecolor = PALETTE.photon,
            strokewidth = 2,
        )
        for insert in p.inserts
            color = insert.material.density < 0.5 ? (PALETTE.muted, 0.25) : (PALETTE.xray, 0.6)
            Mke.poly!(
                ax,
                ellipse(p.centre_mm .+ (insert.x_mm, insert.y_mm), insert.semi_axes_mm);
                color,
                strokecolor = PALETTE.ink,
                strokewidth = 1,
            )
        end
        Mke.scatter!(
            ax,
            [Mke.Point2f(0, 0)];
            marker = :cross,
            color = PALETTE.ink,
            markersize = 12,
        )
        note!(
            ax,
            0,
            -225,
            "Beam Enters From Below";
            align = (:center, :bottom),
            fontsize = 12,
            color = PALETTE.muted,
        )
    end
    fig
end

# ╔═╡ af12453d-0101-5c03-94b3-11b34f6c2190
md"""
## 2. The Scans

The beam: BasisSimulator's IPEM spectrum at 120 kV through 9.2 mm of aluminium, 40 mm wide at the
isocentre, no bowtie, one view (the beam along +y). The direct simulation fires the fan beam through
each phantom placed at the scanner's isocentre, 48 million photons per case in 32 independent chunks
(whose spread gives its own noise), and scores every scattering on the scanner's detector by forced
detection (notebook 10), in whatever material it happened: water, lung, bone or a rod. The
library's prediction takes rays every 0.1° across the fan, each with its water-equivalent length,
its length through the outline and its materials' scattering and attenuation against water's;
stands the view in its water ellipse; and sums the kernels, each at the offset whose chord is the
ray's own water-equivalent length (a ray longer than the ellipse is thick gets an ellipse as thick
as itself), each with its single scatter swapped for the ray's own in the patient as the rays
describe it (notebook 10). BasisSimulator v0.15.1's analytic model, which v0.16 replaced with the library, is run
on the same projection, one ray per column of the detector, with its size scaling at the phantom's
water-equivalent diameter.
"""

# ╔═╡ 3ddaaa30-9111-50c0-9836-f278f92809fa
spectrum = let
    scanner = BS.EICTScanner(
        source_to_isocenter = 600.0,
        source_to_detector = 1072.0,
        detector_rows = 320,
        detector_cols = 896,
        detector_row_size = 0.5,
        detector_col_size = 0.5756,
        detector_shape = :arc,
        target_angle = 10.0,
        flat_filter_material = :aluminum,
        flat_filter_thickness = 9.2,
        bowtie_filter = :large_body,
        detector_material = :ufc,
        detector_depth = 1.4,
    )
    protocol = BS.CTProtocol(;
        kVp = 120,
        mA = 200.0,
        views = 1200,
        rotation_time = 0.5,
        collimation_mm = 40.0,
    )
    BS.resolve_source_spectrum_without_bowtie(BS.SimOptions(), protocol; scanner)
end

# ╔═╡ 73a026f2-074f-5260-823f-6b36d1a3db31
scanner_names = ["SOMATOM Force", "Aquilion ONE"]

# ╔═╡ f980cfd3-0d1d-51dd-915c-88ca48712a60
"""The phantom moved to the scanner's isocentre (the focal spot at the origin, the beam along +y)."""
at_isocenter(p, s) = MC.CylinderPhantom(;
    material = p.material,
    semi_axes_mm = p.semi_axes_mm,
    length_mm = p.length_mm,
    centre_mm = p.centre_mm .+ (0.0, s.source_to_isocenter_mm),
    inserts = p.inserts,
)

# ╔═╡ f7a2b1b9-2d25-5025-97ff-e9d379d4788a
cases = [(phantom = case, scanner = name) for case in phantoms for name in scanner_names]


# ╔═╡ f67c80e6-ec4d-43e1-aaa7-b674a8ee268d
# Geant4's attenuation of water and of every material in the phantoms, for forced detection and for
# the library's ratios
attenuation = MC.forced_attenuation(
    unique(
        m -> m.name,
        vcat(
            MC.DetectorMaterial(:Water),
            [m for case in phantoms for m in vcat(case.phantom.material, [i.material for i in case.phantom.inserts])],
        ),
    );
    physics,
)

# ╔═╡ b05546de-9cdf-4e60-a955-c04520149d6f
# How much each material scatters into the angles each scanner's detector sees, by process, against
# water: from the library's own profile of the angles its kernels' scatter arrived at
angular = Dict(
    s.name => MC.angular_factors(
            [MC.DetectorMaterial(:Water); [m for case in phantoms for m in vcat(case.phantom.material, [i.material for i in case.phantom.inserts])]],
            library.angles[s.name],
            library.energies_keV,
        )
        for s in library.scanners
)

# ╔═╡ 56dcfda7-4d44-5201-8424-15fbdc7859cc
# Every photon of the fan beam: 32 independent chunks of 1.5 million per case
direct_chunks = [
    let s = library.scanners[findfirst(x -> x.name == case.scanner, library.scanners)]
            beam = MC.FocalSpot(;
                distance_mm = s.source_to_isocenter_mm,
                fan_deg = s.fan_deg,
                z_half_mm = 20.0,
            )
            chunks = MC.simulate_sweep(
                [(at_isocenter(case.phantom.phantom, s), MC.Spectrum(spectrum...), 9000 + 100j + chunk, beam) for chunk in 1:32];
                n = 1_500_000,
                physics,
                readout = MC.ForcedScatterReadout([s]; attenuation),
            )
            [only(chunk) for chunk in chunks]
    end
        for (j, case) in enumerate(cases)
]


# ╔═╡ 26def491-0406-41b8-94a9-a816b529c240
direct = [reduce(+, chunks) for chunks in direct_chunks]

# ╔═╡ 8a34c98b-99fc-5892-a874-9edad32772de
# For each case: the ray of each column of the detector and rays every 0.1° across the fan, each with
# its water-equivalent length, its length through the outline, and its materials' Compton and
# Rayleigh scattering against water's
projections = [
    let s = library.scanners[findfirst(x -> x.name == case.scanner, library.scanners)]
            p = at_isocenter(case.phantom.phantom, s)
            cols = MC.column_edges(s)
            function ray(γ, width_deg)
                d = (sind(γ), cosd(γ))
                wet = MC.water_equivalent_length(p, (0.0, 0.0), d)
                r = MC.process_ratios(p, (0.0, 0.0), d, attenuation, wet; angular = angular[s.name])
                return (
                    angle_deg = γ,
                    wet_mm = wet,
                    outline_mm = MC.ellipse_chord((0.0, 0.0), d, p.centre_mm, p.semi_axes_mm),
                    weight = abs(γ) <= s.fan_deg / 2 ? width_deg / s.fan_deg : 0.0,
                    compton_ratio = r.compton,
                    rayleigh_ratio = r.rayleigh,
                    rayleigh_forward_ratio = r.rayleigh_forward,
                    delta_mu_per_mm = r.delta_mu_per_mm,
                )
        end
            (
                rays = [ray(γ, s.column_bin_deg) for γ in (cols[1:(end - 1)] .+ cols[2:end]) ./ 2],
                fine_rays = [ray(γ, 0.1) for γ in (cols[1] + 0.05):0.1:cols[end]],
                wed_mm = MC.water_equivalent_diameter(p; fan_deg = s.fan_deg),
            )
    end
        for case in cases
]

# ╔═╡ a3a2c951-b97d-5e30-aae2-29f934c02655
predicted = [
    MC.library_scan(
            library,
            case.scanner,
            projections[j].fine_rays;
            collimation_mm = 40.0,
            spectrum,
            view = :mean,
        )
        for (j, case) in enumerate(cases)
]

# ╔═╡ 241b138e-6fce-5b2a-a217-71902cdf0f62
md"""
**BasisSimulator v0.15.1's analytic model**, which v0.16 replaced with the library, on each case:
its scatter field (an Ohnesorge convolution, scaled by the scanner's geometry and the phantom's
water-equivalent diameter; kept in this package as `basissimulator_v0_15_1_scatter`) from the
polychromatic projection of the water-equivalent lengths, times its energy weighting. It works in
intensity relative to the unattenuated beam, so it is compared as a scatter-to-primary ratio; the
direct simulation and the library are put on the same footing with the exact primary of each
column.
"""

# ╔═╡ f20ef946-92af-51a4-b778-2a29e23e4804
water_mu = [MC.geant4_attenuation(MC.DetectorMaterial(:Water), Float64(E); physics) for E in 1:150]

# ╔═╡ 6d28368c-4aae-566f-bdfc-140f80a10b98
"""The fraction of the beam's photons a water-equivalent length lets through, unscattered."""
function transmission(wet_mm)
    e, w = spectrum
    return sum(wk * exp(-water_mu[clamp(round(Int, Ek), 1, 150)] * wet_mm) for (Ek, wk) in zip(e, w)) / sum(w)
end

# ╔═╡ a569223d-d467-56fa-9122-3b32a5ca8d8f
# BasisSimulator v0.15.1's analytic model (which v0.16 replaced with the library): its
# scatter-to-primary ratio on the central row, column by column
bs_profiles = [
    let s = library.scanners[findfirst(x -> x.name == case.scanner, library.scanners)]
            rays = projections[j].rays
            sinogram = zeros(Float64, length(rays), 64, 1)
            for (i, ray) in enumerate(rays)
                sinogram[i, :, 1] .= -log(transmission(ray.wet_mm))
        end
            e, w = spectrum
            scatter = MC.basissimulator_v0_15_1_scatter(
                sinogram;
                source_to_isocenter_mm = s.source_to_isocenter_mm,
                source_to_detector_mm = s.source_to_detector_mm,
                detector_col_size_mm = s.source_to_isocenter_mm * deg2rad(s.column_bin_deg),
                phantom_diameter_cm = projections[j].wed_mm / 10,
                energies = e,
                weights = w,
            )
            scatter[:, 32, 1] ./ exp.(-sinogram[:, 32, 1])
    end
        for (j, case) in enumerate(cases)
]

# ╔═╡ 3855003e-b0ba-5371-b6a8-dd1c9a31da0e
"""The exact primary per photon in each column of the central row: Beer–Lambert through every material."""
function exact_primary(case, s, row_share)
    p = at_isocenter(case.phantom.phantom, s)
    e, w = spectrum
    weights = w ./ sum(w)
    cols = MC.column_edges(s)
    centres = (cols[1:(end - 1)] .+ cols[2:end]) ./ 2
    μ(m) = [MC.linear_attenuation(m, Float64(E)) for E in 1:150]
    cache = Dict{String, Vector{Float64}}()
    function column_primary(γ)
        abs(γ) <= s.fan_deg / 2 || return 0.0
        lengths = MC.material_lengths(p, (0.0, 0.0), (sind(γ), cosd(γ)))
        detected = sum(
            wk * exp(-sum(get!(() -> μ(m), cache, m.name)[clamp(round(Int, Ek), 1, 150)] * L for (m, L) in lengths)) *
                s.efficiency[clamp(round(Int, Ek), 1, 150)] * Ek
                for (Ek, wk) in zip(e, weights)
        )
        return s.column_bin_deg / s.fan_deg * row_share * detected
    end
    return [column_primary(γ) for γ in centres]
end

# ╔═╡ 6c7a3173-cca3-5472-9586-44db7ccbdd14
# Central-row scatter: library against direct (absolute, per photon, at the centre: the three middle
# columns), every model as SPR over every column inside the phantom, and the direct simulation's
# own noise at the centre
comparison = [
    let s = library.scanners[findfirst(x -> x.name == case.scanner, library.scanners)]
            d = direct[j].scatter ./ direct[j].n
            l = predicted[j].scatter
            r = (size(d, 2) + 1) ÷ 2
            width = 40.0 * s.source_to_detector_mm / s.source_to_isocenter_mm
            primary = exact_primary(case, s, min(s.row_bin_mm, width) / width)
            # every column whose ray crosses the phantom: the most attenuated rays included
            inside = findall(
                i -> projections[j].rays[i].wet_mm > 0 && primary[i] > 0 && d[i, r] > 0,
                1:size(d, 1),
            )
            middle = ((size(d, 1) + 1) ÷ 2 - 1):((size(d, 1) + 1) ÷ 2 + 1)
            chunk_centres = [sum(k.scatter[middle, r]) / k.n for k in direct_chunks[j]]
            spr_direct = d[inside, r] ./ primary[inside]
            spr_library = l[inside, r] ./ primary[inside]
            spr_bs = bs_profiles[j][inside]
            rms(a, b) = sqrt(sum(abs2, a ./ b .- 1) / length(b))
            (
                centre = abs(sum(l[middle, r]) / sum(d[middle, r]) - 1),
                direct_noise = std(chunk_centres) / sqrt(length(chunk_centres)) / mean(chunk_centres),
                library_rms = rms(spr_library, spr_direct),
                bs_rms = rms(spr_bs, spr_direct),
                inside = inside,
                angles = ((direct[j].column_edges_deg[1:(end - 1)] .+ direct[j].column_edges_deg[2:end]) ./ 2)[inside],
                spr_direct = spr_direct,
                spr_library = spr_library,
                spr_bs = spr_bs,
            )
    end
        for (j, case) in enumerate(cases)
]

# ╔═╡ 3777185c-2648-5803-abbd-12248ba7efc6
let
    Mke.set_theme!(THEME)
    fig = Mke.Figure(size = (1600, 760))
    for (j, case) in enumerate(cases)
        row, col = case.scanner == "SOMATOM Force" ? 1 : 2, (j + 1) ÷ 2
        cmp = comparison[j]
        ax = Mke.Axis(
            fig[row, col];
            title = "$(titlecase(case.phantom.name))\n$(case.scanner)",
            titlesize = 16,
            xlabel = row == 2 ? "Angle Across the Fan (°)" : "",
            ylabel = col == 1 ? "Scatter-to-Primary Ratio" : "",
            yscale = log10,
        )
        Mke.lines!(
            ax,
            cmp.angles,
            cmp.spr_direct;
            color = PALETTE.ink,
            linewidth = 3,
            label = "Direct Monte Carlo",
        )
        Mke.lines!(
            ax,
            cmp.angles,
            cmp.spr_library;
            color = PALETTE.kept,
            linewidth = 3,
            linestyle = :dash,
            label = "Library",
        )
        Mke.lines!(
            ax,
            cmp.angles,
            cmp.spr_bs;
            color = PALETTE.reference,
            linewidth = 2,
            linestyle = :dot,
            label = "BasisSimulator v0.15.1",
        )
        j == 1 && Mke.axislegend(ax; position = :lt, labelsize = 13)
    end
    fig
end

# ╔═╡ 674b51a1-4b66-5f67-9593-94903a24c841
let
    rows = [
        "| $(case.phantom.name) | $(case.scanner) | $(round(projections[j].wed_mm / 10; digits = 1)) cm | $(round(100comparison[j].centre; digits = 1)) % | $(round(100comparison[j].library_rms; digits = 1)) % | $(round(100comparison[j].bs_rms; digits = 1)) % |"
            for (j, case) in enumerate(cases)
    ]
    Markdown.parse(
        """
        | phantom | scanner | WED | library, centre | library, across the fan (rms) | BasisSimulator v0.15.1, across the fan (rms) |
        |---|---|---|---|---|---|
        $(join(rows, "\n"))

        Differences from the direct simulation: the scatter at the centre, and the scatter-to-primary ratio across the fan.
        """
    )
end

# ╔═╡ e67c62ed-d243-4525-ba94-b49b4c3a2b5d
md"""
### Lungs: Which Ellipse?

A view's water ellipse can be read from the rays' water-equivalent lengths (the lungs count by
their water, so the ellipse is thin) or from their lengths through the outline (the lungs count as
water, so it is as large as the body). The scatter that reaches the detector crosses the lungs
cheaply, as the first reading says, but is made all through the body's volume, as the second
says. The library takes the geometric mean of the two predictions, bin by bin. Both thoraxes, the
second held out, against the direct simulation under each reading:
"""

# ╔═╡ 06281871-fe7c-4cf1-b442-c871693bf24e
# The library's prediction for every case with lungs under each reading of the view's ellipse
view_comparison = [
    let d = direct[j].scatter ./ direct[j].n
            r = (size(d, 2) + 1) ÷ 2
            middle = ((size(d, 1) + 1) ÷ 2 - 1):((size(d, 1) + 1) ÷ 2 + 1)
            inside = comparison[j].inside
            errors = map((:wet, :outline, :mean)) do v
                l = MC.library_scan(library, case.scanner, projections[j].fine_rays; collimation_mm = 40.0, spectrum, view = v).scatter
                (
                    view = v,
                    centre = abs(sum(l[middle, r]) / sum(d[middle, r]) - 1),
                    library_rms = sqrt(sum(abs2, l[inside, r] ./ d[inside, r] .- 1) / length(inside)),
                )
        end
            (phantom = case.phantom.name, scanner = case.scanner, errors = errors)
    end
        for (j, case) in enumerate(cases) if startswith(case.phantom.name, "thorax")
]

# ╔═╡ 10db6197-a1f6-43cb-bcbf-7e1f33290858
let
    cell(e) = "$(round(100e.centre; digits = 1)) %, $(round(100e.library_rms; digits = 1)) %"
    rows = ["| $(v.phantom) | $(v.scanner) | $(join(cell.(v.errors), " | ")) |" for v in view_comparison]
    Markdown.parse(
        """
        | phantom | scanner | water-equivalent lengths: centre, across the fan | outline | geometric mean (the method) |
        |---|---|---|---|---|
        $(join(rows, "\n"))

        The mean was chosen on the first thorax, in the pilot; the held-out thorax, larger and with larger
        lungs, tests it. Every reading swaps each kernel's single scatter for the ray's own in the
        patient (notebook 10).
        """
    )
end

# ╔═╡ df233fa9-bedc-4605-9a7a-bb0fa36b193d
md"""
### The Gammex Phantom: Its Solid Water Is Not Water

Water-equivalence matches attenuation, not every kind of scattering. Gammex's solid water is mostly
carbon, water mostly oxygen: at the same total attenuation its Rayleigh scattering (the gentle,
forward kind that a grid lets through most) is 15 % weaker, and its calcium absorbs more of the
lower-energy photons that scattering leaves. The plain body of the phantom, a 33 cm cylinder with
no rods, measures how well the library's material correction follows: the same cylinder in water
and in solid water on both scanners, simulated directly and predicted by the library from water
kernels alone and with its correction, with forced detection checked against counting photon by
photon on the same photons.
"""

# ╔═╡ 46a9849d-76ec-4238-8d63-8fe8db2118cc
# A 33 cm cylinder of water and of Gammex solid water, no rods, on both scanners: direct (16 chunks)
# against the library, from water kernels alone and with its material correction
gammex_body = [
    let s = library.scanners[findfirst(x -> x.name == name, library.scanners)]
            beam = MC.FocalSpot(; distance_mm = s.source_to_isocenter_mm, fan_deg = s.fan_deg, z_half_mm = 20.0)
            cols = MC.column_edges(s)
            p = at_isocenter(MC.CylinderPhantom(; material, semi_axes_mm = (165.0, 165.0)), s)
            chunks = [
                only(c) for c in MC.simulate_sweep(
                    [(p, MC.Spectrum(spectrum...), 9900 + chunk, beam) for chunk in 1:16];
                    n = 1_500_000,
                    physics,
                    readout = MC.ForcedScatterReadout([s]; attenuation),
                )
            ]
            t = reduce(+, chunks)
            r = (size(t.scatter, 2) + 1) ÷ 2
            middle = ((size(t.scatter, 1) + 1) ÷ 2 - 1):((size(t.scatter, 1) + 1) ÷ 2 + 1)
            rays = map((cols[1] + 0.05):0.1:cols[end]) do γ
                d = (sind(γ), cosd(γ))
                wet = MC.water_equivalent_length(p, (0.0, 0.0), d)
                x = MC.process_ratios(p, (0.0, 0.0), d, attenuation, wet; angular = angular[s.name])
                (
                    angle_deg = γ,
                    wet_mm = wet,
                    outline_mm = MC.ellipse_chord((0.0, 0.0), d, p.centre_mm, p.semi_axes_mm),
                    weight = abs(γ) <= s.fan_deg / 2 ? 0.1 / s.fan_deg : 0.0,
                    compton_ratio = x.compton,
                    rayleigh_ratio = x.rayleigh,
                    rayleigh_forward_ratio = x.rayleigh_forward,
                    delta_mu_per_mm = x.delta_mu_per_mm,
                )
        end
            plain = [(angle_deg = x.angle_deg, wet_mm = x.wet_mm, outline_mm = x.outline_mm, weight = x.weight) for x in rays]
            centre(rays) = sum(MC.library_scan(library, s.name, rays; collimation_mm = 40.0, spectrum, view = :mean).scatter[middle, r])
            direct_centre = sum(t.scatter[middle, r]) / t.n
            forced_over_analog = [sum(c.scatter) / sum(c.analog_scatter) for c in chunks]
            (
                scanner = name,
                material = material.name,
                wed_mm = MC.water_equivalent_diameter(p; fan_deg = s.fan_deg),
                water_kernels_over_direct = centre(plain) / direct_centre,
                library_over_direct = centre(rays) / direct_centre,
                centre_per_photon = direct_centre,
                rayleigh_share = sum(t.rayleigh[middle, r]) / sum(t.scatter[middle, r]),
                forced_over_analog = mean(forced_over_analog),
                forced_over_analog_error = std(forced_over_analog) / sqrt(length(forced_over_analog)),
            )
    end
        for name in ("SOMATOM Force", "Aquilion ONE") for material in (MC.DetectorMaterial(:Water), MC.DetectorMaterial(BS.solid_water))
]

# ╔═╡ 8c16e306-3a3a-46b4-bc4a-6d08a6a7bab8
let
    solid, water = MC.DetectorMaterial(BS.solid_water).name, MC.DetectorMaterial(:Water).name
    ratio(kind, E) = getproperty(attenuation[solid], kind)[E] / getproperty(attenuation[water], kind)[E]
    rows = [
        "| $(g.scanner) | $(g.material == water ? "water" : "Gammex solid water") | $(round(g.wed_mm / 10; digits = 1)) cm | $(round(100g.rayleigh_share; digits = 0)) % | $(round(g.water_kernels_over_direct; digits = 3)) | $(round(g.library_over_direct; digits = 3)) | $(round(g.forced_over_analog; digits = 4)) ± $(round(g.forced_over_analog_error; digits = 4)) |"
            for g in gammex_body
    ]
    drop(name) = let w = only(g for g in gammex_body if g.scanner == name && g.material == water),
            sw = only(g for g in gammex_body if g.scanner == name && g.material == solid)
        round(100 * (1 - sw.centre_per_photon / w.centre_per_photon); digits = 0)
    end
    Markdown.parse(
        """
        | scanner | 33 cm cylinder, no rods | WED | Rayleigh share at the centre | water kernels over direct | library over direct | forced detection over counting |
        |---|---|---|---|---|---|---|
        $(join(rows, "\n"))

        The two cylinders have the same WED and nearly the same total and Compton attenuation (at 70 keV
        $(round(ratio(:total, 70); digits = 3)) and $(round(ratio(:compton, 70); digits = 3)) of water's), but solid water's Rayleigh scattering is
        $(round(100 * (1 - ratio(:rayleigh, 70)); digits = 0)) % weaker, and the scatter reaching the centre of the detector is $(drop("SOMATOM Force")) % lower on the
        Force and $(drop("Aquilion ONE")) % on the Aquilion. Forced detection agrees with counting photon by photon, so
        the difference is physics, not the scoring. Water kernels alone miss it; the material correction
        (Compton, wide and forward Rayleigh scaled by the material's own cross-sections into the angles
        the detector sees, and the detected photons' paths by energy against the material's extra
        attenuation there) takes most of it back. What is left is largest on the Aquilion, whose 1-D grid
        lets in more scatter that has scattered more than once, which a correction by the last
        scattering's cross-sections and by the mean path describes least well.
        """
    )
end

# ╔═╡ 0050e067-6aae-5e84-b4eb-1a6248de33ec
md"""
## 3. The Scorecard

For every phantom and scanner: the library's scatter at the centre within 10 % of the direct
simulation, its scatter-to-primary ratio across the fan within 15 % (rms, over every column whose
ray crosses the phantom), and closer to the direct simulation than BasisSimulator v0.15.1's
analytic model; and the direct simulation precise enough to judge that (its own noise at the
centre within 2 %). Every column inside the phantom counts, the most attenuated rays included.
"""

# ╔═╡ 9c1da4a7-b08d-5601-950d-b06473a0e538
checks = vcat(
    MC.check_below(
        "the direct simulation's own noise at the centre (largest)",
        maximum(cmp.direct_noise for cmp in comparison),
        0.02;
        source = "32 independent chunks",
    ),
    [
        MC.check_below(
                "$(case.phantom.name), $(case.scanner): library, scatter at the centre",
                comparison[j].centre,
                0.1;
                source = "direct Monte Carlo",
            )
            for (j, case) in enumerate(cases)
    ],
    [
        MC.check_below(
                "$(case.phantom.name), $(case.scanner): library, SPR across the fan (rms)",
                comparison[j].library_rms,
                0.15;
                source = "direct Monte Carlo",
            )
            for (j, case) in enumerate(cases)
    ],
    [
        MC.check_below(
                "$(case.phantom.name), $(case.scanner): library error over BasisSimulator v0.15.1's",
                comparison[j].library_rms / comparison[j].bs_rms,
                1.0;
                source = "direct Monte Carlo",
            )
            for (j, case) in enumerate(cases)
    ],
)

# ╔═╡ e4d90fed-ae00-5719-8d9f-f4ad795e5bf4
Markdown.parse(MC.scorecard(checks))

# ╔═╡ f30d12f3-dc05-5b43-b022-6454cc112cdd
md"""
## Saving the Results

One file in `lib/BasisMonteCarlo/tables/`: every case's water-equivalent diameter, the three
scatter-to-primary profiles, the errors, the comparison of the ellipse's readings, the Gammex body
and the scorecard.
"""

# ╔═╡ 921f3ab8-b2ce-5f87-817b-12f511e52128
saved = let
    path = joinpath(table_dir, "scatter_validation_geant4.jls")
    Serialization.serialize(
        path,
        Dict{String, Any}(
            "cases" => [(phantom = case.phantom.name, scanner = case.scanner, wed_mm = projections[j].wed_mm) for (j, case) in enumerate(cases)],
            "comparison" => comparison,
            "view_comparison" => view_comparison,
            "gammex_body" => gammex_body,
            "scorecard" => MC.scorecard(checks),
            "source" => "BasisMonteCarlo.jl (Geant4 via Geant4.jl), notebook 11_scatter_validation.jl",
        ),
    )
    path
end;

# ╔═╡ dbd8d69d-152a-4f4d-86c7-7327ec91b732
# A few thousand photons through the thorax, every step kept
thorax_tracks = let s = library.scanners[findfirst(x -> x.name == "SOMATOM Force", library.scanners)]
    MC.record_tracks(
        at_isocenter(phantoms[findfirst(p -> p.name == "thorax", phantoms)].phantom, s),
        70.0;
        n = 6000,
        beam = MC.FocalSpot(; distance_mm = s.source_to_isocenter_mm, fan_deg = 34.0, z_half_mm = 20.0),
        physics,
        seed = 2,
    )
end

# ╔═╡ 99d57830-1c64-4b16-b49b-2d1284468364
let s = library.scanners[findfirst(x -> x.name == "SOMATOM Force", library.scanners)]
    bare = MC.ScatterScanner(;
        (f => getfield(s, f) for f in fieldnames(MC.ScatterScanner) if f !== :grid)...,
        grid = :none,
    )
    MC.fan_movie(thorax_tracks, bare, s)
end

# ╔═╡ 0b5e921f-2a77-477b-8e46-03f5913de286
md"""
**The direct simulation** follows every photon, as above (at 70 keV; without and with the grid).

**The library** needs none of that. It knows what one ray through a water patient sends to the
detector, for every offset from the axis. Below, one ray moves across a 30 cm patient, and the scatter
it sends to two scanners' detectors follows it. A scan's scatter is the sum of these curves over all
rays of the fan.
"""

# ╔═╡ db274074-f284-4174-9afe-c4571d1875d9
let
    u = library.impact_fractions
    names = ("SOMATOM Force", "Aquilion ONE")
    edges(name) = MC.column_edges(library.scanners[findfirst(s -> s.name == name, library.scanners)])
    centres(e) = (e[1:(end - 1)] .+ e[2:end]) ./ 2
    # eV per photon, summed along z: the detector's columns × the ray's offsets
    curves = map(names) do name
        1000 .* reduce(hcat, [
            vec(sum(MC.library_kernel(library, name, 300.0, 1.0, x, 70.0)[1]; dims = 2)) for x in u
        ])
    end
    MC.kernel_movie(
        centres(edges(names[1])),
        curves,
        150.0 .* u;
        semi_axes_mm = (150.0, 150.0),
        source_to_isocenter_mm = 595.0,
        names,
        unit = "eV per Photon",
    )
end

# ╔═╡ Cell order:
# ╟─9e0038f2-df07-5bc8-b36f-25eae12e74eb
# ╟─6c441e5d-e5e6-59ee-ab46-e7bb118e71b5
# ╠═ddfb77a8-1acd-5fc1-90a3-81b04bd7216e
# ╠═3ac59922-7da3-5b41-8448-c49ea6db6ffa
# ╠═482f53df-95cc-5eff-8b49-9f50f561f1f2
# ╠═d8487463-34bf-5901-8cd4-869baad6d729
# ╠═5e0d4372-98f1-5e7d-aaf0-4275aceb5d04
# ╠═3a5cb03a-bff7-51fe-b9d0-04030865ec7d
# ╠═b42b632b-ed78-52a9-8661-c959957e4f4c
# ╠═10023f1f-dc34-5825-9fe8-618da7e842c5
# ╠═7d3fd247-14e0-5f8c-9ed6-868ba1e749a1
# ╠═b9beeb33-1e85-564b-8c42-f8ad1243ad1c
# ╠═62442d0b-ef4d-5cbf-8d1a-e99984d29c0c
# ╠═a6224573-fec9-5281-8cc4-3620e6868dcc
# ╠═5cfb96aa-3d6a-509a-bc47-89f3c7dafa85
# ╠═bdde2ceb-4db8-572a-82a9-f8fb295ba9e0
# ╠═17d722cd-bfe7-55b7-9543-462bec58e049
# ╠═997fd0c7-f40b-5436-87a1-6b85407c0c61
# ╠═9ae13765-5bf9-5316-9464-18955d2d91df
# ╟─df809b21-81f0-5d9e-971f-942df142a15f
# ╠═f5ff809e-9476-59fa-9718-dd4859116c80
# ╟─0ec9cb9c-ca21-5509-88c6-45802583bb6b
# ╟─af12453d-0101-5c03-94b3-11b34f6c2190
# ╠═dbd8d69d-152a-4f4d-86c7-7327ec91b732
# ╟─99d57830-1c64-4b16-b49b-2d1284468364
# ╟─0b5e921f-2a77-477b-8e46-03f5913de286
# ╟─db274074-f284-4174-9afe-c4571d1875d9
# ╠═3ddaaa30-9111-50c0-9836-f278f92809fa
# ╠═73a026f2-074f-5260-823f-6b36d1a3db31
# ╠═f980cfd3-0d1d-51dd-915c-88ca48712a60
# ╠═f7a2b1b9-2d25-5025-97ff-e9d379d4788a
# ╠═f67c80e6-ec4d-43e1-aaa7-b674a8ee268d
# ╠═b05546de-9cdf-4e60-a955-c04520149d6f
# ╠═56dcfda7-4d44-5201-8424-15fbdc7859cc
# ╠═26def491-0406-41b8-94a9-a816b529c240
# ╠═8a34c98b-99fc-5892-a874-9edad32772de
# ╠═a3a2c951-b97d-5e30-aae2-29f934c02655
# ╟─241b138e-6fce-5b2a-a217-71902cdf0f62
# ╠═f20ef946-92af-51a4-b778-2a29e23e4804
# ╠═6d28368c-4aae-566f-bdfc-140f80a10b98
# ╠═a569223d-d467-56fa-9122-3b32a5ca8d8f
# ╠═3855003e-b0ba-5371-b6a8-dd1c9a31da0e
# ╠═6c7a3173-cca3-5472-9586-44db7ccbdd14
# ╟─3777185c-2648-5803-abbd-12248ba7efc6
# ╟─674b51a1-4b66-5f67-9593-94903a24c841
# ╟─e67c62ed-d243-4525-ba94-b49b4c3a2b5d
# ╠═06281871-fe7c-4cf1-b442-c871693bf24e
# ╟─10db6197-a1f6-43cb-bcbf-7e1f33290858
# ╟─df233fa9-bedc-4605-9a7a-bb0fa36b193d
# ╠═46a9849d-76ec-4238-8d63-8fe8db2118cc
# ╟─8c16e306-3a3a-46b4-bc4a-6d08a6a7bab8
# ╟─0050e067-6aae-5e84-b4eb-1a6248de33ec
# ╠═9c1da4a7-b08d-5601-950d-b06473a0e538
# ╟─e4d90fed-ae00-5719-8d9f-f4ad795e5bf4
# ╟─f30d12f3-dc05-5b43-b022-6454cc112cdd
# ╠═921f3ab8-b2ce-5f87-817b-12f511e52128
