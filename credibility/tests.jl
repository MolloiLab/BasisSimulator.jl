# The credibility tests: what BasisSimulator is checked against, how, and what counts as passing.
#
# Each test is one `CredibilityTest`. Its limit is written here before the test is run, with the
# reason for it, and is never changed to make a result pass. `run.jl` runs them all and writes
# `results.toml`; the documentation's Credibility page is built from that file and these texts.
#
# The categories are those of FDA's guidance "Assessing the Credibility of Computational Modeling
# and Simulation in Medical Device Submissions" (2023), Table 2: 1 is code verification, 2 is
# calibration, 3 is bench test validation, 6 is emergent behavior and 7 is model plausibility.

using BasisSimulator
using Statistics: mean, std

const BS = BasisSimulator

"""
One credibility test. `run()` returns `(; value, series)`: the number compared with `limit` (it
passes when `value <= limit`), and the points its figure shows.
"""
Base.@kwdef struct CredibilityTest
    id::String
    title::String
    category::Int
    question::String
    why::String
    how::String
    criterion::String
    limit::Float64
    reason::String
    reference::String
    unit::String
    x_label::String
    y_label::String
    run::Function
end

"""Points for a test's figure: the simulator's `y` and the `expected` value at each `x`."""
series(name, x, y, expected) = (;
    name,
    x = collect(Float64, x),
    y = collect(Float64, y),
    expected = collect(Float64, expected),
)

# ─── Shared parts ───────────────────────────────────────────────────────────────────────────────

const WATER = BS.XA.Materials.water

# The SOMATOM Force's tube and detector, two of its 96 rows, without the bowtie filter.
const SCANNER = BS.EICTScanner(
    BS.SOMATOM_FORCE;
    detector_rows = 2,
    bowtie_filter = :none,
    electronic_noise = 0.0,
    use_lag = false,
)
const RECON = BS.ReconOptions(; matrix_size = (512, 512, 1), fov_cm = 36.0, z_cm = 0.5)

options(; noise = false, seed = 1) = BS.SimOptions(;
    use_noise = noise,
    use_scatter = false,
    use_heel_effect = false,
    use_focal_spot = false,
    seed,
)

"""A water cylinder of `diameter` cm along the rotation axis, on a 0.5 mm grid."""
function water_cylinder(diameter)
    voxel = 0.05
    n = round(Int, 1.1 * diameter / voxel)
    centre = (n + 1) / 2
    mask = [
        UInt8(hypot(i - centre, j - centre) * voxel <= diameter / 2)
        for i in 1:n, j in 1:n, _ in 1:4
    ]
    return BS.Phantom(
        mask,
        Dict{Int, Any}(0 => BS.XA.Materials.air, 1 => WATER),
        (voxel, voxel, voxel),
    )
end

"""The scan of `phantom`: its workspace and its line integrals."""
function scan(phantom; protocol, noise = false, seed = 1, spectrum_override = nothing)
    opts = options(; noise, seed)
    ws = BS.create_workspace(SCANNER, protocol, opts, RECON, phantom; spectrum_override)
    BS.simulate!(ws, phantom, protocol, opts; report_dose = false)
    return ws, Float64.(Array(ws.sinogram))
end

"""
Fan angle of each detector column, in radians. The central ray crosses the detector a quarter
column from its middle (`detector_col_offset`), as on a clinical scanner.
"""
fan_angles(scanner) = [
    (c - (scanner.detector_cols + 1) / 2 - scanner.detector_col_offset) *
        scanner.detector_col_size /
        scanner.source_to_isocenter
    for c in 1:scanner.detector_cols
]

"""Length in cm of each column's ray inside a centred circle of radius `R` cm."""
chords(scanner, R) = [
    2 * sqrt(max(R^2 - (scanner.source_to_isocenter / 10 * sin(γ))^2, 0))
    for γ in fan_angles(scanner)
]

# ─── The tests ──────────────────────────────────────────────────────────────────────────────────

"""NIST XCOM mass attenuation coefficients with coherent scattering, cm²/g."""
const NIST = (
    (
        name = "Water",
        material = BS.XA.Materials.water,
        energies = (30, 40, 50, 60, 80, 100, 150),
        values = (0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707, 0.1505),
    ),
    (
        name = "Aluminum",
        material = BS.XA.Elements.Aluminum,
        energies = (30, 40, 50, 60, 80, 100, 150),
        values = (1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378),
    ),
    (
        name = "Iodine",
        material = BS.XA.Elements.Iodine,
        energies = (30, 40, 50, 60, 80, 100, 150),
        values = (8.561, 22.1, 12.32, 7.579, 3.51, 1.942, 0.6978),
    ),
)

function attenuation_data()
    found = map(NIST) do m
        got = [BS.compute_mass_μ_at_energy(m.material, Float64(E)) for E in m.energies]
        series(m.name, m.energies, got, m.values)
    end
    value = maximum(100 * abs(y / e - 1) for s in found for (y, e) in zip(s.y, s.expected))
    return (; value, series = collect(found))
end

function ray_lengths()
    R = 10.0
    scanner = SCANNER
    truth = chords(scanner, R)
    inner = findall(>(0.6 * 2R), truth)
    errors = map((0.4, 0.2, 0.1)) do voxel
        n = round(Int, 24 / voxel)
        centre = (n + 1) / 2
        fine = ((1:8) .- 4.5) ./ 8
        # each voxel holds the fraction of it inside the circle
        slice = [
            count(
                hypot(i - centre + u, j - centre + v) * voxel <= R
                for u in fine, v in fine
            ) /
                64
            for i in 1:n, j in 1:n
        ]
        geom = BS.CTGeometry(scanner; n_angles = 8, fov_cm = n * voxel, z_cm = 1.0)
        rays = BS.dd_forward_project(repeat(slice, 1, 1, 8), geom)
        got = [mean(rays[c, :, :]) for c in inner]
        rms = 100 * sqrt(mean(abs2, got ./ truth[inner] .- 1))
        (; voxel, rms, got)
    end
    position = [
        scanner.source_to_isocenter / 10 * sin(γ)
        for γ in fan_angles(scanner)[inner]
    ]
    return (;
        value = last(errors).rms,
        series = [
            series("Ray length, 1 mm voxels", position, last(errors).got, truth[inner]),
            series(
                "Error by voxel size",
                [10e.voxel for e in errors],
                [e.rms for e in errors],
                [0, 0, 0],
            ),
        ],
    )
end

function transpose_pair()
    scanner = BS.EICTScanner(
        SCANNER;
        detector_cols = 24,
        detector_rows = 7,
        detector_col_size = 0.8,
    )
    geom = BS.CTGeometry(scanner; n_angles = 9, fov_cm = 8.0, z_cm = 1.4)
    image(k) = [sin(12.9i + 78.2j + 37.7l + k) for i in 1:9, j in 1:9, l in 1:5]
    rays(k) = [
        cos(4.1i + 9.7j + 2.3l + k)
        for i in 1:geom.n_cols, j in 1:geom.n_rows, l in 1:9
    ]
    pairs = map(1:5) do k
        x, y = image(k), rays(k)
        back = zeros(size(x))
        BS.dd_backproject!(back, y, geom)
        sum(BS.dd_forward_project(x, geom) .* y), sum(x .* back)
    end
    value = maximum(abs(a / b - 1) for (a, b) in pairs)
    return (; value, series = [series("Five pairs", 1:5, first.(pairs), last.(pairs))])
end

function polychromatic_rays()
    protocol = BS.CTProtocol(; kVp = 120.0, mAs = 200.0, views = 8)
    R = 15.0
    ws, sinogram = scan(water_cylinder(2R); protocol)
    path = chords(SCANNER, R)
    inner = findall(>(0.6 * 2R), path)
    signal = ws.weights .* ws.m1 # photons at each energy × the detector's signal for one
    μ = [BS.compute_mass_μ_at_energy(WATER, Float64(E)) for E in ws.energies]
    expected = [-log(sum(signal .* exp.(-μ .* L)) / sum(signal)) for L in path[inner]]
    got = [mean(sinogram[c, :, :]) for c in inner]
    return (;
        value = 100 * sqrt(mean(abs2, got ./ expected .- 1)),
        series = [series("30 cm of water at 120 kVp", path[inner], got, expected)],
    )
end

"""Mean CT number of a water cylinder at its centre and near its edge, corrected or not."""
function water_ct_numbers(diameter; corrected)
    protocol = BS.CTProtocol(; kVp = 120.0, mAs = 200.0, views = 1152)
    ws, _ = scan(water_cylinder(diameter); protocol)
    bhc = BS.calibrate_bhc_water(options(), protocol; scanner = SCANNER, geom = ws.geom)
    rays = corrected ? BS.apply_bhc_water(ws.sinogram, bhc) : ws.sinogram
    recon = BS.create_fdk_recon_workspace(rays, ws.geom, RECON.matrix_size)
    μ = Float64.(Array(BS.reconstruct!(recon, rays, ws.geom)))[:, :, 1]
    n = size(μ, 1)
    r = [hypot(i - (n + 1) / 2, j - (n + 1) / 2) * RECON.fov_cm / n for i in 1:n, j in 1:n]
    rings = (0.05:0.1:0.85) .* (diameter / 2)
    width = 0.05 * diameter / 2
    profile = [mean(μ[abs.(r .- ring) .<= width]) for ring in rings]
    scale = corrected ? bhc.μ_water_ref : last(profile)
    return collect(rings), 1000 .* (profile ./ scale .- 1)
end

function water_scale()
    found = map((20.0, 30.0)) do diameter
        r, hu = water_ct_numbers(diameter; corrected = true)
        series("$(round(Int, diameter)) cm of water", r, hu, zero(hu))
    end
    return (; value = maximum(maximum(abs, s.y) for s in found), series = collect(found))
end

function beam_hardening()
    found = map((20.0, 30.0)) do diameter
        r, hu = water_ct_numbers(diameter; corrected = false)
        series("$(round(Int, diameter)) cm of water", r, hu, zero(hu))
    end
    depth = [-first(s.y) for s in found] # how far the centre falls below the edge
    # passes when the centre is darker than the edge, and darker still in the larger cylinder
    return (; value = depth[1] > 0 && depth[2] > depth[1] ? 0.0 : 1.0, series = collect(
        found,
    ))
end

function photon_noise()
    tube = (25.0, 50.0, 100.0, 200.0, 400.0)
    points = map(tube) do mAs
        protocol = BS.CTProtocol(; kVp = 120.0, mAs, views = 180)
        phantom = water_cylinder(20.0)
        ws, clean = scan(phantom; protocol)
        dispersion = Float64.(Array(ws.dispersion))
        _, a = scan(phantom; protocol, noise = true, seed = 1)
        _, b = scan(phantom; protocol, noise = true, seed = 2)
        photons = BS.compute_detector_I0(ws.geom, protocol, sum(ws.weights)) *
            SCANNER.fill_factor_row *
            SCANNER.fill_factor_col
        centre = 457:464
        predicted = mean(
            dispersion[centre, :, :] ./ (photons .* exp.(-clean[centre, :, :])),
        )
        measured = mean(abs2, a[centre, :, :] .- b[centre, :, :]) / 2
        sqrt(measured), sqrt(predicted)
    end
    value = maximum(100 * abs(m / p - 1) for (m, p) in points)
    return (; value, series = [series(
        "Behind 20 cm of water",
        tube,
        first.(points),
        last.(points),
    )])
end

function two_materials()
    phantom = water_cylinder(20.0)
    scans = map((80.0, 140.0)) do kVp
        protocol = BS.CTProtocol(; kVp, mAs = 200.0, views = 8)
        ws, sinogram = scan(phantom; protocol)
        (; sinogram = Float32.(sinogram), basis = BS.spectral_basis(ws, protocol))
    end
    basis = BS.spectral_basis_from_acquisitions(; acquisitions = [s.basis for s in scans])
    out = BS.decompose_nchannel(; channels = [s.sinogram for s in scans], basis)
    path = chords(SCANNER, 10.0)
    inner = findall(>(12.0), path)
    water = Float64.(Array(out.sino_water))
    got = [mean(water[c, :, :]) for c in inner]
    return (;
        value = 100 * sqrt(mean(abs2, got ./ path[inner] .- 1)),
        series = [series("Water found from 80 and 140 kVp", path[inner], got, path[inner])],
    )
end

"""The two scanners with a chosen filter, and their half-value layers in mm of aluminum."""
half_value_layers() = (
    (
        scanner = BS.BRILLIANCE_ICT,
        name = "Philips Brilliance iCT",
        measured = ((80, 6.4), (100, 7.7), (120, 8.8)),
    ),
    (
        scanner = BS.AQUILION_ONE,
        name = "Canon Aquilion ONE",
        measured = ((80, 6.0), (100, 7.4), (120, 8.5)),
    ),
)

function half_value_layer(scanner, kVp)
    kerma(al) = BS.air_kerma_free_in_air(BS.dose_source(
        scanner,
        BS.CTProtocol(;
            kVp,
            mA = 100.0,
            views = 100,
            rotation_time = 0.5,
            collimation_mm = 5.0,
            additional_filters = [("Al", al)],
        ),
    ))
    half = kerma(0.0) / 2
    low, high = 0.0, 30.0
    for _ in 1:40
        middle = (low + high) / 2
        kerma(middle) > half ? (low = middle) : (high = middle)
    end
    return (low + high) / 2
end

function beam_quality()
    found = map(half_value_layers()) do h
        got = [half_value_layer(h.scanner, kVp) for (kVp, _) in h.measured]
        series(h.name, first.(h.measured), got, last.(h.measured))
    end
    value = maximum(maximum(abs, s.y .- s.expected) for s in found)
    return (; value, series = collect(found))
end

const ONE_HU = "One CT number (1 HU) is 0.1% of the attenuation of water, so an error below 0.1% \
    changes a CT number of soft tissue by less than 1 HU."

const TESTS = [
    CredibilityTest(;
        id = "V1",
        title = "Attenuation Data",
        category = 7,
        question = "Does each material absorb X-rays as much as it should?",
        why = "A CT image is a map of how strongly each point absorbs X-rays. If the numbers for \
            water, aluminum or iodine were wrong, every image would be wrong, however good the \
            rest of the simulator is.",
        how = "We ask the simulator for the absorption of three materials at seven X-ray energies \
            and compare each with the table published by the U.S. National Institute of Standards \
            and Technology (NIST).",
        criterion = "Every value within 1% of NIST",
        limit = 1.0,
        reason = "NIST gives the uncertainty of its own tables as about 1 to 2% at these energies.",
        reference = "NIST XCOM and X-Ray Mass Attenuation Coefficients (NISTIR 5632)",
        unit = "%",
        x_label = "X-Ray Energy (keV)",
        y_label = "Mass Attenuation (cm²/g)",
        run = attenuation_data,
    ),
    CredibilityTest(;
        id = "V2",
        title = "Ray Lengths",
        category = 1,
        question = "Does the simulator measure the right distance through an object?",
        why = "Each detector reading depends on how far its ray travels inside the patient. For a \
            circle, that distance is a formula from geometry class, so the right answer is known \
            exactly.",
        how = "We send rays through a circle 20 cm across, built from small square voxels, and \
            compare each distance with the formula. We repeat it with smaller voxels: a correct \
            program must get closer to the formula each time.",
        criterion = "Error at most 0.1% with 1 mm voxels",
        limit = 0.1,
        reason = ONE_HU,
        reference = "Exact chord length of a circle",
        unit = "%",
        x_label = "Distance of the Ray from the Center (cm)",
        y_label = "Length Inside the Circle (cm)",
        run = ray_lengths,
    ),
    CredibilityTest(;
        id = "V3",
        title = "Forward and Back",
        category = 1,
        question = "Is going from the rays back to the image the exact mirror of going from the \
            image to the rays?",
        why = "Iterative reconstruction goes back and forth between the image and the rays many \
            times. If the two directions did not mirror each other, a small error would grow with \
            every pass.",
        how = "Mathematics gives a strict check: multiply and add in the two orders, and the \
            totals must be the same number. We do this for five made-up images and sets of rays.",
        criterion = "The two totals agree to 1 part in 10 billion",
        limit = 1.0e-10,
        reason = "The identity is exact, so only the computer's rounding may remain.",
        reference = "Adjoint (dot-product) identity",
        unit = "",
        x_label = "Pair",
        y_label = "Total",
        run = transpose_pair,
    ),
    CredibilityTest(;
        id = "V4",
        title = "A Real X-Ray Beam in Water",
        category = 1,
        question = "Does a beam with many X-ray energies fade in water as physics says?",
        why = "An X-ray tube makes X-rays of many energies at once. Water stops the weak ones \
            first, so the beam changes as it travels. Getting this right is what separates a CT \
            simulator from a simple shadow calculator.",
        how = "We scan 30 cm of water at 120 kVp without noise. Separately, we add up the \
            Beer–Lambert law over every energy, using the exact ray lengths, and compare the two.",
        criterion = "Error at most 0.1%",
        limit = 0.1,
        reason = ONE_HU,
        reference = "Beer–Lambert law summed over the spectrum",
        unit = "%",
        x_label = "Water Along the Ray (cm)",
        y_label = "Detector Reading (Line Integral)",
        run = polychromatic_rays,
    ),
    CredibilityTest(;
        id = "V5",
        title = "Water Is Zero",
        category = 1,
        question = "Does water measure 0 HU everywhere in the image?",
        why = "The CT scale is defined by water at 0 HU. Every hospital checks this on its \
            scanners, because diagnoses use the numbers.",
        how = "We scan water cylinders 20 and 30 cm across, reconstruct them, and measure the CT \
            number from the center to near the edge.",
        criterion = "Within ±5 HU at every distance from the center",
        limit = 5.0,
        reason = "The American College of Radiology asks for water within ±7 HU, and prefers ±5 HU.",
        reference = "ACR CT Quality Control Manual",
        unit = "HU",
        x_label = "Distance from the Center (cm)",
        y_label = "CT Number (HU)",
        run = water_scale,
    ),
    CredibilityTest(;
        id = "V6",
        title = "Photon Noise",
        category = 1,
        question = "Is the image grain the right size, and does it shrink with dose as it should?",
        why = "X-rays arrive one at a time, like raindrops, so every reading varies a little. \
            Radiation dose is a trade against this noise: a simulator used to study dose must \
            get it right.",
        how = "We scan 20 cm of water twice at five tube currents. The two scans differ only by \
            noise, which we compare with the value predicted from the number of X-rays.",
        criterion = "Within 5% of the prediction at every dose",
        limit = 5.0,
        reason = "With 2,880 readings per point, chance alone moves the measured noise by about \
            1.3%, so 5% is almost four times the chance variation.",
        reference = "Poisson statistics of the detected X-rays",
        unit = "%",
        x_label = "Tube Current–Time Product (mAs)",
        y_label = "Noise of One Reading",
        run = photon_noise,
    ),
    CredibilityTest(;
        id = "V7",
        title = "Two Energies, One Answer",
        category = 1,
        question = "Can two scans at different energies find how much water was there?",
        why = "Spectral CT uses two or more energies to tell materials apart, for example iodine \
            from calcium. The first requirement is to recover a known amount of a known material.",
        how = "We scan 20 cm of water at 80 and at 140 kVp and let the simulator work out the \
            amount of water on each ray. The exact amount is known from geometry.",
        criterion = "Error at most 0.1%",
        limit = 0.1,
        reason = ONE_HU,
        reference = "Exact chord length of a circle",
        unit = "%",
        x_label = "Water Along the Ray (cm)",
        y_label = "Water Found (g/cm²)",
        run = two_materials,
    ),
    CredibilityTest(;
        id = "E1",
        title = "Beam Hardening Appears by Itself",
        category = 6,
        question = "Does a known artifact of real scanners appear without being programmed?",
        why = "In real CT, the middle of a large object looks falsely dark if nothing corrects \
            it, because the beam hardens on the way. Nobody wrote this effect into the simulator. \
            It should follow from the physics.",
        how = "We repeat the water test with the correction switched off, and look for a darker \
            center that gets darker in the larger cylinder.",
        criterion = "The center is darker than the edge, and more so at 30 cm than at 20 cm",
        limit = 0.0,
        reason = "The direction of the effect is known, and its size depends on the scanner.",
        reference = "Beam hardening, a known behavior of CT",
        unit = "yes/no",
        x_label = "Distance from the Center (cm)",
        y_label = "CT Number Relative to the Edge (HU)",
        run = beam_hardening,
    ),
    CredibilityTest(;
        id = "C1",
        title = "Beam Strength of Two Scanners",
        category = 2,
        question = "Do two scanners with unpublished filters have the measured beam?",
        why = "Manufacturers do not publish the metal filter in front of the X-ray tube. For two \
            scanners we chose the filter so that the beam agrees with published measurements. \
            This checks the choice. It is a calibration, which is weaker evidence than a prediction.",
        how = "The half-value layer is the thickness of aluminum that stops half of the beam. We \
            compute it at three tube voltages and compare it with the measurements.",
        criterion = "Within 0.2 mm of aluminum",
        limit = 0.2,
        reason = "About 2 to 3% of the half-value layer.",
        reference = "Trattner et al. 2017 (Philips); Ito et al. 2026 (Canon)",
        unit = "mm Al",
        x_label = "Tube Voltage (kVp)",
        y_label = "Half-Value Layer (mm Al)",
        run = beam_quality,
    ),
]
