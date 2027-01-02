# The first and last slices of a reconstruction.
#
# A water cylinder that goes on along z beyond everything the scan sees looks the same in every
# slice, so every slice of its image must too. At the ends along z that takes care: part of an axial
# scan's views miss the end slices, and a helical scan's rays run on past the requested ones.

using Test
using Statistics
import BasisSimulator as BS

_z_scanner(shape) = BS.EICTScanner(
    source_to_isocenter = 541.0,
    source_to_detector = 949.0,
    detector_rows = 64,
    detector_cols = 96,
    detector_row_size = 1.25,
    detector_col_size = 2.5,
    detector_shape = shape,
)

# its sinogram, and the largest difference of any slice's mean from the middle slice's (HU)
function _long_cylinder(geom; μ = 0.2f0, radius = 9.0)
    n, fov = 144, 24.0
    at(i) = (i - (n + 1) / 2) * fov / n
    disk = [hypot(at(i), at(j)) < radius ? μ : 0.0f0 for i in 1:n, j in 1:n]
    volume = repeat(disk, 1, 1, 8)
    return BS.dd_forward_project(volume, geom; volume_extent = (fov, fov, 60.0))
end
function _slice_error(image, geom; μ = 0.2f0)
    n = size(image, 1)
    at(i) = (i - (n + 1) / 2) * geom.fov[1] / n
    ρ = [hypot(at(i), at(j)) for i in 1:n, j in 1:n]
    middle = image[:, :, cld(end, 2)]
    return maximum(Iterators.product((ρ .< 3, 6 .< ρ .< 8), axes(image, 3))) do (ring, k)
        1000 * abs(mean(image[:, :, k][ring]) - mean(middle[ring])) / μ
    end
end
_z_hir(sinogram, geom, size3; kwargs...) = BS.reconstruct!(
    BS.create_hir_recon_workspace(sinogram, geom, size3; strength = 60, kwargs...),
    sinogram,
    geom,
)

@testset "axial: the end slices of the whole beam ($shape)" for shape in (:arc, :flat)
    # 40 mm of beam, 40 mm of slices: views from one side miss the end slices' rim
    geom = BS.CTGeometry(
        _z_scanner(shape);
        n_angles = 180,
        fov_cm = 20.0,
        z_cm = 4.0,
        n_rows = 32,
    )
    size3 = (64, 64, 16)
    sinogram = _long_cylinder(geom)
    image = BS.fdk_reconstruct(sinogram, geom, size3)
    @test _slice_error(image, geom) < 4
    ws = BS.create_fdk_recon_workspace(sinogram, geom, size3)
    @test BS.reconstruct!(ws, sinogram, geom) ≈ image rtol = 1.0e-4
    @test _slice_error(_z_hir(sinogram, geom, size3), geom) < 4

    # with the cone-guard rows of a collimated scan every view sees every voxel: nothing to add
    guarded = BS.CTGeometry(
        _z_scanner(shape);
        n_angles = 180,
        fov_cm = 20.0,
        z_cm = 4.0,
        collimation_mm = 40.0,
    )
    before = fill(7.0f0, size3)
    data = _long_cylinder(guarded)
    @test BS._complete_cone!(before, data, similar(data), guarded) == fill(7.0f0, size3)
end

@testset "a flat detector's image is as even as a curved one's" begin
    means = map((:arc, :flat)) do shape
        geom = BS.CTGeometry(
            _z_scanner(shape);
            n_angles = 180,
            fov_cm = 20.0,
            z_cm = 1.0,
            n_rows = 32,
        )
        image = BS.fdk_reconstruct(_long_cylinder(geom), geom, (64, 64, 1))[:, :, 1]
        ρ = [hypot(i - 32.5, j - 32.5) * 20 / 64 for i in 1:64, j in 1:64]
        (mean(image[ρ .< 3]), mean(image[6 .< ρ .< 8]))
    end
    for (curved, flat) in zip(means...)
        @test flat ≈ curved rtol = 0.003
    end
end

@testset "helical iterative: the end slices ($shape)" for shape in (:arc, :flat)
    scan(; kwargs...) = BS.CTGeometry(
        _z_scanner(shape);
        n_angles = 120,
        fov_cm = 20.0,
        n_rows = 16,
        pitch = 1.0,
        n_rotations = 3,
        kwargs...,
    )
    # everything the helix covers, a slab inside it, and one thin slice
    for (geom, nz) in ((scan(), 16), (scan(z_cm = 1.0), 4), (scan(z_cm = 0.25), 1))
        sinogram = _long_cylinder(geom)
        size3 = (64, 64, nz)
        fbp = BS.fdk_reconstruct(sinogram, geom, size3)
        hir = _z_hir(sinogram, geom, size3)
        nz == 1 || @test _slice_error(hir, geom) < 4
        inside = 0.15 .< fbp .< 0.25
        @test mean(hir[inside]) ≈ mean(fbp[inside]) rtol = 0.003
    end
end

@testset "helical iterative: rays that leave the model's ends ($shape, $rows rows)" for
    shape in (:arc, :flat), rows in (15, 16)

    geom = BS.CTGeometry(
    _z_scanner(shape);
    n_angles = 48,
    fov_cm = 20.0,
    n_rows = rows,
    pitch = 1.0,
    n_rotations = 3,
)
    kept = BS._drop_truncated_rays!(ones(Float32, geom.n_cols, rows, geom.n_angles), geom)
    radius, top = geom.fov[1] / 2, geom.fov[3] / 2
    # both edges of the row, where the ray enters and leaves the scan circle
    expected = map(CartesianIndices(kept)) do index
    column, row, view = Tuple(index)
    u = (column - BS.column_center(Float64, geom)) * geom.pixel_size / geom.SAD
    cosγ = shape === :arc ? cos(u) : 1 / sqrt(1 + u^2)
    chord = radius^2 - geom.SAD^2 * (1 - cosγ^2)
    chord > 0 || return true
    edges = ((row - (rows + 1) / 2) .+ (-0.5, 0.5)) .* geom.pixel_row_size ./ geom.SAD
    shape === :flat && (edges = edges .* cosγ)
    ends = geom.SAD * cosγ .+ (-sqrt(chord), sqrt(chord))
    all(abs(geom.source_positions[3, view] + e * s) <= top for e in edges, s in ends)
end
    @test count((kept .> 0) .!= expected) <= 1.0e-4 * length(kept)
    @test 0.1 < mean(expected) < 0.9
end

@testset "axial iterative: fewer slices than the beam ($shape)" for shape in (:arc, :flat)
    for (z_cm, nz) in ((1.0, 4), (0.25, 1))
        geom = BS.CTGeometry(
            _z_scanner(shape);
            n_angles = 180,
            fov_cm = 20.0,
            z_cm,
            n_rows = 32,
        )
        sinogram = _long_cylinder(geom)
        fbp = BS.fdk_reconstruct(sinogram, geom, (64, 64, nz))
        hir = _z_hir(sinogram, geom, (64, 64, nz))
        nz == 1 || @test _slice_error(hir, geom) < 4
        ρ = [hypot(i - 32.5, j - 32.5) * 20 / 64 for i in 1:64, j in 1:64]
        for ring in (ρ .< 3, 6 .< ρ .< 8)
            @test mean(hir[:, :, 1][ring]) ≈ mean(fbp[:, :, 1][ring]) rtol = 0.005
        end
    end
end

@testset "axial: an odd number of views, halved" begin
    # a spectral pair is made from every second view: 91 and 90 of 181, half a step off a turn each
    geom = BS.CTGeometry(
        _z_scanner(:arc);
        n_angles = 361,
        fov_cm = 20.0,
        z_cm = 4.0,
        n_rows = 32,
    )
    sinogram = _long_cylinder(geom)
    for views in (1:2:361, 2:2:361)
        half = BS.view_subset(geom, collect(views))
        image = BS.fdk_reconstruct(sinogram[:, :, views], half, (64, 64, 16))
        @test _slice_error(image, half) < 4
    end
end

@testset "a requested range the scan does not cover is reported" begin
    scanner = _z_scanner(:arc)
    @test_logs (:warn, r"along z") BS.CTGeometry(
        scanner;
        n_angles = 90,
        fov_cm = 20.0,
        z_cm = 5.0,
        n_rows = 32,
    )
    helix = (n_angles = 90, fov_cm = 20.0, n_rows = 16, pitch = 1.0, n_rotations = 3)
    @test_logs (:warn, r"along z") BS.CTGeometry(scanner; z_cm = 6.0, helix...)
    @test_logs BS.CTGeometry(scanner; helix...)
    @test_logs BS.CTGeometry(scanner; n_angles = 90, fov_cm = 20.0, z_cm = 0.5, n_rows = 1)
    # at twice the beam per turn some lines are never measured
    @test_logs (:warn, r"along z") BS.CTGeometry(scanner; z_cm = 1.0, helix..., pitch = 2.0)
end
