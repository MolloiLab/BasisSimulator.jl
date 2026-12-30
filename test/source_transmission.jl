# The source's transmission (bowtie × heel effect × grid cell) multiplied out on the device, against
# the host's full tables, and the bricks the projector reads the phantom from.

@testset "source transmission on the device" begin
    scanner = BS.PCCTScanner(BS.NAEOTOM_ALPHA; detector_cols = 120, detector_rows = 12)
    geom = BS.CTGeometry(scanner; n_angles = 4, fov_cm = 30.0, z_cm = 0.4)
    energies = Float32.(25:5:140)
    n, padded = length(energies), 32
    ref = to_gpu(zeros(Float32, 1))
    bowtie = BS.resolve_bowtie_filter(:large_body)
    heel = BS.default_heel_effect(; anode_angle_deg = 8.0)
    cell = BS.pcct_position_gain(energies)
    host = BS.compute_bowtie_attenuation_spectral(bowtie, geom, Float64.(energies)) .*
        BS.compute_heel_spectral(heel, geom, Float64.(energies)) .*
        [
            cell[mod1(c, 4), mod1(r, 6), e]
            for c in 1:geom.n_cols, r in 1:geom.n_rows, e in 1:n
        ]
    device = BS._source_transmission(
        ref,
        Float32,
        geom,
        bowtie,
        heel,
        energies,
        padded;
        cell,
    )
    table = Array(device)
    @test size(table) == (geom.n_cols, geom.n_rows, padded)
    @test table[:, :, 1:n] ≈ host rtol = 1.0e-6
    @test maximum(abs.(table[:, :, 1:n] .- host) ./ host) < 1.0e-5
    @test all(iszero, table[:, :, (n + 1):end])
    @test BS._source_transmission(
        ref,
        Float32,
        geom,
        nothing,
        nothing,
        energies,
        padded,
    ) ===
        nothing

    # the air response, at the table's resolution and binned 2 × 2
    W = rand(MersenneTwister(1), Float32, padded, 3)
    sums = [
        sum(W[e, b] * host[c, r, e] for e in 1:n)
        for c in 1:geom.n_cols, r in 1:geom.n_rows, b in 1:3
    ]
    air = Array(BS._air_response(device, to_gpu(W), geom.n_cols, geom.n_rows))
    @test air ≈ sums rtol = 1.0e-5
    # every reading is divided by it: the sum adds no rounding of its own to the table's
    exact = [
        sum(Float64(W[e, b]) * Float64(table[c, r, e]) for e in 1:padded)
        for c in 1:geom.n_cols, r in 1:geom.n_rows, b in 1:3
    ]
    @test maximum(abs.(air ./ exact .- 1)) < 1.5e-7
    binned = [
        sum(sums[(2c - 1):(2c), (2r - 1):(2r), b])
        for c in 1:(geom.n_cols ÷ 2), r in 1:(geom.n_rows ÷ 2), b in 1:3
    ]
    half = (geom.n_cols ÷ 2, geom.n_rows ÷ 2)
    @test Array(BS._air_response(device, to_gpu(W), half..., 2)) ≈ binned rtol = 1.0e-5
    open_beam = Array(BS._air_response(nothing, to_gpu(W), 5, 4, 2))
    @test open_beam ≈ repeat(4 .* reshape(sum(W; dims = 1), 1, 1, 3); outer = (5, 4, 1))
end

@testset "4 × 4 × 4 bricks hold every voxel once" begin
    mask = rand(
        MersenneTwister(2),
        UInt8(1):UInt8(200),
        9,
        6,
        5,
    ) # no side is a multiple of 4
    bricks = Array(BS._bricks(to_gpu(mask)))
    nbx, nby = BS._bricks_along(9), BS._bricks_along(6)
    at(i, j, k) = BS._brick_index(Int32(i), Int32(j), Int32(k), nbx, nbx * nby)
    @test all(bricks[at(Tuple(I)...)] == mask[I] for I in CartesianIndices(mask))
    @test allunique(at(Tuple(I)...) for I in CartesianIndices(mask))
    @test count(!iszero, bricks) == length(mask)
end
