# =============================================================================
# The ends of an axial scan along z
# =============================================================================
#
# A cone beam is narrower on the source's side of the patient than on the detector's. Near the first
# and last slices a voxel is therefore outside the beam of the views that pass closest to it, and a
# sum over the views that do see it falls short: by 170 HU at the center and 510 HU near the rim of
# the end slices of a 4 cm beam.
#
# The line a missed view would have measured was measured from the other side of the circle, where the
# voxel lies deeper in the cone. Each view is therefore weighted by its share of its line,
# w / (w + w*), with w the aperture weight of the voxel's detector row and w* that of the opposite
# ray's. Such weights are exact only after the fan is rebinned to parallel rays (wfbp_helical.jl), so
# these voxels, and only these, are reconstructed from the rebinned scan.

"Is a voxel `voxel_z` off the mid-plane, `ρ` from the axis, outside the beam of some view?"
@inline _outside_cone(voxel_z, ρ, SAD, half_beam) = abs(voxel_z) * SAD >
    (SAD - ρ) * half_beam

# Half the beam's height at the isocenter.
_half_beam(::Type{T}, geom::CTGeometry) where {T} = T(geom.n_rows * geom.pixel_row_size / 2)

"""
    _leaves_cone(geom, nz, planes = 1:nz) -> Bool

Whether [`_complete_cone!`](@ref) has voxels to rebuild in the slices `planes` of `nz`: an axial scan
of one full turn with its source circle and its detector in the mid-plane, some of whose views miss a
voxel of those slices.
"""
function _leaves_cone(geom::CTGeometry, nz::Int, planes = 1:nz)
    circle = min(geom.fov[1], geom.fov[2]) / 2
    (is_helical(geom) || geom.n_angles < 2 || circle >= geom.SAD) && return false
    farthest = maximum(k -> abs(k - (nz + 1) / 2) * geom.fov[3] / nz, planes)
    Δβ = geom.angles[2] - geom.angles[1]
    # (every second view of an odd number makes a turn to within half a step)
    return _outside_cone(farthest, circle, geom.SAD, _half_beam(Float64, geom)) &&
        abs(geom.n_angles * Δβ - 2π) < 0.6 * abs(Δβ) &&
        all(iszero, view(geom.source_positions, 3, :)) &&
        all(iszero, view(geom.detector_centers, 3, :))
end

"""
    _complete_cone!(volume, sinogram, rebinned, geom; planes = axes(volume, 3), filtering...) -> volume

Reconstruct the voxels of an axial FDK image that lie outside the beam of some of the views, in the
slices `planes` (see the top of this file). `rebinned` is a buffer of the sinogram's size, and
`filtering` goes to [`filter_sinogram!`](@ref): a filter, or a workspace's kernel for the fan.
Nothing is computed when every view sees every voxel, as in a scan with cone-guard rows.
"""
function _complete_cone!(
    volume::AbstractArray{T, 3},
    sinogram::AbstractArray{T, 3},
    rebinned::AbstractArray{T, 3},
    geom::CTGeometry;
    planes::UnitRange{Int} = 1:size(volume, 3),
    ws_filter_kernel = nothing,
    filtering...,
) where {T <: AbstractFloat}
    nx, ny, nz = size(volume)
    dx, dy, dz = geom.fov ./ size(volume)
    SAD = T(geom.SAD)
    half_beam = _half_beam(T, geom)
    circle = min(geom.fov[1], geom.fov[2]) / 2
    _leaves_cone(geom, nz, planes) || return volume
    Δβ = geom.angles[2] - geom.angles[1]

    _, Δt = _wfbp_rebin!(rebinned, sinogram, geom)
    kernel = ws_filter_kernel === nothing ?
        nothing :
        _parallel_kernel(ws_filter_kernel, geom)
    filter_sinogram!(
        rebinned,
        geom;
        apply_cosine = false,
        ray_spacing = Δt,
        ws_filter_kernel = kernel,
        filtering...,
    )
    kernel === nothing ||
        kernel === ws_filter_kernel ||
        release_backend!(kernel; collect = false)

    nc, nr, nv = Int32.(size(rebinned))
    nxi, nyi = Int32(nx), Int32(ny)
    x0, y0, z0 = T((nx + 1) / 2), T((ny + 1) / 2), T((nz + 1) / 2)
    vx, vy, vz = T(dx), T(dy), T(dz)
    first_plane, last_plane = Int32(first(planes)), Int32(last(planes))
    radius_sq = T(circle)^2
    Δθ, θ0 = T(Δβ), T(geom.angles[1])
    tc, rc = T(nc + 1) / T(2), T(nr + 1) / T(2)
    half_rows = T(nr) / T(2)
    plateau = T(0.7)
    arc = is_arc(geom)
    _foreachindex(volume) do idx
        idx0 = Int32(idx - 1)
        k = idx0 ÷ (nxi * nyi) + Int32(1)
        x = (T(idx0 % nxi + Int32(1)) - x0) * vx
        y = (T((idx0 ÷ nxi) % nyi + Int32(1)) - y0) * vy
        z = (T(k) - z0) * vz
        ρ_sq = x * x + y * y
        if first_plane <= k <= last_plane &&
                ρ_sq <= radius_sq &&
                _outside_cone(z, sqrt(ρ_sq), SAD, half_beam)
            total = zero(T)
            seen = zero(T)
            for j in Int32(1):nv
                θ = T(j - Int32(1)) * Δθ + θ0
                sinθ, cosθ = sincos(θ)
                t = x * cosθ - y * sinθ
                sinγ = t / SAD
                cosγ = sqrt(one(T) - sinγ * sinγ)
                # in-plane distance from this source, and from the opposite one on the same line
                distance = x * sinθ + y * cosθ + SAD * cosγ
                opposite = T(2) * SAD * cosγ - distance
                # the voxel's row over half the detector
                q = z * SAD / (arc ? distance : distance * cosγ) / half_beam
                w = _wq_aperture(q, plateau)
                column = t / Δt + tc
                if w > zero(T) && column >= T(0.5) && column <= T(nc) + T(0.5)
                    row = q * half_rows + rc
                    ca = clamp(unsafe_trunc(Int32, column), Int32(1), nc)
                    ra = clamp(unsafe_trunc(Int32, row), Int32(1), nr)
                    cb, rb = min(ca + Int32(1), nc), min(ra + Int32(1), nr)
                    wc = clamp(column - T(ca), zero(T), one(T))
                    wr = clamp(row - T(ra), zero(T), one(T))
                    value = (one(T) - wr) *
                        fma(wc, rebinned[cb, ra, j], (one(T) - wc) * rebinned[ca, ra, j]) +
                        wr *
                            fma(
                                wc,
                                rebinned[cb, rb, j],
                                (one(T) - wc) * rebinned[ca, rb, j],
                            )
                    share = w / (w + _wq_aperture(q * distance / opposite, plateau))
                    total += share * value
                    seen += share
                end
            end
            # A line outside the beam from both sides is missing, in the corner of the last slices:
            # the mean of the others stands for it. Above the beam nothing is measured.
            volume[idx] = seen > zero(T) ? T(π) * total / seen : zero(T)
        end
    end
    return volume
end

# A workspace's ramp kernel for parallel rays: without the equiangular fan's `(γ/sin γ)²`.
function _parallel_kernel(kernel::AbstractVector{T}, geom::CTGeometry) where {T}
    is_arc(geom) || return kernel
    scale = equiangular_kernel_scale!(ones(T, length(kernel)), geom.pixel_size / geom.SAD)
    parallel = copyto!(similar(kernel), scale)
    return @. parallel = kernel / parallel
end
