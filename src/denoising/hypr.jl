# Generalized HYPR-LR for spectral CT, in the projection and the image domain.
#
# HYPR-LR (Leng et al. 2011) estimates each energy image as a low-noise composite times the
# locally pooled ratio of the image to the composite. Written as a local-likelihood estimate it
# has four parts — the composite, the quantity pooled (its complement), the weights and the local
# model — and here each follows from the measurement:
#
#   - projection domain: the composite is each ray's total count T_i, the complement its split
#     p_ik across the K channels. For independent Poisson channels the likelihood factorizes
#     exactly into Poisson(T) × Multinomial(split | T), so the totals are ancillary for the split
#     and weights computed from them, exp(-(T_i - T_j)² / 2(T_i + T_j)), do not bias it. The split
#     is fitted locally linear in (column, view) within each detector row — rows are never mixed —
#     and each ray keeps its own total: ŷ_ik = T_i p̂_ik. Its job is the O(1/N) bias of the
#     per-ray decomposition, which only the counts can reach.
#   - image domain: on the reconstructed basis pair (a, c), the composite is the minimum-noise VMI
#     M at E* = argmin gᵀΣg, Σ the pair's noise covariance measured from the odd/even half-view
#     reconstructions; the complement I⊥ = a − βM is the iodine component whose noise is
#     uncorrelated with M. M, the conventional image of the acquisition, is kept as reconstructed;
#     I⊥, which carries only spectral information, is pooled within its slice with Gaussian
#     likelihood weights on M at M's local noise, over a window selected by an unbiased estimate of
#     its risk; and the pair is recombined. Neither instance ever pools across detector rows or
#     slices: on an object that does not change along z that would be a thicker slice.
#
# Nothing in either instance is a smoothing parameter: the weights' scales are measured from the
# acquisition, and the image-domain window is selected from it. The window extents and spatial
# profiles can also be specified the way an FBP apodization is — `HYPRKernel(window, profile)` with
# `BoxProfile`, `TriangleProfile` or `CustomProfile(control_x, control_y)`, the counterpart of
# `CustomFilter`.
#
# The odd and even views of an acquisition stay independent through the whole chain — the
# projection-domain instance pools views of one parity — so the image-domain instance can measure
# the noise of what it receives from their difference.
#
# The kernels are `AK.foreachindex` bodies, so the same code runs on CPU, CUDA, Metal, ROCm and
# oneAPI arrays. Ported from MolloiLab/basis-spectral-denoising (`notebooks/denoising_results.jl`).

# =============================================================================
# Window profiles and kernels
# =============================================================================

"""
Spatial profile of a HYPR-LR window: the weight a neighbour receives as a function of its
distance from the centre, as a fraction `x ∈ [0, 1]` of one step past the window's half-width
(so the outermost neighbours keep a nonzero weight). Separable along each window axis.
"""
abstract type HYPRProfile end

"""Uniform weights — Leng's HYPR-LR."""
struct BoxProfile <: HYPRProfile end

"""Weights falling linearly to zero one step past the window's edge."""
struct TriangleProfile <: HYPRProfile end

"""
    CustomProfile(control_x, control_y)

Piecewise-linear window profile through control points, exactly as [`CustomFilter`](@ref)
specifies an FBP apodization over frequency: `control_x` runs from 0 (the centre) to 1 (one step
past the window's edge), `control_y` is the weight there.

# Example
```julia
p = CustomProfile((0.0, 0.5, 1.0), (1.0, 0.8, 0.2))
k = HYPRKernel((5, 5), p)
```
"""
struct CustomProfile{N} <: HYPRProfile
    control_x::NTuple{N, Float64}
    control_y::NTuple{N, Float64}
    function CustomProfile{N}(
        control_x::NTuple{N, Float64},
        control_y::NTuple{N, Float64},
    ) where {N}
        N >= 1 || throw(ArgumentError("a profile needs at least one control point"))
        issorted(control_x) ||
            throw(ArgumentError("control_x must be increasing, got $(control_x)"))
        all(>=(0), control_y) ||
            throw(ArgumentError("control_y must be non-negative, got $(control_y)"))
        new{N}(control_x, control_y)
    end
end
CustomProfile(
    control_x::NTuple{N, Real},
    control_y::NTuple{N, Real},
) where {N} = CustomProfile{N}(Float64.(control_x), Float64.(control_y))

control_points(::BoxProfile) = ((0.0, 1.0), (1.0, 1.0))
control_points(::TriangleProfile) = ((0.0, 1.0), (1.0, 0.0))
control_points(p::CustomProfile) = (p.control_x, p.control_y)

"""
    profile_weight(profile, x) -> Float64

The profile's weight at fractional distance `x ∈ [0, 1]`.
"""
function profile_weight(p::HYPRProfile, x::Real)
    xs, ys = control_points(p)
    x <= xs[1] && return ys[1]
    for i in 1:(length(xs) - 1)
        x <= xs[i + 1] && return ys[i] +
            (x - xs[i]) / (xs[i + 1] - xs[i]) * (ys[i + 1] - ys[i])
    end
    return ys[end]
end

"""
    profile_weights(profile, n) -> Vector{Float64}

The 1-D weights of a width-`n` (odd) window.
"""
function profile_weights(p::HYPRProfile, n::Integer)
    h = n ÷ 2
    return [profile_weight(p, abs(d) / (h + 1)) for d in -h:h]
end

"""
    HYPRKernel(window, profile = BoxProfile(); guided = true, linear = true)

A generalized HYPR-LR kernel: the window extent in odd widths — `(columns, views)` within a
detector row in the projection domain, `(x, y, 1)` within a slice in the image domain; its spatial profile ([`HYPRProfile`](@ref)),
separable along each axis; whether each weight is also multiplied by the likelihood that the
neighbour's composite shares the centre's (`guided`); and whether the complement is fitted locally
linear (`linear`) or locally constant — HYPR-LR's pooled ratio. The local linear fit is available
in the projection domain; image-domain kernels are locally constant.

`HYPRKernel((7, 7); guided = false, linear = false)` is Leng's HYPR-LR in the counts.
"""
struct HYPRKernel{D, P <: HYPRProfile}
    window::NTuple{D, Int}
    profile::P
    guided::Bool
    linear::Bool
end
function HYPRKernel(
    window::NTuple{D, Integer},
    profile::HYPRProfile = BoxProfile();
    guided::Bool = true,
    linear::Bool = D == 2,
) where {D}
    D in (2, 3) ||
        throw(ArgumentError("a window has 2 (projection) or 3 (image) axes, got $(D)"))
    all(w -> w >= 1 && isodd(w), window) ||
        throw(ArgumentError("window widths must be odd and positive, got $(window)"))
    D == 3 &&
        linear &&
        throw(ArgumentError(
            "image-domain kernels are locally constant; pass linear = false",
        ))
    return HYPRKernel{D, typeof(profile)}(Int.(window), profile, guided, linear)
end

function Base.show(io::IO, k::HYPRKernel)
    print(io, "HYPRKernel(", join(k.window, " × "))
    k.profile isa BoxProfile || print(io, ", ", k.profile)
    k.guided || print(io, ", unguided")
    k.linear && print(io, ", local linear")
    print(io, ")")
end

# =============================================================================
# The two instances and the chain's denoiser
# =============================================================================

"""
    ProjectionHYPR(; kernel = HYPRKernel((3, 3)), dispersion = :measured, view_stride = 2)

The projection-domain instance: count-domain generalized HYPR-LR within each detector row
([`hypr_lr`](@ref)). `dispersion` is `:measured` — read off the acquisition's own air rays by
[`estimate_dispersion`](@ref) — or a vector of `K` variance-to-mean ratios. `view_stride = 2` pools
views of one parity (the kernel's view neighbours are two views apart), so that the odd and even
halves of the acquisition stay independent: the image-domain instance measures the noise of the
chain from their difference, which pooling adjacent views would correlate and understate.
"""
struct ProjectionHYPR{Kr <: HYPRKernel{2}, Dp}
    kernel::Kr
    dispersion::Dp
    view_stride::Int
end
function ProjectionHYPR(;
    kernel::HYPRKernel{2} = HYPRKernel((3, 3)),
    dispersion = :measured,
    view_stride::Integer = 2,
)
    dispersion === :measured ||
        dispersion isa AbstractVector{<:Real} ||
        throw(ArgumentError("dispersion must be :measured or a vector, got $(dispersion)"))
    view_stride in (1, 2) ||
        throw(ArgumentError("view_stride must be 1 or 2, got $(view_stride)"))
    return ProjectionHYPR(kernel, dispersion, Int(view_stride))
end

"""
    ImageHYPR(; candidates = (3, 5, 7, 11, 15, 21, 31, 41), noise_window = 15)

The image-domain instance on the reconstructed basis pair ([`image_hypr`](@ref)). The composite, the
minimum-noise VMI, is kept as reconstructed; the complement is pooled within its slice — adjacent
slices are never averaged, which on an object that does not change along z would be a thicker slice —
over the width among `candidates` with the least estimated full-data risk. `noise_window` is the width
of the neighbourhood over which the composite's local noise, the scale of every weight, is measured
from the half-view difference (225 samples at 15: about 5 % precision).
"""
struct ImageHYPR{N}
    candidates::NTuple{N, Int}
    noise_window::Int
end
function ImageHYPR(; candidates = (3, 5, 7, 11, 15, 21, 31, 41), noise_window::Integer = 15)
    all(w -> w >= 1 && isodd(w), candidates) ||
        throw(ArgumentError("candidate widths must be odd and positive, got $(candidates)"))
    noise_window >= 3 && isodd(noise_window) ||
        throw(ArgumentError("noise_window must be odd and at least 3, got $(noise_window)"))
    return ImageHYPR(Tuple(Int.(candidates)), Int(noise_window))
end

"""
    SpectralHYPR(; projection = ProjectionHYPR(), image = ImageHYPR())

The spectral chain's denoiser for [`vmi_pipeline`](@ref): the projection-domain instance on the
counts before the decomposition, and the image-domain instance on the basis pair after FDK. Pass
`nothing` for either to run the other alone.

The published configuration is `vmi_pipeline(; …, denoiser = SpectralHYPR())`.
"""
struct SpectralHYPR{P <: Union{Nothing, ProjectionHYPR}, I <: Union{Nothing, ImageHYPR}}
    projection::P
    image::I
end
SpectralHYPR(; projection = ProjectionHYPR(), image = ImageHYPR()) = SpectralHYPR(
    projection,
    image,
)

# A Float32 copy of `x` on the backend: a host array goes there, any other already is there.
function _to_backend_copy(to_backend, x::AbstractArray)
    AK.get_backend(x) isa AK.CPU || return Float32.(x)
    host = x isa Array{Float32} ? x : Float32.(x)
    y = to_backend(host)
    return y === x ? copy(x) : y # `to_backend` can be `identity`
end

# =============================================================================
# Projection domain
# =============================================================================

"""
    hypr_lr(channels, I0; kernel = HYPRKernel((3, 3)), dispersion = ones(K), view_stride = 1,
            to_backend = identity) -> Vector{Array{Float32,3}}

Count-domain generalized HYPR-LR within each detector row: each ray keeps its own total count,
and its split across the `K` channels is the `kernel`'s pooled split of its neighbourhood,
`ŷ_ik = T_i p̂_ik`. Returns the `K` denoised log-transmission sinograms. Rows are never mixed, so
they go to the backend a few at a time.

The counts are Poisson-equivalent, `N_k = I0_k e^{-h_k} / D_k`, with totals `T`. The pooled split is
the kernel-weighted pooled ratio when the kernel is locally constant (HYPR-LR), or the intercept of
the weighted least-squares fit of the neighbours' splits `N_jk / T_j` on `(1, Δc, Δv)` with weights
`w_ij T_j` when it is locally linear, which removes the bias an asymmetric window would otherwise put
into the pooled ratio. Fractions are floored at 1e-6 and sum to one. Columns are clamped at the
detector edges; views wrap around a full rotation, and `view_stride = 2` takes the view neighbours two
views apart, within one parity.

- `channels`: `K` corrected log-transmission sinograms `(n_col, n_row, n_view)`.
- `I0`: `(nc, nr, K)` air counts; `nc`, `nr` may be 1 when every ray shares one value.
- `dispersion`: each channel's variance-to-mean ratio ([`estimate_dispersion`](@ref)); 1 for
  photon counting.
"""
function hypr_lr(
    channels::AbstractVector,
    I0::AbstractArray{<:Real, 3};
    kernel::HYPRKernel{2} = HYPRKernel((3, 3)),
    dispersion = ones(length(channels)),
    view_stride::Integer = 1,
    to_backend = identity,
)
    K = length(channels)
    I0 = _host(I0)
    K == size(I0, 3) == length(dispersion) ||
        throw(DimensionMismatch(
            "$(K) channels, $(size(I0, 3)) air channels, $(length(dispersion)) dispersions",
        ))
    nc, nr, nv = size(first(channels))
    a = kernel.window[1] ÷ 2
    b = min(kernel.window[2] ÷ 2, (nv - 1) ÷ (2 * Int(view_stride)))
    wc = to_backend(Float32.(profile_weights(kernel.profile, 2a + 1)))
    wv = to_backend(Float32.(profile_weights(kernel.profile, 2b + 1)))
    out = [Array{Float32, 3}(undef, nc, nr, nv) for _ in 1:K]
    rows_per_tile = clamp(_HYPR_TILE_RAYS ÷ (nc * nv), 1, nr)
    try
        for rows in tile_ranges(nr, rows_per_tile)
            air = Array{Float32}(undef, nc, length(rows), 1, K)
            for k in 1:K
                air[:, :, 1, k] .= view(I0, :, size(I0, 2) == 1 ? (1:1) : rows, k) ./
                    Float32(dispersion[k])
            end
            aird = to_backend(air)
            whole = length(rows) == nr
            n = nc * length(rows) * nv
            h = similar(aird, nc, length(rows), nv, K)
            for k in 1:K
                c = channels[k]
                source = whole && c isa Array{Float32} ?
                    c :
                    Float32.(Array(view(c, :, rows, :)))
                copyto!(h, (k - 1) * n + 1, source, 1, n)
            end
            N = @. aird * exp(-h)
            T = dropdims(sum(N; dims = 4); dims = 4)
            try
                _pooled_split_log!(
                    h,
                    N,
                    T,
                    aird,
                    wc,
                    wv,
                    a,
                    b,
                    Int(view_stride),
                    kernel.guided,
                    Val(kernel.linear),
                    Val(K),
                )
                for k in 1:K
                    target = whole ? out[k] : Array{Float32}(undef, nc, length(rows), nv)
                    copyto!(target, 1, h, (k - 1) * n + 1, n)
                    whole || (out[k][:, rows, :] .= target)
                end
            finally
                release_backend!((aird, h, N, T); collect = false)
            end
        end
    finally
        release_backend!((wc, wv); collect = false)
    end
    return out
end

# Rays per tile of `hypr_lr`: a tile holds `2K + 1` values for each of them.
const _HYPR_TILE_RAYS = 2^25

# Every ray's `-log(T p̂_k / air_k)` into `h`: one walk of the window accumulates the moments of the
# totals and of every channel, then the 3 × 3 system (locally linear) or the ratio gives the split.
function _pooled_split_log!(
    h,
    N,
    T,
    air,
    wc,
    wv,
    a,
    b,
    vs,
    guided,
    ::Val{linear},
    ::Val{K},
) where {linear, K}
    nc, nr, nv = size(T)
    n = nc * nr * nv
    # views wrap around a full rotation; with a stride of 2 only an even number of views keeps
    # each parity closed under the wrap, otherwise views are clamped at the ends
    wrap = vs == 1 || iseven(nv)
    _foreachindex(T) do idx
        i = (idx - 1) % nc + 1
        r = ((idx - 1) ÷ nc) % nr + 1
        j = (idx - 1) ÷ (nc * nr) + 1
        Ti = T[idx]
        z = 0.0f0
        m00 = m10 = m01 = m20 = m11 = m02 = z
        b0 = ntuple(_ -> z, Val(K))
        b1 = b0
        b2 = b0
        for dj in -b:b
            jv = j + vs * dj
            (wrap || 1 <= jv <= nv) || continue
            jj = mod(jv - 1, nv) + 1
            y = Float32(vs * dj)
            for ii in max(1, i - a):min(nc, i + a)
                at = ii + (r - 1) * nc + (jj - 1) * nc * nr
                Tj = T[at]
                w = wc[ii - i + a + 1] * wv[dj + b + 1]
                if guided
                    d = Ti - Tj
                    w *= exp(-d * d / (2.0f0 * max(Ti + Tj, 1.0f0)))
                end
                x = Float32(ii - i)
                wT = w * Tj
                m00 += wT
                weight = w # assigned once, so the closure does not box it
                q = ntuple(k -> weight * N[at + (k - 1) * n], Val(K))
                b0 = map(+, b0, q)
                if linear
                    m10 += wT * x
                    m01 += wT * y
                    m20 += wT * x * x
                    m11 += wT * x * y
                    m02 += wT * y * y
                    b1 = map((s, v) -> s + v * x, b1, q)
                    b2 = map((s, v) -> s + v * y, b2, q)
                end
            end
        end
        s = 1.0f0 / max(m00, 1.0f-30)
        p = map(v -> v * s, b0)
        if linear
            # Cramer's rule on the 3 × 3 moment system over its first moment; its intercept is
            # the pooled split
            x1, y1, xx, xy, yy = m10 * s, m01 * s, m20 * s, m11 * s, m02 * s
            c00 = xx * yy - xy * xy
            c10 = x1 * yy - xy * y1
            c01 = x1 * xy - xx * y1
            F = c00 - x1 * c10 + y1 * c01
            # where nearly all the weight is on the ray itself (an edge of the object) there is no
            # slope to fit, and the products below would leave Float32's range
            if m00 > 0 && xx * yy > 1.0f-20 && abs(F) > 1.0f-6 * xx * yy
                g = 1.0f0 / F
                p = map(p, b1, b2) do v0, v1, v2
                    (
                        v0 * c00 -
                            x1 * (v1 * s * yy - xy * v2 * s) +
                            y1 * (v1 * s * xy - xx * v2 * s)
                    ) *
                        g
                end
            end
        end
        p = map(v -> max(v, 1.0f-6), p)
        t = Ti / sum(p)
        for k in 1:K
            # a count that the log can take, far below any count a detector reports
            count = max(p[k] * t, 1.0f-6)
            h[idx + (k - 1) * n] = -log(count / air[i + (r - 1) * nc + (k - 1) * nc * nr])
        end
    end
    return h
end

"""
    estimate_dispersion(channels, I0; max_attenuation = 0.05) -> Vector{Float64}

`D_k`, the variance-to-mean ratio of each channel's photon-equivalent counts, read off the
acquisition's air rays: the (column, row) positions whose attenuation, averaged over the rotation, is
below `max_attenuation` (95 % transmission; a centimetre of water attenuates by 0.2), which miss the
object in every view. At such a ray the expected signal is the same, or changes only slowly, from view
to view, while its noise is independent from view to view, so half the mean square difference of
successive views is the noise variance, free of the ray's residual attenuation (the air of a phantom's
volume, a bowtie edge) and of any structure that changes slowly with the view. Each air ray gives one
estimate; `D_k` is their median, which a few rays grazing the object cannot move. 1.0, with a
warning, when the acquisition has no air ray; a photon-counting acquisition should return values
near one.
"""
function estimate_dispersion(
    channels::AbstractVector,
    I0::AbstractArray{<:Real, 3};
    max_attenuation::Real = 0.05,
)
    n_col, n_row, n_view = size(first(channels))
    n_view >= 3 ||
        throw(ArgumentError("the dispersion needs at least 3 views, got $(n_view)"))
    air = _host(I0)
    col(i) = size(air, 1) == 1 ? 1 : i
    row(r) = size(air, 2) == 1 ? 1 : r
    return map(eachindex(channels)) do k
        channel = _host(channels[k])
        # one value per detector row and column, NaN where the ray meets the object
        ratio = fill(NaN, n_col, n_row)
        Threads.@threads for r in 1:n_row
            _air_dispersion!(
                view(ratio, :, r),
                view(channel, :, r, :),
                max_attenuation,
            ) do i
                Float64(air[col(i), row(r), k])
            end
        end
        D = filter(!isnan, vec(ratio))
        if isempty(D)
            @warn "estimate_dispersion: channel $(k) has no air ray (no ray below $(max_attenuation) attenuation); using 1.0"
            return 1.0
        end
        median(D)
    end
end

# `x` itself when it is in the host's memory, else a copy there.
_host(x::AbstractArray) = AK.get_backend(x) isa AK.CPU ? x : Array(x)

# The variance-to-mean ratio of the counts of every air ray of one detector row `h (n_col, n_view)`,
# walked view by view, as it lies in memory.
function _air_dispersion!(air, ratio, h, max_attenuation)
    n_col, n_view = size(h)
    attenuation, total, square, last = (zeros(n_col) for _ in 1:4)
    for j in 1:n_view, i in 1:n_col
        a = Float64(h[i, j])
        t = exp(-a)
        attenuation[i] += a
        total[i] += t
        j > 1 && (square[i] += (t - last[i])^2)
        last[i] = t
    end
    for i in 1:n_col
        attenuation[i] / n_view < max_attenuation || continue
        m = total[i] / n_view
        v = square[i] / (2 * (n_view - 1))
        m > 0 && v > 0 && (ratio[i] = air(i) * v / m)
    end
    return ratio
end

# =============================================================================
# Image domain
# =============================================================================

"""
    guided_pool(X, G, σ, kernel; to_backend = identity) -> Array{Float32,3}

The local estimate of `X` at every voxel over `kernel`'s in-plane window `(x, y, 1)`, within the
voxel's slice: each neighbour weighted by the kernel's spatial profile and, if `kernel.guided`, by
the Gaussian likelihood that its guide value equals the voxel's, `exp(-(G_i - G_j)² / 2(σ_i² + σ_j²))`,
with `σ` the guide's noise, a map the size of `X`. Slices are never pooled: on an object that does not
change along z that would be a thicker slice.
"""
function guided_pool(
    X::AbstractArray{<:Real, 3},
    G::AbstractArray{<:Real, 3},
    σ::AbstractArray{<:Real, 3},
    kernel::HYPRKernel{3};
    to_backend = identity,
)
    size(X) == size(G) == size(σ) ||
        throw(DimensionMismatch(
            "X $(size(X)), guide $(size(G)) and noise map $(size(σ)) differ",
        ))
    kernel.window[3] == 1 ||
        throw(ArgumentError(
            "image-domain windows are (x, y, 1): pooling adjacent slices makes a thicker slice, got $(kernel.window)",
        ))
    Xd, Gd, σd = map(x -> _to_backend_copy(to_backend, x), (X, G, σ))
    out = nothing
    try
        out = _guided_pool(Xd, Gd, σd, kernel)
        return out isa Array ? out : Array(out)
    finally
        release_backend!((Xd, Gd, σd, out); collect = false)
    end
end

# `guided_pool` of arrays that are already on the backend.
function _guided_pool(X, G, σ, kernel::HYPRKernel{3})
    nx, ny = size(X, 1), size(X, 2)
    a, b = kernel.window[1] ÷ 2, kernel.window[2] ÷ 2
    wx = copyto!(similar(X, 2a + 1), Float32.(profile_weights(kernel.profile, 2a + 1)))
    wy = copyto!(similar(X, 2b + 1), Float32.(profile_weights(kernel.profile, 2b + 1)))
    out = similar(X)
    guided = kernel.guided
    _foreachindex(out) do idx
        i = (idx - 1) % nx + 1
        j = ((idx - 1) ÷ nx) % ny + 1
        Gi = G[idx]
        vi = σ[idx]^2
        s = 0.0f0
        sw = 0.0f0
        for jj in max(1, j - b):min(ny, j + b), ii in max(1, i - a):min(nx, i + a)
            at = idx + (ii - i) + (jj - j) * nx
            w = wx[ii - i + a + 1] * wy[jj - j + b + 1]
            if guided
                d = Gi - G[at]
                w *= exp(-d * d / (2.0f0 * max(vi + σ[at]^2, 1.0f-30)))
            end
            s += w * X[at]
            sw += w
        end
        out[idx] = sw > 0 ? s / sw : X[idx]
    end
    release_backend!((wx, wy); collect = false)
    return out
end

# The estimated risk of every candidate width (`image_hypr`), summed over the slices' reconstruction
# circles: `Σ (S P₁ − P₂)² − (S δ)²`, `S` the uniform guided pool over the width. The windows are
# nested, so one walk outwards from the voxel, ring by ring, gives every candidate's pool.
function _pool_risks(P1, P2, δ, G, σ, halves::NTuple{C, Int}) where {C}
    nx, ny, nz = size(P1)
    n = nx * ny
    slices = clamp(
        2^25 ÷ (n * C),
        1,
        nz,
    ) # per tile, which holds one value per voxel and candidate
    e = similar(P1, nx, ny, slices, C)
    risks = zeros(Float64, C)
    for zs in tile_ranges(nz, slices)
        z0 = first(zs) - 1
        stride = n * slices
        _foreachindex(view(P1, :, :, zs)) do idx
            i = (idx - 1) % nx + 1
            j = ((idx - 1) ÷ nx) % ny + 1
            here = idx + z0 * n
            inside = hypot(i - (nx + 1) / 2.0f0, j - (ny + 1) / 2.0f0) < 0.45f0 * nx
            Gi = G[here]
            vi = σ[here]^2
            s1 = 0.0f0
            sδ = 0.0f0
            sw = 0.0f0
            done = -1 # the half-width already walked
            for c in 1:C
                h = halves[c]
                if inside
                    for dj in -h:h
                        1 <= j + dj <= ny || continue
                        di = -h
                        while di <= h
                            # the square already walked is stepped over
                            if abs(dj) <= done && di == -done
                                di = done + 1
                                continue
                            end
                            if 1 <= i + di <= nx
                                at = here + di + dj * nx
                                d = Gi - G[at]
                                w = exp(-d * d / (2.0f0 * max(vi + σ[at]^2, 1.0f-30)))
                                s1 += w * P1[at]
                                sδ += w * δ[at]
                                sw += w
                            end
                            di += 1
                        end
                    end
                    done = h
                end
                e[idx + (c - 1) * stride] = inside ?
                    (s1 / sw - P2[here])^2 - (sδ / sw)^2 :
                    0.0f0
            end
        end
        for c in 1:C
            risks[c] += sum(view(e, :, :, 1:length(zs), c))
        end
    end
    release_backend!(e; collect = false)
    return risks
end

"""
    local_noise(d, width) -> the noise map, on `d`'s backend

The local noise of an image from its half-view difference `d` (half the odd-view minus the
even-view reconstruction, whose noise is the full reconstruction's): the root mean square of `d`
over the `width × width` neighbourhood of every voxel, within its slice. FDK noise is not
stationary — it is highest where the rays are most attenuated — so the weights of the image-domain
instance take it voxel by voxel; one value per slice would make the noisiest voxels look like
structure to the weights, and leave them unpooled.
"""
function local_noise(d::AbstractArray{<:Real, 3}, width::Integer)
    isodd(width) || throw(ArgumentError("width must be odd, got $(width)"))
    nx, ny = size(d, 1), size(d, 2)
    h = Int(width) ÷ 2
    rows, out = similar(d, float(eltype(d))), similar(d, float(eltype(d)))
    _foreachindex(rows) do idx
        i = (idx - 1) % nx + 1
        s = zero(eltype(rows))
        for ii in max(1, i - h):min(nx, i + h)
            s += d[idx + ii - i]^2
        end
        rows[idx] = s / (min(nx, i + h) - max(1, i - h) + 1)
    end
    _foreachindex(out) do idx
        j = ((idx - 1) ÷ nx) % ny + 1
        s = zero(eltype(out))
        for jj in max(1, j - h):min(ny, j + h)
            s += rows[idx + (jj - j) * nx]
        end
        out[idx] = sqrt(s / (min(ny, j + h) - max(1, j - h) + 1))
    end
    release_backend!(rows; collect = false)
    return out
end

"""
    PairFilter(composite, complement)
    PairFilter(; composite, complement)

The FDK windows of a spectral reconstruction, on the pair of images whose noise is uncorrelated:
the composite `M`, the minimum-noise VMI, and its complement `I⊥` ([`spectral_pair`](@ref)). The
water and iodine images are the wrong pair to filter differently: their noise is strongly
anti-correlated, a VMI near the minimum-noise energy is quiet because that noise cancels, and it
cancels only at the frequencies where both were filtered alike — two windows there leave a shelf
of uncancelled noise in every VMI. On the uncorrelated pair the windows may differ freely: the
composite's sets the resolution and noise texture at `E*`, the complement's how the resolution
changes away from it, and every VMI of the acquisition comes from the same two reconstructions.
"""
struct PairFilter{A, B}
    composite::A
    complement::B
end
PairFilter(; composite, complement) = PairFilter(composite, complement)

_composite_filter(f) = f isa PairFilter ? f.composite : f
_complement_filter(f) = f isa PairFilter ? f.complement : f

"""
    view_subset(geom, idx) -> CTGeometry

The geometry of the projection views `idx` of an acquisition.
"""
function view_subset(g::CTGeometry, idx::AbstractVector{<:Integer})
    sub(M) = size(M, 1) == g.n_angles ? M[idx, :] : M[:, idx]
    return CTGeometry(
        g.SAD,
        g.SDD,
        length(idx),
        g.n_rows,
        g.n_cols,
        g.pixel_size,
        g.pixel_row_size,
        g.angles[idx],
        sub(g.source_positions),
        sub(g.detector_centers),
        sub(g.detector_u),
        sub(g.detector_v),
        g.fov,
        g.pitch,
        g.table_feed,
        g.detector_shape,
        g.column_offset,
    )
end

_reconstruction_circle(nx, ny) = [
    hypot(i - (nx + 1) / 2, j - (ny + 1) / 2) < 0.45nx
    for i in 1:nx, j in 1:ny
]

"""
    spectral_pair(sino_water, sino_iodine, geom, matrix_size; filter = SoftFilter(),
                  basis = nothing, composite_energy = nothing, antialias = true,
                  n_rows = geom.n_rows, to_backend = identity, energies = 40:140) -> NamedTuple

FDK of a decomposed basis pair (g/cm², as [`vmi_pipeline`](@ref) returns them) and of its odd- and
even-view halves, whose difference measures the noise of everything downstream:

- the pair's noise covariance `Σ` from half the halves' difference inside the reconstruction
  circle, both basis images reconstructed with the composite's window;
- the minimum-noise energy `E* = argmin gᵀΣg` over `energies`, `g = (μ_I, μ_W) / μ_W`,
  `f = (μ_I(E*), μ_W(E*))`, the composite `M = f₁ a + f₂ c` and the complement `I⊥ = a − βM`,
  `β = (Σf)₁ / fᵀΣf`, the iodine component whose noise is uncorrelated with `M`;
- with a [`PairFilter`](@ref), `M` reconstructed from its own sinogram `f₁ p_a + f₂ p_c` with the
  composite's window and `I⊥` from `p_a − β(f₁ p_a + f₂ p_c)` with the complement's, and the pair
  recovered, `a = I⊥ + βM`, `c = (M − f₁ a) / f₂`; with one window, FDK of each basis image;
- then the minimum-noise composite of the reconstructed pair itself, `E*`, `f` and `β` from the
  noise of its halves: what ACNR and the image-domain instance act on.

`composite_energy` fixes the composite's energy instead of measuring it; `β` is still measured from
the pair's halves at that energy. Where the noise of the VMIs hardly changes with energy near its
minimum, the measured argmin is itself noise and moves between acquisitions of one scanner and
protocol; its energy is a property of the scanner and protocol, measured once.

`basis = (Estar = …, β = …)` fixes the pair the windows act on instead of measuring it: a
noise-free acquisition has no noise to measure it from, and is reconstructed exactly as its
noisy counterpart. The composite of the result is still measured from the result (for a noise-free
acquisition, from its aliasing alone, which nothing downstream uses).

Returns `(water, iodine, halves, Estar, f, β, Σ, basis)`: the reconstructed pair, the `(water,
iodine)` pairs of the odd and even views reconstructed alike, the minimum-noise composite of the
pair and its noise covariance `Σ`, and `basis`, the `(Estar, β)` the windows acted on.
"""
function spectral_pair(
    sino_water::AbstractArray{<:Real, 3},
    sino_iodine::AbstractArray{<:Real, 3},
    geom::CTGeometry,
    matrix_size;
    kwargs...,
)
    pair = _spectral_pair(sino_water, sino_iodine, geom, matrix_size; kwargs...)
    host(p) = (water = Array(p.water), iodine = Array(p.iodine))
    try
        return merge(pair, host(pair), (halves = map(host, pair.halves),))
    finally
        release_backend!(_pair_images(pair); collect = false)
    end
end

_pair_images(pair) = (pair.water, pair.iodine, pair.halves)

# `spectral_pair` with its images left on the backend, as the image-domain steps take them.
function _spectral_pair(
    sino_water,
    sino_iodine,
    geom,
    matrix_size;
    filter = SoftFilter(),
    basis = nothing,
    composite_energy = nothing,
    antialias::Bool = true,
    n_rows::Integer = geom.n_rows,
    to_backend = identity,
    energies = 40.0:1.0:140.0,
)
    size(sino_water) == size(sino_iodine) ||
        throw(DimensionMismatch(
            "water $(size(sino_water)) and iodine $(size(sino_iodine)) differ",
        ))
    nv = size(sino_water, 3)
    nv >= 4 ||
        throw(ArgumentError(
            "the half-view noise estimate needs at least 4 views, got $(nv)",
        ))
    # FDK of the sinogram `c·water + a·iodine` of the views `h`
    rec(a, c, h, g, window) = _fdk_image(
        _combined_sinogram(a, sino_iodine, c, sino_water, h, to_backend),
        g,
        matrix_size,
        window,
        n_rows,
        antialias,
    )
    wM, wP = _composite_filter(filter), _complement_filter(filter)
    halves_idx = (1:2:nv, 2:2:nv)
    geoms = map(h -> view_subset(geom, collect(h)), halves_idx)
    inside = _reconstruction_circle(matrix_size[1], matrix_size[2])
    # the noise covariance of a pair from half its halves' difference, inside the circle
    function covariance(h1, h2)
        dI, dW = map((:iodine, :water)) do m
            x, y = h1[m], h2[m]
            d = @. (x - y) / 2
            host = Array(d)
            release_backend!(d; collect = false)
            reduce(vcat, [Float64.(s[inside]) for s in eachslice(host; dims = 3)])
        end
        return [var(dI) cov(dI, dW); cov(dI, dW) var(dW)]
    end
    μI(E) = compute_mass_μ_at_energy(XA.Elements.Iodine, Float64(E))
    μW(E) = compute_mass_μ_at_energy(XA.Materials.water, Float64(E))
    minimum_noise(Σ) = Float64(energies[argmin([
        let g = [μI(E), μW(E)] ./ μW(E)
            g' * Σ * g
        end
        for E in energies
    ])])

    # Both basis images of each half with the composite's window: the result itself with one
    # window, and what the pair of a `PairFilter` is measured from when `basis` does not fix it.
    two_windows = filter isa PairFilter
    plain = two_windows && basis !== nothing ?
        nothing :
        [
            (water = rec(0, 1, h, g, wM), iodine = rec(1, 0, h, g, wM))
            for (h, g) in zip(halves_idx, geoms)
        ]
    Estar, β = if basis === nothing
        Σ = covariance(plain...)
        E = minimum_noise(Σ)
        fE = [μI(E), μW(E)]
        (E, (Σ * fE)[1] / (fE' * Σ * fE))
    else
        (Float64(basis.Estar), Float64(basis.β))
    end
    f = [μI(Estar), μW(Estar)]
    function pair(h, g)
        two_windows || return (water = rec(0, 1, h, g, wM), iodine = rec(1, 0, h, g, wM))
        M = rec(f[1], f[2], h, g, wM)
        P = rec(1 - β * f[1], -β * f[2], h, g, wP)
        f1, f2, b = Float32(f[1]), Float32(f[2]), Float32(β)
        @. P = P + b * M
        @. M = (M - f1 * P) / f2
        return (water = M, iodine = P)
    end
    halves = two_windows ? [pair(h, g) for (h, g) in zip(halves_idx, geoms)] : plain
    two_windows && plain !== nothing && release_backend!(plain; collect = false)
    # A circular FDK is linear in the views: without the angular filter, which acts on all of them
    # together, the full reconstruction is the views' weighted mean of the halves. A helical one and
    # the end slices of a whole beam are not: they interpolate between neighbouring views.
    antialiased() = antialias &&
        !all(
            ==(1.0),
            angular_antialias_response(; n_views = nv, matrix_nx = matrix_size[1]),
        )
    full = if is_helical(geom) || _leaves_cone(geom, matrix_size[3]) || antialiased()
        pair(1:nv, geom)
    else
        a1, a2 = Float32.(length.(halves_idx) ./ nv)
        map((x, y) -> (@. a1 * x + a2 * y), halves...)
    end
    # the composite of the pair as reconstructed: its own minimum-noise energy, from its halves
    Σp = covariance(halves...)
    Ep = composite_energy !== nothing ? Float64(composite_energy) : minimum_noise(Σp)
    fp = [μI(Ep), μW(Ep)]
    return (
        water = full.water,
        iodine = full.iodine,
        halves = halves,
        Estar = Ep,
        f = fp,
        β = (Σp * fp)[1] / (fp' * Σp * fp),
        Σ = Σp,
        basis = (Estar = Estar, β = β),
    )
end

# `a·x + b·y` of the views `h` of two sinograms, on the backend.
function _combined_sinogram(a, x, b, y, h, to_backend)
    everything = h isa Colon || h == axes(x, 3)
    at(s) = _to_backend_copy(to_backend, everything ? s : Float32.(view(s, :, :, h)))
    iszero(b) && isone(a) && return at(x)
    iszero(a) && isone(b) && return at(y)
    out, other = at(x), at(y)
    af, bf = Float32(a), Float32(b)
    @. out = af * out + bf * other
    release_backend!(other; collect = false)
    return out
end

"""
    acnr_complement!(pair; hp_sigma_px = 1.5, window = 4, passes = 4, beta_max = 20) -> pair

Anti-correlated noise reduction (Kalender 1988, [`apply_acnr_kalender!`](@ref)) acting only on what
it is for: the anti-correlated part of the pair. The Kalender correction is applied to the pair and
the composite then restored — `a = I⊥′ + βM`, `c = (M − f₁ a) / f₂`, with `I⊥′` the complement of
the corrected pair and `M` the composite before it — so the minimum-noise image, which carries no
anti-correlated noise, is unchanged by construction; left to itself the per-pixel regression also
moves the composite, and adds noise at the energies where the VMIs are quietest. Applied alike to
the odd- and even-view halves of `pair` ([`spectral_pair`](@ref)), so that the noise downstream
steps measure is the noise of what they receive.
"""
function acnr_complement!(
    pair;
    hp_sigma_px::Real = 1.5,
    window::Integer = 4,
    passes::Integer = 4,
    beta_max::Real = 20.0,
)
    f, β = Float32.(pair.f), Float32(pair.β)
    for p in (pair, pair.halves...)
        M = @. f[1] * p.iodine + f[2] * p.water
        apply_acnr_kalender!(
            p.water,
            p.iodine;
            hp_sigma_px = hp_sigma_px,
            window = window,
            passes = passes,
            beta_max = beta_max,
        )
        # the corrected pair's complement, with the composite put back
        @. p.iodine = p.iodine - β * (f[1] * p.iodine + f[2] * p.water) + β * M
        @. p.water = (M - f[1] * p.iodine) / f[2]
        release_backend!(M; collect = false)
    end
    return pair
end

"""
    image_hypr(pair; image = ImageHYPR(), to_backend = identity) -> NamedTuple

The image-domain instance on a reconstructed pair ([`spectral_pair`](@ref), after ACNR when the chain
uses it), slice by slice — adjacent slices are never pooled:

- the composite `M = f₁ a + f₂ c` at the pair's `E*`, kept as reconstructed; its local noise `σ_M`
  from the half-view difference ([`local_noise`](@ref));
- the complement `I⊥ = a − βM` with the pair's `β`, measured by [`spectral_pair`](@ref) before any
  step that changes the pair, so that its noise is uncorrelated with `M`'s (ACNR's correction,
  [`acnr_complement!`](@ref), leaves the complement correlated with the composite; re-measuring `β`
  after it would fold part of the composite, its edges included, into the pooled complement);
- `I⊥` pooled with weights from `M`, `exp(-(M_i − M_j)² / 2(σ_i² + σ_j²))`: the complement carries
  only spectral information, which changes where the material does, and there the composite does
  too. Its window is the candidate width with the least estimated full-data risk: the weights come
  from `M`, whose noise is uncorrelated with `I⊥`'s, so the pool is a linear smoother `S` of `I⊥`,
  and with `I⊥₁, I⊥₂` the halves' complements and `δ = (I⊥₁ − I⊥₂) / 2` — the full reconstruction's
  noise — `E‖S I⊥₁ − I⊥₂‖² − E‖S δ‖² = ‖(S − 1) I⊥‖² + tr(S C Sᵀ) + const`, bias² plus variance of
  the full-data estimate (`C` the complement's noise covariance), summed inside the reconstruction
  circle. The halves must be independent, which the projection-domain instance keeps
  ([`ProjectionHYPR`](@ref)'s `view_stride`);
- the pair recombined, `a = Î⊥ + βM`, `c = (M − f₁ a) / f₂`.

Returns `(water, iodine, Estar, β, window, risks, σM)`, `window` the complement's width and `risks`
each candidate's estimated risk relative to the smallest's.
"""
function image_hypr(pair::NamedTuple; image::ImageHYPR = ImageHYPR(), to_backend = identity)
    f, β = Float32.(pair.f), Float32(pair.β)
    device(p) = (
        _to_backend_copy(to_backend, p.iodine),
        _to_backend_copy(to_backend, p.water),
    )
    # the composite and the complement of a pair, its arrays reused
    function split!((a, c))
        @. c = f[1] * a + f[2] * c
        @. a = a - β * c
        return (M = c, P = a)
    end
    full, h1, h2 = map(split! ∘ device, (pair, pair.halves...))
    try
        # half the halves' difference: the noise of the full reconstruction
        dM = @. h1.M = (h1.M - h2.M) / 2
        σM = local_noise(dM, image.noise_window)
        δ = @. h2.M = (h1.P - h2.P) / 2
        order = sortperm(collect(image.candidates)) # the walk goes outwards
        r = similar(order, Float64)
        r[order] = _pool_risks(
            h1.P,
            h2.P,
            δ,
            full.M,
            σM,
            Tuple(image.candidates[c] ÷ 2 for c in order)
        )
        window = image.candidates[argmin(r)]
        pooled = _guided_pool(
            full.P,
            full.M,
            σM,
            HYPRKernel((window, window, 1); linear = false),
        )
        @. pooled = pooled + β * full.M
        @. full.M = (full.M - f[1] * pooled) / f[2]
        result = (
            water = Array(full.M),
            iodine = Array(pooled),
            Estar = pair.Estar,
            β = pair.β,
            window = window,
            risks = collect(zip(image.candidates, r ./ first(r))),
            σM = Array(σM),
        )
        release_backend!((σM, pooled); collect = false)
        return result
    finally
        release_backend!((full, h1, h2); collect = false)
    end
end
export HYPRProfile, BoxProfile, TriangleProfile, CustomProfile, HYPRKernel
export ProjectionHYPR, ImageHYPR, SpectralHYPR, PairFilter
export hypr_lr,
    estimate_dispersion,
    guided_pool,
    local_noise,
    spectral_pair,
    acnr_complement!,
    image_hypr
