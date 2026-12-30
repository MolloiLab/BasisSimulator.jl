# =============================================================================
# The source's transmission per ray, on the device
# =============================================================================
#
# What the source sends along a ray depends on small factors only: the bowtie's thickness on the
# fan angle (the column) and its obliquity on the cone angle (the row), the heel effect on the row,
# the anti-scatter grid's shadow on the dexel's place in its 4 × 6 cell. The host works out those
# factors; the full table, [cols, rows, energies] (tens of millions of values on a clinical
# detector), is multiplied out on the device.

_on_device(ref, ::Type{T}, x::AbstractArray) where {T} = copyto!(
    similar(ref, T, size(x)...),
    T.(x),
)

"""
    _source_transmission(ref, T, geom, bowtie, heel, energies, n_padded; cell = nothing)

The source transmission of every ray and energy (bowtie × heel effect × `cell`), an array like `ref`
of size `[cols, rows, n_padded]`, zero beyond the last energy; `nothing` without any factor.
`cell[k, l, energy]` is the gain of the dexel `k` columns and `l` rows into its grid cell.
"""
function _source_transmission(
    ref,
    ::Type{T},
    geom::CTGeometry,
    bowtie,
    heel,
    energies,
    n_padded::Integer;
    cell = nothing,
) where {T}
    has_bowtie = bowtie !== nothing && bowtie.name != "none"
    has_bowtie || heel !== nothing || cell !== nothing || return nothing
    E = Float64.(energies)
    n = length(E)
    out = similar(ref, T, geom.n_cols, geom.n_rows, n_padded)
    out .= reshape(_on_device(ref, T, [e <= n for e in 1:n_padded]), 1, 1, :)
    if has_bowtie
        f = _bowtie_factors(bowtie, geom, E)
        μ = _on_device(ref, T, [f.μ zeros(size(f.μ, 1), n_padded - n)])
        _multiply_bowtie!(
            out,
            μ,
            _on_device(ref, T, f.thickness),
            _on_device(ref, T, 1 ./ f.cos_cone),
        )
    end
    if heel !== nothing
        rows = [_heel_factor(heel, geom, E) zeros(geom.n_rows, n_padded - n)]
        out .*= reshape(_on_device(ref, T, rows), 1, geom.n_rows, n_padded)
    end
    cell === nothing ||
        _multiply_cell!(
            out,
            _on_device(ref, T, cat(cell, zeros(4, 6, n_padded - n); dims = 3)),
        )
    return out
end

function _multiply_bowtie!(out, μ, thickness, secant)
    at = CartesianIndices(out)
    n_materials = size(μ, 1)
    _foreachindex(out) do i
        @inbounds begin
            c, r, e = Tuple(at[i])
            μt = zero(eltype(out))
            for m in 1:n_materials
                μt += μ[m, e] * thickness[m, c]
            end
            out[i] *= exp(-μt * secant[r])
        end
    end
    return out
end

function _multiply_cell!(out, gain)
    at = CartesianIndices(out)
    _foreachindex(out) do i
        @inbounds begin
            c, r, e = Tuple(at[i])
            out[i] *= gain[mod1(c, 4), mod1(r, 6), e]
        end
    end
    return out
end

"""
    _air_response(trans, W, n_cols, n_rows, bf = 1)

What each dexel reads in air in every channel, `[cols, rows, channels]`: `Σ_e W[e, channel] ·
trans[col, row, e]` (`trans === nothing` is 1), summed over the `bf × bf` native dexels of `trans`
each of the `n_cols × n_rows` dexels is binned from.
"""
function _air_response(
    trans,
    W::AbstractMatrix{T},
    n_cols,
    n_rows,
    bf::Integer = 1,
) where {T}
    out = similar(W, T, n_cols, n_rows, size(W, 2))
    trans === nothing && return out .= T(bf * bf) .* reshape(sum(W; dims = 1), 1, 1, :)
    at = CartesianIndices(out)
    n = size(W, 1)
    _foreachindex(out) do i
        @inbounds begin
            c, r, b = Tuple(at[i])
            # compensated (Kahan) sum: every reading is divided by this one, so its rounding
            # would be an offset in every line integral
            s = zero(T)
            lost = zero(T)
            for e in 1:n
                w = W[e, b]
                for q in ((r - 1) * bf + 1):(r * bf), p in ((c - 1) * bf + 1):(c * bf)
                    x = w * trans[p, q, e] - lost
                    t = s + x
                    lost = (t - s) - x
                    s = t
                end
            end
            out[i] = s
        end
    end
    return out
end
