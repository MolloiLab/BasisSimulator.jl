# =============================================================================
# Pulse pile-up of a photon-counting dexel
# =============================================================================
#
# The pile-up model fitted in BasisMonteCarlo notebook 03 (section 10) to the count loss of two
# clinical NAEOTOM Alphas (Li et al. 2025, Med Phys 52:e70045), re-implemented from its saved
# inputs (`pcct_native_table().pileup`): each photon makes `pulses_per_photon` pulses in a dexel
# (charge sharing gives a dexel pulses from its neighbours' photons too) with heights
# `heights[E, h]`; every pulse is a first-order CR-RC shape of FWHM `shaper_fwhm_ns`; pulses that
# overlap add; one retriggering comparator per threshold counts every peak of the summed signal
# above its threshold at least `dead_time_ns` after its own last count. Each dexel piles up on its
# own: a 2 × 2 binned pixel is the digital sum of four counters, each at a quarter of its rate.
# =============================================================================

using Random

const _PILEUP_MATRIX_CACHE = Dict{UInt64, Matrix{Float64}}()
const _PILEUP_MATRIX_LOCK = ReentrantLock()

# A first-order CR-RC pulse of unit height: (x/τ)·e^{1 − x/τ}, whose FWHM is 2.4464 τ.
const _CRRC_FWHM_PER_TAU = 2.446386
@inline _crrc(x::Float64, τ::Float64) = x <= 0 ? 0.0 : (x / τ) * exp(1 - x / τ)

"""
    compute_mc_pileup_matrix(thresholds_keV, spectrum_weights, energies, count_rate,
                             dead_time_ns; n_pulses = 200_000, seed = 42) -> Matrix

The pile-up of one dexel at `count_rate` incident photons per second, as the migration matrix of
its energy bins: `S[i, j]`, the counts recorded in bin `i` per count of bin `j` at zero rate. A
pulse train of `n_pulses` pulses from the spectrum (`spectrum_weights` on `energies`) runs
through the shaper and one retriggering comparator per threshold with dead time
`dead_time_ns`; each count is charged to the bin of the pulse that dominates its peak. Columns
sum to less than one: piled-up pulses are lost, or counted in a higher bin. Memoised per
argument set ([`empty_pileup_cache!`](@ref)).
"""
function compute_mc_pileup_matrix(
    thresholds_keV::AbstractVector{<:Real},
    spectrum_weights::AbstractVector{<:Real},
    energies::AbstractVector{<:Real},
    count_rate::Real,
    dead_time_ns::Real;
    n_pulses::Integer = 200_000,
    seed::Integer = 42,
)
    key = hash((
        Float64.(thresholds_keV),
        Float64.(spectrum_weights),
        Float64.(energies),
        Float64(count_rate),
        Float64(dead_time_ns),
        n_pulses,
        seed,
    ))
    cached = lock(() -> get(_PILEUP_MATRIX_CACHE, key, nothing), _PILEUP_MATRIX_LOCK)
    cached === nothing || return copy(cached)

    pu = pcct_native_table().pileup
    thr = Float64.(thresholds_keV)
    nb = length(thr)
    w = _table_weights(pu.energies, energies, spectrum_weights)
    # pulses per photon, per height bin
    H = vec(sum(w .* pu.heights; dims = 1))
    per_photon = sum(H)
    rate_ns = Float64(count_rate) * per_photon * 1.0e-9 # pulses per ns
    S = Matrix{Float64}(I, nb, nb)
    if rate_ns > 0 && per_photon > 0
        S = _comparator_migration(
            thr,
            H ./ per_photon,
            pu.edges,
            rate_ns,
            Float64(dead_time_ns),
            pu.shaper_fwhm_ns / _CRRC_FWHM_PER_TAU,
            Int(n_pulses),
            MersenneTwister(seed),
        )
    end
    lock(() -> (_PILEUP_MATRIX_CACHE[key] = copy(S)), _PILEUP_MATRIX_LOCK)
    return S
end

# The signal's two sums (`_comparator_migration`) with a pulse of height `h` that arrived `y` ago.
@inline function _add_pulse(a, b, h, y, τ)
    e = h * exp(-y / τ)
    return a + e, b + y * e
end

# The two sums a time `y` later, no pulse arriving or leaving.
@inline function _decay(a, b, y, τ)
    e = exp(-y / τ)
    return a * e, (b + a * y) * e
end

# The largest of the pulses `first:last` at time `x` (0 if none is within reach).
function _dominant_pulse(t, h, first, last, x, reach, τ)
    best, dom = -1.0, 0
    for k in last:-1:first
        x - t[k] > reach && break
        t[k] > x && continue
        c = h[k] * _crrc(x - t[k], τ)
        c >= best && (best = c; dom = k)
    end
    return dom
end

# The peaks of the summed signal of the pulses that arrive at the sorted times `t` with heights `h`,
# sampled every τ/16: their times, their heights and the largest pulse under each.
function _signal_peaks(t, h, τ)
    reach = 10τ # a pulse is spent after 10 τ
    dt = τ / 16
    d = exp(-dt / τ)
    peaks_t, peaks_s, peaks_pulse = Float64[], Float64[], Int[]
    n = length(t)
    i = 1
    while i <= n
        # the cluster of overlapping pulses
        j = i
        while j < n && t[j + 1] - t[j] < reach
            j += 1
        end
        # an isolated pulse peaks at its height, τ after it
        if j == i
            push!(peaks_t, t[i] + τ)
            push!(peaks_s, h[i])
            push!(peaks_pulse, i)
            i += 1
            continue
        end
        # The summed signal at the samples x = t[i] + m dt. With a = Σ h e^{−(x − t)/τ} and
        # b = Σ h (x − t) e^{−(x − t)/τ} over the pulses within reach it is (e/τ) b, and one step
        # takes (a, b) to (a d, (b + a dt) d), d = e^{−dt/τ}.
        lo, next = i, i # the pulses within reach are lo:(next - 1)
        a, b, m = 0.0, 0.0, 0
        s_prev2, s_prev = -Inf, -Inf
        x, x_end = t[i], t[j] + reach
        while x <= x_end
            while next <= j && t[next] <= x
                a, b = _add_pulse(a, b, h[next], x - t[next], τ)
                next += 1
            end
            while lo < next && x - t[lo] > reach
                a, b = _add_pulse(a, b, -h[lo], x - t[lo], τ)
                lo += 1
            end
            s = b * ℯ / τ
            if s_prev > s_prev2 && s_prev >= s && s_prev > 0
                push!(peaks_t, x - dt)
                push!(peaks_s, s_prev)
                push!(peaks_pulse, _dominant_pulse(t, h, i, next - 1, x - dt, reach, τ))
            end
            falling = s < s_prev && b > a * τ
            s_prev2, s_prev = s_prev, s
            if falling
                # it falls until a pulse arrives or leaves: go to the last sample before that
                next > j && lo >= next && break
                event = next <= j ? min(t[next], t[lo] + reach) : t[lo] + reach
                skip = floor(Int, (event - x) / dt) - 1
                if skip > 1
                    a, b = _decay(a, b, skip * dt, τ)
                    m += skip
                    s_prev2, s_prev = Inf, b * ℯ / τ
                end
            end
            a, b = (a * d, (b + a * dt) * d)
            m += 1
            x = t[i] + m * dt
        end
        i = j + 1
    end
    return peaks_t, peaks_s, peaks_pulse
end

# The pulse train: arrival times, heights and their bins; the summed signal's peaks, each
# charged to its dominant pulse; one comparator per threshold.
function _comparator_migration(thr, p_height, edges, rate_ns, dead_ns, τ, n, rng)
    nb = length(thr)
    cdf = cumsum(p_height)
    centres = (edges[1:(end - 1)] .+ edges[2:end]) ./ 2
    t = cumsum(randexp(rng, n) ./ rate_ns)
    h = [
        centres[min(searchsortedfirst(cdf, rand(rng) * cdf[end]), length(centres))]
        for _ in 1:n
    ]
    bin_of(x) = searchsortedlast(thr, x) # 0 below the lowest threshold
    truth = zeros(nb)
    for x in h
        b = bin_of(x)
        b > 0 && (truth[b] += 1)
    end

    peaks_t, peaks_s, peaks_pulse = _signal_peaks(t, h, τ)
    peaks_bin = [bin_of(h[k]) for k in peaks_pulse]

    C = zeros(nb, nb) # counts at comparator k, by bin
    for k in 1:nb
        last = -Inf
        for (x, s, b) in zip(peaks_t, peaks_s, peaks_bin)
            (s > thr[k] && x - last >= dead_ns) || continue
            last = x
            b > 0 && (C[k, b] += 1)
        end
    end
    S = zeros(nb, nb)
    for j in 1:nb
        truth[j] > 0 || (S[j, j] = 1; continue)
        for i in 1:nb
            S[i, j] = (C[i, j] - (i < nb ? C[i + 1, j] : 0.0)) / truth[j]
        end
    end
    return S
end

"""
    counted_per_photon(thresholds_keV, spectrum_weights, energies) -> Float64

The pulses a dexel counts (above its lowest threshold) per photon of the spectrum at zero rate,
from the pile-up model's pulse heights: the factor between a dexel's counted rate and the photon
rate [`compute_mc_pileup_matrix`](@ref) takes.
"""
function counted_per_photon(thresholds_keV, spectrum_weights, energies)
    pu = pcct_native_table().pileup
    w = _table_weights(pu.energies, energies, spectrum_weights)
    H = vec(sum(w .* pu.heights; dims = 1)) ./ sum(w)
    centres = (pu.edges[1:(end - 1)] .+ pu.edges[2:end]) ./ 2
    return sum(H[centres .>= minimum(thresholds_keV)])
end

# The mean bin (1 … nb) of a dexel's counts: the hardness index of its spectrum.
@inline function _mean_bin(n::NTuple{NB, T}) where {NB, T}
    tot = sum(n)
    return tot > 0 ? sum(ntuple(b -> T(b) * n[b], Val(NB))) / tot : one(T)
end

# The family's spectra: the source spectrum through 0, 1, 2, 4, 8, 16 and 32 cm of water. A
# dexel's spectrum (the bowtie's and the patient's hardening) is placed in it by its mean bin.
const PILEUP_HARDENING_CM = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

# The family's counted-rate step in units of rate × dead time (2e6 counts per second at the
# NAEOTOM Alpha's 27 ns): the same absolute rates in every workspace of a detector, so a calibration
# at another tube current sees the same pile-up. A family needing more than 64 rates (a toy protocol
# far beyond a scanner's rates) spreads 64 over its range instead.
const PILEUP_RATE_STEP_TAU = 0.054
const PILEUP_MAX_RATES = 64

"""
    pileup_family(thresholds_keV, spectrum_weights, energies, rate_max, dead_time_ns)
        -> (; S, rates, hardness)

The pile-up of one dexel as a function of its counted rate and its spectrum: the migration
matrices of [`compute_mc_pileup_matrix`](@ref), `S[:, :, k, m]`, at counted rates `rates[k]` (counts per
second per dexel above the lowest threshold, evenly spaced from 0 to `rate_max` by 0.054 / τ —
2e6 at the NAEOTOM Alpha's 27 ns — the same absolute rates in every workspace of a detector) and at the spectrum hardened through `PILEUP_HARDENING_CM[m]` of water,
whose mean bin is `hardness[m]`. Every matrix draws the same pulse train (one seed, common random
numbers), so the family is smooth in both. A dexel takes the matrix bilinear in its counted rate and
its mean bin. With one threshold the spectrum cannot be told apart, and the family has the source
spectrum only (twice, so that it still has two hardness nodes).
"""
function pileup_family(
    thresholds_keV,
    spectrum_weights,
    energies,
    rate_max::Real,
    dead_time_ns::Real,
)
    thr = Float64.(thresholds_keV)
    nb = length(thr)
    e = Float64.(energies)
    w0 = Float64.(spectrum_weights) ./ sum(spectrum_weights)
    μ = [
        ustrip(u"cm^-1", XA.linear_attenuation_coeff(XA.Materials.water, x * u"keV"))
        for x in e
    ]
    cms = nb > 1 ? collect(PILEUP_HARDENING_CM) : [0.0, 0.0]
    spectra = map(cms) do t
        w = w0 .* exp.(.-μ .* t)
        w ./ sum(w)
    end
    step = max(
        PILEUP_RATE_STEP_TAU / (Float64(dead_time_ns) * 1.0e-9),
        Float64(rate_max) / (PILEUP_MAX_RATES - 1),
    )
    K = max(2, ceil(Int, Float64(rate_max) / step) + 1)
    rates = collect(0:(K - 1)) .* step
    # the mean bin of each spectrum at zero rate, from the pulse heights the matrices count
    pu = pcct_native_table().pileup
    centres = (pu.edges[1:(end - 1)] .+ pu.edges[2:end]) ./ 2
    hardness = map(spectra) do w
        H = vec(sum(_table_weights(pu.energies, e, w) .* pu.heights; dims = 1))
        counts = [
            sum(H[
                (centres .>= thr[b]) .&
                    (b < nb ? centres .< thr[b + 1] : trues(length(centres))),
            ])
            for b in 1:nb
        ]
        sum((1:nb) .* counts) / sum(counts)
    end
    nb == 1 && (hardness = [1.0, 2.0])
    per_photon = [counted_per_photon(thr, w, e) for w in spectra]
    S = zeros(nb, nb, K, length(spectra))
    jobs = [(k, m) for k in 1:K for m in eachindex(spectra)]
    Threads.@threads for (k, m) in jobs
        S[:, :, k, m] = k == 1 ?
            Matrix{Float64}(I, nb, nb) :
            compute_mc_pileup_matrix(
                thr,
                spectra[m],
                e,
                rates[k] / per_photon[m],
                dead_time_ns;
                seed = 42,
            )
    end
    return (; S, rates, hardness)
end

"Forget every memoised pile-up migration matrix (see [`compute_mc_pileup_matrix`](@ref))."
empty_pileup_cache!() = lock(
    () -> (empty!(_PILEUP_MATRIX_CACHE); nothing),
    _PILEUP_MATRIX_LOCK,
)

export compute_mc_pileup_matrix, empty_pileup_cache!, pileup_family, counted_per_photon
