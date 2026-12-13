module NeuralEstimatorsFFTWExt

using NeuralEstimators
using FFTW
using LinearAlgebra: mul!
import NeuralEstimators: variogram

variogram(Z::AbstractMatrix; n_bins::Int = 20, maxlag = 0.5) = vec(variogram(reshape(Z, size(Z, 1), size(Z, 2), 1); n_bins, maxlag))

function variogram(Z::AbstractArray{<:Real, 3}; n_bins::Int = 20, maxlag = 0.5)
    (0 < maxlag <= 1) || throw(ArgumentError("maxlag must be in (0, 1]"))
    nx, ny, K = size(Z)
    T = float(eltype(Z))
    px = nextpow(2, 2nx - 1)
    py = nextpow(2, 2ny - 1)
    idxs, bins, counts = _variogram_lagmap(nx, ny, px, py, n_bins, maxlag)

    # Transforms of a single zero-padded field, planned once and shared by all tasks: executing
    # an FFTW plan on new arrays is thread safe. NB each plan uses one thread, since the fields
    # themselves are processed in parallel
    M = zeros(T, px, py)
    @inbounds M[1:nx, 1:ny] .= one(T)
    forward = FFTW.plan_rfft(M, 1:2; num_threads = 1)
    FM = forward * M
    backward = FFTW.plan_brfft(similar(FM), px, 1:2; num_threads = 1)

    # The fields are split into one chunk per thread, and each task writes only its own columns
    sums = zeros(T, n_bins, K)
    chunks = Iterators.partition(1:K, max(1, cld(K, Threads.nthreads())))
    tasks = [Threads.@spawn _variogram_sums!(sums, Z, ks, forward, backward, FM, idxs, bins) for ks in chunks]
    foreach(wait, tasks)
    sums ./ (2 .* counts .* (px * py)) # NB brfft is unnormalised
end

# Accumulates, for the fields ks, the sum of squared differences at each lag into its distance bin.
# For a zero-padded field P, its square P2 and the mask M of the grid, the sum over lag h is
# Q1(h) + Q2(h) - 2C(h), with Q1 the cross-correlation of P2 and M, Q2(h) = Q1(-h), and C the
# autocorrelation of P. By linearity, its transform is 2Re(F2 conj(FM)) - 2|Fp|², so one inverse
# transform per field suffices
function _variogram_sums!(sums, Z, ks, forward, backward, FM, idxs, bins)
    T = eltype(sums)
    nx, ny = size(Z, 1), size(Z, 2)
    px, py = size(forward)
    P = zeros(T, px, py)  # NB the padding stays zero, since only the grid is overwritten
    P2 = zeros(T, px, py)
    S = zeros(T, px, py)
    Fp = similar(FM)
    F2 = similar(FM)
    @inbounds for k in ks
        for j = 1:ny, i = 1:nx
            z = T(Z[i, j, k])
            P[i, j] = z
            P2[i, j] = z^2
        end
        mul!(Fp, forward, P)
        mul!(F2, forward, P2)
        @. F2 = 2 * (real(F2 * conj(FM)) - abs2(Fp))
        mul!(S, backward, F2) # NB overwrites F2
        for t in eachindex(idxs)
            sums[bins[t], k] += S[idxs[t]]
        end
    end
    sums
end

# Unique unordered lags on the FFT grid, with isotropic distance bins and
# closed-form pair counts for a complete rectangular lattice.
function _variogram_lagmap(nx::Int, ny::Int, px::Int, py::Int, n_bins::Int, maxlag)
    hmax = maxlag * hypot(nx - 1, ny - 1)
    edges = range(0, hmax; length = n_bins + 1)
    idxs = Int[]
    bins = Int[]
    counts = zeros(Int, n_bins)
    sizehint!(idxs, nx * ny)
    sizehint!(bins, nx * ny)
    @inbounds for j = 1:py
        dy = j - 1
        dy > py ÷ 2 && (dy -= py)
        absdy = abs(dy)
        absdy >= ny && continue
        for i = 1:px
            dx = i - 1
            dx > px ÷ 2 && (dx -= px)
            absdx = abs(dx)
            absdx >= nx && continue
            (dy > 0 || (dy == 0 && dx > 0)) || continue
            n = (nx - absdx) * (ny - absdy)
            n == 0 && continue
            h = hypot(dx, dy)
            h > hmax && continue
            b = min(searchsortedlast(edges, h), n_bins)
            push!(idxs, i + px * (j - 1))
            push!(bins, b)
            counts[b] += n
        end
    end
    idxs, bins, counts
end

end
