"""
	simulategaussian(L::AbstractMatrix, m = 1)
Simulates `m` independent and identically distributed realisations from
a mean-zero multivariate Gaussian random vector with associated lower Cholesky 
factor `L`. 

If `m` is not specified, the simulated data are returned as a vector with
length equal to the number of spatial locations, ``n``; otherwise, the data are
returned as an ``n``x`m` matrix.

# Examples
```julia
using NeuralEstimators, Distances, LinearAlgebra

n = 500
S = rand(n, 2)
D = pairwise(Euclidean(), S, dims = 1)
ρ = 0.6
Σ = Symmetric(exp.(-D / ρ))
L = cholesky(Σ).L
simulategaussian(L)
```
"""
function simulategaussian(obj::M, m::Integer) where {M <: AbstractMatrix{T}} where {T <: Number}
    y = [simulategaussian(obj) for _ ∈ 1:m]
    y = stack(y)
    return y
end

function simulategaussian(L::M) where {M <: AbstractMatrix{T}} where {T <: Number}
    L * randn(T, size(L, 1))
end

"""
	simulateschlather(L::Matrix, m = 1; C = 3.5, Gumbel::Bool = false)
Simulates `m` independent and identically distributed realisations from
[Schlather's (2002)](https://link.springer.com/article/10.1023/A:1020977924878) max-stable model given the lower Cholesky factor `L` of the covariance matrix of the underlying Gaussian process. 

The function uses the algorithm for approximate simulation given
by [Schlather (2002)](https://link.springer.com/article/10.1023/A:1020977924878).

If `m` is not specified, the simulated data are returned as a vector with
length equal to the number of spatial locations, ``n``; otherwise, the data are 
returned as an ``n``x`m` matrix.

# Keyword arguments
- `C = 3.5`: a tuning parameter that controls the accuracy of the algorithm. Small `C` favours computational efficiency, while large `C` favours accuracy. 
- `Gumbel = true`: flag indicating whether the data should be log-transformed from the unit Fréchet scale to the Gumbel scale.

# Examples
```julia
using NeuralEstimators, Distances, LinearAlgebra

n = 500
S = rand(n, 2)
D = pairwise(Euclidean(), S, dims = 1)
ρ = 0.6
Σ = Symmetric(exp.(-D / ρ))
L = cholesky(Σ).L
simulateschlather(L)
```
"""
function simulateschlather(obj::M, m::Integer; kwargs...) where {M <: AbstractMatrix{T}} where {T <: Number}
    y = [simulateschlather(obj; kwargs...) for _ ∈ 1:m]
    y = stack(y)
    return y
end

function simulateschlather(obj::M; C = 3.5, Gumbel::Bool = false) where {M <: AbstractMatrix{T}} where {T <: Number}
    n = size(obj, 1)  # number of observations
    Z = fill(zero(T), n)
    ζ⁻¹ = randexp(T)
    ζ = 1 / ζ⁻¹

    # We must enforce E(max{0, Yᵢ}) = 1. It can
    # be shown that this condition is satisfied if the marginal variance of Y(⋅)
    # is equal to 2π. Now, our simulation design embeds a marginal variance of 1
    # into fields generated from the cholesky factors, and hence
    # simulategaussian(L) returns simulations from a Gaussian
    # process with marginal variance 1. To scale the marginal variance to
    # 2π, we therefore need to multiply the field by √(2π).

    # Note that, compared with Algorithm 1.2.2 of Dey DK, Yan J (2016),
    # some simplifications have been made to the code below. This is because
    # max{Z(s), ζW(s)} ≡ max{Z(s), max{0, ζY(s)}} = max{Z(s), ζY(s)}, since
    # Z(s) is initialised to 0 and increases during simulation.

    while (ζ * C) > minimum(Z)
        Y = simulategaussian(obj)
        Y = √(T(2π)) * Y
        Z = max.(Z, ζ * Y)
        E = randexp(T)
        ζ⁻¹ += E
        ζ = 1 / ζ⁻¹
    end

    # Log transform the data from the unit Fréchet scale to the Gumbel scale,
    # which stabilises the variance and helps to prevent neural-network collapse.
    if Gumbel
        Z = log.(Z)
    end

    return Z
end

# ---- Miscellaneous functions ----

@doc raw"""
    scaledlogistic(θ, a, b)
    scaledlogistic(θ, Ω)
Maps ``\theta \in \mathbb{R}`` to the interval ``(a, b)``, where either bound may be infinite:
```math
\begin{cases}
a + (b - a)/(1 + e^{-\theta}), & a \textrm{ and } b \textrm{ finite}, \\
a + e^{\theta}, & a \textrm{ finite}, b = \infty, \\
b - e^{-\theta}, & a = -\infty, b \textrm{ finite}, \\
\theta, & a = -\infty, b = \infty.
\end{cases}
```
The bounds may instead be given as the minimum and maximum of a collection `Ω`. Bounds that are not `Real` numbers must be finite: in particular, Reactant.jl traces the arguments of a broadcast, so that infinite bounds must then be fixed in a closure (e.g., `(θ -> scaledlogistic(θ, 0, Inf)).(x)`).

This is the inverse of [`scaledlogit`](@ref). It is used, for example, to map the posterior draws of a [`PosteriorEstimator`](@ref) constructed with bounds back to the parameter space.
"""
scaledlogistic(θ, Ω) = scaledlogistic(θ, minimum(Ω), maximum(Ω))
scaledlogistic(θ, a, b) = a + (b - a) / (1 + exp(-θ))
# Bounds that may be infinite. NB the branches are on the bounds only, so that θ may be traced (e.g., by Reactant). Bounds
# that are traced (e.g., the arguments of a broadcast traced by Reactant) are not Real, so the method above is then used
function scaledlogistic(θ, a::Real, b::Real)
    θ = float(promote_type(typeof(θ), typeof(a), typeof(b)))(θ) # computed in the precision of the bounds
    isfinite(a) && isfinite(b) && return clamp(a + (b - a) / (1 + exp(-θ)), a, b) # NB rounding can give a value just beyond b
    isfinite(a) && return a + exp(θ)
    isfinite(b) && return b - exp(-θ)
    return θ
end

@doc raw"""
    scaledlogit(θ, a, b)
    scaledlogit(θ, Ω)
Maps ``\theta \in (a, b)`` to the real line, where either bound may be infinite: by the scaled logit function ``\log\{(\theta - a)/(b - \theta)\}`` if both bounds are finite, by ``\log(\theta - a)`` if only ``a`` is finite, by ``-\log(b - \theta)`` if only ``b`` is finite, and by the identity otherwise. The bounds may instead be given as the minimum and maximum of a collection `Ω`. As for [`scaledlogistic`](@ref), bounds that are not `Real` numbers must be finite.

This is the inverse of [`scaledlogistic`](@ref).

A value on a finite bound (e.g., a `rand(Float32)` draw equal to zero), or beyond it by less than ``64\epsilon\max(|a|, |b|)`` (e.g., through rounding in single precision), where ``\epsilon`` is the machine epsilon of `Float32` and infinite bounds are ignored, is mapped to ``\mp\log(1/\epsilon - 1) \approx \mp 15.9``: that is, as if it lay a relative distance ``\epsilon`` inside an interval with finite bounds. A value further beyond a bound gives the logarithm of a negative number (a `DomainError`).
"""
scaledlogit(θ, Ω) = scaledlogit(θ, minimum(Ω), maximum(Ω))
scaledlogit(θ, a, b) = log((θ - a) / (b - θ))
# Bounds that may be infinite (see the corresponding method of scaledlogistic). NB θ may be traced, so the branches on θ use
# ifelse, and the logarithm is evaluated at a valid argument for a value on a bound, so that its gradient is finite
function scaledlogit(θ, a::Real, b::Real)
    T = float(promote_type(typeof(θ), typeof(a), typeof(b)))
    θ = T(θ) # computed in the precision of the bounds
    L = T(log(1 / eps(Float32) - 1)) # the value of a parameter on a bound
    tol = 64 * eps(Float32) * max(isfinite(a) ? abs(a) : 0, isfinite(b) ? abs(b) : 0) # rounding error beyond a bound
    if isfinite(a) && isfinite(b)
        lo = (a - tol <= θ) & (θ <= a)
        hi = (b <= θ) & (θ <= b + tol)
        θ₀ = ifelse(lo | hi, T((a + b) / 2), θ)
        return ifelse(lo, -L, ifelse(hi, L, log((θ₀ - a) / (b - θ₀))))
    elseif isfinite(a)
        lo = (a - tol <= θ) & (θ <= a)
        return ifelse(lo, -L, log(ifelse(lo, one(θ), θ - a)))
    elseif isfinite(b)
        hi = (b <= θ) & (θ <= b + tol)
        return ifelse(hi, L, -log(ifelse(hi, one(θ), b - θ)))
    end
    return θ
end

@doc raw"""
    gaussiandensity(Z::V, L::LT) where {V <: AbstractVector, LT <: LowerTriangular}
	gaussiandensity(Z::A, L::LT) where {A <: AbstractArray, LT <: LowerTriangular}
	gaussiandensity(Z::A, Σ::M) where {A <: AbstractArray, M <: AbstractMatrix}
Efficiently computes the density function for `Z` ~ 𝑁(0, `Σ`), namely,  
```math
|2\pi\boldsymbol{\Sigma}|^{-1/2} \exp\{-\frac{1}{2}\boldsymbol{Z}^\top \boldsymbol{\Sigma}^{-1}\boldsymbol{Z}\},
```
for covariance matrix `Σ`, and where `L` is lower Cholesky factor of `Σ`.

The method `gaussiandensity(Z::A, L::LT)` assumes that the last dimension of `Z`
contains independent and identically distributed replicates.

If `logdensity = true` (default), the log-density is returned.
"""
function gaussiandensity(y::V, L::LT; logdensity::Bool = true) where {V <: AbstractVector, LT <: LowerTriangular}
    n = length(y)
    x = L \ y # solution to Lx = y. If we need non-zero μ in the future, use x = L \ (y - μ)
    l = -0.5n*log(2π) - logdet(L) - 0.5dot(x, x)
    return logdensity ? l : exp(l)
end

function gaussiandensity(y::A, L::LT; logdensity::Bool = true) where {A <: AbstractArray{T, N}, LT <: LowerTriangular} where {T, N}
    l = mapslices(y -> gaussiandensity(vec(y), L; logdensity = logdensity), y, dims = 1:(N - 1))
    return logdensity ? sum(l) : prod(l)
end

function gaussiandensity(y::A, Σ::M; args...) where {A <: AbstractArray, M <: AbstractMatrix}
    L = cholesky(Symmetric(Σ)).L
    gaussiandensity(y, L; args...)
end

"""
	schlatherbivariatedensity(z₁, z₂, ψ₁₂; logdensity = true)
The bivariate density function (see, e.g., [Sainsbury-Dale et al., 2024](https://www.tandfonline.com/doi/suppl/10.1080/00031305.2023.2249522?scroll=top), Sec. S6.2) for [Schlather's (2002)](https://link.springer.com/article/10.1023/A:1020977924878) max-stable model, where `ψ₁₂` denotes the spatial correlation function evaluated at the locations of observations `z₁` and `z₂`.
"""
schlatherbivariatedensity(z₁, z₂, ψ; logdensity::Bool = true) = logdensity ? logG₁₂(z₁, z₂, ψ) : G₁₂(z₁, z₂, ψ)
_schlatherbivariatecdf(z₁, z₂, ψ) = G(z₁, z₂, ψ)
G(z₁, z₂, ψ) = exp(-V(z₁, z₂, ψ))
G₁₂(z₁, z₂, ψ) = (V₁(z₁, z₂, ψ) * V₂(z₁, z₂, ψ) - V₁₂(z₁, z₂, ψ)) * exp(-V(z₁, z₂, ψ))
logG₁₂(z₁, z₂, ψ) = log(V₁(z₁, z₂, ψ) * V₂(z₁, z₂, ψ) - V₁₂(z₁, z₂, ψ)) - V(z₁, z₂, ψ)
f(z₁, z₂, ψ) = z₁^2 - 2*z₁*z₂*ψ + z₂^2
V(z₁, z₂, ψ) = (1/z₁ + 1/z₂) * (1 - 0.5(1 - (z₁+z₂)^-1 * f(z₁, z₂, ψ)^0.5))
V₁(z₁, z₂, ψ) = -0.5 * z₁^-2 + 0.5(ψ / z₁ - z₂/(z₁^2)) * f(z₁, z₂, ψ)^-0.5
V₂(z₁, z₂, ψ) = V₁(z₂, z₁, ψ)
V₁₂(z₁, z₂, ψ) = -0.5(1 - ψ^2) * f(z₁, z₂, ψ)^-1.5
