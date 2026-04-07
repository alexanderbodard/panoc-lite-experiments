using Base.Iterators
using ProximalAlgorithms.IterationTools
using ProximalCore: Zero
using LinearAlgebra
using Printf

"""
    ZeroFPRPPIteration(; <keyword-arguments>)

Iterator implementing the ZeroFPRPP algorithm [1].

This iterator solves optimization problems of the form

    minimize f(Ax) + g(x),

where `f` is smooth and `A` is a linear mapping (for example, a matrix).

See also: [`ZeroFPRPP`](@ref).

# Arguments
- `x0`: initial point.
- `f=Zero()`: smooth objective term.
- `A=I`: linear operator (e.g. a matrix).
- `g=Zero()`: proximable objective term.
- `Lf=nothing`: Lipschitz constant of the gradient of x ↦ f(Ax).
- `gamma=nothing`: stepsize to use, defaults to `1/Lf` if not set (but `Lf` is).
- `adaptive=false`: forces the method stepsize to be adaptively adjusted.
- `minimum_gamma=1e-7`: lower bound to `gamma` in case `adaptive == true`.
- `max_backtracks=20`: maximum number of line-search backtracks.
- `directions=LBFGS(5)`: strategy to use to compute line-search directions.

# References
1. Themelis, Stella, Patrinos, "Forward-backward envelope for the sum of two nonconvex functions: Further properties and nonmonotone line-search algorithms", SIAM Journal on Optimization, vol. 28, no. 3, pp. 2274-2303 (2018).
"""
Base.@kwdef struct ZeroFPRPPIteration{R,Tx,Tf,TA,Tg,TLf,Tgamma,D}
    f::Tf = Zero()
    A::TA = I
    g::Tg = Zero()
    x0::Tx
    alpha::R = real(eltype(x0))(0.95)
    beta::R = real(eltype(x0))(0.5)
    Lf::TLf = nothing
    gamma::Tgamma = Lf === nothing ? nothing : (alpha / Lf)
    adaptive::Bool = gamma === nothing
    minimum_gamma::R = real(eltype(x0))(1e-7)
    max_backtracks::Int = 20
    directions::D = ProximalAlgorithms.LBFGS(5)
    struclbfgs::Bool = false
    hybrid::Bool=false
end

Base.IteratorSize(::Type{<:ZeroFPRPPIteration}) = Base.IsInfinite()

Base.@kwdef mutable struct ZeroFPRPPState{R,Tx,TAx,TH}
    x::Tx             # iterate
    xhat::Tx             # iterate
    Axhat::TAx           # A times x
    g_xhat::R         # value of nonsmooth term (at xbar)
    gamma::R          # stepsize parameter of forward and backward steps
    f_Axhat::R        # value of smooth term
    H::TH             # variable metric
    res_nat_xhat::Tx = ones(typeof(x[1]), size(x))  # fixed-point residual at iterate (= x - xbar)
    tau::R = zero(gamma)
    grad_f_Axhat::TAx = similar(Axhat)    # gradient of f at Ax
    At_grad_f_Axhat::Tx = similar(x) # gradient of smooth term
    xbarprox::Tx = ones(typeof(x[1]), size(x))
    Axbarprox::TAx = similar(Axhat)
    grad_f_Axbarprox::TAx = similar(Axhat)    # gradient of f at Ax
    At_grad_f_Axbarprox::Tx = ones(typeof(x[1]), size(x)) # gradient of smooth term
    xbar::Tx = similar(x)         # forward-backward point
    xbar_prev::Tx = similar(x)
    res_nor_xbar::Tx = similar(x)
    res_nor_xbar_prev::Tx = similar(x)
    is_prev_set::Bool = false
    d::Tx = similar(x)
end

function Base.iterate(iter::ZeroFPRPPIteration{R}) where {R}
    x = copy(iter.x0)
    gamma =
        iter.gamma === nothing ?
        iter.alpha / ProximalAlgorithms.lower_bound_smoothness_constant(iter.f, iter.A, x) :
        iter.gamma
    gamma = min(gamma, 1e6)
    xhat, g_xhat = prox(iter.g, x, gamma)
    Axhat = iter.A * xhat
    f_Axhat = iter.f(Axhat)
    state = ZeroFPRPPState(
        x = x,
        xhat = xhat,
        Axhat = Axhat,
        g_xhat = g_xhat,
        f_Axhat = f_Axhat,
        gamma = gamma,
        H = ProximalAlgorithms.initialize(iter.directions, x),
    )
    return state, state
end

function dotJ(a, b, J)
    return dot(a, J .* b)
end

function apply_masked(d, L::ProximalAlgorithms.LBFGSOperator{M}, v, J) where {M}
    copyto!(d, v)
    idx = L.curridx
    for i = 1:L.currmem
        rho = 1 / dotJ(L.s_M[idx], L.y_M[idx], J)
        L.alphas[idx] = real(dotJ(L.s_M[idx], d, J)) * rho
        d .-= L.alphas[idx] .* L.y_M[idx] .* J
        idx -= 1
        if idx == 0
            idx = M
        end
    end
    d[J] .*= L.H
    for i = 1:L.currmem
        idx += 1
        if idx > M
            idx = 1
        end
        rho = 1 / dotJ(L.s_M[idx], L.y_M[idx], J)
        beta = real(dotJ(L.y_M[idx], d, J)) * rho
        d .+= J .* (L.alphas[idx] - beta) .* L.s_M[idx]
    end
end

function set_next_direction!(::ProximalAlgorithms.QuasiNewtonStyle, iter::ZeroFPRPPIteration, state::ZeroFPRPPState)
    if iter.struclbfgs
        # TODO: Assumes box constraints. Check this or throw error

        # Determine active set K
        K = state.xbar .!== state.xbarprox
        J = .! K

        apply_masked(state.d, state.H, state.res_nor_xbar, J)
        # mul!(state.d, state.H, state.res_nor_xbar)
        state.d .*= -1
        state.d[K] .= state.gamma .* state.res_nor_xbar[K]
    else
        mul!(state.d, state.H, state.res_nor_xbar)
        state.d .*= -1
    end
end
set_next_direction!(::ProximalAlgorithms.NoAccelerationStyle, ::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    state.d .= .-state.res_nor_xbar
set_next_direction!(iter::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    set_next_direction!(ProximalAlgorithms.acceleration_style(typeof(iter.directions)), iter, state)

function update_direction_state!(
    ::ProximalAlgorithms.QuasiNewtonStyle,
    ::ZeroFPRPPIteration,
    state::ZeroFPRPPState,
)
    state.xbar_prev .= state.xbar .- state.xbar_prev
    state.res_nor_xbar_prev .= state.res_nor_xbar .- state.res_nor_xbar_prev
    ProximalAlgorithms.update!(state.H, state.xbar_prev, state.res_nor_xbar_prev)
end
update_direction_state!(::ProximalAlgorithms.NoAccelerationStyle, ::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    return
update_direction_state!(iter::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    update_direction_state!(ProximalAlgorithms.acceleration_style(typeof(iter.directions)), iter, state)

reset_direction_state!(::ProximalAlgorithms.QuasiNewtonStyle, ::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    ProximalAlgorithms.reset!(state.H)
reset_direction_state!(::ProximalAlgorithms.NoAccelerationStyle, ::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    return
reset_direction_state!(iter::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    reset_direction_state!(ProximalAlgorithms.acceleration_style(typeof(iter.directions)), iter, state)

"""
    Slightly modified for dealing with larger step sizes
"""
function backtrack_stepsize!(
    gamma::R,
    f,
    A,
    g,
    x,
    f_Ax::R,
    At_grad_f_Ax,
    y,
    z,
    res;
    alpha = R(1),
    minimum_gamma = R(1e-7),
    reduce_gamma = R(0.5),
) where {R}
    f_Az_upp = ProximalAlgorithms.f_model(f_Ax, At_grad_f_Ax, res, alpha / gamma / 2)
    Az = A * z
    # f_Az, grad_f_Az_tmp = ProximalAlgorithms.value_and_gradient(f, Az)
    f_Az = f(Az)
    tol = 10 * eps(R) * (1 + abs(f_Az))
    while f_Az > f_Az_upp + tol && gamma >= minimum_gamma
        gamma *= reduce_gamma
        y .= x .- gamma .* At_grad_f_Ax
        prox_only!(z, g, y, gamma)
        res .= x .- z
        f_Az_upp = ProximalAlgorithms.f_model(f_Ax, At_grad_f_Ax, res, alpha / gamma / 2)
        mul!(Az, A, z)
        # f_Az, grad_f_Az_tmp = ProximalAlgorithms.value_and_gradient(f, Az)
        f_Az = f(Az)
        tol = 10 * eps(R) * (1 + abs(f_Az))
    end
    if gamma < minimum_gamma
        @warn "stepsize `gamma` became too small ($(gamma))"
    end
    return gamma, f_Az, f_Az_upp
end

function Base.iterate(iter::ZeroFPRPPIteration{R}, state::ZeroFPRPPState) where {R}
    # Technically, only the gradient needs to be evaluated here, since function itself is already evaluated...
    # state.f_Axhat, grad_f_Axhat = ProximalAlgorithms.value_and_gradient(iter.f, state.Axhat)
    grad_f_Axhat = gradient_only(iter.f, state.Axhat)
    state.grad_f_Axhat .= grad_f_Axhat
    mul!(state.At_grad_f_Axhat, iter.A', state.grad_f_Axhat)
    state.xbar .= state.xhat .- state.gamma .* state.At_grad_f_Axhat
    
    # compute natural residual at xbar
    prox_only!(state.xbarprox, iter.g, state.xbar, state.gamma)
    state.res_nat_xhat .= state.xhat .- state.xbarprox

    # Check QUB between xhat and xbarprox = T_\gamma(xhat)
    if iter.adaptive == true
        gamma_prev = state.gamma
        state.gamma, _, _ = backtrack_stepsize!(
            state.gamma,
            iter.f,
            iter.A,
            iter.g,
            state.xhat,
            state.f_Axhat,
            state.At_grad_f_Axhat,
            state.xbar,
            state.xbarprox,
            state.res_nat_xhat,
            alpha = iter.alpha,
            minimum_gamma = iter.minimum_gamma,
        )
        if state.gamma != gamma_prev
            reset_direction_state!(iter, state)
        end
    end

    # compute FBE
    φ_xhat = state.f_Axhat + state.g_xhat

    # compute normal residual at xbar
    mul!(state.Axbarprox, iter.A, state.xbarprox)
    # Technically, only the gradient needs to be evaluated here, since function itself is already evaluated...
    # _, grad_f_Axbarprox = ProximalAlgorithms.value_and_gradient(iter.f, state.Axbarprox)
    grad_f_Axbarprox = gradient_only(iter.f, state.Axbarprox)
    state.grad_f_Axbarprox .= grad_f_Axbarprox
    mul!(state.At_grad_f_Axbarprox, iter.A', state.grad_f_Axbarprox)
    state.res_nor_xbar .= state.gamma .* state.At_grad_f_Axbarprox + (state.xbar - state.xbarprox)

    if state.is_prev_set == true
        update_direction_state!(iter, state)
    end

    copyto!(state.xbar_prev, state.xbar)
    copyto!(state.res_nor_xbar_prev, state.res_nor_xbar)
    state.is_prev_set = true

    set_next_direction!(iter, state)

    # Perform line-search over the FBE
    state.tau = R(1)

    sigma = iter.beta * (0.5 / state.gamma) * (2 - iter.alpha)
    tol = 10 * eps(R) * (1 + abs(φ_xhat))
    threshold = φ_xhat - sigma * norm(state.res_nat_xhat)^2 + tol

    for k = 1:iter.max_backtracks
        state.x .= state.xbar_prev .+ state.tau .* state.d
        state.g_xhat = prox!(state.xhat, iter.g, state.x, state.gamma)
        mul!(state.Axhat, iter.A, state.xhat)
        state.f_Axhat = iter.f(state.Axhat)
        φ_xhat = state.f_Axhat + state.g_xhat

        if φ_xhat <= threshold
            break
        end

        state.tau = k >= iter.max_backtracks - 1 ? R(0) : state.tau / 2
    end

    if iter.hybrid

        while state.tau == R(1) && (norm(state.res_nor_xbar, Inf) / state.gamma > 1e-8) #&& norm(state.res_nat_xhat, Inf) / state.gamma < 1e-3
            φ_xhat_prev = φ_xhat

            grad_f_Axhat = gradient_only(iter.f, state.Axhat)
            state.grad_f_Axhat .= grad_f_Axhat
            mul!(state.At_grad_f_Axhat, iter.A', state.grad_f_Axhat)

            # Compute normal residual at x
            state.res_nor_xbar .= state.gamma .* state.At_grad_f_Axhat + (state.x - state.xhat)

            if state.is_prev_set == true
                # Update L-BFGS state
                state.xbar_prev .= state.x .- state.xbar_prev
                state.res_nor_xbar_prev .= state.res_nor_xbar .- state.res_nor_xbar_prev
                ProximalAlgorithms.update!(state.H, state.xbar_prev, state.res_nor_xbar_prev)
            end
        
            copyto!(state.xbar_prev, state.x)
            copyto!(state.res_nor_xbar_prev, state.res_nor_xbar)
            state.is_prev_set = true
        
            set_next_direction!(iter, state)
        
            x_prev = copy(state.x)

            max_backtracks = iter.max_backtracks
            for k = 1:max_backtracks
                state.x .= x_prev .+ state.tau .* state.d
                state.g_xhat = prox!(state.xhat, iter.g, state.x, state.gamma)
                mul!(state.Axhat, iter.A, state.xhat)
                state.f_Axhat = iter.f(state.Axhat)
                φ_xhat = state.f_Axhat + state.g_xhat
            
                if φ_xhat <= φ_xhat_prev + state.tau * dot(state.res_nor_xbar, state.d) / state.gamma + tol
                    break
                end
            
                state.tau = k >= max_backtracks - 1 ? R(0) : state.tau / 2
            end
        end
    end

    return state, state
end

default_stopping_criterion(tol, ::ZeroFPRPPIteration, state::ZeroFPRPPState) =
    norm(state.res_nat_xhat, Inf) / state.gamma <= tol
default_solution(::ZeroFPRPPIteration, state::ZeroFPRPPState) = state.xhat
default_display(it, ::ZeroFPRPPIteration, state::ZeroFPRPPState) = @printf(
    "%5d | %.3e | %.3e | %.3e\n",
    it,
    state.gamma,
    norm(state.res_nat_xhat, Inf) / state.gamma,
    state.tau,
)

"""
    ZeroFPRPP(; <keyword-arguments>)

Constructs the ZeroFPRPP algorithm [1].

This algorithm solves optimization problems of the form

    minimize f(Ax) + g(x),

where `f` is smooth and `A` is a linear mapping (for example, a matrix).

The returned object has type `IterativeAlgorithm{ZeroFPRPPIteration}`,
and can be called with the problem's arguments to trigger its solution.

See also: [`ZeroFPRPPIteration`](@ref), [`IterativeAlgorithm`](@ref).

# Arguments
- `maxit::Int=1_000`: maximum number of iteration
- `tol::1e-8`: tolerance for the default stopping criterion
- `stop::Function`: termination condition, `stop(::T, state)` should return `true` when to stop the iteration
- `solution::Function`: solution mapping, `solution(::T, state)` should return the identified solution
- `verbose::Bool=false`: whether the algorithm state should be displayed
- `freq::Int=10`: every how many iterations to display the algorithm state
- `display::Function`: display function, `display(::Int, ::T, state)` should display a summary of the iteration state
- `kwargs...`: additional keyword arguments to pass on to the `ZeroFPRPPIteration` constructor upon call

# References
1. Themelis, Stella, Patrinos, "Forward-backward envelope for the sum of two nonconvex functions: Further properties and nonmonotone line-search algorithms", SIAM Journal on Optimization, vol. 28, no. 3, pp. 2274-2303 (2018).
"""
ZeroFPRPP(;
    maxit = 1_000,
    tol = 1e-8,
    stop = (iter, state) -> default_stopping_criterion(tol, iter, state),
    solution = default_solution,
    verbose = false,
    freq = 10,
    display = default_display,
    kwargs...,
) = ProximalAlgorithms.IterativeAlgorithm(
    ZeroFPRPPIteration;
    maxit,
    stop,
    solution,
    verbose,
    freq,
    display,
    kwargs...,
)
