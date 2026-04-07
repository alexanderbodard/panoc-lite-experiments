import LinearAlgebra as LA

using ProximalAlgorithms, Alpaqa
include("../src/SecondOrderProximalAlgorithms.jl")
using .SecondOrderProximalAlgorithms
using CSV, DataFrames, Plots
using Random
pgfplotsx()
Random.seed!(1)

LBFGS_BUFFER_SIZE = 50
N = 30
PLOTTING = true

# ============================================================
# Global MPC / initialization settings
# ============================================================

const WARM_START = false   # false => cold start, true => warm start
const TOL = 1e-4
const MAXIT = 1_000
const ALM_MAX_ITER = 50
const ALM_MAX_PENALTY = 1e6

PROBLEMS = [
    "quadcopter_ss_32",
    "hermans_bicycle_ss_32",
]
Nh = 32

function ProximalAlgorithms.:value_and_gradient(problem::InnerProblem, x)
    return value_and_gradient(problem, x)
end

function ProximalAlgorithms.:prox!(y, problem::InnerProblem, x, gamma)
    return prox!(y, problem, x, gamma)
end

(problem::InnerProblem)(x) = value(problem, x)

# ============================================================
# Solver construction
# ============================================================

function make_zfpr_solver(xl, xu; maxit=MAXIT)
    return (problem, x, tol) -> begin
        solver = ProximalAlgorithms.ZeroFPR(
            tol = tol,
            verbose = false,
            freq = 1,
            maxit = maxit,
            directions = ProximalAlgorithms.LBFGS(LBFGS_BUFFER_SIZE),
            stop = (iter, state) ->
                LA.norm(
                    max.(min.(state.xbar_prev .- state.At_grad_f_Ax, xu), xl) .- state.xbar_prev,
                    Inf,
                ) < tol,
        )
        x_sol, iters = solver(x0 = x, f = problem, g = problem, minimum_gamma = 1e-16)
        copyto!(x, x_sol)
        return InnerSolverResult(iters < maxit, iters, tol)
    end
end

function make_panoc_solver(xl, xu; maxit=MAXIT)
    return (problem, x, tol) -> begin
        solver = SecondOrderProximalAlgorithms.PANOCplus(
            tol = tol,
            verbose = false,
            freq = 1,
            maxit = maxit,
            directions = ProximalAlgorithms.LBFGS(LBFGS_BUFFER_SIZE),
            stop = (iter, state) ->
                LA.norm(
                    max.(min.(state.x_prev .- state.At_grad_f_Ax, xu), xl) .- state.x_prev,
                    Inf,
                ) < tol,
        )
        x_sol, iters = solver(x0 = x, f = problem, g = problem, minimum_gamma = 1e-16)
        copyto!(x, x_sol)
        return InnerSolverResult(iters < maxit, iters, tol)
    end
end

function make_zfpr_pp_solver(xl, xu; maxit=MAXIT)
    return (problem, x, tol) -> begin
        solver = SecondOrderProximalAlgorithms.ZeroFPRPP(
            tol = tol,
            verbose = false,
            freq = 1,
            alpha = 1.95,
            maxit = maxit,
            directions = ProximalAlgorithms.LBFGS(LBFGS_BUFFER_SIZE),
            stop = (iter, state) ->
                LA.norm(
                    max.(min.(state.xbarprox .- state.At_grad_f_Axbarprox, xu), xl) .- state.xbarprox,
                    Inf,
                ) < tol,
        )
        x_sol, iters = solver(x0 = x, f = problem, g = problem, minimum_gamma = 1e-16)
        copyto!(x, x_sol)
        return InnerSolverResult(iters < maxit, iters, tol)
    end
end

# ============================================================
# Metrics helpers
# ============================================================

function total_function_evals(ev::EvalCounter)
    return Int(ev.augmented_lagrangian) +
           Int(ev.augmented_lagrangian_and_gradient) +
           Int(ev.objective)
end

function total_gradient_evals(ev::EvalCounter)
    return Int(ev.augmented_lagrangian_gradient) +
           Int(ev.augmented_lagrangian_and_gradient)
end

function total_function_plus_gradient_evals(ev::EvalCounter)
    return total_function_evals(ev) + total_gradient_evals(ev)
end

# ============================================================
# MPC runner for one solver
# ============================================================

function run_mpc_for_solver(problem_path::String, solver_name::Symbol)
    # Base problem only used to get initial sizes/bounds/initial parameter
    base_problem = load_casadi_problem(problem_path)
    nvar = num_variables(base_problem)
    ncon = num_constraints(base_problem)
    nu = ocp_nu_casadi(base_problem)
    xl, xu = bounds(base_problem)

    # Initial plant state / parameter
    current_state = get_param_casadi(base_problem)

    # Explicit cold-start initialization vectors
    x_cold = LA.zeros(nvar)
    y_cold = LA.zeros(ncon)

    # Warm-start memory
    x_ws = copy(x_cold)
    y_ws = copy(y_cold)

    iters = zeros(Float64, N)
    f_evals = zeros(Float64, N)
    grad_evals = zeros(Float64, N)
    f_plus_grad_evals = zeros(Float64, N)
    success = falses(N)

    alm_options = [
        # "alm.initial_penalty=$(100.)",
        "alm.max_penalty=$(ALM_MAX_PENALTY)",
        "alm.max_iter=$(ALM_MAX_ITER)",
        "alm.tolerance=$(TOL)",
        "alm.dual_tolerance=$(TOL)",
        # "alm.penalty_update_factor=$(1.1)"
    ]

    for realization in 1:N
        problem = load_casadi_problem(problem_path)
        set_param_casadi(problem, current_state)

        # Choose initialization
        x_init = WARM_START ? copy(x_ws) : copy(x_cold)
        y_init = WARM_START ? copy(y_ws) : copy(y_cold)

        inner_solver =
            solver_name == :zfpr    ? InnerSolverFunction(make_zfpr_solver(xl, xu)) :
            solver_name == :panoc   ? InnerSolverFunction(make_panoc_solver(xl, xu)) :
            solver_name == :zfpr_pp ? InnerSolverFunction(make_zfpr_pp_solver(xl, xu)) :
            error("Unknown solver: $solver_name")

        result = run_alm(problem, inner_solver, x_init, y_init, alm_options)

        success[realization] = result.success
        iters[realization] = result.num_inner_iter
        f_evals[realization] = total_function_evals(result.evaluations)
        grad_evals[realization] = total_gradient_evals(result.evaluations)
        f_plus_grad_evals[realization] = total_function_plus_gradient_evals(result.evaluations)

        if realization == 1 && solver_name == :zfpr_pp
            global solution = x_init
        end

        # Save solution for warm start of next MPC step
        u0 = x_init[1:nu]
        x_ws .= vcat(x_init[nu+1:end], x_init[end-nu+1:end])
        ny = ncon ÷ (Nh + 1)
        y_ws .= vcat(y_init[ny+1:end], y_init[end-ny+1:end])

        # Apply first control input and propagate system
        u0 = x_init[1:nu]
        current_state = ocp_simulate_casadi(problem, current_state, u0)

        println("[$solver_name] step $realization/$N | success=$(result.success) | iters=$(iters[realization]) | f=$(f_evals[realization]) | grad=$(grad_evals[realization]) | f+grad=$(f_plus_grad_evals[realization])")
    end

    return (
        solver = solver_name,
        success = success,
        iters = iters,
        f_evals = f_evals,
        grad_evals = grad_evals,
        f_plus_grad_evals = f_plus_grad_evals,
    )
end

# ============================================================
# Plotting
# ============================================================

# ============================================================
# Plotting
# ============================================================

function plot_metric_vs_step(results, metric_key::Symbol, ylabel_text::String, outfile::String)
    p = plot(
        xlabel = "MPC time step",
        ylabel = ylabel_text,
        yaxis = :log,
        legend = :topright,
        linewidth = 2,
        markershape = :circle,
    )

    steps = 1:N
    for r in results
        y = getproperty(r, metric_key)
        plot!(p, steps, y, label = String(r.solver))
    end

    savefig(p, outfile)
    display(p)
end

# ============================================================
# Main
# ============================================================

for PROBLEM in PROBLEMS
    println("============================================================")
    println("Problem: $PROBLEM")
    println("Warm start: $WARM_START")
    println("============================================================")

    problem_dir = joinpath(@__DIR__, "..", "problems", "staging", "lib")
    problem_path = joinpath(problem_dir, PROBLEM * ".so")

    solver_results = [
        run_mpc_for_solver(problem_path, :panoc),
        run_mpc_for_solver(problem_path, :zfpr),
        run_mpc_for_solver(problem_path, :zfpr_pp),
    ]

    # Console summary
    println("\nFinal summary for $PROBLEM:\n")
    for r in solver_results
        println("Solver: $(r.solver)")
        println("  successes   = $(sum(r.success)) / $N")
        println("  total iters = $(sum(r.iters))")
        println("  total f     = $(sum(r.f_evals))")
        println("  total grad  = $(sum(r.grad_evals))")
        println("")
    end

    if PLOTTING
        problem_dir = joinpath(@__DIR__, "..", "paper-experiments", "output", "mpc")
        out_prefix = joinpath(problem_dir, "mpc_metrics_$(PROBLEM)_N$(N)_mem$(LBFGS_BUFFER_SIZE)_warm$(WARM_START)")

        plot_metric_vs_step(
            solver_results,
            :iters,
            "Total inner iterations",
            "$(out_prefix)_iters.pdf",
        )

        plot_metric_vs_step(
            solver_results,
            :f_evals,
            "Function evaluations",
            "$(out_prefix)_f_evals.pdf",
        )

        plot_metric_vs_step(
            solver_results,
            :grad_evals,
            "Gradient evaluations",
            "$(out_prefix)_grad_evals.pdf",
        )

        plot_metric_vs_step(
            solver_results,
            :f_plus_grad_evals,
            "Function + gradient evaluations",
            "$(out_prefix)_f_plus_grad_evals.pdf",
        )
        plot_metric_vs_step(
            solver_results,
            :f_plus_grad_evals,
            "Function + gradient evaluations",
            "$(out_prefix)_f_plus_grad_evals.tex",
        )
    end
end

println("Solution:\n$(solution)")