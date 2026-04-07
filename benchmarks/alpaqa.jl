import LinearAlgebra as LA
using Alpaqa

# Load a problem
problem_dir = joinpath(@__DIR__, "..", "problems", "staging", "lib")
problem_path = joinpath(problem_dir, "quadcopter_ss_32.so")
problem = load_casadi_problem(problem_path)
describe(problem)
sol, multipliers = initial_guess(problem)

# Solve a problem
run_alpaqa(problem, nothing, sol, multipliers, [
    "method=panoc.lbfgs",
    "accel.memory=150",
    "alm.tolerance=1e-6",
    "alm.dual_tolerance=1e-6",
    "accel.memory=150",
    "alm.penalty_update_factor=20",
    "alm.initial_penalty=100",
    "alm.initial_tolerance=1e2",
    "alm.single_penalty_factor=true",
])

# Update the initial state of the OCP and simulate one step
x_initial = get_param_casadi(problem)
u0 = sol[1:ocp_nu_casadi(problem)]
x_next = ocp_simulate_casadi(problem, x_initial, u0)
set_param_casadi(problem, x_next)

# Custom inner solver
inner_solver = (inner_problem, x, tol) -> begin
    println("Julia inner solver called with tol = ", tol)
    n = length(x)
    fx, grad_fx = value_and_gradient(inner_problem, x)
    fx_2, grad_fx_2 = value(inner_problem, x), gradient(inner_problem, x)
    println("error cost = ", fx - fx_2)
    println("error grad = ", LA.norm(grad_fx - grad_fx_2))
    return InnerSolverResult(true, 42, tol)
end
run_alpaqa(problem, InnerSolverFunction(inner_solver), sol, multipliers, ["method=jl", "alm.max_iter=1"])
