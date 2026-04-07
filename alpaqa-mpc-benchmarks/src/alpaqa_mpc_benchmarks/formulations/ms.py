import numpy as np
import casadi as cs
from typing import Tuple
from dataclasses import dataclass

from .ocp import OCProblem

@dataclass
class MSProblem:
    ocp: OCProblem
    state_input_var: cs.SX
    cost: cs.Function
    constr: cs.Function
    C: Tuple[np.ndarray, np.ndarray]
    D: Tuple[np.ndarray, np.ndarray]
    initial_guess: np.ndarray
    initial_state: np.ndarray
    initial_state_var: cs.SX
    penalty_alm_split: int = 0

def ocp_to_ms(ocp: OCProblem) -> MSProblem:
    # Problem variables
    u_mat = cs.SX.sym("u", ocp.nu, ocp.N)  # type: ignore
    x_mat = cs.SX.sym("x", ocp.nx, ocp.N)  # type: ignore
    x0 = cs.SX.sym("x0", ocp.nx)  # type: ignore
    x_mat = cs.horzcat(x0, x_mat)
    xu_mat = cs.vertcat(x_mat[:, :-1], u_mat)
    xN = x_mat[:, -1]

    # Input constraints
    inf_x = np.inf * np.ones((ocp.nx,))
    C_lb = np.tile(np.concatenate((ocp.input_constr_box[0], -inf_x)), ocp.N)
    C_ub = np.tile(np.concatenate((ocp.input_constr_box[1], +inf_x)), ocp.N)

    # Cost
    stage_cost = cs.sum2(ocp.stage_cost.map(ocp.N)(xu_mat))
    term_cost = ocp.term_cost(xN)
    ms_vars = cs.vec(cs.vertcat(u_mat, x_mat[:, 1:]))
    ms_cost = cs.Function('f_ms', [ms_vars, x0], [stage_cost + term_cost])

    # Constraints
    g = cs.vertcat(cs.vec(ocp.stage_constr.map(ocp.N)(x_mat[:, :-1])),
                   ocp.term_constr(xN))

    # Dynamics
    f_dyn = ocp.f_dynamics.map(ocp.N)
    g_dyn = cs.vec(x_mat[:, 1:] - f_dyn(x_mat[:, :-1], u_mat))
    ms_constr = cs.Function("g_ms", [ms_vars, x0], [cs.vertcat(g, g_dyn)])
    D_lb = np.concatenate((np.tile(ocp.stage_constr_box[0], ocp.N), ocp.term_constr_box[0], np.zeros((ocp.nx * ocp.N,))))
    D_ub = np.concatenate((np.tile(ocp.stage_constr_box[1], ocp.N), ocp.term_constr_box[1], np.zeros((ocp.nx * ocp.N,))))

    # Initial guess
    u0_mat = ocp.initial_guess.reshape((ocp.nu, ocp.N), order="F")
    x0_mat = ocp.f_dynamics.mapaccum(ocp.N)(ocp.initial_state, u0_mat)
    initial_guess = cs.vec(cs.vertcat(u0_mat, x0_mat)).full().ravel()

    return MSProblem(
        ocp=ocp,
        state_input_var=ms_vars,
        cost=ms_cost,
        constr=ms_constr,
        C=(C_lb, C_ub),
        D=(D_lb, D_ub),
        initial_guess=initial_guess,
        initial_state=ocp.initial_state.copy(),
        initial_state_var=x0,
        penalty_alm_split=g.size1() if ocp.penalty else 0,
    )

def ocp_to_ms_bounds_alm(ocp: OCProblem) -> MSProblem:
    # Problem variables
    u_mat = cs.SX.sym("u", ocp.nu, ocp.N)  # type: ignore
    x_mat = cs.SX.sym("x", ocp.nx, ocp.N)  # type: ignore
    x0 = cs.SX.sym("x0", ocp.nx)  # type: ignore
    x_mat = cs.horzcat(x0, x_mat)
    xu_mat = cs.vertcat(x_mat[:, :-1], u_mat)
    xN = x_mat[:, -1]

    # Input constraints
    inf_x = np.inf * np.ones((ocp.nx,))
    C_lb = np.tile(np.concatenate((ocp.input_constr_box[0], -inf_x)), ocp.N)
    C_ub = np.tile(np.concatenate((ocp.input_constr_box[1], +inf_x)), ocp.N)

    # Cost
    stage_cost = cs.sum2(ocp.stage_cost.map(ocp.N)(xu_mat))
    term_cost = ocp.term_cost(xN)
    ms_vars = cs.vec(cs.vertcat(u_mat, x_mat[:, 1:]))
    ms_cost = cs.Function('f_ms', [ms_vars, x0], [stage_cost + term_cost])

    # Constraints
    g = cs.vertcat(cs.vec(ocp.stage_constr.map(ocp.N)(x_mat[:, :-1])),
                   ocp.term_constr(xN))
    fin_constr, = np.where(np.logical_or(C_lb > -np.inf, C_ub < np.inf))

    # Dynamics
    f_dyn = ocp.f_dynamics.map(ocp.N)
    g_dyn = cs.vec(x_mat[:, 1:] - f_dyn(x_mat[:, :-1], u_mat))
    ms_constr = cs.Function("g_ms", [ms_vars, x0], [cs.vertcat(ms_vars[fin_constr], g, g_dyn)])
    D_lb = np.concatenate((np.tile(ocp.stage_constr_box[0], ocp.N), ocp.term_constr_box[0], np.zeros((ocp.nx * ocp.N,))))
    D_ub = np.concatenate((np.tile(ocp.stage_constr_box[1], ocp.N), ocp.term_constr_box[1], np.zeros((ocp.nx * ocp.N,))))
    D_lb = np.concatenate((C_lb[fin_constr], D_lb))
    D_ub = np.concatenate((C_ub[fin_constr], D_ub))
    C_lb = -np.inf * np.ones(ms_vars.shape)
    C_ub = +np.inf * np.ones(ms_vars.shape)

    assert len(C_lb) == ms_vars.size1()
    assert len(C_ub) == ms_vars.size1()
    assert len(D_lb) == ms_constr.size1_out(0)
    assert len(D_ub) == ms_constr.size1_out(0)

    # Initial guess
    u0_mat = ocp.initial_guess.reshape((ocp.nu, ocp.N), order="F")
    x0_mat = ocp.f_dynamics.mapaccum(ocp.N)(ocp.initial_state, u0_mat)
    initial_guess = cs.vec(cs.vertcat(u0_mat, x0_mat)).full().ravel()

    return MSProblem(
        ocp=ocp,
        state_input_var=ms_vars,
        cost=ms_cost,
        constr=ms_constr,
        C=(C_lb, C_ub),
        D=(D_lb, D_ub),
        initial_guess=initial_guess,
        initial_state=ocp.initial_state.copy(),
        initial_state_var=x0,
        penalty_alm_split=g.size1() if ocp.penalty else 0,
    )

def ocp_to_ms_soft(ocp: OCProblem, μ: np.ndarray) -> MSProblem:
    # Problem variables
    u_mat = cs.SX.sym("u", ocp.nu, ocp.N)  # type: ignore
    x_mat = cs.SX.sym("x", ocp.nx, ocp.N)  # type: ignore
    x0 = cs.SX.sym("x0", ocp.nx)  # type: ignore
    x_mat = cs.horzcat(x0, x_mat)
    xu_mat = cs.vertcat(x_mat[:, :-1], u_mat)
    xN = x_mat[:, -1]

    # Input constraints
    inf_x = np.inf * np.ones((ocp.nx,))
    C_lb = np.tile(np.concatenate((ocp.input_constr_box[0], -inf_x)), ocp.N)
    C_ub = np.tile(np.concatenate((ocp.input_constr_box[1], +inf_x)), ocp.N)

    # Cost
    stage_cost = cs.sum2(ocp.stage_cost.map(ocp.N)(xu_mat))
    term_cost = ocp.term_cost(xN)
    ms_vars = cs.vec(cs.vertcat(u_mat, x_mat[:, 1:]))

    # Constraints
    g = cs.vertcat(cs.vec(ocp.stage_constr.map(ocp.N)(x_mat[:, :-1])),
                   ocp.term_constr(xN))
    D_lb = np.concatenate((np.tile(ocp.stage_constr_box[0], ocp.N), ocp.term_constr_box[0]))
    D_ub = np.concatenate((np.tile(ocp.stage_constr_box[1], ocp.N), ocp.term_constr_box[1]))
    f2 = g - cs.fmax(D_lb, cs.fmin(g, D_ub))
    constr_cost = 0.5 * cs.sum1(μ * f2**2)
    ms_cost = cs.Function('f_ms', [ms_vars, x0], [stage_cost + term_cost + constr_cost])

    # Dynamics
    f_dyn = ocp.f_dynamics.map(ocp.N)
    g_dyn = cs.vec(x_mat[:, 1:] - f_dyn(x_mat[:, :-1], u_mat))
    ms_constr = cs.Function("g_ms", [ms_vars, x0], [g_dyn])
    D_lb = np.zeros((ocp.nx * ocp.N,))
    D_ub = np.zeros((ocp.nx * ocp.N,))

    # Initial guess
    u0_mat = ocp.initial_guess.reshape((ocp.nu, ocp.N), order="F")
    x0_mat = ocp.f_dynamics.mapaccum(ocp.N)(ocp.initial_state, u0_mat)
    initial_guess = cs.vec(cs.vertcat(u0_mat, x0_mat)).full().ravel()

    return MSProblem(
        ocp=ocp,
        state_input_var=ms_vars,
        cost=ms_cost,
        constr=ms_constr,
        C=(C_lb, C_ub),
        D=(D_lb, D_ub),
        initial_guess=initial_guess,
        initial_state=ocp.initial_state.copy(),
        initial_state_var=x0,
    )

def ms_solver_ipopt(ms: MSProblem, opts: dict):
    u = ms.state_input_var
    p = ms.initial_state_var
    nlp = {"x": u, "p": p, "f": ms.cost(u, p), "g": ms.constr(u, p)}
    bounds = {"lbx": ms.C[0], "ubx": ms.C[1], "lbg": ms.D[0], "ubg": ms.D[1]}
    guess = {"x0": ms.initial_guess}
    nlpsol = cs.nlpsol("ms_nlp", "ipopt", nlp, opts)
    return nlpsol, bounds, guess

def ms_extract_states_inputs(ms: MSProblem, sol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Note: includes x0.
    """
    N, nu, nx = ms.ocp.N, ms.ocp.nu, ms.ocp.nx
    nxu = nu + nx
    ux = np.reshape(sol, (nxu, N), order='F')
    x0 = ms.initial_state
    x = np.ravel(ux[nu:nxu, :], order='F')
    u = np.ravel(ux[:nu, :], order='F')
    return np.concatenate((x0, x)), u

def ms_merge_states_inputs(ms: MSProblem, x: np.ndarray, u:np.ndarray) -> np.ndarray:
    """
    Note: ignores x0 (first nx elements of x).
    """
    N, nu, nx = ms.ocp.N, ms.ocp.nu, ms.ocp.nx
    x = np.reshape(x[nx:], (nx, N), order='F')
    u = np.reshape(u, (nu, N), order='F')
    return np.vstack((u, x)).ravel(order="F")

__all__ = [
    'MSProblem',
    'ocp_to_ms',
    'ocp_to_ms_soft',
    'ms_solver_ipopt',
    'ms_extract_states_inputs',
    'ms_merge_states_inputs',
]
