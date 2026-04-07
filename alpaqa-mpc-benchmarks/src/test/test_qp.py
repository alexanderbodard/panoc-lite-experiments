from alpaqa_mpc_benchmarks.formulations.qp import *
import numpy.linalg as la
import numpy as np
import qpalm
import scipy.sparse


def build_qp():
    rng = np.random.default_rng(seed=123)
    n, m, p = 6, 2, 3
    hQ = rng.uniform(-10, 10, (n, n))
    Q = hQ.T @ hQ
    q = rng.uniform(-10, 10, n)
    x_unconstr = la.solve(Q, -q)
    x_ub = np.inf * np.ones(n)
    x_lb = -x_ub
    x_ub[0] = x_unconstr[0] - 0.1
    x_lb[1] = x_unconstr[1] + 0.1
    AG = rng.uniform(-10, 10, (m + p, n))
    AG[:, [0, 1]] = 0
    A, G = AG[:m, :], AG[m:, :]
    b = A @ x_unconstr + rng.uniform(-0.1, 0.1, m)
    h_l, h_u = G @ x_unconstr - 5, G @ x_unconstr + 5
    h_l[1] += 5.5
    h_u[2] -= 5.5
    return GeneralQP(Q=Q, q=q, A=A, b=b, G=G, h_l=h_l, h_u=h_u, x_l=x_lb, x_u=x_ub)


def test_qp_ineq():
    qp = build_qp()
    iqp = InequalityQP(qp=qp, with_bounds_constr=False)

    data = qpalm.Data(iqp.num_var, iqp.num_constr)
    data.Q = iqp.Q
    data.q = iqp.q
    data.c = iqp.c
    data.A = iqp.G
    data.bmin = iqp.h_l
    data.bmax = iqp.h_u
    assert iqp.x_l is None
    assert iqp.x_u is None
    settings = qpalm.Settings()
    settings.eps_abs = 1e-8
    settings.eps_rel = 0
    solver = qpalm.Solver(data, settings)
    solver.solve()

    isol = InequalityQP.Solution(x=solver.solution.x, z=solver.solution.y, w=None)
    sol = iqp.convert_solution(isol)
    e = compute_kkt_error(qp, sol)
    print(e)
    assert 0 <= e.stationarity < 1e-6
    assert 0 <= e.constr_violation < 1e-6
    assert 0 <= e.complementarity < 1e-6


def test_qp_unilateral():
    qp = build_qp()
    iqp = UnilateralQP(qp=qp, with_bounds_constr=False)

    data = qpalm.Data(iqp.num_var, iqp.num_ineq_constr + iqp.num_eq_constr)
    data.Q = iqp.Q
    data.q = iqp.q
    data.c = iqp.c
    data.A = scipy.sparse.vstack((iqp.G, iqp.A), format="csc")
    data.bmin = np.concatenate((-np.inf * np.ones_like(iqp.h), iqp.b))
    data.bmax = np.concatenate((iqp.h, iqp.b))
    assert iqp.x_l is None
    assert iqp.x_u is None
    settings = qpalm.Settings()
    settings.eps_abs = 1e-8
    settings.eps_rel = 0
    solver = qpalm.Solver(data, settings)
    solver.solve()

    z, y = (
        solver.solution.y[: iqp.num_ineq_constr],
        solver.solution.y[iqp.num_ineq_constr :],
    )
    isol = UnilateralQP.Solution(x=solver.solution.x, y=y, z=z, w=None)
    sol = iqp.convert_solution(isol)
    e = compute_kkt_error(qp, sol)
    print(e)
    assert 0 <= e.stationarity < 1e-6
    assert 0 <= e.constr_violation < 1e-6
    assert 0 <= e.complementarity < 1e-6
