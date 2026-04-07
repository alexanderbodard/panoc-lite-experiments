from __future__ import annotations

import warnings

import numpy as np
import numpy.linalg as la
import scipy.sparse
import casadi as cs
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

from .ocp import OCProblem

if TYPE_CHECKING:
    import qpalm


@dataclass
class QPProblem:
    ocp: OCProblem | None
    QRS: np.ndarray  # Stage cost Hessians (N, nx+nu, nx+nu)
    QN: np.ndarray  # Terminal cost Hessian (nx, nx)
    AB: np.ndarray  # Dynamics Jacobians (N, nx, nx+nu)
    CD: np.ndarray  # Stage constraint Jacobians (N, ny, nx+nu)
    CN: np.ndarray  # Terminal constraint Jacobian (ny_N, nx)
    qr: np.ndarray  # Linear cost term (N×(nx+nu)+nx)
    rhs_eq: np.ndarray  # Right-hand side of dynamics constraints ((N+1)×n)
    rhs_lb: np.ndarray  # Right-hand side of the general constraints (N×ny+ny_N)
    rhs_ub: np.ndarray  # Right-hand side of the general constraints (N×ny+ny_N)
    x_lb: np.ndarray | None = None  # Bound constraints
    x_ub: np.ndarray | None = None  # Bound constraints
    c: float = 0.0  # Constant cost term

    @property
    def data(self):
        return {
            field.name: np.asfortranarray(getattr(self, field.name))
            for field in fields(self)
            if field.name != "ocp" and getattr(self, field.name) is not None
        }


def _has_constr(box: tuple[np.ndarray, np.ndarray]):
    return np.logical_or(np.isfinite(box[0]), np.isfinite(box[1]))


"""
            ⎲ [ Δxᵢ ]ᵀ[ Q  Sᵀ] [ Δxᵢ ]   [ Δxᵢ ]ᵀ[ qᵢ ]
minimize    ⎳ [ Δuᵢ ] [ S  R ] [ Δuᵢ ] + [ Δuᵢ ]ᵀ[ rᵢ ]  + ΔxₙᵀQₙ Δxₙ + Δxₙᵀqₙ + c

subject to  Δxᵢ₊₁ = Aᵢ Δxᵢ₊₁ + Bᵢ Δuᵢ + f(xᵢ, uᵢ) - xᵢ
            lbuᵢ - uᵢ  ≤  Δuᵢ  ≤  ubuᵢ - uᵢ
            lbcᵢ - c(xᵢ, uᵢ)  ≤  Cᵢ Δxᵢ + Dᵢ Δuᵢ  ≤  ubcᵢ - c(xᵢ, uᵢ)
"""


def ocp_to_qp(
    ocp: OCProblem,
    u: np.ndarray,
    x: np.ndarray,
    y: np.ndarray | None = None,
    x0: np.ndarray | None = None,
    *,
    gauss_newton: bool = True,
    separate_box_constr=False,
) -> QPProblem:

    if not gauss_newton:
        msg = "Hessian of the Lagrangian is not yet implemented, "
        msg += "use gauss_newton=True."
        raise NotImplementedError(msg)
    if x0 is None:
        x0 = ocp.initial_state
    N, nu, nx, nc, nc_N = ocp.N, ocp.nu, ocp.nx, ocp.nc, ocp.nc_N
    # print(f"{N=}, {nu=}, {nx=}, {nc=}, {nc_N=}")

    # Problem variables
    u_mat = u.reshape((nu, N), order="F")
    x_mat = x.reshape((nx, N + 1), order="F")
    xsym, usym = cs.SX.sym("x", nx), cs.SX.sym("u", nu)
    xusym = cs.vertcat(xsym, usym)

    # Dynamics
    f_dyn = ocp.f_dynamics.map(ocp.N)
    fxu = np.array(f_dyn(x_mat[:, :-1], u_mat))
    rhs_eq = np.concatenate((x0, fxu.reshape(-1, order="F"))) - x
    Jf_dyn_xpr = cs.jacobian(ocp.f_dynamics(xsym, usym), xusym)
    Jf_dyn = cs.Function("Jf_dyn", [xsym, usym], [Jf_dyn_xpr]).map(ocp.N)
    Jxu = np.array(Jf_dyn(x_mat[:, -1], u_mat))
    assert Jxu.shape == (nx, (nx + nu) * N)
    AB = Jxu.reshape((nx, nx + nu, N), order="F")
    assert np.all(AB[:, :, 0] - Jxu[:, : nx + nu] == 0)
    AB = AB.transpose([2, 0, 1])
    assert AB.shape == (N, nx, nx + nu)

    # Input constraints
    finite_box_constr = _has_constr(ocp.input_constr_box)
    nb = 0 if separate_box_constr else np.count_nonzero(finite_box_constr)
    ny = nb + nc
    ny_N = nc_N
    CD = np.zeros((N, max(ny, ny_N), nx + nu))
    if not separate_box_constr:
        CD[:, :nb, nx:] = np.eye(nu)[finite_box_constr, :]
    # Stage constraints
    g_con = ocp.stage_constr.map(ocp.N)
    gxu = np.array(g_con(x_mat[:, :-1]))
    assert gxu.shape == (nc, N)
    Jg_con_xpr = cs.jacobian(ocp.stage_constr(xsym), xsym)
    Jg_con = cs.Function("Jg_con", [xsym], [Jg_con_xpr]).map(ocp.N)
    Jxu_cs = np.array(Jg_con(x_mat[:, :-1]))
    assert Jxu_cs.shape == (nc, nx * N)
    Jxu = Jxu_cs.reshape((nc, nx, N), order="F")
    assert np.all(Jxu[:, :, 0] - Jxu_cs[:, :nx] == 0)
    Jxu = Jxu.transpose([2, 0, 1])
    assert Jxu.shape == (N, nc, nx)
    CD[:, nb:ny, :nx] = Jxu
    g_lb = np.tile(ocp.stage_constr_box[0], (N, 1)).T
    g_ub = np.tile(ocp.stage_constr_box[1], (N, 1)).T
    if separate_box_constr:
        rhs_lb = (g_lb - gxu).reshape(-1, order="F")
        rhs_ub = (g_ub - gxu).reshape(-1, order="F")
        state_box = -np.inf * np.ones(nx), +np.inf * np.ones(nx)
        stage_box_l = np.concatenate((state_box[0], ocp.input_constr_box[0]))
        stage_box_u = np.concatenate((state_box[1], ocp.input_constr_box[1]))
        x_lb = np.concatenate((np.tile(stage_box_l, (N,)), state_box[0]))
        x_ub = np.concatenate((np.tile(stage_box_u, (N,)), state_box[1]))
    else:
        u_lb = np.tile(ocp.input_constr_box[0][finite_box_constr], (N, 1)).T
        rhs_lb = np.vstack((u_lb - u_mat, g_lb - gxu)).reshape(-1, order="F")
        u_ub = np.tile(ocp.input_constr_box[1][finite_box_constr], (N, 1)).T
        rhs_ub = np.vstack((u_ub - u_mat, g_ub - gxu)).reshape(-1, order="F")
        x_lb = None
        x_ub = None

    # Terminal constraints
    gNx = np.array(ocp.term_constr(x_mat[:, -1])).reshape(-1)
    Jg_con_xpr = cs.jacobian(ocp.term_constr(xsym), xsym)
    Jg_con = cs.Function("Jg_con", [xsym], [Jg_con_xpr])
    CN = np.array(Jg_con(x_mat[:, -1]))
    assert CN.shape == (ny_N, nx)
    rhs_lb = np.concatenate((rhs_lb, ocp.term_constr_box[0] - gNx))
    rhs_ub = np.concatenate((rhs_ub, ocp.term_constr_box[1] - gNx))

    # Stage cost
    fxu_stages = ocp.stage_cost.map(N)(cs.vertcat(x_mat[:, :-1], u_mat))
    Hf_obj_xpr, gr_f_obj_xpr = cs.hessian(ocp.stage_cost(xusym), xusym)
    Hf_obj = cs.Function("Hf_obj", [xsym, usym], [Hf_obj_xpr]).map(ocp.N)
    gr_f_obj = cs.Function("gr_f_obj", [xsym, usym], [gr_f_obj_xpr]).map(ocp.N)
    Hxu_cs = np.array(Hf_obj(x_mat[:, :-1], u_mat))
    assert Hxu_cs.shape == (nx + nu, (nx + nu) * N)
    Hxu = Hxu_cs.reshape((nx + nu, nx + nu, N), order="F")
    assert np.all(Hxu[:, :, 0] - Hxu_cs[:, : nx + nu] == 0)
    QRS = Hxu.transpose([2, 0, 1])
    assert QRS.shape == (N, nx + nu, nx + nu)
    grxu = np.array(gr_f_obj(x_mat[:, :-1], u_mat))
    assert grxu.shape == (nx + nu, N)
    qr = grxu.reshape(-1, order="F")

    # Terminal cost
    c = cs.sum2(fxu_stages) + ocp.term_cost(x_mat[:, -1])
    Hf_obj_xpr, gr_f_obj_xpr = cs.hessian(ocp.term_cost(xsym), xsym)
    Hf_obj = cs.Function("Hf_obj", [xsym], [Hf_obj_xpr])
    gr_f_obj = cs.Function("gr_f_obj", [xsym], [gr_f_obj_xpr])
    QN = np.array(Hf_obj(x_mat[:, -1]))
    assert QN.shape == (nx, nx)
    qN = np.array(gr_f_obj(x_mat[:, -1])).reshape(-1)
    assert qN.shape == (nx,)
    qr = np.concatenate((qr, qN))

    return QPProblem(
        ocp=ocp,
        QRS=QRS,
        QN=QN,
        AB=AB,
        CD=CD,
        CN=CN,
        qr=qr,
        rhs_eq=rhs_eq,
        rhs_lb=rhs_lb,
        rhs_ub=rhs_ub,
        x_lb=x_lb,
        x_ub=x_ub,
        c=c,
    )

    if 0:  # may be useful later when we add mixed state-input constraints
        g_con = ocp.stage_constr.map(ocp.N)
        gxu = np.array(g_con(x_mat[:, :-1], u_mat))
        Jg_con_xpr = cs.jacobian(ocp.stage_constr(xsym, usym), xusym)
        Jg_con = cs.Function("Jg_con", [xsym, usym], [Jg_con_xpr]).map(ocp.N)
        Jxu_cs = np.array(Jg_con(x_mat[:, :-1], u_mat))
        assert Jxu_cs.shape == (nc, (nx + nu) * N)
        Jxu = Jxu_cs.reshape((nc, nx + nu, N), order="F")
        assert np.all(Jxu[:, :, 0] - Jxu_cs[:, : nx + nu] == 0)
        Jxu = Jxu.transpose([2, 0, 1])
        assert Jxu.shape == (N, nc, nx + nu)


def qp_to_qpalm(qp: QPProblem, *, eliminate_zeros=True) -> "qpalm.Data":
    import qpalm
    import scipy.sparse as spa

    N, nx, nxu = qp.AB.shape
    _, ny, _ = qp.CD.shape
    ny_N, _ = qp.CN.shape

    m_ineq = N * ny + ny_N
    m_eq = (N + 1) * nx
    n = N * nxu + nx
    m = m_ineq + m_eq

    data = qpalm.Data(n=n, m=m)
    Q = spa.block_diag((*qp.QRS, qp.QN), format="csc")
    A_ineq = spa.block_diag((*qp.CD, qp.CN), format="csc")
    A_eq = spa.lil_array((m_eq, n))
    for i in range(N):
        inx = i * nx
        inxu = i * nxu
        A_eq[inx : inx + nx, inxu : inxu + nx] = spa.eye(nx)
        A_eq[inx + nx : inx + 2 * nx, inxu : inxu + nxu] = -qp.AB[i, :, :]
    A_eq[-nx:, -nx:] = spa.eye(nx)
    A = spa.vstack((A_ineq, A_eq), format="csc")
    if eliminate_zeros:
        Q.eliminate_zeros()
        A.eliminate_zeros()
    data.Q = Q
    data.A = A
    data.q = qp.qr
    data.bmin = np.concatenate((qp.rhs_lb, qp.rhs_eq))
    data.bmax = np.concatenate((qp.rhs_ub, qp.rhs_eq))
    data.c = qp.c

    return data


@dataclass
class GeneralQP:
    """
    minimize  ½ xᵀQ x + qᵀx + c
    s.t.            Ax = b
              h_l ≤ Gx ≤ h_u
              x_l ≤  x ≤ x_u
    """

    Q: np.ndarray | scipy.sparse.csc_array
    q: np.ndarray
    A: np.ndarray | scipy.sparse.csc_array
    b: np.ndarray
    G: np.ndarray | scipy.sparse.csc_array
    h_l: np.ndarray
    h_u: np.ndarray
    x_l: np.ndarray | None = None
    x_u: np.ndarray | None = None
    c: float = 0.0

    @property
    def num_var(self) -> int:
        assert self.Q.shape[0] == self.Q.shape[1]
        assert self.Q.shape[0] == len(self.q)
        assert self.Q.shape[0] == self.A.shape[1]
        assert self.Q.shape[0] == self.G.shape[1]
        assert self.x_l is None or self.Q.shape[0] == len(self.x_l)
        assert self.x_u is None or self.Q.shape[0] == len(self.x_u)
        return int(self.Q.shape[0])

    @property
    def num_eq_constr(self) -> int:
        assert self.A.shape[0] == len(self.b)
        return int(self.A.shape[0])

    @property
    def num_ineq_constr(self) -> int:
        assert self.G.shape[0] == len(self.h_l)
        assert self.G.shape[0] == len(self.h_u)
        return int(self.G.shape[0])

    @dataclass
    class Solution:
        x: np.ndarray  # primal variables
        y: np.ndarray  # multipliers corresponding to Ax = b
        z: np.ndarray  # multipliers corresponding to h_l ≤ Gx ≤ h_u
        w: np.ndarray | None  # multipliers corresponding to x_l ≤ x ≤ x_u


@dataclass
class KKTError:
    stationarity: float
    constr_violation: float
    complementarity: float
    bounds_violation: float = np.nan
    eq_constr_violation: float = np.nan
    ineq_constr_violation: float = np.nan
    ineq_complementarity: float = np.nan
    bounds_complementarity: float = np.nan


def compute_kkt_error(qp: GeneralQP, s: GeneralQP.Solution):
    dual_res = qp.Q @ s.x + qp.q + qp.A.T @ s.y + qp.G.T @ s.z
    if s.w is not None:
        dual_res += s.w
    Gx = qp.G @ s.x
    prim_res_eq = qp.A @ s.x - qp.b
    prim_res_ineq = Gx - np.clip(Gx, qp.h_l, qp.h_u)  # h_l ≤ Gx ≤ h_u
    stat = la.norm(dual_res, np.inf)
    viol_eq = la.norm(prim_res_eq, np.inf) if prim_res_eq.size else 0.0
    viol_ineq = la.norm(prim_res_ineq, np.inf) if prim_res_ineq.size else 0.0
    comp_ineq = la.norm(s.z * prim_res_ineq, np.inf) if prim_res_ineq.size else 0.0
    viol = np.fmax(viol_eq, viol_ineq)
    comp = comp_ineq
    viol_box = comp_box = 0.0
    if qp.x_l is not None or qp.x_u is not None:
        x_l = -np.inf * np.ones_like(s.x) if qp.x_l is None else qp.x_l
        x_u = +np.inf * np.ones_like(s.x) if qp.x_u is None else qp.x_u
        prim_res_box = s.x - np.clip(s.x, x_l, x_u)  # x_l ≤ x ≤ x_u
        viol_box = la.norm(prim_res_box, np.inf)
        comp_box = 0.0 if s.w is None else la.norm(s.w * prim_res_box, np.inf)
        viol = np.fmax(viol, viol_box)
        comp = np.fmax(comp, comp_box)
    return KKTError(
        stationarity=float(stat),
        constr_violation=float(viol),
        complementarity=float(comp),
        eq_constr_violation=float(viol_eq),
        ineq_constr_violation=float(viol_ineq),
        bounds_violation=float(viol_box),
        ineq_complementarity=float(comp_ineq),
        bounds_complementarity=float(comp_box),
    )


def qp_to_sparse_qp_new(
    qp: QPProblem, *, eliminate_zeros=True, full_constr=False, optimize_box_constr=False
) -> GeneralQP:
    import scipy.sparse as spa

    N, nx, nxu = qp.AB.shape
    m_eq = (N + 1) * nx
    n = N * nxu + nx

    Q: spa.csc_array = spa.block_diag((*qp.QRS, qp.QN), format="csc")
    G: spa.csc_array = spa.block_diag((*qp.CD, qp.CN), format="csc")
    Alil = spa.lil_array((m_eq, n))
    for i in range(N):
        inx = i * nx
        inxu = i * nxu
        Alil[inx : inx + nx, inxu : inxu + nx] = spa.eye(nx)
        Alil[inx + nx : inx + 2 * nx, inxu : inxu + nxu] = -qp.AB[i, :, :]
    Alil[-nx:, -nx:] = spa.eye(nx)
    A: spa.csc_array = Alil.tocsc()
    for M in (Q, G, A):
        M.check_format()
        M.sort_indices()
    if eliminate_zeros:
        for M in (Q, G, A):
            M.eliminate_zeros()
    if full_constr:
        i_lub = np.ones(qp.rhs_lb.shape, dtype=np.bool)
    else:
        i_lub = np.logical_or(np.isfinite(qp.rhs_lb), np.isfinite(qp.rhs_ub))
    G = G[i_lub, :].tocsc()
    h_l, h_u = qp.rhs_lb[i_lub], qp.rhs_ub[i_lub]

    x_lb, x_ub = qp.x_lb, qp.x_ub
    if optimize_box_constr:
        if x_lb is None:
            x_lb = -np.inf * np.ones(n)
        if x_ub is None:
            x_ub = +np.inf * np.ones(n)
        # Find rows with a single nonzero element
        i_box = np.bincount(G.indices, minlength=G.shape[0]) == 1
        h_lbox, h_ubox = h_l[i_box], h_u[i_box]
        G_box = G[i_box, :].tocsc()
        G = G[np.logical_not(i_box), :].tocsc()
        h_l, h_u = h_l[np.logical_not(i_box)], h_u[np.logical_not(i_box)]
        for c in range(G_box.shape[1]):
            i0, i1 = G_box.indptr[c], G_box.indptr[c + 1]
            for i in range(i0, i1):
                r = G_box.indices[i]
                Grc = G_box.data[i]
                if Grc > 0:
                    x_lb[c] = np.fmax(x_lb[c], h_lbox[r] / Grc)
                    x_ub[c] = np.fmin(x_ub[c], h_ubox[r] / Grc)
                elif Grc < 0:
                    x_lb[c] = np.fmax(x_lb[c], h_ubox[r] / Grc)
                    x_ub[c] = np.fmin(x_ub[c], h_lbox[r] / Grc)

    return GeneralQP(
        Q=Q,
        q=qp.qr,
        A=A,
        b=qp.rhs_eq,
        G=G,
        h_l=h_l,
        h_u=h_u,
        x_l=x_lb,
        x_u=x_ub,
        c=qp.c,
    )


def _sparse_identity_matrix_rows(ix):
    m, n = np.sum(ix, dtype=np.int64), len(ix)
    return scipy.sparse.csc_array(
        (np.ones(m), np.arange(m), np.cumulative_sum(ix, include_initial=True)),
        shape=(m, n),
    )


@dataclass
class UnilateralQP:
    """
    minimize  ½ xᵀQ x + qᵀx + c
    s.t.            Ax = b
                    Gx ≤ h
              x_l ≤  x ≤ x_u
    """

    qp: GeneralQP
    with_bounds_constr: bool = True

    @property
    def Q(self):
        return self.qp.Q

    @property
    def q(self):
        return self.qp.q

    @property
    def A(self):
        return self.qp.A

    @property
    def b(self):
        return self.qp.b

    @property
    def G(self):
        i_l, i_u = np.isfinite(self.qp.h_l), np.isfinite(self.qp.h_u)
        if self.with_bounds_constr:
            Gs = -self.qp.G[i_l, :], self.qp.G[i_u, :]
        else:
            Gs = ()
            if self.qp.x_l is not None:
                i_xl = np.isfinite(self.qp.x_l)
                Gs += (-_sparse_identity_matrix_rows(i_xl),)
            if self.qp.x_u is not None:
                i_xu = np.isfinite(self.qp.x_u)
                Gs += (_sparse_identity_matrix_rows(i_xu),)
            Gs += -self.qp.G[i_l, :], self.qp.G[i_u, :]
        return scipy.sparse.vstack(Gs, format="csc")

    @property
    def h(self):
        i_l, i_u = np.isfinite(self.qp.h_l), np.isfinite(self.qp.h_u)
        if self.with_bounds_constr:
            hs = -self.qp.h_l[i_l], self.qp.h_u[i_u]
        else:
            hs = ()
            if self.qp.x_l is not None:
                i_xl = np.isfinite(self.qp.x_l)
                hs += (-self.qp.x_l[i_xl],)
            if self.qp.x_u is not None:
                i_xu = np.isfinite(self.qp.x_u)
                hs += (self.qp.x_u[i_xu],)
            hs += -self.qp.h_l[i_l], self.qp.h_u[i_u]
        return np.concatenate(hs)

    @property
    def x_l(self):
        if self.with_bounds_constr:
            return self.qp.x_l
        return None

    @property
    def x_u(self):
        if self.with_bounds_constr:
            return self.qp.x_u
        return None

    @property
    def c(self):
        return self.qp.c

    @property
    def num_var(self) -> int:
        return self.qp.num_var

    @property
    def num_eq_constr(self) -> int:
        return self.qp.num_eq_constr

    @property
    def num_ineq_constr(self) -> int:
        assert self.G.shape[0] == len(self.h)
        return int(self.G.shape[0])

    @dataclass
    class Solution:
        x: np.ndarray  # primal variables
        y: np.ndarray  # multipliers corresponding to Ax = b
        z: np.ndarray  # multipliers corresponding to Gx ≤ h
        w: np.ndarray | None  # multipliers corresponding to x_l ≤ x ≤ x_u

    def convert_solution(self, s: Solution) -> GeneralQP.Solution:
        i_l, i_u = np.isfinite(self.qp.h_l), np.isfinite(self.qp.h_u)
        nl, nu = np.sum(i_l, dtype=np.int64), np.sum(i_u, dtype=np.int64)
        zl, zu = np.zeros_like(self.qp.h_l), np.zeros_like(self.qp.h_u)
        zz = np.asarray(s.z)
        if np.any(zz < 0):
            warnings.warn("Negative Lagrange multipliers detected")
        if not self.with_bounds_constr:
            assert s.w is None or np.all(s.w == 0)
            w, wl = None, None
            if self.qp.x_l is not None:
                i_xl = np.isfinite(self.qp.x_l)
                nlx = np.sum(i_xl, dtype=np.int64)
                wl = np.zeros_like(self.qp.x_l)
                wl[i_xl], zz = zz[:nlx], zz[nlx:]
            if self.qp.x_u is not None:
                i_xu = np.isfinite(self.qp.x_u)
                nux = np.sum(i_xu, dtype=np.int64)
                wu = np.zeros_like(self.qp.x_u)
                wu[i_xu], zz = zz[:nux], zz[nux:]
                if wl is None:
                    w = wu
                else:
                    w = np.where(wl > wu, -wl, wu)
        else:
            w = s.w
        assert len(zz) == nl + nu
        zl[i_l], zu[i_u] = zz[:nl], zz[nl:]
        z = np.where(zl > zu, -zl, zu)
        return GeneralQP.Solution(x=s.x, y=s.y, z=z, w=w)


@dataclass
class InequalityQP:
    """
    minimize  ½ xᵀQ x + qᵀx + c
    s.t.      h_l ≤ Gx ≤ h_u
              x_l ≤  x ≤ x_u
    """

    qp: GeneralQP
    with_bounds_constr: bool = True

    @property
    def Q(self):
        return self.qp.Q

    @property
    def q(self):
        return self.qp.q

    @property
    def G(self):
        if not self._includes_box_constr_in_G():
            Gs = self.qp.G, self.qp.A
        else:
            Ix = _sparse_identity_matrix_rows(self._i_x)
            Gs = Ix, self.qp.G, self.qp.A
        return scipy.sparse.vstack(Gs, format="csc")

    @property
    def h_l(self):
        if not self._includes_box_constr_in_G():
            return np.concatenate((self.qp.h_l, self.qp.b))
        else:
            return np.concatenate((self.qp.x_l[self._i_x], self.qp.h_l, self.qp.b))

    @property
    def h_u(self):
        if not self._includes_box_constr_in_G():
            return np.concatenate((self.qp.h_u, self.qp.b))
        else:
            return np.concatenate((self.qp.x_u[self._i_x], self.qp.h_u, self.qp.b))

    @property
    def x_l(self):
        if self.with_bounds_constr:
            return self.qp.x_l
        return None

    @property
    def x_u(self):
        if self.with_bounds_constr:
            return self.qp.x_u
        return None

    @property
    def c(self):
        return self.qp.c

    def _includes_box_constr_in_G(self):
        if self.with_bounds_constr:
            return False
        if (self.qp.x_l is None) != (self.qp.x_u is None):
            msg = "qp.x_l and qp.x_u should both be None or both non-None"
            raise ValueError(msg)
        return self.qp.x_l is not None

    @property
    def num_var(self):
        return self.qp.num_var

    @property
    def num_constr(self):
        if not self._includes_box_constr_in_G():
            return self.qp.num_ineq_constr + self.qp.num_eq_constr
        else:
            n_bounds = np.sum(self._i_x, dtype=np.int64)
            return n_bounds + self.qp.num_ineq_constr + self.qp.num_eq_constr

    @property
    def _i_x(self):
        return np.logical_or(np.isfinite(self.qp.x_l), np.isfinite(self.qp.x_u))

    @dataclass
    class Solution:
        x: np.ndarray  # primal variables
        z: np.ndarray  # multipliers corresponding to h_l ≤ Gx ≤ h_u
        w: np.ndarray | None  # multipliers corresponding to x_l ≤ x ≤ x_u

    def convert_solution(self, s: Solution) -> GeneralQP.Solution:
        if not self._includes_box_constr_in_G():
            y, z = s.z[self.qp.num_ineq_constr :], s.z[: self.qp.num_ineq_constr]
            return GeneralQP.Solution(x=s.x, y=y, z=z, w=s.w)
        else:
            i_x = self._i_x
            n_x = np.sum(i_x, dtype=np.int64)
            w = np.zeros_like(s.x)
            ww, zy = s.z[:n_x], s.z[n_x:]
            w[i_x] = ww
            y, z = zy[self.qp.num_ineq_constr :], zy[: self.qp.num_ineq_constr]
            return GeneralQP.Solution(x=s.x, y=y, z=z, w=w)


def qp_to_sparse_qp(
    qp: QPProblem, *, eliminate_zeros=True, bilateral=False, full_constr=False
) -> dict:
    import scipy.sparse as spa

    N, nx, nxu = qp.AB.shape
    _, ny, _ = qp.CD.shape
    ny_N, _ = qp.CN.shape

    m_eq = (N + 1) * nx
    n = N * nxu + nx

    Q = spa.block_diag((*qp.QRS, qp.QN), format="csc")
    G = spa.block_diag((*qp.CD, qp.CN), format="csc")
    A = spa.lil_array((m_eq, n))
    for i in range(N):
        inx = i * nx
        inxu = i * nxu
        A[inx : inx + nx, inxu : inxu + nx] = spa.eye(nx)
        A[inx + nx : inx + 2 * nx, inxu : inxu + nxu] = -qp.AB[i, :, :]
    A[-nx:, -nx:] = spa.eye(nx)
    A = A.tocsc()
    if eliminate_zeros:
        Q.eliminate_zeros()
        A.eliminate_zeros()
        G.eliminate_zeros()
    q = qp.qr
    b = qp.rhs_eq
    if bilateral:
        if full_constr:
            i_lub = np.ones(qp.rhs_lb.shape, dtype=np.bool)
        else:
            i_lub = np.logical_or(np.isfinite(qp.rhs_lb), np.isfinite(qp.rhs_ub))
        G = G[i_lub, :].tocsc()
        h_l, h_u = qp.rhs_lb[i_lub], qp.rhs_ub[i_lub]
        return dict(P=Q, q=q, G=G, h_l=h_l, h_u=h_u, A=A, b=b)
    else:
        if full_constr:
            i_lb = i_ub = np.ones(qp.rhs_lb.shape, dtype=np.bool)
        else:
            i_lb, i_ub = np.isfinite(qp.rhs_lb), np.isfinite(qp.rhs_ub)
        G = spa.vstack((-G[i_lb, :], G[i_ub, :]), format="csc")
        h = np.concatenate((-qp.rhs_lb[i_lb], qp.rhs_ub[i_ub]))
        return dict(P=Q, q=q, G=G, h=h, A=A, b=b)
    # TODO: isolate box constraints?


def reconstruct_multipliers(
    qp: QPProblem, y: np.ndarray, *, bilateral=False, includes_eq=False
) -> np.ndarray:
    m_ineq, m_eq = len(qp.rhs_lb), len(qp.rhs_eq)
    λ = np.zeros(0)
    if bilateral:
        if includes_eq:
            if len(y) == m_ineq + m_eq:
                return y
            if m_eq != 0:
                λ = y[-m_eq:]
                y = y[:-m_eq]
        elif len(y) == m_ineq:
            return y
        i_lub = np.logical_or(np.isfinite(qp.rhs_lb), np.isfinite(qp.rhs_ub))
        y_full = np.zeros(m_ineq)
        y_full[i_lub] = y
        return np.concatenate((y_full, λ)) if includes_eq else y_full
    else:
        if includes_eq:
            if len(y) == 2 * m_ineq + m_eq:
                return y
            if m_eq != 0:
                λ = y[-m_eq:]
                y = y[:-m_eq]
        elif len(y) == 2 * m_ineq:
            return y
        i_lb, i_ub = np.isfinite(qp.rhs_lb), np.isfinite(qp.rhs_ub)
        i_lub = np.concatenate((i_lb, i_ub))
        y_full = np.zeros(2 * m_ineq)
        y_full[i_lub] = y
        return np.concatenate((y_full, λ)) if includes_eq else y_full


def qp_extract_states_inputs(
    qp: QPProblem, sol: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    N, nu, nx = qp.ocp.N, qp.ocp.nu, qp.ocp.nx
    nxu = nu + nx
    ux = np.reshape(sol[:-nx], (nxu, N), order="F")
    x = np.concatenate((ux[:nx, :].ravel(order="F"), sol[-nx:]))
    u = ux[nx:, :].ravel(order="F")
    return x, u


def qp_save(qp: QPProblem, data_folder: Path, name: str) -> Path:
    """Saves the QPProblem instance to a .npz file, excluding the 'ocp' field."""
    data_folder.mkdir(parents=True, exist_ok=True)
    file_path = data_folder / f"{name}.npz"
    np.savez(file_path, **qp.data)
    return file_path


def qp_load(file_path: Path) -> QPProblem:
    """Loads a .npz file that was saved by qp_save."""
    data = np.load(file_path, allow_pickle=True)
    qp_data = {"ocp": None}
    for field in fields(QPProblem):
        if field.name in ("ocp", "x_lb", "x_ub") and field.name not in data:
            continue
        if field.name not in data:
            raise KeyError(f"Field '{field.name}' is missing in the .npz file.")
        qp_data[field.name] = data[field.name]
    return QPProblem(**qp_data)


__all__ = [
    "GeneralQP",
    "InequalityQP",
    "KKTError",
    "QPProblem",
    "UnilateralQP",
    "annotations",
    "compute_kkt_error",
    "ocp_to_qp",
    "qp_extract_states_inputs",
    "qp_load",
    "qp_save",
    "qp_to_qpalm",
    "qp_to_sparse_qp",
    "qp_to_sparse_qp_new",
    "reconstruct_multipliers",
]
