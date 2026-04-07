import importlib
import alpaqa.casadi_generator as cg
from sys import argv
import numpy as np
import casadi as cs
from alpaqa_mpc_benchmarks.formulations.ocp import OCProblem

formulations: dict[str, cg.SECOND_ORDER_SPEC] = {
    "ocp": "no",
    "ss2p": "psi_prod", "ss2": "full", "ss": "no",
    "ssb2p": "psi_prod", "ssb2": "full", "ssb": "no",
    "msb2": "full", "ms2p": "psi_prod", "ms2": "full", "ms": "no",
}

valid = argv[2] in formulations
if len(argv) < 4 or not valid:
    print(f"Usage:    {argv[0]} <problem-name> ocp|ss|ms <horizon>")
    print("          ocp:   stage-wise optimal control formulation")
    print("          ss:    single-shooting formulation (first order)")
    print("          ssb:   single-shooting formulation (first order, bounds in ALM)")
    print("          ss2:   single-shooting formulation (second order, full hessians)")
    print("          ssb2:  single-shooting formulation (second order, full hessians, bounds in ALM)")
    print("          ss2p:  single-shooting formulation (second order, hessian-vector products)")
    print("          ssb2p: single-shooting formulation (second order, hessian-vector products, bounds in ALM)")
    print("          ms:    multiple-shooting formulation (first order)")
    print("          ms2:   multiple-shooting formulation (second order, full hessians)")
    print("          ms2p:  multiple-shooting formulation (second order, hessian-vector products)")
    print("          msb2:  multiple-shooting formulation (second order, full hessians, bounds in ALM)")
    exit(0 if valid else 1)

name, formulation = argv[1:3]
N = int(argv[3])
module = importlib.import_module("alpaqa_mpc_benchmarks.problems." + name)
if N:
    name += "_" + formulation + "_" + str(N)
else:
    name += "_" + formulation
ocp: OCProblem = module.Problem(N=N if N > 0 else 1)
if formulation == "ocp":
    codegen = cg.generate_casadi_control_problem(
        f=ocp.f_dynamics,
        l=ocp.stage_cost,
        l_N=ocp.term_cost,
        c=ocp.stage_constr,
        c_N=ocp.term_constr,
        name=name,
    )
    codegen.generate()
    cg.write_casadi_control_problem_data(
        name + ".so",
        U=ocp.input_constr_box,
        D=ocp.stage_constr_box,
        D_N=ocp.term_constr_box,
        x_init=ocp.initial_guess,
        param=[],
        penalty_alm_split=ocp.nc,
        penalty_alm_split_N=ocp.nc_N,
    )
elif formulation in ["ss", "ss2", "ss2p"]:
    from alpaqa_mpc_benchmarks.formulations.ss import ocp_to_ss

    ss = ocp_to_ss(ocp)
    codegen = cg.generate_casadi_problem(
        f=ss.cost,
        g=ss.constr,
        name=name,
        second_order=formulations[formulation],
        sym=cs.SX.sym,
    )
    codegen.add(
        cs.Function(
            "extra_func_0",
            [ocp.state_var, ocp.input_var],
            [ocp.f_dynamics(ocp.state_var, ocp.input_var)],
        )
    )
    codegen.generate()
    cg.write_casadi_problem_data(
        name + ".so",
        C=ss.C,
        D=ss.D,
        param=ss.initial_state,
        l1_reg=[],
        penalty_alm_split=ss.penalty_alm_split,
        name=name
    )

    with open(f"{name}.guess.csv", "w") as f:
        np.savetxt(f, [ss.initial_guess], delimiter=",", newline="\n")
elif formulation in ["ssb", "ssb2", "ssb2p"]:
    from alpaqa_mpc_benchmarks.formulations.ss import ocp_to_ss_bounds_alm

    ss = ocp_to_ss_bounds_alm(ocp)
    codegen = cg.generate_casadi_problem(
        f=ss.cost,
        g=ss.constr,
        name=name,
        second_order=formulations[formulation],
        sym=cs.SX.sym,
    )
    codegen.add(
        cs.Function(
            "extra_func_0",
            [ocp.state_var, ocp.input_var],
            [ocp.f_dynamics(ocp.state_var, ocp.input_var)],
        )
    )
    codegen.generate()
    cg.write_casadi_problem_data(
        name + ".so",
        C=ss.C,
        D=ss.D,
        param=ss.initial_state,
        l1_reg=[],
        penalty_alm_split=ss.penalty_alm_split,
        name=name,
    )

    with open(f"{name}.guess.csv", "w") as f:
        np.savetxt(f, [ss.initial_guess], delimiter=",", newline="\n")
elif formulation in ["ms", "ms2", "ms2p", "msb2"]:
    from alpaqa_mpc_benchmarks.formulations.ms import ocp_to_ms, ocp_to_ms_bounds_alm

    ms = ocp_to_ms(ocp) if formulation != "msb2" else ocp_to_ms_bounds_alm(ocp)
    codegen = cg.generate_casadi_problem(
        f=ms.cost,
        g=ms.constr,
        name=name,
        second_order=formulations[formulation],
        sym=cs.SX.sym,
    )
    codegen.add(
        cs.Function(
            "extra_func_0",
            [ocp.state_var, ocp.input_var],
            [ocp.f_dynamics(ocp.state_var, ocp.input_var)],
        )
    )
    codegen.generate()
    cg.write_casadi_problem_data(
        name + ".so",
        C=ms.C,
        D=ms.D,
        param=ms.initial_state,
        l1_reg=[],
        penalty_alm_split=ms.penalty_alm_split,
        name=name
    )

    with open(f"{name}.guess.csv", "w") as f:
        np.savetxt(f, [ms.initial_guess], delimiter=",", newline="\n")
else:
    assert False, "Invalid formulation"
