import LinearAlgebra as LA

using ProximalAlgorithms, Alpaqa

include("../src/SecondOrderProximalAlgorithms.jl")
using .SecondOrderProximalAlgorithms

using CSV, DataFrames, Plots, DelimitedFiles
using Random, Logging
Random.seed!(1)

LBFGS_BUFFER_SIZE = 25
N = 1
WRITE_OUTPUT = true

PROBLEM_FOLDER = "/home/alexander/Documents/alpaqa.jl/staging/lib/CUTEst/"
PROBLEM_PREFIX = "Thesis"
PROBLEMS = [
    "3PK", 
    "A4X12", 
    "ACOPP14", 
    "ACOPP30", 
    "ACOPR14", 
    "AIRCRFTA", 
    "AIRPORT",
    "ALLINITA", 
    "ALLINITC", 
    "ALSOTAME", 
    "ANTWERP",
    "AVION2",
    "BATCH",
    "BRITGAS", 
    "BT13",
    "C-RELOAD",
    "CANTILVR", 
    "CONCON", 
    "CORE2", 
    "CRESC50", 
    "DALLASM", 
    "DALLASS", 
    "DECONVBNE", 
    "DECONVC", 
    "DECONVNE", 
    "DECONVU", 
    "DEGENLPA", 
    "DEGENLPB",
    "DEMBO7",
    "DISC2",
    "DISCS",
    "DNIEPER",
    "EQC",
    "ERRINBAR",
    "EXPLIN",
    "EXPLIN2",
    "EXPQUAD",
    "FCCU",
    "FEEDLOC",
    "FLETCHER",
    "FLOSP2TM",
    "GAUSSELM",
    "GILBERT",
    "GRIDGENA",
    "GRIDNETA",
    "GRIDNETI",
    "GROUPING",
    "HADAMARD",
    "HANGING",
    "HELSBY",
    "HIMMELBI",
    "HIMMELBJ",
    "HIMMELBK",
    "HIMMELP1",
    "HIMMELP2",
    "HIMMELP3",
    "HIMMELP4",
    "HIMMELP5",
    "HIMMELP6",
    "HOLMES",
    "HONG",
    "HS101",
    "HS102",
    "HS103",
    "HS104",
    "HS105",
    "HS106",
    "HS107",
    "HS108",
    "HS109",
    "HS110",
    "HS111",
    "HS112",
    "HS114",
    "HS116",
    "HS117",
    "HS119",
    "HS13",
    "HS15",
    "HS16",
    "HS17",
    "HS18",
    "HS19",
    "HS2",
    "HS20",
    "HS21MOD",
    "HS23",
    "HS24",
    "HS25",
    "HS25NE",
    "HS2NE",
    "HS30",
    "HS31",
    "HS32",
    "HS33",
    "HS34",
    "HS36",
    "HS37",
    "HS38",
    "HS4",
    "HS41",
    "HS45",
    "HS5",
    "HS54",
    "HS55",
    "HS57",
    "HS59",
    "HS60",
    "HS62",
    "HS63",
    "HS64",
    "HS65",
    "HS66",
    "HS67",
    "HS68",
    "HS69",
    "HS70",
    "HS71",
    "HS72",
    "HS73",
    "HS74",
    "HS75",
    "HS80",
    "HS81",
    "HS83",
    "HS84",
    "HS85",
    "HS86",
    "HS87",
    "HS93",
    "HS95",
    "HS96",
    "HS97",
    "HS98",
    "HS99",
    "HS99EXP",
    "HUBFIT",
    "HVYCRASH",
    "HYDROELL",
    "HYDROELM",
    "HYDROELS",
    "INTEGREQ",
    "JANNSON3",
    "JANNSON4",
    "JUNKTURN",
    "KISSING2",
    "KTMODEL",
    "LAKES",
    "LAUNCH",
    "LEAKNET",
    "LEWISPOL",
    "LIN",
    "LINSPANH",
    "LOADBAL",
    "LOOTSMA",
    "LSNNODOC",
    "LSQFIT",
    "LUKVLI5",
    "MANNE",
    "MARINE",
    "MATRIX2",
    "MCONCON",
    "MESH",
    "MINC44",
    "MINPERM",
    "MINSURFO",
    "MISTAKE",
    "MODEL",
    "MRIBASIS",
    "NGONE",
    "NUFFIELD",
    "NYSTROM5",
    "ODFITS",
    "PFIT1",
    "PFIT2",
    "PFIT3",
    "PFIT4",
    "PORTFL1",
    "PORTFL2",
    "PORTFL3",
    "PORTFL4",
    "PORTFL6",
    "PRODPL0",
    "PRODPL1",
    "QC",
    "QCNEW",
    "READING7",
    "RES",
    "RK23",
    "ROBOT",
    "ROTDISC",
    "S365",
    "S365MOD",
    "S368",
    "SCOND1LS",
    "SMBANK",
    "SMMPSF",
    "SPANHYD",
    "SUPERSIM",
    "SWOPF",
    "SYNTHES1",
    "SYNTHES2",
    "SYNTHES3",
    "TRUSPYR1",
    "TRUSPYR2",
    "TRY-B",
    "TWIRISM1",
    "TWOBARS",
    "WACHBIEG",
    "WATER",
    "YORKNET",
    "ZAMB2-10",
    "ZAMB2-11",
    "ZAMB2-8",
    "ZAMB2-9",
    "ZECEVIC3",
    "ZECEVIC4",
    "ZIGZAG",
    "ZY2",
]

function ProximalAlgorithms.:value_and_gradient(problem::InnerProblem, x)
    return value_and_gradient(problem, x)
end

function ProximalAlgorithms.:prox!(y, problem::InnerProblem, x, gamma)
    return prox!(y, problem, x, gamma)
end

(problem::InnerProblem)(x) = value(problem, x)

with_logger(NullLogger()) do

    # if WRITE_OUTPUT
    #     n_problems = length(PROBLEMS)

    #     if n_problems < 10
    #         io = open("paper-experiments/output/cutest/$(PROBLEM_PREFIX).csv", "w")
    #         writedlm(io, "")
    #         close(io)
    #     else
    #         for i = 1:n_problems ÷ 10 + 1
    #             io = open("paper-experiments/output/cutest/$(PROBLEM_PREFIX)_p$(i).csv", "w")
    #             writedlm(io, "")
    #             close(io)
    #         end
    #     end
    # end

    for (problem_i, PROBLEM) in enumerate(PROBLEMS)

        PROBLEM_PATH = PROBLEM_FOLDER * PROBLEM_PREFIX * "/" * PROBLEM * "/PROBLEM.so"

        problem = load_cutest_problem(PROBLEM_PATH)
        x0, y0 = initial_guess(problem)
        xl, xu = bounds(problem)

        tol = 1e-3
        maxit = 5_000

        ######################
        ### Julia solvers
        ######################

        # ZeroFPR

        # problem = load_casadi_problem(PROBLEM_PATH)
        zfpr_inner_solver = (problem, x, _) -> begin
            zfpr = ProximalAlgorithms.ZeroFPR(
                tol = tol, 
                verbose = false,
                freq = 1,
                maxit = maxit,
                directions = ProximalAlgorithms.LBFGS(LBFGS_BUFFER_SIZE),
                stop = (iter, state) -> LA.norm(max.(min.(state.xbar_prev .- state.At_grad_f_Ax, xu), xl) - state.xbar_prev, Inf) < tol,
            )
            x_zfpr, iters = zfpr(x0 = x, f = problem, g = problem, minimum_gamma = 1e-16)
            copyto!(x, x_zfpr)
            return InnerSolverResult(iters < maxit, iters, tol)
        end
        result_zfpr = run_alpaqa(problem, InnerSolverFunction(zfpr_inner_solver), copy(x0), copy(y0), ["alm.max_penalty=1e6", "alm.max_iter=50", "alm.tolerance=$(tol)", "alm.dual_tolerance=$(tol)"])
        reset_counters(problem)

        iters_zfpr = result_zfpr.num_inner_iter
        eval_f_zfpr = Int(result_zfpr.evaluations.augmented_lagrangian) + Int(result_zfpr.evaluations.augmented_lagrangian_and_gradient) + Int(result_zfpr.evaluations.objective) + Int(result_zfpr.evaluations.objective_and_constraints) + Int(result_zfpr.evaluations.objective_and_gradient)
        grad_f_zfpr = Int(result_zfpr.evaluations.augmented_lagrangian_gradient) + Int(result_zfpr.evaluations.augmented_lagrangian_and_gradient) + Int(result_zfpr.evaluations.lagrangian_gradient) + Int(result_zfpr.evaluations.objective_and_gradient) + Int(result_zfpr.evaluations.objective_gradient)

        # Panoc

        # problem = load_casadi_problem(PROBLEM_PATH)
        panoc_inner_solver = (problem, x, _) -> begin
            panoc = SecondOrderProximalAlgorithms.PANOCplus(
                tol = tol, 
                verbose = false,
                freq = 1,
                maxit = maxit,
                directions = ProximalAlgorithms.LBFGS(LBFGS_BUFFER_SIZE),
                stop = (iter, state) -> LA.norm(max.(min.(state.x_prev .- state.At_grad_f_Ax, xu), xl) - state.x_prev, Inf) < tol,
            )
            x_panoc, iters = panoc(x0 = x, f = problem, g = problem, minimum_gamma = 1e-16)
            copyto!(x, x_panoc)
            return InnerSolverResult(iters < maxit, iters, tol)
        end
        result_panoc = run_alpaqa(problem, InnerSolverFunction(panoc_inner_solver), copy(x0), copy(y0), ["alm.max_penalty=1e6", "alm.max_iter=50", "alm.tolerance=$(tol)", "alm.dual_tolerance=$(tol)"])
        reset_counters(problem)

        iters_panoc = result_panoc.num_inner_iter
        eval_f_panoc = Int(result_panoc.evaluations.augmented_lagrangian) + Int(result_panoc.evaluations.augmented_lagrangian_and_gradient) + Int(result_panoc.evaluations.objective) + Int(result_panoc.evaluations.objective_and_constraints) + Int(result_panoc.evaluations.objective_and_gradient)
        grad_f_panoc = Int(result_panoc.evaluations.augmented_lagrangian_gradient) + Int(result_panoc.evaluations.augmented_lagrangian_and_gradient) + Int(result_panoc.evaluations.lagrangian_gradient) + Int(result_panoc.evaluations.objective_and_gradient) + Int(result_panoc.evaluations.objective_gradient)

        # ZeroFPR++

        # problem = load_casadi_problem(PROBLEM_PATH)
        zfpr_pp_inner_solver = (problem, x, _) -> begin
            zfpr_pp = SecondOrderProximalAlgorithms.ZeroFPRPP(
                tol = tol, 
                verbose = false,
                freq = 1,
                alpha = 1.95,
                maxit = maxit,
                directions = ProximalAlgorithms.LBFGS(LBFGS_BUFFER_SIZE),
                stop = (iter, state) -> LA.norm(max.(min.(state.xbarprox .- state.At_grad_f_Axbarprox, xu), xl) - state.xbarprox, Inf) < tol,
            )
            x_zfpr_pp, iters = zfpr_pp(x0 = x, f = problem, g = problem, minimum_gamma = 1e-16)
            copyto!(x, x_zfpr_pp)
            return InnerSolverResult(iters < maxit, iters, tol)
        end
        result_zfpr_pp = run_alpaqa(problem, InnerSolverFunction(zfpr_pp_inner_solver), copy(x0), copy(y0), ["alm.max_penalty=1e6", "alm.max_iter=50", "alm.tolerance=$(tol)", "alm.dual_tolerance=$(tol)"])
        reset_counters(problem)

        iters_zfpr_pp = result_zfpr_pp.num_inner_iter
        eval_f_zfpr_pp = Int(result_zfpr_pp.evaluations.augmented_lagrangian) + Int(result_zfpr_pp.evaluations.augmented_lagrangian_and_gradient) + Int(result_zfpr_pp.evaluations.objective) + Int(result_zfpr_pp.evaluations.objective_and_constraints) + Int(result_zfpr_pp.evaluations.objective_and_gradient)
        grad_f_zfpr_pp = Int(result_zfpr_pp.evaluations.augmented_lagrangian_gradient) + Int(result_zfpr_pp.evaluations.augmented_lagrangian_and_gradient) + Int(result_zfpr_pp.evaluations.lagrangian_gradient) + Int(result_zfpr_pp.evaluations.objective_and_gradient) + Int(result_zfpr_pp.evaluations.objective_gradient)

        # Panoc++
        ################################
        ### Results
        ################################

        println("")
        println("\t\tZFPR\t\t\t\tPANOC\t\t\t\tZFPR++")
        println("Success: \t$(result_zfpr.success)\t\t\t\t$(result_panoc.success)\t\t\t\t$(result_zfpr_pp.success)")
        println("Iters: \t\t$(iters_zfpr)\t\t\t\t$(iters_panoc)\t\t\t\t$(iters_zfpr_pp)")
        println("# eval f:\t$(eval_f_zfpr)\t\t\t\t$(eval_f_panoc)\t\t\t\t$(eval_f_zfpr_pp)")
        println("# grad f:\t$(grad_f_zfpr)\t\t\t\t$(grad_f_panoc)\t\t\t\t$(grad_f_zfpr_pp)")

        # @assert result_zfpr.success "$(PROBLEM)"
        # @assert result_panoc.success "$(PROBLEM)"
        # @assert result_zfpr_pp.success "$(PROBLEM)"

        if WRITE_OUTPUT
            data = LA.zeros(4, 3)
            data[1, 1:3] .= [
                result_panoc.success ? 1 : 0,
                result_zfpr.success ? 1 : 0,
                result_zfpr_pp.success ? 1 : 0,
            ]
            data[2, 1:3] .= [
                iters_panoc,
                iters_zfpr,
                iters_zfpr_pp,
            ]
            data[3, 1:3] .= [
                eval_f_panoc,
                eval_f_zfpr,
                eval_f_zfpr_pp,
            ]
            data[4, 1:3] .= [
                grad_f_panoc,
                grad_f_zfpr,
                grad_f_zfpr_pp,
            ]

            # io = open("paper-experiments/output/cutest.csv", "a")
            # writedlm(io, data)
            # close(io)


            n_problems = length(PROBLEMS)
            if n_problems < 10
                io = open("paper-experiments/output/cutest/$(PROBLEM_PREFIX).csv", "a")
                writedlm(io, data)
                close(io)
            else
                io = open("paper-experiments/output/cutest/$(PROBLEM_PREFIX)_p$((problem_i - 1) ÷ 10 + 1).csv", "a")
                writedlm(io, data)
                close(io)
            end

        end
    end
end