using ProximalAlgorithms, SparseArrays, Plots, Random
using ProximalOperators

include("../src/SecondOrderProximalAlgorithms.jl")
using .SecondOrderProximalAlgorithms

import LinearAlgebra as LA
import Base.eltype

using LIBSVMdata, DelimitedFiles

Random.seed!(1)

maxit = 5000
VERBOSE = false
WRITE_OUTPUT = true

DATASETS = [
    "a1a",
    "a2a",
    "a3a",
    "a4a",
    "a5a",
    "a6a",
    "a7a",
    "a8a",
    "a9a",
    "w1a",
    "w2a",
    "w3a",
    "w4a",
    "w5a",
    "w6a",
    "w7a",
    "w8a",
]

λ_ratios = [
    0.1,
    0.05,
    0.01,
    0.02,
    0.2,
]

struct AffineLogisticLoss{TL}
    f::ProximalOperators.LogisticLoss
    L::TL
    function AffineLogisticLoss{TL}(L::TL) where {TL}
        m = size(L)[1]
        new(
            ProximalOperators.LogisticLoss(
                ones(m),
                1. / m
            ), 
            L
        )
    end
end
AffineLogisticLoss(L :: TL) where {TL} = AffineLogisticLoss{TL}(L)

function (f::AffineLogisticLoss)(x)
    return f.f(f.L*x)
end

function ProximalOperators.:gradient(f::AffineLogisticLoss, x)
    Lx = f.L * x
    grad_fx, fx = ProximalOperators.gradient(f.f, Lx)
    return f.L' * grad_fx, fx
end

function ProximalAlgorithms.:value_and_gradient(f :: AffineLogisticLoss, x)
    Lx = f.L * x
    grad_fx, fx = ProximalOperators.gradient(f.f, Lx)
    return fx, f.L' * grad_fx
end

#########################################
### Define test problem
#########################################

for (DATASET_i, DATASET) in enumerate(DATASETS)
    A, b = load_dataset(DATASET,
        dense   = false,
        replace = false, 
        verbose = true,
    )
    m, n = size(A)
    λ_max = LA.norm(0.5 .* A' * b, Inf) / m

    # Affine transformation
    L = spdiagm(b) * A

    for (λ_ratio_i, λ_ratio) in enumerate(λ_ratios)
        # λ
        λ = λ_ratio * λ_max


        f = AffineLogisticLoss(
            L
        )
        g = ProximalOperators.NormL1(λ)

        f_zfpr = SecondOrderProximalAlgorithms.Counting(f)
        g_zfpr = SecondOrderProximalAlgorithms.Counting(g)
        f_panoc = SecondOrderProximalAlgorithms.Counting(f)
        g_panoc = SecondOrderProximalAlgorithms.Counting(g)
        f_zfpr_pp = SecondOrderProximalAlgorithms.Counting(f)
        g_zfpr_pp = SecondOrderProximalAlgorithms.Counting(g)
        f_panoc_p = SecondOrderProximalAlgorithms.Counting(f)
        g_panoc_p = SecondOrderProximalAlgorithms.Counting(g)

        x0 = randn(n)

        zfpr = ProximalAlgorithms.ZeroFPR(
                tol = 1e-6,
                verbose = VERBOSE,
                freq = 1,
                maxit = maxit,
                directions = ProximalAlgorithms.LBFGS(5),
            )
        x_zfpr, iters_zfpr = zfpr(x0 = x0, f = f_zfpr, g = g_zfpr)

        panoc_p = SecondOrderProximalAlgorithms.PANOCplus(
                tol = 1e-6,
                verbose = VERBOSE,
                freq = 1,
                maxit = maxit,
                directions = ProximalAlgorithms.LBFGS(5),
            )
        x_panoc_p, iters_panoc_p = panoc_p(x0 = x0, f = f_panoc_p, g = g_panoc_p)

        zfpr_pp = SecondOrderProximalAlgorithms.ZeroFPRPP(
                tol = 1e-6,
                verbose = VERBOSE,
                freq = 1,
                alpha = 1.95,
                maxit = maxit,
                directions = ProximalAlgorithms.LBFGS(5),
        )
        x_zfpr_pp, iters_zfpr_pp = zfpr_pp(x0 = x0, f = f_zfpr_pp, g = g_zfpr_pp)

        if VERBOSE || true
            println("")
            println("\t\tZFPR\t\t\t\tPANOC+\t\t\t\tZFPR++")
            println("Iters: \t\t$(iters_zfpr)\t\t\t\t$(iters_panoc_p)\t\t\t\t$(iters_zfpr_pp)")
            println("Objective: \t$(f(x_zfpr) + g(x_zfpr))\t\t$(f(x_panoc_p) + g(x_panoc_p))\t\t$(f(x_zfpr_pp) + g(x_zfpr_pp))")
            println("# eval f:\t$(f_zfpr.eval_count)\t\t\t\t$(f_panoc_p.eval_count)\t\t\t\t$(f_zfpr_pp.eval_count)")
            println("# grad f:\t$(f_zfpr.grad_count)\t\t\t\t$(f_panoc_p.grad_count)\t\t\t\t$(f_zfpr_pp.grad_count)")
            println("# eval g:\t$(g_zfpr.eval_count)\t\t\t\t$(g_panoc_p.eval_count)\t\t\t\t$(g_zfpr_pp.eval_count)")
            println("# prox g:\t$(g_zfpr.prox_count)\t\t\t\t$(g_panoc_p.prox_count)\t\t\t\t$(g_zfpr_pp.prox_count)")
        end

        if WRITE_OUTPUT
            data = LA.zeros(5, 3)
            data[1, 1:3] .= [
                iters_panoc_p,
                iters_zfpr,
                iters_zfpr_pp,
            ]
            data[2, 1:3] .= [
                f_panoc_p.eval_count,
                f_zfpr.eval_count,
                f_zfpr_pp.eval_count,
            ]
            data[3, 1:3] .= [
                f_panoc_p.grad_count,
                f_zfpr.grad_count,
                f_zfpr_pp.grad_count,
            ]
            data[4, 1:3] .= [
                g_panoc_p.eval_count,
                g_zfpr.eval_count,
                g_zfpr_pp.eval_count,
            ]
            data[5, 1:3] .= [
                g_panoc_p.prox_count,
                g_zfpr.prox_count,
                g_zfpr_pp.prox_count,
            ]

            io = open("paper-experiments/output/logistic_regression/logistic_regression_$(DATASET)_$(λ_ratio).csv", "w")
            writedlm(io, data)
            close(io)
        end
    end
end