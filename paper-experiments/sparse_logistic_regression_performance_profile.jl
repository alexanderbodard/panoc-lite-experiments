#!/usr/bin/env julia
include("../src/SecondOrderProximalAlgorithms.jl")
using .SecondOrderProximalAlgorithms

using DelimitedFiles
using Statistics
using Printf
using Plots
pgfplotsx()

# =========================
# Global settings
# =========================

const DIR = "paper-experiments/output/logistic_regression/"
const NAME_END = "_0.01"
const OUTPUT_FILE = "performance_profile" * NAME_END * ".pdf"

# Solver columns to include, using the original column numbering in the files
const SELECTED_SOLVERS = [1, 2, 3]

# Names for all solvers in the original files
const ALL_SOLVER_NAMES = ["PANOC", "ZeroFPR", "ZeroFPR++"]

const DELIM = '\t'

# =========================
# Helper functions
# =========================

function read_problem_file(path::AbstractString)
    data = readdlm(path, DELIM, Float64)

    ndims(data) == 2 || error("File $path does not contain a 2D table.")

    nrows, nsolvers = size(data)
    nrows >= 3 || error("File $path must have at least 3 rows, found $nrows.")

    f_evals = data[2, :]
    g_evals = data[3, :]

    matvecs = f_evals .+ g_evals
    return vec(matvecs)
end

function collect_problem_data(dir::AbstractString)
    suffix = NAME_END * ".csv"
    files = sort(filter(f -> endswith(f, suffix), readdir(dir)))

    isempty(files) && error("No files ending with \"$suffix\" found in directory: $dir")

    problem_names = String[]
    rows = Vector{Vector{Float64}}()
    expected_nsolvers = nothing

    for file in files
        path = joinpath(dir, file)
        matvecs = read_problem_file(path)

        if expected_nsolvers === nothing
            expected_nsolvers = length(matvecs)
        elseif length(matvecs) != expected_nsolvers
            error("File $file has $(length(matvecs)) solvers, expected $expected_nsolvers.")
        end

        push!(problem_names, file)
        push!(rows, matvecs)
    end

    M = reduce(vcat, permutedims.(rows))
    return problem_names, M
end

function validate_selected_solvers(selected::Vector{Int}, nsolvers::Int)
    isempty(selected) && error("SELECTED_SOLVERS is empty.")
    length(unique(selected)) == length(selected) || error("SELECTED_SOLVERS contains duplicates.")

    for s in selected
        1 <= s <= nsolvers || error("Selected solver column $s is out of bounds for $nsolvers solvers.")
    end
end

function select_solvers(M::AbstractMatrix, selected::Vector{Int})
    return M[:, selected]
end

function selected_solver_names(selected::Vector{Int}, nsolvers::Int)
    length(ALL_SOLVER_NAMES) == nsolvers ||
        error("ALL_SOLVER_NAMES has length $(length(ALL_SOLVER_NAMES)), but data has $nsolvers solvers.")

    return ALL_SOLVER_NAMES[selected]
end

function performance_ratios(M::AbstractMatrix{<:Real})
    nproblems, nsolvers = size(M)
    R = fill(Inf, nproblems, nsolvers)

    for p in 1:nproblems
        row = Float64.(M[p, :])
        valid = [isfinite(x) && x > 0 for x in row]

        if !any(valid)
            @warn "Problem $p has no valid solver results; skipping."
            continue
        end

        best = minimum(row[valid])

        for s in 1:nsolvers
            if valid[s]
                R[p, s] = row[s] / best
            end
        end
    end

    return R
end

function profile_curve(ratios::AbstractVector{<:Real}, τgrid::AbstractVector{<:Real})
    n = length(ratios)
    return [count(r -> r <= τ, ratios) / n for τ in τgrid]
end

function print_summary(R::AbstractMatrix{<:Real}, solver_names)
    nproblems, nsolvers = size(R)

    println("\nSummary:")
    for s in 1:nsolvers
        ratios = R[:, s]
        wins = count(r -> r == 1.0, ratios) / nproblems
        solved = count(isfinite, ratios) / nproblems
        @printf("  %-12s  wins: %6.2f%%   solved: %6.2f%%\n",
                solver_names[s], 100*wins, 100*solved)
    end
end

function plot_performance_profile(R::AbstractMatrix{<:Real};
        solver_names,
        outfile::AbstractString)

    nproblems, nsolvers = size(R)

    finite_vals = R[isfinite.(R)]
    max_ratio = isempty(finite_vals) ? 10.0 : maximum(finite_vals)
    τmax = max(2.0, ceil(max_ratio * 1.05, digits=2))
    τgrid = range(1.0, τmax; length=500)

    plt = plot(
        xlabel = "Performance ratio τ",
        ylabel = "ρ(τ)",
        legend = :bottomright,
        lw = 2
    )

    for s in 1:nsolvers
        ρ = profile_curve(R[:, s], τgrid)
        plot!(plt, τgrid, ρ, label=solver_names[s])
    end

    savefig(plt, outfile)
    return plt
end

# =========================
# Main
# =========================

function main()
    problem_names, M_all = collect_problem_data(DIR)
    nproblems, nsolvers_total = size(M_all)

    println("Read $nproblems problems with $nsolvers_total solvers each.")
    println("Matched files ending with \"$(NAME_END).csv\" in:")
    println("  $DIR")

    validate_selected_solvers(SELECTED_SOLVERS, nsolvers_total)

    M = select_solvers(M_all, SELECTED_SOLVERS)
    solver_names = selected_solver_names(SELECTED_SOLVERS, nsolvers_total)

    println("Selected solver columns: $(SELECTED_SOLVERS)")
    println("Selected solver names: ", solver_names)

    R = performance_ratios(M)

    print_summary(R, solver_names)

    outfile = joinpath(DIR, OUTPUT_FILE)
    plot_performance_profile(R; solver_names=solver_names, outfile=outfile)

    println("\nSaved figure to:")
    println("  $outfile")
end

main()