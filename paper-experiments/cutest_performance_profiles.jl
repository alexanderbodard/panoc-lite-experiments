#!/usr/bin/env julia

using DelimitedFiles
using Printf
using Statistics
using Plots
pgfplotsx()

# =========================
# Global settings
# =========================

const DIR = "paper-experiments/output/cutest/"

# List of CSV files to include
const FILES = [
    "Thesis_p1.csv",
    "Thesis_p2.csv",
    "Thesis_p3.csv",
    "Thesis_p4.csv",
    "Thesis_p5.csv",
    "Thesis_p6.csv",
    "Thesis_p7.csv",
    "Thesis_p8.csv",
    "Thesis_p9.csv",
    "Thesis_p10.csv",
    "Thesis_p11.csv",
    "Thesis_p12.csv",
    "Thesis_p13.csv",
    "Thesis_p14.csv",
    "Thesis_p15.csv",
    "Thesis_p16.csv",
    "Thesis_p17.csv",
    "Thesis_p18.csv",
    "Thesis_p19.csv",
    "Thesis_p20.csv",
    "Thesis_p21.csv",
    "Thesis_p22.csv",
]

# Which solver columns to include in the plots
const SELECTED_SOLVERS = [1, 2, 3]

const ALL_SOLVER_NAMES = [
    "PANOC", "ZeroFPR", "ZeroFPR++"
]

# Delimiter in the files
const DELIM = '\t'   # use ',' if needed

# Output filenames
const OUTFILE_ITERS  = "performance_profile_iters.tex"
const OUTFILE_ORACLE = "performance_profile_fplusg.tex"
const OUTFILE_FEVAL  = "performance_profile_feval.tex"
const OUTFILE_GEVAL  = "performance_profile_geval.tex"

# Plot settings
const PROFILE_POINTS = 500
const MIN_XMAX = 2.0

# =========================
# Read one benchmark file
# =========================

"""
    read_benchmark_file(path)

Reads one file whose rows come in blocks of 4:
  row 1: success flag (1 = success, 0 = fail)
  row 2: iterations
  row 3: function evaluations
  row 4: gradient evaluations

Each column is a solver.

Returns a named tuple with fields:
- success :: Matrix{Bool}
- iters   :: Matrix{Float64}
- feval   :: Matrix{Float64}
- geval   :: Matrix{Float64}

Rows correspond to problems, columns to solvers.
"""
function read_benchmark_file(path::AbstractString)
    data = readdlm(path, DELIM, Float64)

    ndims(data) == 2 || error("File $path does not contain a 2D table.")

    nrows, nsolvers = size(data)
    nrows % 4 == 0 || error("File $path has $nrows rows, which is not a multiple of 4.")

    nproblems = div(nrows, 4)

    success = falses(nproblems, nsolvers)
    iters   = zeros(Float64, nproblems, nsolvers)
    feval   = zeros(Float64, nproblems, nsolvers)
    geval   = zeros(Float64, nproblems, nsolvers)

    for p in 1:nproblems
        r = 4 * (p - 1)
        success[p, :] .= data[r + 1, :] .== 1.0
        iters[p, :]   .= data[r + 2, :]
        feval[p, :]   .= data[r + 3, :]
        geval[p, :]   .= data[r + 4, :]
    end

    return (success=success, iters=iters, feval=feval, geval=geval)
end

# =========================
# Aggregate all files
# =========================

"""
    collect_all_data(dir, files)

Reads all listed files and concatenates all problem blocks.
"""
function collect_all_data(dir::AbstractString, files::Vector{String})
    isempty(files) && error("FILES is empty.")

    success_all = Matrix{Bool}(undef, 0, 0)
    iters_all   = Matrix{Float64}(undef, 0, 0)
    feval_all   = Matrix{Float64}(undef, 0, 0)
    geval_all   = Matrix{Float64}(undef, 0, 0)

    expected_nsolvers = nothing
    total_problems = 0

    for file in files
        path = joinpath(dir, file)
        isfile(path) || error("File not found: $path")

        tbl = read_benchmark_file(path)
        nproblems, nsolvers = size(tbl.iters)

        if expected_nsolvers === nothing
            expected_nsolvers = nsolvers
            success_all = Matrix{Bool}(undef, 0, nsolvers)
            iters_all   = Matrix{Float64}(undef, 0, nsolvers)
            feval_all   = Matrix{Float64}(undef, 0, nsolvers)
            geval_all   = Matrix{Float64}(undef, 0, nsolvers)
        elseif nsolvers != expected_nsolvers
            error("File $file has $nsolvers solvers, expected $expected_nsolvers.")
        end

        success_all = vcat(success_all, tbl.success)
        iters_all   = vcat(iters_all,   tbl.iters)
        feval_all   = vcat(feval_all,   tbl.feval)
        geval_all   = vcat(geval_all,   tbl.geval)

        total_problems += nproblems
        println("Read $(nproblems) problems from $file")
    end

    println("\nTotal problems read: $total_problems")

    return (success=success_all, iters=iters_all, feval=feval_all, geval=geval_all)
end

# =========================
# Solver selection
# =========================

function validate_selected_solvers(selected::Vector{Int}, nsolvers::Int)
    isempty(selected) && error("SELECTED_SOLVERS is empty.")
    length(unique(selected)) == length(selected) || error("SELECTED_SOLVERS contains duplicates.")

    for s in selected
        1 <= s <= nsolvers || error("Selected solver column $s is out of bounds for $nsolvers solvers.")
    end
end

function select_solvers(tbl, selected::Vector{Int})
    return (
        success = tbl.success[:, selected],
        iters   = tbl.iters[:, selected],
        feval   = tbl.feval[:, selected],
        geval   = tbl.geval[:, selected],
    )
end

function selected_solver_names(selected::Vector{Int}, nsolvers::Int)
    all_names = ALL_SOLVER_NAMES === nothing ?
        ["Solver $j" for j in 1:nsolvers] :
        ALL_SOLVER_NAMES

    length(all_names) == nsolvers ||
        error("ALL_SOLVER_NAMES has length $(length(all_names)), but data has $nsolvers solvers.")

    return all_names[selected]
end

# =========================
# Performance profiles
# =========================

"""
    performance_ratios(metric, success)

Given:
- metric[p,s]  = cost for problem p and solver s
- success[p,s] = whether solver s successfully solved problem p

Returns ratio matrix R where:
- R[p,s] = metric[p,s] / best successful metric on problem p
- failures are assigned Inf
- if no solver succeeds on a problem, that problem is excluded from all profiles
"""
function performance_ratios(metric::AbstractMatrix{<:Real}, success::AbstractMatrix{Bool})
    size(metric) == size(success) || error("metric and success must have the same size.")

    nproblems, nsolvers = size(metric)
    R = fill(Inf, nproblems, nsolvers)
    keep = falses(nproblems)

    for p in 1:nproblems
        valid = [success[p, s] && isfinite(metric[p, s]) && metric[p, s] > 0 for s in 1:nsolvers]

        if !any(valid)
            continue
        end

        best = minimum(metric[p, valid])
        keep[p] = true

        for s in 1:nsolvers
            if valid[s]
                R[p, s] = metric[p, s] / best
            end
        end
    end

    return R[keep, :]
end

function profile_curve(ratios::AbstractVector{<:Real}, τgrid::AbstractVector{<:Real})
    n = length(ratios)
    n == 0 && error("Empty ratio vector.")
    return [count(r -> r <= τ, ratios) / n for τ in τgrid]
end

function plot_performance_profile(R::AbstractMatrix{<:Real};
        solver_names::Vector{String},
        title::AbstractString,
        outfile::AbstractString)

    nproblems, nsolvers = size(R)
    nproblems > 0 || error("No valid problems available for performance profile: $title")

    finite_vals = R[isfinite.(R)]
    max_ratio = isempty(finite_vals) ? MIN_XMAX : maximum(finite_vals)
    τmax = max(MIN_XMAX, ceil(max_ratio * 1.05, digits=2))
    τmax = 10.
    τgrid = range(1.0, τmax; length=PROFILE_POINTS)

    plt = plot(
        xlabel = "Performance ratio τ",
        ylabel = "Fraction ρ(τ)",
        # title = title,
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
# Summary printing
# =========================

function print_summary(R::AbstractMatrix{<:Real}, solver_names::Vector{String}, metric_name::AbstractString)
    nproblems, nsolvers = size(R)

    println("\nSummary for $metric_name:")
    for s in 1:nsolvers
        ratios = R[:, s]
        wins = count(r -> r == 1.0, ratios) / nproblems
        solved = count(isfinite, ratios) / nproblems
        @printf("  %-15s wins: %6.2f%%   solved: %6.2f%%\n",
                solver_names[s], 100 * wins, 100 * solved)
    end
end

# =========================
# Main
# =========================

function main()
    tbl_all = collect_all_data(DIR, FILES)
    _, nsolvers_total = size(tbl_all.iters)

    validate_selected_solvers(SELECTED_SOLVERS, nsolvers_total)

    tbl = select_solvers(tbl_all, SELECTED_SOLVERS)
    solver_names = selected_solver_names(SELECTED_SOLVERS, nsolvers_total)

    nproblems, nsolvers = size(tbl.iters)
    oracle = tbl.feval .+ tbl.geval

    println("\nSelected solver columns: $(SELECTED_SOLVERS)")
    println("Selected solver names: ", solver_names)
    println("Total aggregated problems: $nproblems")
    println("Number of selected solvers: $nsolvers")

    metrics = [
        ("Iterations", tbl.iters, OUTFILE_ITERS),
        ("Function + gradient evaluations", oracle, OUTFILE_ORACLE),
        ("Function evaluations", tbl.feval, OUTFILE_FEVAL),
        ("Gradient evaluations", tbl.geval, OUTFILE_GEVAL),
    ]

    for (metric_name, metric, outfile_name) in metrics
        R = performance_ratios(metric, tbl.success)

        println("\nMetric: $metric_name")
        println("  Problems with at least one successful selected solver: $(size(R, 1)) / $nproblems")

        print_summary(R, solver_names, metric_name)

        outfile = joinpath(DIR, outfile_name)
        plot_performance_profile(
            R;
            solver_names=solver_names,
            title="Performance Profile ($metric_name)",
            outfile=outfile
        )

        println("  Saved plot to: $outfile")
    end
end

main()