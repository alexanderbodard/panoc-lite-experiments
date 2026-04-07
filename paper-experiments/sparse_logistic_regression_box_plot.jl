#!/usr/bin/env julia

using DelimitedFiles
using Printf
using Statistics
using StatsPlots
using Colors
using LaTeXStrings
using PGFPlotsX
pgfplotsx()

# =========================
# Global settings
# =========================

const DIR = "paper-experiments/output/logistic_regression/"
const NAME_ENDS = ["0.01", "0.02", "0.05", "0.1", "0.2",]
const OUTPUT_FILE = "matvec_boxplot_two_solvers.pdf"
const DELIM = '\t'              # use ',' if needed
const USE_LOG10_Y = false

const SOLVER_A_COL = 2
const SOLVER_B_COL = :last

const SOLVER_A_LABEL = "ZeroFPR"
const SOLVER_B_LABEL = "ZeroFPR++"

# Horizontal separation inside each NAME_END group
const DX = 0.18

const COLOR_SOLVER_A = palette(:default)[1]   # Julia blue
const COLOR_SOLVER_B = palette(:default)[2]   # Julia orange

# =========================
# Read one file
# =========================

function read_problem_file(path::AbstractString)
    data = readdlm(path, DELIM, Float64)

    nrows, nsolvers = size(data)
    nrows >= 3 || error("File $path must have at least 3 rows.")

    col_a = SOLVER_A_COL
    col_b = (SOLVER_B_COL === :last) ? nsolvers : SOLVER_B_COL

    1 <= col_a <= nsolvers || error("In file $path, solver column $col_a does not exist.")
    1 <= col_b <= nsolvers || error("In file $path, solver column $col_b does not exist.")

    matvecs = data[2, :] .+ data[3, :]
    return matvecs[col_a], matvecs[col_b]
end

# =========================
# Collect data for one suffix
# =========================

function collect_matvecs_for_suffix(dir::AbstractString, name_end::AbstractString)
    suffix = name_end * ".csv"
    files = sort(filter(f -> endswith(f, suffix), readdir(dir)))

    if isempty(files)
        @warn "No files ending with \"$suffix\" found in directory: $dir"
        return String[], Float64[], Float64[]
    end

    vals_a = Float64[]
    vals_b = Float64[]

    for file in files
        path = joinpath(dir, file)
        a, b = read_problem_file(path)

        if isfinite(a) && a > 0
            push!(vals_a, a)
        end
        if isfinite(b) && b > 0
            push!(vals_b, b)
        end
    end

    return files, vals_a, vals_b
end

# =========================
# Build data
# =========================

function build_boxplot_data(dir::AbstractString, name_ends::Vector{String})
    labels = String[]
    data_a = Vector{Vector{Float64}}()
    data_b = Vector{Vector{Float64}}()

    println("Reading data from:")
    println("  $dir")

    for name_end in name_ends
        files, vals_a, vals_b = collect_matvecs_for_suffix(dir, name_end)

        println("\nNAME_END = $name_end")
        println("  matched files          : $(length(files))")
        println("  $(SOLVER_A_LABEL) values : $(length(vals_a))")
        println("  $(SOLVER_B_LABEL) values : $(length(vals_b))")

        if isempty(vals_a) || isempty(vals_b)
            @warn "Skipping $name_end because one solver has no valid data."
            continue
        end

        push!(labels, name_end)
        push!(data_a, vals_a)
        push!(data_b, vals_b)
    end

    isempty(labels) && error("No valid data found for any NAME_END.")

    return labels, data_a, data_b
end

# =========================
# Summary
# =========================

function print_summary(labels, data_a, data_b)
    println("\nSummary:")
    for i in eachindex(labels)
        @printf("  %-10s  %-12s n=%4d  median=%10.2f  mean=%10.2f\n",
                labels[i], SOLVER_A_LABEL, length(data_a[i]), median(data_a[i]), mean(data_a[i]))
        @printf("  %-10s  %-12s n=%4d  median=%10.2f  mean=%10.2f\n",
                "",        SOLVER_B_LABEL, length(data_b[i]), median(data_b[i]), mean(data_b[i]))
    end
end

# =========================
# Plot
# =========================

function make_boxplot(labels, data_a, data_b, outfile)

    n = length(labels)
    centers = collect(1:n)

    pos_a = centers .- DX
    pos_b = centers .+ DX

    plt = plot(
        xlabel = L"Ratio $\lambda / \lambda_{\max}$",
        ylabel = "Matrix-vector products",
        legend = :topright,
        size = (1000, 600)
    )

    first_a = true
    first_b = true

    for i in eachindex(labels)

        boxplot!(
            plt,
            fill(pos_a[i], length(data_a[i])),
            data_a[i];
            label = first_a ? SOLVER_A_LABEL : "",
            linewidth = 2,
            alpha = 0.85,
            bar_width = 2DX * 0.9,
            fillcolor = COLOR_SOLVER_A,
            linecolor = COLOR_SOLVER_A
        )

        first_a = false

        boxplot!(
            plt,
            fill(pos_b[i], length(data_b[i])),
            data_b[i];
            label = first_b ? SOLVER_B_LABEL : "",
            linewidth = 2,
            alpha = 0.85,
            bar_width = 2DX * 0.9,
            fillcolor = COLOR_SOLVER_B,
            linecolor = COLOR_SOLVER_B
        )

        first_b = false
    end

    xticks!(plt, centers, labels)
    xlims!(plt, 0.5, n + 0.5)

    if USE_LOG10_Y
        plot!(plt, yscale = :log10)
    end

    savefig(plt, outfile)
    return plt
end

# =========================
# Main
# =========================

function main()
    labels, data_a, data_b = build_boxplot_data(DIR, NAME_ENDS)
    print_summary(labels, data_a, data_b)

    outfile = joinpath(DIR, OUTPUT_FILE)
    make_boxplot(labels, data_a, data_b, outfile)

    println("\nSaved plot to:")
    println("  $outfile")
end

main()