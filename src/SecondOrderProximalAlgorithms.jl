__precompile__(false)
module SecondOrderProximalAlgorithms

abstract type ABSTRACT_PROBLEM end
abstract type STATE end

using ProximalCore, ProximalOperators, ProximalAlgorithms, LinearAlgebra

### ProximalOperators
include("ProximalOperators/main.jl")

### ProximalAlgorithms
include("ProximalAlgorithms/accel/l-quasi-newton.jl")

mutable struct Counting{F, I}
    f::F
    eval_count::I
    grad_count::I
    prox_count::I
end

Counting(f::F) where {F} = begin
    count = 0
    Counting{F,typeof(count)}(f, count, count, count)
end

(f::Counting)(x) = begin
    f.eval_count += 1
    f.f(x)
end

function ProximalAlgorithms.:value_and_gradient(c::Counting, x)
    c.eval_count += 1
    c.grad_count += 1

    return ProximalAlgorithms.value_and_gradient(c.f, x)
end

function ProximalAlgorithms.:value_and_gradient(f::ProximalCore.Zero, x)
    return f(x), zero(x)
end

function ProximalAlgorithms.:value_and_gradient(f::ProximalOperators.Quadratic, x)
    grad, fx = ProximalOperators.gradient(f, x)
    return fx, grad
end

function gradient_only(c::Counting, x)
    c.grad_count += 1

    fx, grad_fx = ProximalAlgorithms.value_and_gradient(c.f, x)
    return grad_fx
end

function gradient_only(f, x)
    fx, grad_fx = ProximalAlgorithms.value_and_gradient(f, x)
    return grad_fx
end

function prox_only!(y, c::Counting, x, γ)
    c.prox_count += 1
    
    _ = prox!(y, c.f, x, γ)
end

function prox_only!(y, f, x, γ)
    _ = prox!(y, f, x, γ)
end

function ProximalOperators.:prox!(y, c :: Counting, x, γ)
    c.prox_count += 1
    c.eval_count += 1
    return prox!(y, c.f, x, γ)
end
function ProximalOperators.:prox(c::Counting, x, γ)
    c.prox_count += 1
    c.eval_count += 1
    return prox(c.f, x, γ)
end

#########################################################
### ZeroFPR++
#########################################################

include("ProximalAlgorithms/zerofprpp.jl")

#########################################################
### Panoc+
#########################################################

include("ProximalAlgorithms/panocp.jl")

end # module SecondOrderProximalAlgorithms
