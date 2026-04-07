###############################################
### LogisticLossMat
###############################################

struct LogisticLossMat{T, TM, R}
    b::T
    A::TM
    mu::R
    temp::T
    temp2::T
    function LogisticLossMat{T, TM, R}(b::T, A::TM, mu::R) where {T, TM, R}
        if mu <= R(0)
            error("parameter mu must be positive")
        end
        new(b, A, mu, similar(b), similar(b))
    end
end

LogisticLossMat(b::T, A :: TM, mu::R=1) where {R, T, TM} = LogisticLossMat{T, TM, R}(b, A, mu)

is_separable(f::Type{<:LogisticLoss}) = true
is_convex(f::Type{<:LogisticLoss}) = true
is_smooth(f::Type{<:LogisticLoss}) = true
is_prox_accurate(f::Type{<:LogisticLoss}) = false

function (f::LogisticLossMat)(x)
    R = Base.eltype(f.b)
    val = R(0)
    for k in eachindex(f.b)
        expbxa = exp(f.b[k] * dot(f.A[k,:], x))
        val += log(R(1) + R(1) / expbxa)
    end
    return f.mu * val
end

function ProximalOperators.:gradient!(g, f::LogisticLossMat, x)
    R = Base.eltype(f.b)
    val = R(0)
    fill!(g, 0.)

    for k in eachindex(f.b)
        expbxa = exp(f.b[k] * dot(f.A[k,:], x))
        sigma = R(1) / (R(1) + R(1) / expbxa)
        g[1:end] .+= f.mu * f.b[k] * (sigma - R(1)) * f.A[k,:]
        val += log(R(1) + R(1) / expbxa)
    end
    return f.mu * val
end

####################################################
### Box
####################################################

function ProximalOperators.:prox(f::IndBox, x, gamma)
    return [
        if x[k] < ProximalOperators.get_kth_elem(f.lb, k) eltype(x)(ProximalOperators.get_kth_elem(f.lb, k)) else (
            if x[k] > ProximalOperators.get_kth_elem(f.ub, k) eltype(x)(ProximalOperators.get_kth_elem(f.ub, k)) else eltype(x)(x[k]) end
        ) 
        end 
        for k in eachindex(x) 
    ], eltype(x)(0)
    # for k in eachindex(x)
    #     if x[k] < get_kth_elem(f.lb, k)
    #         y[k] = get_kth_elem(f.lb, k)
    #     elseif x[k] > get_kth_elem(f.ub, k)
    #         y[k] = get_kth_elem(f.ub, k)
    #     else
    #         y[k] = x[k]
    #     end
    # end
end